"""
Small U-Net that outlines the nodule at a clicked point (single axial slice).

Trained on LIDC-IDRI radiologist outlines by scripts/train_segmenter.py, including clicks on
places without a nodule, for which the correct answer is an empty outline.
"""
import logging
from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

from utils.crops import crop_patch_2d

logger = logging.getLogger(__name__)

WEIGHTS_PATH = "model/nodule_outline.pth"
PATCH_MM, PATCH_PX = 72.0, 96          # 0.75 mm per pixel


class NoduleUNet(nn.Module):
    def __init__(self, widths: Tuple[int, ...] = (8, 24, 48, 72)):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        w = widths
        self.down = nn.ModuleList([block(2, w[0]), block(w[0], w[1]), block(w[1], w[2]), block(w[2], w[3])])
        self.up = nn.ModuleList([block(w[3] + w[2], w[2]), block(w[2] + w[1], w[1]), block(w[1] + w[0], w[0])])
        self.out = nn.Conv2d(w[0], 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, layer in enumerate(self.down):
            x = layer(x if i == 0 else nn.functional.max_pool2d(x, 2))
            skips.append(x)
        for layer, skip in zip(self.up, reversed(skips[:-1])):
            x = nn.functional.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = layer(torch.cat([x, skip], 1))
        return self.out(x)


@lru_cache(maxsize=2)
def load_outline_model(path: str = WEIGHTS_PATH) -> Optional[NoduleUNet]:
    """The trained outline network, or None (the segmenter then uses its HU threshold)."""
    if not Path(path).exists():
        logger.warning("Outline network %s not found; falling back to HU thresholding.", path)
        return None
    model = NoduleUNet()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def network_input(patch_hu: np.ndarray) -> np.ndarray:
    """[..., H, W] HU -> [..., 2, H, W]: lung window and soft-tissue window, both in [0, 1]."""
    lung = (np.clip(patch_hu, -1000, 400) + 1000) / 1400
    soft = (np.clip(patch_hu, -160, 240) + 160) / 400
    return np.stack([lung, soft], axis=-3).astype(np.float32)


@torch.inference_mode()
def outline_probability(model: nn.Module, slice_hu: np.ndarray, center_xy: Tuple[float, float],
                        spacing_mm: Tuple[float, float]) -> np.ndarray:
    """Probability map [PATCH_PX, PATCH_PX] of the patch centred on center_xy."""
    patch = crop_patch_2d(slice_hu, center_xy, spacing_mm, PATCH_MM, PATCH_PX)
    device = next(model.parameters()).device
    return torch.sigmoid(model(torch.from_numpy(network_input(patch))[None].to(device)))[0, 0].cpu().numpy()


def to_slice(prob: np.ndarray, center_xy: Tuple[float, float], spacing_mm: Tuple[float, float],
             shape: Tuple[int, int]) -> np.ndarray:
    """Inverse of crop_patch_2d: resample the patch back onto the slice's own pixels."""
    step = PATCH_MM / PATCH_PX
    x = (np.arange(shape[1], dtype=np.float32) - center_xy[0]) * spacing_mm[1] / step + PATCH_PX / 2 - 0.5
    y = (np.arange(shape[0], dtype=np.float32) - center_xy[1]) * spacing_mm[0] / step + PATCH_PX / 2 - 0.5
    return cv2.remap(prob, np.tile(x, (shape[0], 1)), np.tile(y[:, None], (1, shape[1])),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)


def component_near(mask: np.ndarray, seed_xy: Tuple[float, float], max_distance_px: float) -> Optional[np.ndarray]:
    """Connected component under the seed, or the nearest one within reach."""
    n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    ys, xs = np.nonzero(lab)
    d2 = (ys - seed_xy[1]) ** 2 + (xs - seed_xy[0]) ** 2
    j = int(np.argmin(d2))
    if d2[j] > max_distance_px ** 2:
        return None
    return (lab == lab[ys[j], xs[j]]).astype(np.uint8)


def segment_at_seed(model: nn.Module, slice_hu: np.ndarray, seed_xy: Tuple[float, float],
                    spacing_mm: Tuple[float, float], threshold: float = 0.5, max_distance_mm: float = 4.0) -> np.ndarray:
    """Outline (uint8 0/1, slice size) of the nodule at the seed; all zero when there is none."""
    empty = np.zeros(slice_hu.shape, np.uint8)
    reach = max_distance_mm / float(np.sqrt(spacing_mm[0] * spacing_mm[1]))
    center, found = (float(seed_xy[0]), float(seed_xy[1])), None
    for _ in range(2):                                        # second pass: centred on the nodule, not the click
        prob = to_slice(outline_probability(model, slice_hu, center, spacing_mm), center, spacing_mm, slice_hu.shape)
        mask = component_near(prob >= threshold, seed_xy, reach)
        if mask is None:
            return empty if found is None else found
        found = mask
        ys, xs = np.nonzero(mask)
        center = (float(xs.mean()), float(ys.mean()))
    contours, _ = cv2.findContours(found, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(found, contours, -1, 1, -1)              # fill cavities: diameters use the outer border
    return found
