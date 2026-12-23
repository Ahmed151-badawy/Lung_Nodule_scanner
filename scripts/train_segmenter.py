"""
Train and evaluate the nodule outline network (preprocessing/nodule_unet.py) on LIDC-IDRI.

Needs scripts/build_lidc_crops.py and scripts/fetch_lidc_slices.py first, and pylidc.
    python scripts/train_segmenter.py                                          # train (about 45 min on a CPU)
    python scripts/train_segmenter.py --evaluate test                          # score the installed weights
Reference: pixels inside at least half of the radiologists' outlines on the nodule's central slice.
Patients are split into train / val / test once (--seed). Use "val" for every decision and "test"
only for the final number.
"""
import argparse, copy, json, logging, pickle, sys, time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from data.crop_dataset import read_manifest
from data.lidc_source import import_pylidc, slice_path
from preprocessing.nodule_segmenter import AnatomicalNoduleSegmenter
from preprocessing.nodule_unet import PATCH_MM, PATCH_PX, WEIGHTS_PATH, NoduleUNet, load_outline_model, network_input
from utils.crops import crop_patch_2d

CENTER = slice(PATCH_PX // 2 - 8, PATCH_PX // 2 + 8)


def outline_mask(ann, z, shape):
    """One radiologist's filled outline on slice z, or None. LIDC outlines run just outside the nodule."""
    mask, found = np.zeros(shape, np.uint8), False
    for c in ann.contours:
        if abs(c.image_z_position - z) > 0.01:
            continue
        pts = c.to_matrix(include_k=False)[:, ::-1].astype(np.int32).reshape(-1, 1, 2)
        part = np.zeros(shape, np.uint8)
        cv2.fillPoly(part, [pts], 1)
        if len(pts) > 8:
            cv2.polylines(part, [pts], True, 0, 1)
        if c.inclusion:
            mask |= part
            found = True
        else:
            mask &= 1 - part
    return mask if found else None


def load_references(rows, crops):
    """index -> {"box", "mask", "near"}; near = centres of everything annotated around the slice."""
    cache = Path(crops) / "outlines.pkl"                      # written by this script only
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    pl, by_scan, out = import_pylidc(), defaultdict(list), {}
    for i, r in enumerate(rows):
        by_scan[r["series_uid"]].append(i)
    for uid, ids in by_scan.items():
        scan = pl.query(pl.Scan).filter(pl.Scan.series_instance_uid == uid).first()
        clusters = scan.cluster_annotations(verbose=False)
        centers = [(c.image_z_position, c.to_matrix(include_k=False).mean(0)) for a in scan.annotations for c in a.contours]
        for i in ids:
            z = float(rows[i]["slice_z"])
            shape = np.load(slice_path(crops, uid, z))["hu"].shape
            anns = clusters[int(rows[i]["nodule_id"].split("n")[1])]
            masks = [m for m in (outline_mask(a, z, shape) for a in anns) if m is not None]
            agreed = (np.sum(masks, 0) * 2 >= len(anns)).astype(np.uint8) if masks else np.zeros(shape, np.uint8)
            if agreed.sum() < 4:
                continue
            ys, xs = np.nonzero(agreed)
            y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
            out[i] = {"box": (y0, y1, x0, x1), "mask": agreed[y0:y1, x0:x1],
                      "near": [(float(p[1]), float(p[0])) for cz, p in centers if abs(cz - z) < 6]}
    cache.write_bytes(pickle.dumps(out))
    return out


def split_patients(rows, seed):
    """Patient-disjoint; 20% test, then 15% of the rest for validation; test stratified by label."""
    rng = np.random.RandomState(seed)
    patients = sorted({r["patient_id"] for r in rows})
    malignant = {r["patient_id"] for r in rows if r["label"]}
    test = set()
    for flag in (False, True):
        group = [p for p in patients if (p in malignant) == flag]
        rng.shuffle(group)
        test |= set(group[:round(0.2 * len(group))])
    rest = [p for p in patients if p not in test]
    rng.shuffle(rest)
    return test, set(rest[:round(0.15 * len(rest))])


class Nodules:
    def __init__(self, rows, refs, crops, ids):
        self.rows, self.refs, self.ids = rows, refs, ids
        self.hu = {i: np.load(slice_path(crops, rows[i]["series_uid"], float(rows[i]["slice_z"])))["hu"] for i in ids}
        rng, finder = np.random.RandomState(0), AnatomicalNoduleSegmenter()
        self.empty = {i: self._empty_points(i, rng, finder) for i in ids}

    def spacing(self, i):
        return float(self.rows[i]["pixel_spacing_mm"])

    def mask(self, i):
        m = np.zeros(self.hu[i].shape, np.uint8)
        y0, y1, x0, x1 = self.refs[i]["box"]
        m[y0:y1, x0:x1] = self.refs[i]["mask"]
        return m

    def _empty_points(self, i, rng, finder):
        """Clicks inside the lung field, mostly on vessels, away from everything annotated."""
        s, hu = self.spacing(i), self.hu[i]
        ys, xs = np.nonzero(finder.compute_lung_mask(hu.astype(np.float32)))
        if not len(ys):
            return []
        w = np.where(hu[ys, xs] > -500, 8.0, 1.0)
        y0, y1, x0, x1 = self.refs[i]["box"]
        pts = [(xs[j], ys[j]) for j in rng.choice(len(ys), 60, p=w / w.sum())
               if all(np.hypot(xs[j] - a, ys[j] - b) * s > 12 for a, b in self.refs[i]["near"])
               and max(y0 - ys[j], ys[j] - y1, x0 - xs[j], xs[j] - x1) * s > 8]
        return pts[:12]

    def sample(self, i, empty, rng):
        s = self.spacing(i) * rng.uniform(0.88, 1.12)
        mask = self.mask(i)
        if empty:
            x, y = self.empty[i][rng.randint(len(self.empty[i]))]
        else:
            ys, xs = np.nonzero(mask)
            j = rng.randint(len(xs))
            x, y = (xs.mean(), ys.mean()) if rng.rand() < 0.5 else (xs[j], ys[j])
            x, y = x + rng.normal(0, 1 / s), y + rng.normal(0, 1 / s)
        hu = crop_patch_2d(self.hu[i], (x, y), (s, s), PATCH_MM, PATCH_PX)
        target = crop_patch_2d(mask, (x, y), (s, s), PATCH_MM, PATCH_PX, 0.0)
        if empty and not target[CENTER, CENTER].any():
            target[:] = 0                                     # a nodule elsewhere in the patch was not clicked
        k = rng.randint(4)
        hu, target = np.rot90(hu, k), np.rot90(target, k)
        if rng.rand() < 0.5:
            hu, target = hu[:, ::-1], target[:, ::-1]
        noise = rng.normal(0, 1, hu.shape) * rng.uniform(0, 45) * (rng.rand() < 0.6)
        return network_input(hu + noise + rng.normal(0, 15)), (target > 0.5).astype(np.float32).copy()


def evaluate(segmenter, nodules):
    """Clicks near each nodule's centre, plus two clicks per slice where nothing was annotated."""
    rng, dice, ratio, missed, false, clicks = np.random.RandomState(1), [], [], 0, 0, 0

    def mean_diameter(mask, hu, s):
        r = segmenter.measure_recist_11(mask, hu, (s, s))
        return r.mean_recist_diameter_mm if r else 0.0

    for i in nodules.ids:
        s, ref, hu = nodules.spacing(i), nodules.mask(i), nodules.hu[i].astype(np.float32)
        ys, xs = np.nonzero(ref)
        off = rng.normal(0, min(1.5, nodules.rows[i]["diameter_mm"] / 8), 2) / s
        seed = (int(round(xs.mean() + off[0])), int(round(ys.mean() + off[1])))
        got = segmenter.segment_candidate_roi(hu, seed_point=seed, spacing_mm=(s, s))
        dice.append(2.0 * (got & ref).sum() / (got.sum() + ref.sum()))
        if got.any():
            ratio.append(mean_diameter(got, hu, s) / max(mean_diameter(ref, hu, s), 0.1))
        else:
            missed += 1
        for x, y in nodules.empty[i][:2]:
            clicks += 1
            false += bool(segmenter.segment_candidate_roi(hu, seed_point=(int(x), int(y)), spacing_mm=(s, s)).any())
    dice, ratio = np.array(dice), np.array(ratio)
    return {"n_nodules": len(dice), "n_patients": len({nodules.rows[i]["patient_id"] for i in nodules.ids}),
            "dice_mean": round(float(dice.mean()), 3), "dice_median": round(float(np.median(dice)), 3),
            "outline_failed": round(float((dice < 0.5).mean()), 3), "missed": missed,
            "size_ratio_median": round(float(np.median(ratio)), 3),
            "size_within_25pct_of_all": round(float((np.abs(np.log(ratio)) < np.log(1.25)).sum() / len(dice)), 3),
            "false_outline_on_empty_clicks": round(false / max(clicks, 1), 3), "n_empty_clicks": clicks}


def train(nodules, val, epochs, seed):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    net = NoduleUNet()
    ema = copy.deepcopy(net).eval()
    per_step, steps_per_epoch = 18, len(nodules.ids) // 18
    with_empty = [i for i in nodules.ids if nodules.empty[i]]
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * steps_per_epoch)
    step, t0 = 0, time.time()
    for ep in range(1, epochs + 1):
        net.train()
        order, total = rng.permutation(nodules.ids), 0.0
        for b in range(steps_per_epoch):
            batch = [nodules.sample(i, False, rng) for i in order[b * per_step:(b + 1) * per_step]]
            batch += [nodules.sample(with_empty[rng.randint(len(with_empty))], True, rng) for _ in range(6)]
            x, t = (torch.from_numpy(np.stack(v)) for v in zip(*batch))
            z = net(x)[:, 0]
            p = torch.sigmoid(z)
            dice = 1 - (2 * (p * t).sum((1, 2)) + 1) / (p.sum((1, 2)) + t.sum((1, 2)) + 1)
            loss = 4 * F.binary_cross_entropy_with_logits(z, t) + dice.mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step()
            step += 1; total += loss.item()
            with torch.no_grad():                             # averaged weights are steadier than the last ones
                a = min(0.995, step / (step + 20))
                for u, v in zip(ema.state_dict().values(), net.state_dict().values()):
                    u.copy_(u * a + v * (1 - a) if u.is_floating_point() else v)
        print(f"epoch {ep:02d}  loss {total / steps_per_epoch:.3f}  {time.time() - t0:.0f}s", flush=True)
        if ep % 10 == 0 or ep == epochs:
            print("  val", evaluate(AnatomicalNoduleSegmenter(outline_model=ema), val), flush=True)
    return ema


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", default="data/lidc_crops")
    ap.add_argument("--weights", default=WEIGHTS_PATH, help="where to write (training) or read (--evaluate) the weights")
    ap.add_argument("--evaluate", choices=("val", "test"))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args()
    logging.getLogger("preprocessing").setLevel(logging.ERROR)

    rows = read_manifest(args.crops)
    refs = load_references(rows, args.crops)
    test, val = split_patients(rows, args.seed)
    pick = lambda keep: Nodules(rows, refs, args.crops, [i for i in sorted(refs) if keep(rows[i]["patient_id"])])
    meta_path = Path(args.weights).with_suffix(".meta.json")

    if args.evaluate:
        nodules = pick(lambda p: p in (test if args.evaluate == "test" else val))
        result = {"network": evaluate(AnatomicalNoduleSegmenter(outline_model=load_outline_model(args.weights)), nodules),
                  "threshold": evaluate(AnatomicalNoduleSegmenter(), nodules)}
        print(json.dumps(result, indent=2))
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        meta[f"{args.evaluate}_metrics"] = result
    else:
        net = train(pick(lambda p: p not in test and p not in val), pick(lambda p: p in val), args.epochs, seed=0)
        torch.save(net.state_dict(), args.weights)
        meta = {}
    meta.update({"data": "LIDC-IDRI (CC BY 3.0), radiologist outlines on one slice per nodule", "split_seed": args.seed,
                 "test_patients": sorted(test), "updated": datetime.now(timezone.utc).isoformat(),
                 "intended_use": "RESEARCH ONLY. Not validated for clinical use."})
    meta_path.write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
