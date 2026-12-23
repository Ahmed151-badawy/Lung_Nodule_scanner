"""
LIDC-IDRI access: nodule list from pylidc, slices from a local copy or from the public archive.

ArchiveSlices downloads only the slices that contain a nodule centre. It reads the first few KB
of each file in a scan to find the slice positions, so the ~133 GB dataset is never stored.
Source: NCI Imaging Data Commons, collection lidc_idri, CC BY 3.0, no login.
"""
import io
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple
from xml.etree import ElementTree

import numpy as np
import pydicom

from data.lidc_labels import consensus_label

ARCHIVE_URL = "https://{bucket}.s3.amazonaws.com/"
HEADER_BYTES = 4096        # enough to reach ImagePositionPatient, which precedes the pixel data
Z_TOLERANCE_MM = 0.5


def import_pylidc():
    """pylidc 0.2.3 uses numpy aliases removed in 1.24 and an unindexed database (100x slower)."""
    for alias, target in (("int", int), ("float", float), ("bool", bool)):
        if alias not in np.__dict__:
            try:
                getattr(np, alias)
            except AttributeError:
                setattr(np, alias, target)
    import pylidc
    try:
        with sqlite3.connect(Path(pylidc.__file__).parent / "pylidc.sqlite") as db:
            db.execute("CREATE INDEX IF NOT EXISTS ix_contours_annotation ON contours(annotation_id)")
            db.execute("CREATE INDEX IF NOT EXISTS ix_annotations_scan ON annotations(scan_id)")
            db.execute("CREATE INDEX IF NOT EXISTS ix_zvals_scan ON zvals(scan_id)")
    except sqlite3.OperationalError:
        pass               # read-only install: works, only slower
    # Clustering compares every pair of annotations and rebuilds both outlines each time
    build = pylidc.Annotation.contours_matrix.fget
    if not hasattr(build, "cache_info"):
        pylidc.Annotation.contours_matrix = property(lru_cache(maxsize=128)(build))
    return pylidc


def scan_nodules(scan, min_annotators: int, min_diameter_mm: float, skipped: Dict[str, int]) -> Iterator[Dict[str, Any]]:
    """Usable nodules of one scan, with the slice through the mean centroid. Needs no images."""
    zvals = scan.slice_zvals
    for ni, anns in enumerate(scan.cluster_annotations(verbose=False)):
        lab = consensus_label([a.malignancy for a in anns], min_annotators)
        if lab is None:
            skipped["few_annotators_or_ambiguous"] += 1
            continue
        diam = float(np.mean([a.diameter for a in anns]))
        if diam < min_diameter_mm:
            skipped["too_small"] += 1
            continue
        c = np.mean([np.asarray(a.centroid, dtype=float) for a in anns], axis=0)     # (row, col, slice)
        k = int(round(c[2]))
        if not 0 <= k < len(zvals):
            skipped["bad_slice"] += 1
            continue
        yield {
            # scan.id: 8 patients have two scans, so patient + nodule number alone is not unique
            "patient_id": scan.patient_id, "nodule_id": f"s{scan.id:04d}n{ni:02d}", "series_uid": scan.series_instance_uid,
            "label": lab["label"], "median_malignancy": lab["median_malignancy"],
            "mean_malignancy": round(lab["mean_malignancy"], 3), "n_annotators": lab["n_annotators"],
            "diameter_mm": round(diam, 2), "median_spiculation": float(np.median([a.spiculation for a in anns])),
            "pixel_spacing_mm": float(scan.pixel_spacing), "slice_idx": k, "slice_z": float(zvals[k]),
            "x": round(float(c[1]), 1), "y": round(float(c[0]), 1),
        }


def slice_path(crops_dir: Path, series_uid: str, z: float) -> Path:
    """Where scripts/fetch_lidc_slices.py keeps a full slice (int16 HU, key 'hu')."""
    return Path(crops_dir) / "slices" / f"{series_uid}_{z:.2f}.npz"


def to_hu(ds) -> np.ndarray:
    return (ds.pixel_array.astype(np.float32) * float(getattr(ds, "RescaleSlope", 1.0))
            + float(getattr(ds, "RescaleIntercept", 0.0)))


def nearest_slice(positions: List[Tuple[float, float, Any]], z: float) -> Any:
    """positions: (z, instance number, item). Same z twice -> lower instance number, as pylidc does."""
    best = min(positions, key=lambda p: (round(abs(p[0] - z), 3), p[1]))
    if abs(best[0] - z) > Z_TOLERANCE_MM:
        raise LookupError(f"no slice within {Z_TOLERANCE_MM} mm of z={z:.2f} (nearest {best[0]:.2f})")
    return best[2]


class LocalSlices:
    """Full local LIDC-IDRI copy, located through pylidc's configuration file."""

    def load(self, scan, zs: List[float]) -> Dict[float, np.ndarray]:
        images = scan.load_all_dicom_images(verbose=False)
        positions = [(float(im.ImagePositionPatient[2]), float(im.InstanceNumber), im) for im in images]
        return {z: to_hu(nearest_slice(positions, z)) for z in zs}


class ArchiveSlices:
    """Slices fetched on demand from the public Imaging Data Commons bucket."""

    def __init__(self, workers: int = 32):
        import duckdb
        import idc_index_data
        import requests
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry

        self.series = {uid: (bucket, uuid) for uid, bucket, uuid in duckdb.execute(
            "SELECT SeriesInstanceUID, aws_bucket, crdc_series_uuid FROM read_parquet(?) "
            "WHERE collection_id = 'lidc_idri' AND Modality = 'CT'",
            [str(idc_index_data.IDC_INDEX_PARQUET_FILEPATH)]).fetchall()}
        self.http = requests.Session()
        self.http.mount("https://", HTTPAdapter(pool_maxsize=workers, max_retries=Retry(
            total=6, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504))))
        self.pool = ThreadPoolExecutor(workers)
        self.bytes_downloaded = 0

    def _get(self, url: str, **kw) -> bytes:
        r = self.http.get(url, timeout=(10, 60), **kw)
        r.raise_for_status()
        self.bytes_downloaded += len(r.content)
        return r.content

    def _list_files(self, base: str, prefix: str) -> List[str]:
        keys, token = [], None
        while True:
            params = {"list-type": "2", "prefix": prefix}
            if token:
                params["continuation-token"] = token
            root = ElementTree.fromstring(self._get(base, params=params))
            keys += [e.text for e in root.iter() if e.tag.endswith("}Key") and e.text.endswith(".dcm")]
            token = next((e.text for e in root.iter() if e.tag.endswith("}NextContinuationToken")), None)
            if not token:
                return keys

    def _position(self, url: str) -> Tuple[float, float, str]:
        for size in (HEADER_BYTES, 16 * HEADER_BYTES):
            head = self._get(url, headers={"Range": f"bytes=0-{size - 1}"})
            try:
                ds = pydicom.dcmread(io.BytesIO(head), stop_before_pixels=True,
                                     specific_tags=["ImagePositionPatient", "InstanceNumber"])
                return float(ds.ImagePositionPatient[2]), float(ds.InstanceNumber), url
            except (AttributeError, EOFError, OSError, ValueError):
                continue   # header longer than expected: read more
        raise ValueError(f"no slice position in {url}")

    def load(self, scan, zs: List[float]) -> Dict[float, np.ndarray]:
        bucket, uuid = self.series[scan.series_instance_uid]
        base = ARCHIVE_URL.format(bucket=bucket)
        positions = list(self.pool.map(self._position, [base + k for k in self._list_files(base, uuid + "/")]))
        out = {}
        for z in zs:
            ds = pydicom.dcmread(io.BytesIO(self._get(nearest_slice(positions, z))))
            if ds.SeriesInstanceUID != scan.series_instance_uid:
                raise ValueError("archive returned a slice from another series")
            if abs(float(ds.PixelSpacing[0]) - float(scan.pixel_spacing)) > 0.01:
                raise ValueError("pixel spacing differs between the archive and the annotations")
            out[z] = to_hu(ds)
        return out
