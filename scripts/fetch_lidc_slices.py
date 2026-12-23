"""
Keep the full CT slice of every nodule in the manifest (needs scripts/build_lidc_crops.py first).

Used to measure nodules with the app's own segmenter, so a model can be trained and tested on the
sizes it will really receive. Downloads about 1 GB from the public NCI Imaging Data Commons and
keeps the slices compressed in <crops>/slices. Start it again to continue an interrupted run.
"""
import argparse, csv, sys, logging
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from data.lidc_source import ArchiveSlices, slice_path

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logging.getLogger("urllib3").setLevel(logging.ERROR)
log = logging.getLogger("fetch_lidc_slices")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", default="data/lidc_crops")
    args = ap.parse_args()
    root = Path(args.crops)
    (root / "slices").mkdir(exist_ok=True)

    wanted, spacing = defaultdict(set), {}
    with open(root / "manifest.csv", newline="") as f:
        for r in csv.DictReader(f):
            z = float(r["slice_z"])
            if not slice_path(root, r["series_uid"], z).exists():
                wanted[r["series_uid"]].add(z)
            spacing[r["series_uid"]] = float(r["pixel_spacing_mm"])
    log.info("%d scans to fetch", len(wanted))

    archive, failed = ArchiveSlices(), 0
    for i, (uid, zs) in enumerate(sorted(wanted.items()), 1):
        try:
            images = archive.load(SimpleNamespace(series_instance_uid=uid, pixel_spacing=spacing[uid]), sorted(zs))
            for z, hu in images.items():
                path = slice_path(root, uid, z)
                part = path.with_suffix(".part")
                with open(part, "wb") as f:
                    np.savez_compressed(f, hu=np.clip(np.round(hu), -32768, 32767).astype(np.int16))
                part.replace(path)                            # a finished name always means a complete file
        except Exception as exc:
            log.warning("%s failed: %s", uid, exc); failed += 1
        if i % 20 == 0 or i == len(wanted):
            log.info("[%d/%d] %.0f MB downloaded", i, len(wanted), archive.bytes_downloaded / 1e6)
    if failed:
        sys.exit(f"{failed} scans failed; run the same command again to retry them")


if __name__ == "__main__":
    main()
