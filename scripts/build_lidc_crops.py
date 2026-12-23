"""
Build nodule patches + manifest from LIDC-IDRI via pylidc.

First run:   python scripts/build_lidc_crops.py --source archive --limit 3 --preview 12
then LOOK at <out>/preview.png: nodules centred, ~1 mm/pixel, labels plausible.
Interrupted runs continue where they stopped when started again with the same settings.

--source archive  downloads only the needed slices from the public NCI Imaging Data Commons.
                  Setup: pip install pylidc idc-index
--source local    uses a full LIDC-IDRI copy (~133 GB).
                  Setup: pip install pylidc ;  create ~/.pylidcrc (Windows: %USERPROFILE%\\pylidc.conf) containing
                      [dicom]
                      path = /path/to/LIDC-IDRI
Output: <out>/patches/*.npy (int16 HU, out_px x out_px, patch_mm wide), <out>/manifest.csv, <out>/build_info.json
"""
import argparse, csv, json, sys, logging
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import cv2

from data.lidc_source import ArchiveSlices, LocalSlices, import_pylidc, scan_nodules
from utils.crops import crop_patch_2d
from utils.image_utils import apply_lung_window

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("build_lidc_crops")

FIELDS = ["patient_id", "nodule_id", "series_uid", "label", "median_malignancy", "mean_malignancy",
          "n_annotators", "diameter_mm", "median_spiculation", "pixel_spacing_mm", "slice_idx",
          "slice_z", "x", "y", "patch_path"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/lidc_crops")
    ap.add_argument("--source", choices=("local", "archive"), default="local")
    ap.add_argument("--patch_mm", type=float, default=64.0)
    ap.add_argument("--out_px", type=int, default=64)
    ap.add_argument("--min_annotators", type=int, default=3)
    ap.add_argument("--min_diameter_mm", type=float, default=3.0)
    ap.add_argument("--limit", type=int, default=0, help="only first N scans (0 = all)")
    ap.add_argument("--preview", type=int, default=0, help="write preview.png with first N patches")
    args = ap.parse_args()

    pl = import_pylidc()                                      # imported late: heavy / optional
    scans = sorted(pl.query(pl.Scan).all(), key=lambda s: (s.patient_id, s.series_instance_uid))
    if args.limit:
        scans = scans[:args.limit]

    out = Path(args.out); (out / "patches").mkdir(parents=True, exist_ok=True)
    settings = {k: getattr(args, k) for k in ("source", "patch_mm", "out_px", "min_annotators", "min_diameter_mm")}
    done = {}                                                 # series_uid -> {"rows": [...], "skipped": {...}}
    progress = out / "progress.jsonl"
    if progress.exists():
        lines = progress.read_text().splitlines()
        if json.loads(lines[0]) != settings:
            sys.exit(f"{out} was built with other settings: {lines[0]}. Use another --out folder.")
        for line in lines[1:]:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:                      # last line cut off by an interruption
                continue
            done[rec["series_uid"]] = rec
        log.info("continuing: %d scans already done", len(done))
    else:
        progress.write_text(json.dumps(settings) + "\n")

    slices = ArchiveSlices() if args.source == "archive" else LocalSlices()
    scan_errors = 0
    with open(progress, "a") as f:
        f.write("\n")                                         # never append to a cut-off line
        for si, scan in enumerate(scans, 1):
            uid = scan.series_instance_uid
            if uid in done:
                continue
            skipped = {"few_annotators_or_ambiguous": 0, "too_small": 0, "bad_slice": 0}
            rows = []
            try:
                nodules = list(scan_nodules(scan, args.min_annotators, args.min_diameter_mm, skipped))
                images = slices.load(scan, sorted({n["slice_z"] for n in nodules})) if nodules else {}
                for n in nodules:
                    sp = n["pixel_spacing_mm"]                # pylidc: isotropic in-plane spacing (mm)
                    patch = crop_patch_2d(images[n["slice_z"]], (n["x"], n["y"]), (sp, sp), args.patch_mm, args.out_px)
                    name = f"{n['patient_id']}_{n['nodule_id']}.npy"
                    np.save(out / "patches" / name, np.clip(patch, -1024, 3071).astype(np.int16))
                    rows.append({**n, "patch_path": f"patches/{name}"})
            except Exception as exc:                          # not recorded as done: retried on the next run
                log.warning("scan %s failed: %s", scan.patient_id, exc); scan_errors += 1; continue
            done[uid] = {"series_uid": uid, "rows": rows, "skipped": skipped}
            f.write(json.dumps(done[uid]) + "\n"); f.flush()
            if si % 10 == 0 or si == len(scans):
                log.info("[%d/%d] %d nodules, %.0f MB downloaded", si, len(scans),
                         sum(len(d["rows"]) for d in done.values()), getattr(slices, "bytes_downloaded", 0) / 1e6)

    used = [done[s.series_instance_uid] for s in scans if s.series_instance_uid in done]
    rows = [r for d in used for r in d["rows"]]
    skipped = {k: sum(d["skipped"][k] for d in used) for k in ("few_annotators_or_ambiguous", "too_small", "bad_slice")}
    skipped["scan_error"] = scan_errors

    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)

    n_mal = sum(r["label"] for r in rows)
    info = {"source": args.source, "patch_mm": args.patch_mm, "out_px": args.out_px, "min_annotators": args.min_annotators,
            "min_diameter_mm": args.min_diameter_mm, "n_nodules": len(rows), "n_malignant": n_mal,
            "n_patients": len({r["patient_id"] for r in rows}), "skipped": skipped,
            "label_definition": "median radiologist malignancy rating: <3 benign, >3 malignant, ==3 excluded "
                                "(perceived malignancy, NOT pathology)"}
    (out / "build_info.json").write_text(json.dumps(info, indent=2))
    log.info("done: %s", info)
    if scan_errors:
        log.warning("%d scans failed; run the same command again to retry them", scan_errors)

    if args.preview and rows:
        tiles = []
        for r in rows[:args.preview]:
            p = np.load(out / r["patch_path"]).astype(np.float32)
            g = apply_lung_window(p)
            g = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR) if g.ndim == 2 else g
            g = cv2.resize(g, (192, 192), interpolation=cv2.INTER_NEAREST)
            cv2.putText(g, f"{'MAL' if r['label'] else 'BEN'} {r['diameter_mm']}mm", (4, 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
            tiles.append(g)
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
        cv2.imwrite(str(out / "preview.png"), grid)
        log.info("wrote %s", out / "preview.png")


if __name__ == "__main__":
    main()
