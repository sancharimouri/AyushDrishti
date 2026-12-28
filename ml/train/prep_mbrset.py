"""mBRSET: cache it the way prep_desktop.py caches every other domain (retina crop -> pad square -> resize 512,
Lanczos, JPEG q95).

Source: data/mbrset/{images/,metadata.csv}, the 448-px datathon release on Hugging Face
(`dsrestrepo/mbrset-datathon`, gated): all 5,164 photographs, with its patient-level train/val/test split
(no patient on two sides), used as it is.

Writes ml/build/mbrset_cache/:
  img/mbrset/<id>.jpg   512-px cached copies of all 5,164 images
  mbrset_manifest.csv   prep_desktop.py's manifest columns, graded images only (4,884; ICDR grade)
  mbrset_meta.csv       all 5,164 rows: id, split, patient, eye, laterality, grade ("" = ungraded),
                        quality (final_quality yes/no), artifacts, edema, age, sex, stage-1 stats
Run: python ml/train/prep_mbrset.py
"""
import csv
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ayush.data import CACHE_SIZE, dhash, preprocess, quality_stats, retina_box  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "mbrset"
OUT = ROOT / "ml" / "build" / "mbrset_cache"
FIELDS = ["id", "domain", "split", "grade", "patient", "source_set", "path", "eyeq_quality", "eyeq_split",
          "brightness", "lapvar", "crop_ok", "orig_w", "orig_h", "dhash"]
META = ["id", "split", "patient", "eye", "laterality", "grade", "quality", "artifacts", "edema", "increased_cdr",
        "age", "sex", "brightness", "lapvar", "crop_ok", "path"]


def main():
    rows = list(csv.DictReader((SRC / "metadata.csv").open()))
    assert len(rows) == 5164, len(rows)
    man, meta = [], []
    for k, r in enumerate(rows):
        image_id = Path(r["image"]).stem                    # e.g. 248.3 = patient 248, photo 3
        dest = OUT / "img" / "mbrset" / f"{image_id}.jpg"
        with Image.open(SRC / "images" / r["image"]) as im:
            im = im.convert("RGB")
            box = retina_box(im)
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                preprocess(im, CACHE_SIZE, box=box).save(dest, quality=95)
            w, h = im.size
        with Image.open(dest) as cached:
            b, lap = quality_stats(cached)
            dh = f"{dhash(cached):064x}"
        split = {"train": "train", "val": "val", "test": "test"}[r["split"]]
        patient = f"mbrset_{r['patient']}"
        grade = "" if r["final_icdr"] in ("", "nan") else str(int(float(r["final_icdr"])))
        path = dest.relative_to(OUT).as_posix()
        if grade:
            man.append({"id": image_id, "domain": "mbrset", "split": split, "grade": grade, "patient": patient,
                        "source_set": "mbrset_448", "path": path, "eyeq_quality": "", "eyeq_split": "",
                        "brightness": round(b, 2), "lapvar": round(lap, 2), "crop_ok": int(box is not None),
                        "orig_w": w, "orig_h": h, "dhash": dh})
        meta.append({"id": image_id, "split": split, "patient": patient, "eye": f"{patient}_{r['laterality']}",
                     "laterality": r["laterality"], "grade": grade, "quality": r["final_quality"],
                     "artifacts": r["final_artifacts"], "edema": r["final_edema"], "increased_cdr": r["increased_cdr"],
                     "age": r["age"], "sex": r["sex"], "brightness": round(b, 2), "lapvar": round(lap, 2),
                     "crop_ok": int(box is not None), "path": path})
        if (k + 1) % 500 == 0:
            print(k + 1, flush=True)
    for name, fields, data in (("mbrset_manifest.csv", FIELDS, man), ("mbrset_meta.csv", META, meta)):
        with (OUT / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(data)
    # checks: every image cached, no patient on two sides, graded count as published
    assert len(list((OUT / "img" / "mbrset").glob("*.jpg"))) == 5164 and len(man) == 4884
    sides = {}
    for m in meta:
        sides.setdefault(m["patient"], set()).add(m["split"])
    assert all(len(s) == 1 for s in sides.values())
    print("graded", len(man), "all", len(meta), "crop failed", sum(1 for m in meta if not m["crop_ok"]))


if __name__ == "__main__":
    main()
