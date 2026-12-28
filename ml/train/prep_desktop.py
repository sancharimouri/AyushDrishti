"""Data prep (Kaggle CPU): one cached, identically preprocessed copy of every image + manifest.

Sources (originals wherever practical):
  * EyePACS 2015 (Kaggle DR Detection) train 35,126 + test 53,576 labelled images. The original
    is 82 GB of split 7z volumes, so photos come from the 1024-px aspect-preserving mirror
    c7934597/resized-2015-2019-diabetic-retinopathy-detection; its trainLabels15.csv was checked
    byte-identical to the official trainLabels.csv.
  * APTOS 2019 train (3,662), from the competition itself.
  * IDRiD official release: grading 413 train / 103 test,
    plus the 81 lesion-segmentation images and masks (for Grad-CAM++ evaluation).
  * EyeQ quality labels (Fu et al. 2019) from the authors' GitHub, joined onto EyePACS.
  * mBRSET is cached separately (prep_mbrset.py) and joins at training time as domain "mbrset".

Splits (seeded, fixed here once, never changed after results):
  * EyePACS by patient (both eyes together), stratified by the patient's worst grade.
    Test = 10% of patients, drawn ONLY from the 2015 test set, so no test image was ever used
    to train the reused EyeQ gradability model (EyeQ train = 2015 train images). Val = 5%.
  * APTOS has no patient ids: near-duplicate images (dhash) are grouped and kept on one side.
    80 / 10 / 10 by group, stratified by grade.
  * IDRiD: official test set = test; official train split 85 / 15 into train / val.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import urllib.request
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ayush.data import CACHE_SIZE, dhash, preprocess, quality_stats, retina_box  # noqa: E402

SEED = 20261114
EYEQ_URL = "https://raw.githubusercontent.com/HzFu/EyeQ/master/data/Label_EyeQ_{}.csv"
LESIONS = {"MA": "1. Microaneurysms", "HE": "2. Haemorrhages", "EX": "3. Hard Exudates",
           "SE": "4. Soft Exudates", "OD": "5. Optic Disc"}


def find(root: Path, name: str) -> Path:
    hits = sorted(root.rglob(name))
    if not hits:
        raise SystemExit(f"[error] {name!r} not found under {root}; is the dataset attached?")
    return hits[0]


# ---------------------------------------------------------------- loaders: (id, domain, src, grade, patient, source_set)
def load_eyepacs(root: Path):
    rows = []
    for fname, source_set in (("trainLabels15.csv", "eyepacs15_train"), ("testLabels15.csv", "eyepacs15_test")):
        labels = find(root, fname)
        images = next(p for p in labels.parents[1].rglob("resized_traintest15_train19") if p.is_dir())
        for r in csv.DictReader(open(labels)):
            rows.append((r["image"], "eyepacs", images / f"{r['image']}.jpg", int(r["level"]),
                         "eyepacs:" + r["image"].split("_")[0], source_set))
    return rows


def load_aptos(root: Path):
    labels = next(p for p in root.rglob("train.csv") if (p.parent / "train_images").is_dir())
    return [(r["id_code"], "aptos", labels.parent / "train_images" / f"{r['id_code']}.png", int(r["diagnosis"]),
             None, "aptos19_train") for r in csv.DictReader(open(labels))]


def load_idrid(root: Path):
    rows = []
    for tag, setname in (("a", "Training"), ("b", "Testing")):
        labels = find(root, f"{tag}. IDRiD_Disease Grading_{setname} Labels.csv")
        folder = labels.parents[1] / "1. Original Images" / f"{tag}. {setname} Set"
        for r in csv.DictReader(open(labels, encoding="utf-8-sig")):
            name = (r.get("Image name") or "").strip()
            if name:
                rows.append((name, "idrid", folder / f"{name}.jpg", int(r["Retinopathy grade"]), "idrid:" + name,
                             f"idrid_{setname.lower()}"))
    return rows


def load_eyeq(root: Path) -> dict:
    out = {}
    for split in ("train", "test"):
        try:
            text = urllib.request.urlopen(EYEQ_URL.format(split), timeout=60).read().decode()
            print(f"[eyeq] {split} from the authors' GitHub")
        except Exception as exc:   # fall back to an attached copy of the same file
            print(f"[eyeq] GitHub unavailable ({exc}); looking for an attached copy")
            text = next(root.rglob(f"Label_EyeQ_{split}*.csv")).read_text()
        for r in csv.DictReader(text.splitlines()):
            out[Path(r["image"]).stem] = (int(r["quality"]), split)
    return out


# ---------------------------------------------------------------- per-image work (runs in a pool)
def work(task):
    image_id, domain, src, out_dir = task
    dest = Path(out_dir) / "img" / domain / f"{image_id}.jpg"
    try:
        with Image.open(src) as im:
            im = im.convert("RGB")
            w, h = im.size
            box = retina_box(im)
            cached = preprocess(im, CACHE_SIZE, box=box)
        dest.parent.mkdir(parents=True, exist_ok=True)
        cached.save(dest, quality=95)
        b, lap = quality_stats(cached)
        return image_id, domain, {"path": str(dest.relative_to(out_dir)), "orig_w": w, "orig_h": h,
                                  "crop_ok": int(box is not None), "brightness": round(b, 2),
                                  "lapvar": round(lap, 2), "dhash": f"{dhash(cached):064x}"}
    except Exception as exc:
        return image_id, domain, {"error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------- splits
def stratified_take(keys_by_stratum: dict, fraction: float, rng: random.Random) -> set:
    taken = set()
    for stratum in sorted(keys_by_stratum):
        keys = sorted(keys_by_stratum[stratum])
        rng.shuffle(keys)
        taken.update(keys[: round(len(keys) * fraction)])
    return taken


def hamming_groups(hashes: list[str], max_distance: int) -> list[int]:
    """Union-find over images whose 256-bit dhashes differ by <= max_distance bits."""
    bits = np.array([[int(c) for c in bin(int(h, 16))[2:].zfill(256)] for h in hashes], dtype=np.float32)
    dist = bits @ (1 - bits).T + (1 - bits) @ bits.T
    parent = list(range(len(hashes)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in zip(*np.where(np.triu(dist <= max_distance, 1))):
        parent[root(i)] = root(j)
    return [root(i) for i in range(len(hashes))]


def assign_splits(rows: list[dict], rng: random.Random) -> None:
    # EyePACS: by patient, stratified by the patient's worst grade
    ep = [r for r in rows if r["domain"] == "eyepacs"]
    worst, test_set = defaultdict(int), {}
    eyeq_train = {r["patient"] for r in ep if r["eyeq_split"] == "train"}
    for r in ep:
        worst[r["patient"]] = max(worst[r["patient"]], r["grade"])
        test_set[r["patient"]] = r["source_set"]
    n_patients = len(worst)
    from_test15 = defaultdict(list)
    for p, g in worst.items():
        if test_set[p] == "eyepacs15_test" and p not in eyeq_train:   # gate never trained on a test eye
            from_test15[g].append(p)
    frac_test = 0.10 * n_patients / sum(len(v) for v in from_test15.values())
    test = stratified_take(from_test15, frac_test, rng)
    rest = defaultdict(list)
    for p, g in worst.items():
        if p not in test:
            rest[g].append(p)
    val = stratified_take(rest, 0.05 * n_patients / sum(len(v) for v in rest.values()), rng)
    for r in ep:
        r["split"] = "test" if r["patient"] in test else "val" if r["patient"] in val else "train"

    # APTOS: near-duplicate groups stand in for patients
    ap = [r for r in rows if r["domain"] == "aptos"]
    groups = hamming_groups([r["dhash"] for r in ap], max_distance=24)
    by_group = defaultdict(list)
    for r, g in zip(ap, groups):
        r["patient"] = f"aptos:g{g}"
        by_group[r["patient"]].append(r)
    strata = defaultdict(list)
    for g, members in by_group.items():
        strata[max(m["grade"] for m in members)].append(g)
    a_test = stratified_take(strata, 0.10, rng)
    strata_rest = {k: [g for g in v if g not in a_test] for k, v in strata.items()}
    a_val = stratified_take(strata_rest, 0.10 / 0.90, rng)
    for r in ap:
        r["split"] = "test" if r["patient"] in a_test else "val" if r["patient"] in a_val else "train"

    # IDRiD: official test; official train -> train / val
    idr = [r for r in rows if r["domain"] == "idrid"]
    strata = defaultdict(list)
    for r in idr:
        if r["source_set"] == "idrid_training":
            strata[r["grade"]].append(r["patient"])
    i_val = stratified_take(strata, 0.15, rng)
    for r in idr:
        r["split"] = "test" if r["source_set"] == "idrid_testing" else "val" if r["patient"] in i_val else "train"


# ---------------------------------------------------------------- IDRiD lesion masks (same geometry as the images)
def prep_segmentation(root: Path, out: Path, grading_rows: list[dict]) -> list[dict]:
    seg_rows = []
    grading_hash = [(int(r["dhash"], 16), r["id"], r["split"]) for r in grading_rows]
    seg_root = find(root, "2. All Segmentation Groundtruths").parent
    for tag, setname in (("a", "Training"), ("b", "Testing")):
        images = seg_root / "1. Original Images" / f"{tag}. {setname} Set"
        masks = seg_root / "2. All Segmentation Groundtruths" / f"{tag}. {setname} Set"
        for src in sorted(images.glob("*.jpg")):
            with Image.open(src) as im:
                im = im.convert("RGB")
                box = retina_box(im)
                cached = preprocess(im, CACHE_SIZE, box=box)
            dest = out / "img" / "idrid_seg" / src.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            cached.save(dest, quality=95)
            row = {"id": src.stem, "path": str(dest.relative_to(out)), "seg_set": setname.lower()}
            for code, folder in LESIONS.items():
                mfile = masks / folder / f"{src.stem}_{code}.tif"
                if mfile.exists():
                    with Image.open(mfile) as m:
                        m = m.convert("L").point(lambda v: 255 if v > 0 else 0)
                        mm = preprocess(m, CACHE_SIZE, box=box, resample=Image.NEAREST)
                    mdest = out / "masks" / "idrid_seg" / f"{src.stem}_{code}.png"
                    mdest.parent.mkdir(parents=True, exist_ok=True)
                    mm.save(mdest)
                    row[code] = str(mdest.relative_to(out))
            h = dhash(cached)
            d, gid, gsplit = min(((bin(h ^ gh).count("1"), i, s) for gh, i, s in grading_hash))
            row.update({"nearest_grading_id": gid, "nearest_grading_split": gsplit, "nearest_distance": d})
            seg_rows.append(row)
    return seg_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="/kaggle/input")
    ap.add_argument("--out", default="/kaggle/working")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N images per domain")
    a = ap.parse_args()
    root, out = Path(a.input), Path(a.out)
    rng = random.Random(SEED)

    sources = load_eyepacs(root) + load_aptos(root) + load_idrid(root)
    if a.limit:
        per = Counter()
        sources = [s for s in sources if (per.update([s[1]]) or per[s[1]] <= a.limit)]
    print(f"[data] {Counter(s[1] for s in sources)}")
    meta = {(s[0], s[1]): s for s in sources}

    results, errors = {}, []
    with Pool(a.workers) as pool:
        for n, (image_id, domain, info) in enumerate(pool.imap_unordered(
                work, [(s[0], s[1], str(s[2]), str(out)) for s in sources], chunksize=32), 1):
            (errors.append((image_id, info["error"])) if "error" in info else results.__setitem__((image_id, domain), info))
            if n % 5000 == 0:
                print(f"[prep] {n}/{len(sources)}", flush=True)
    print(f"[prep] done: {len(results)} ok, {len(errors)} failed {errors[:5]}")

    eyeq = load_eyeq(root)
    rows = []
    for key, info in results.items():
        image_id, domain, _, grade, patient, source_set = meta[key]
        q = eyeq.get(image_id) if domain == "eyepacs" else None
        rows.append({"id": image_id, "domain": domain, "grade": grade, "patient": patient, "source_set": source_set,
                     "eyeq_quality": "" if q is None else q[0], "eyeq_split": "" if q is None else q[1], **info})
    rows.sort(key=lambda r: (r["domain"], r["id"]))
    assign_splits(rows, rng)

    fields = ["id", "domain", "split", "grade", "patient", "source_set", "path", "eyeq_quality", "eyeq_split",
              "brightness", "lapvar", "crop_ok", "orig_w", "orig_h", "dhash"]
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows({k: r[k] for k in fields} for r in rows)

    seg = prep_segmentation(root, out, [r for r in rows if r["domain"] == "idrid"])
    with open(out / "idrid_seg_manifest.csv", "w", newline="") as f:
        keys = sorted({k for r in seg for k in r})
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(seg)

    # ---- checks the split rules promise
    test_patients = {r["patient"] for r in rows if r["split"] == "test"}
    for split_a, split_b in (("train", "test"), ("train", "val"), ("val", "test")):
        pa = {r["patient"] for r in rows if r["split"] == split_a}
        pb = {r["patient"] for r in rows if r["split"] == split_b}
        assert not pa & pb, f"patient overlap {split_a}/{split_b}"
    eyeq_train_in_test = sum(1 for r in rows if r["split"] == "test" and r["eyeq_split"] == "train")
    assert eyeq_train_in_test == 0, "EyeQ-train image in the test split"
    report = {
        "seed": SEED, "cache_size": CACHE_SIZE, "n_images": len(rows), "failed": errors,
        "counts": {f"{d}/{s}": dict(sorted(Counter(r["grade"] for r in rows if r["domain"] == d and r["split"] == s).items()))
                   for d in ("eyepacs", "aptos", "idrid") for s in ("train", "val", "test")},
        "patients": {f"{d}/{s}": len({r["patient"] for r in rows if r["domain"] == d and r["split"] == s})
                     for d in ("eyepacs", "aptos", "idrid") for s in ("train", "val", "test")},
        "aptos_duplicate_groups": Counter(Counter(r["patient"] for r in rows if r["domain"] == "aptos").values()),
        "crop_failed": Counter(r["domain"] for r in rows if not r["crop_ok"]),
        "eyeq_joined": Counter(r["eyeq_split"] for r in rows if r["domain"] == "eyepacs"),
        "eyeq_train_images_in_test": eyeq_train_in_test,
        "n_test_patients": len(test_patients),
        "segmentation": {"n": len(seg), "nearest_grading_split": Counter(r["nearest_grading_split"] for r in seg),
                         "likely_same_photo_as_grading (dhash<=24)": sum(r["nearest_distance"] <= 24 for r in seg)},
    }
    report["aptos_duplicate_groups"] = {str(k): v for k, v in report["aptos_duplicate_groups"].items()}
    (out / "prep_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str)[:4000])


if __name__ == "__main__":
    main()
