"""The desktop-only baseline (never trained on mBRSET) on mBRSET: inference only, CPU.

Exactly the app's path: 512 cache -> inference FDA -> dr_int8.onnx (weight-only INT8). Same validation-only choices
as train.py: FDA reference (training mean | mBRSET-train mean) x beta by val QWK. Writes per-photo predictions in
train.py's format (preds_{val,test}[_flip].npz), so analysis.py treats it like the trained models.
Run: python ml/evaluate/desktop_baseline.py  ->  ml/build/results/desktop_only/
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ayush import fda, metrics, models  # noqa: E402
from ayush.data import normalise, read_manifest  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "ml/build/mbrset_cache"
RUN = ROOT / "ml/build/output/desktop-base/run"
ASSETS = ROOT / "ml/build/assets_desktop"
OUT = ROOT / "ml/build/results/desktop_only"
BETAS = (0.0, 0.005, 0.01, 0.02, 0.03)


def batches(rows, bs=16):
    for i in range(0, len(rows), bs):
        yield torch.stack([torch.from_numpy(np.asarray(Image.open(CACHE / r["path"]).convert("RGB"), dtype=np.float32)
                                            .transpose(2, 0, 1) / 255.0) for r in rows[i:i + bs]])


def run(dr, rows, refs, flip=False):
    """{(ref_name, beta): probs [N,5]} for every setting, one image pass per batch."""
    out = {k: [] for k in refs}
    for x in batches(rows):
        for (name, beta), ref in refs.items():
            xi = fda.to_reference(x, ref, beta)
            views = [xi, xi.flip(3)] if flip else [xi]
            p = 0
            for v in views:
                v = normalise(v).numpy()
                logits = torch.from_numpy(np.concatenate([dr.run(None, {"image": v[j:j + 1]})[0] for j in range(len(v))]))
                p = p + models.grade_probs("coral", logits)
            out[(name, beta)].append(p / len(views))
    return {k: torch.cat(v) for k, v in out.items()}


def dump(path, rows, probs):
    np.savez_compressed(path, id=np.array([r["id"] for r in rows]), domain=np.array([r["domain"] for r in rows]),
                        grade=np.array([r["grade"] for r in rows]), probs=probs.numpy().astype(np.float32))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    o = ort.SessionOptions()
    o.add_session_config_entry("session.disable_quant_qdq", "1")
    dr = ort.InferenceSession(str(ASSETS / "dr_int8.onnx"), sess_options=o, providers=["CPUExecutionProvider"])
    rows = read_manifest(CACHE / "mbrset_manifest.csv")
    split = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    train_ref = torch.from_numpy(np.load(RUN / "fda_reference.npy")).float()
    tgt = split["train"][:: max(1, len(split["train"]) // 600)]
    target_ref = fda.mean_amplitude(batches(tgt))
    refs = {("train_mean", b): train_ref for b in BETAS}
    refs.update({("target_mean", b): target_ref for b in BETAS if b > 0})

    yv = np.array([r["grade"] for r in split["val"]])
    pv = run(dr, split["val"], refs)
    scores = {f"{n}@{b}": metrics.qwk(yv, models.grade_from_probs("coral", p).numpy()) for (n, b), p in pv.items()}
    choice = max(scores, key=scores.get)
    name, beta = choice.split("@")[0], float(choice.split("@")[1])
    print("[val]", scores, "->", choice, flush=True)
    ref = {"train_mean": train_ref, "target_mean": target_ref}[name]
    np.save(OUT / "fda_reference.npy", ref.numpy().astype(np.float32))
    dump(OUT / "preds_val.npz", split["val"], pv[(name, beta)])
    dump(OUT / "preds_val_flip.npz", split["val"], run(dr, split["val"], {(name, beta): ref}, flip=True)[(name, beta)])
    for flip in (False, True):
        pt = run(dr, split["test"], {(name, beta): ref, ("train_mean", 0.0): train_ref}, flip=flip)
        dump(OUT / f"preds_test{'_flip' if flip else ''}.npz", split["test"], pt[(name, beta)])
        if not flip:
            dump(OUT / "preds_test_no_fda.npz", split["test"], pt[("train_mean", 0.0)])
    (OUT / "choice.json").write_text(json.dumps({"fda_infer_reference": name, "fda_infer_beta": beta,
                                                 "val_scores": scores, "model": str(ASSETS / "dr_int8.onnx"),
                                                 "size": 512}, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
