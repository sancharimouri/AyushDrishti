"""The deployed model on mBRSET: the app's own dr_int8.onnx (weight-only INT8), CPU, inference only.

run_kaggle.py scores the mixed model in FP32; the app runs models/dr_int8.onnx. This scores that file with the run's
own FDA reference and beta (no re-tuning) and reports the four inference variants with the same validation-chosen
thresholds and patient bootstrap as analysis.py.
Run: python ml/evaluate/int8_model.py  ->  ml/build/results/int8/{preds_*.npz, int8.json}
"""
import csv
import json

import numpy as np
import onnxruntime as ort
import torch

from analysis import B, MODELS, ROOT, fuse, load, pred, ref_score
from desktop_baseline import CACHE, batches, dump
from ayush import fda, metrics, models
from ayush.data import normalise, read_manifest

ASSETS = ROOT / "models"
RUN = MODELS["mixed"]
OUT = B / "results/int8"


def run(dr, rows, ref, beta, flip):
    out = []
    for x in batches(rows):
        xi = fda.to_reference(x, ref, beta)
        p = 0
        for v in ([xi, xi.flip(3)] if flip else [xi]):
            v = normalise(v).numpy()
            lg = torch.from_numpy(np.concatenate([dr.run(None, {dr.get_inputs()[0].name: v[j:j + 1]})[0]
                                                  for j in range(len(v))]))
            p = p + models.grade_probs("coral", lg)
        out.append(p / (2 if flip else 1))
    return torch.cat(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    o = ort.SessionOptions()
    o.intra_op_num_threads = 2
    o.add_session_config_entry("session.disable_quant_qdq", "1")
    dr = ort.InferenceSession(str(ASSETS / "dr_int8.onnx"), sess_options=o, providers=["CPUExecutionProvider"])
    cfg = json.loads((RUN / "metrics.json").read_text())
    beta = cfg["fda_infer_beta"]
    ref = torch.from_numpy(np.load(RUN / "fda_reference.npy")).float()
    rows = read_manifest(CACHE / "mbrset_manifest.csv")
    for s in ("val", "test"):
        sr = [r for r in rows if r["split"] == s]
        for flip in (False, True):
            f = OUT / f"preds_{s}{'_flip' if flip else ''}.npz"
            if not f.exists():
                dump(f, sr, run(dr, sr, ref, beta, flip))
                print("[int8]", f.name, flush=True)
    meta = {r["id"]: r for r in csv.DictReader((B / "mbrset_cache/mbrset_meta.csv").open())}
    res = {}
    for variant, flip, fusion in (("single", False, False), ("flip", True, False), ("fusion", False, True),
                                  ("flip+fusion", True, True)):
        v, t = load(OUT, "val", flip, meta), load(OUT, "test", flip, meta)
        if fusion:
            v, t = fuse(v), fuse(t)
        thr = {"sens90_on_val": metrics.threshold_for_sensitivity(ref_score(v["probs"]), v["grade"] >= 2, 0.90)}
        r = metrics.report(t["grade"], pred(t["probs"]), t["probs"], t["patient"], thr, n_boot=1000)
        res[variant] = {"val_qwk": metrics.qwk(v["grade"], pred(v["probs"])), "test": r}
        print(variant, round(res[variant]["val_qwk"], 3), round(r["qwk"], 3), r.get("qwk_ci95"),
              round(r["referable_auc"], 3), r["referable_at"]["sens90_on_val"], flush=True)
    (OUT / "int8.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
