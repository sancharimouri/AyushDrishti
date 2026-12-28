"""Rule-and-threshold quality gate on mBRSET quality labels (final_quality "no" = inadequate photo): inference and
threshold choice only (CPU); chosen on validation, reported once on test.

Gate: stage 1 = brightness / Laplacian-variance rules; stage 2 = EyeQ gradability model (EfficientNet-B0, P(reject)),
applied only when the DR model does not flag referable DR (a flagged eye is never sent back). Compares thresholds
from desktop labels with thresholds re-tuned on mBRSET; the learned probe is ../train/quality_gate.py.
Writes ml/build/results/gate/: p_reject.npz (all 5,164 photos), gate.json.
Run: python ml/evaluate/quality_gate.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ayush import metrics  # noqa: E402
from ayush.gate import p_reject  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "ml/build/mbrset_cache"
ASSETS = ROOT / "ml/build/assets_desktop"
OUT = ROOT / "ml/build/results/gate"
MAX_GOOD_REFUSED = 0.05      # same budget as the original EyePACS calibration


def p_reject_all(rows):
    gate = ort.InferenceSession(str(ASSETS / "gradability.onnx"), providers=["CPUExecutionProvider"])
    out = []
    for k, r in enumerate(rows):
        out.append(p_reject(gate, Image.open(CACHE / r["path"]).convert("RGB")))
        if (k + 1) % 1000 == 0:
            print(k + 1, flush=True)
    return np.array(out)


def rates(refused, bad):
    return {"good_refused": float(refused[~bad].mean()), "bad_caught": float(refused[bad].mean()),
            "refused": float(refused.mean()), "n": int(len(bad)), "n_bad": int(bad.sum())}


def stage1(b, lv, t):
    return (b < t["brightness_min"]) | (b > t["brightness_max"]) | (lv < t["lapvar_min"])


def tune_stage1(b, lv, bad, budget):
    """As ayush.gate.calibrate_stage1, on mBRSET-val quality labels: percentiles of the GOOD photos."""
    best = (-1.0, None)
    for qb_lo in (0, .5, 1, 2, 3, 4):
        for qb_hi in (100, 99.5, 99, 98, 97):
            for ql in (0, .5, 1, 2, 3, 4, 5):
                t = {"brightness_min": float(np.percentile(b[~bad], qb_lo)) if qb_lo else -np.inf,
                     "brightness_max": float(np.percentile(b[~bad], qb_hi)) if qb_hi < 100 else np.inf,
                     "lapvar_min": float(np.percentile(lv[~bad], ql)) if ql else -np.inf}
                ref = stage1(b, lv, t)
                if ref[~bad].mean() <= budget and ref[bad].mean() > best[0]:
                    best = (ref[bad].mean(), t)
    return best[1]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((CACHE / "mbrset_meta.csv").open()))
    cache = OUT / "p_reject.npz"
    if cache.exists():
        pr = np.load(cache)["p_reject"]
    else:
        pr = p_reject_all(rows)
        np.savez_compressed(cache, id=np.array([r["id"] for r in rows]), p_reject=pr)
    split = np.array([r["split"] for r in rows])
    bad = np.array([r["quality"] == "no" for r in rows])
    b = np.array([float(r["brightness"]) for r in rows])
    lv = np.array([float(r["lapvar"]) for r in rows])
    old_cfg = json.loads((ASSETS / "app_config.json").read_text())["quality"]
    old = {**{k: old_cfg["stage1"][k] for k in ("brightness_min", "brightness_max", "lapvar_min")},
           "p_reject_threshold": old_cfg["gradability_threshold"]}

    v, te = split == "val", split == "test"
    report = {"signal_auc_test": {"p_reject": metrics.roc_auc(pr[te], bad[te]),
                                  "neg_lapvar": metrics.roc_auc(-lv[te], bad[te]),
                                  "neg_brightness": metrics.roc_auc(-b[te], bad[te])},
              "signal_auc_val": {"p_reject": metrics.roc_auc(pr[v], bad[v]),
                                 "neg_lapvar": metrics.roc_auc(-lv[v], bad[v])}}
    # re-tune on val: the share of the 5% false-refusal budget given to stage 1 is itself chosen on val
    # (stage 1 may get nothing when its rules do not separate good from bad phone photos), then the P(reject)
    # threshold takes the rest
    off = {"brightness_min": -np.inf, "brightness_max": np.inf, "lapvar_min": -np.inf}
    best_all = (-1.0, None, None)
    for share in (0.0, 0.25, 0.5, 0.75):
        s1 = tune_stage1(b[v], lv[v], bad[v], MAX_GOOD_REFUSED * share) if share else off
        s1 = s1 or off
        s1v = stage1(b[v], lv[v], s1)
        best = (-1.0, 1.01)
        for thr in np.unique(np.round(pr[v], 4)):
            ref = s1v | (pr[v] >= thr)
            if ref[~bad[v]].mean() <= MAX_GOOD_REFUSED and ref[bad[v]].mean() > best[0]:
                best = (ref[bad[v]].mean(), float(thr))
        report.setdefault("budget_share_stage1_val_caught", {})[share] = best[0]
        if best[0] > best_all[0]:
            best_all = (best[0], s1, best[1])
    new = {**best_all[1], "p_reject_threshold": best_all[2]}
    for name, t in (("old_eyepacs", old), ("retuned_mbrset_val", new)):
        for sname, m in (("val", v), ("test", te)):
            s = stage1(b[m], lv[m], t)
            g = pr[m] >= t["p_reject_threshold"]
            report[f"{name}_{sname}"] = {"stage1": rates(s, bad[m]), "stage2": rates(g, bad[m]),
                                         "combined": rates(s | g, bad[m])}
    report["thresholds"] = {"old_eyepacs": old, "retuned_mbrset_val": new,
                            "rule": "refuse if stage1 fails or P(reject) >= threshold (stage 2 exempts referable eyes "
                                    "in the app; that exception is applied in analysis.py)",
                            "budget_good_refused_val": MAX_GOOD_REFUSED}
    (OUT / "gate.json").write_text(json.dumps(report, indent=2, default=float))
    for k in ("signal_auc_test", "old_eyepacs_test", "retuned_mbrset_val_test"):
        print(k, json.dumps(report[k] if "auc" in k else report[k]["combined"]))
    print("thresholds", new)


if __name__ == "__main__":
    main()
