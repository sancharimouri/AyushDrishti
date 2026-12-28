"""Referral rules for the deployed model (test-time flip), per EYE (mBRSET has two photos per eye), compared at the
same validation-chosen sensitivity target (>= 0.90):
  mean    : refer if the mean P(referable) of the eye's photos >= tau          (the rule the app uses)
  agree   : refer only if BOTH photos >= tau  (score = min over the eye's photos)
  either  : refer if ANY photo >= tau         (score = max)
  grey    : on the mean score, eyes inside [lo, hi] are sent back for a retake instead of a decision;
            lo/hi = val thresholds for a sensitivity / specificity target (three bands, 0.97/0.97 to 0.93/0.90).
            Reported: retake share, sens/spec on decided eyes, and sens/spec if a still-borderline eye is referred.
Thresholds come from validation only; test is scored once. Patient-cluster bootstrap 95% CIs.
Run: python ml/evaluate/referral_rules.py [--int8]  ->  ml/build/results/rules[_int8].json
"""
import csv
import json
from pathlib import Path

import numpy as np

from analysis import B, MODELS, load, ref_score
from ayush import metrics

RUN = MODELS["mixed"]


def eyes(d):
    """-> eye ids, referable truth, per-eye mean/min/max of P(referable), patient of each eye."""
    s = ref_score(d["probs"])
    ids = np.unique(d["eye"])
    sel = [d["eye"] == e for e in ids]
    return {"truth": np.array([d["grade"][m].max() >= 2 for m in sel]),
            "mean": np.array([s[m].mean() for m in sel]), "min": np.array([s[m].min() for m in sel]),
            "max": np.array([s[m].max() for m in sel]), "patient": np.array([d["patient"][m][0] for m in sel]),
            "n_photos": np.array([m.sum() for m in sel])}


def thr_spec(score, pos, min_spec):
    """Lowest threshold whose specificity >= min_spec."""
    neg = np.sort(score[~pos])
    return float(neg[int(np.ceil(min_spec * len(neg))) - 1]) + 1e-9


def boot(fn, patients, n=1000, seed=0):
    uniq, inv = np.unique(patients, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    vals = [fn(np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])) for _ in range(n)]
    vals = np.array(vals, float)
    return [float(np.nanpercentile(v, 2.5)) for v in vals.T], [float(np.nanpercentile(v, 97.5)) for v in vals.T]


def ss(truth, refer, idx=None):
    idx = np.arange(len(truth)) if idx is None else idx
    t, r = truth[idx], refer[idx]
    return (r[t].mean() if t.any() else np.nan, (~r[~t]).mean() if (~t).any() else np.nan)


def main():
    import sys
    int8 = "--int8" in sys.argv   # the app's INT8 grader (int8_model.py predictions): thresholds for app_config "eye"
    run, name, dst = (B / "results/int8", "mixed INT8 (app), test-time flip", "results/rules_int8.json") if int8 else \
        (RUN, "mixed, test-time flip", "results/rules.json")
    meta = {r["id"]: r for r in csv.DictReader((B / "mbrset_cache/mbrset_meta.csv").open())}
    v, t = eyes(load(run, "val", True, meta)), eyes(load(run, "test", True, meta))
    out = {"model": name, "n_eyes": {"val": len(v["truth"]), "test": len(t["truth"])},
           "n_referable_eyes": {"val": int(v["truth"].sum()), "test": int(t["truth"].sum())}}
    for rule in ("mean", "min", "max"):
        tau = metrics.threshold_for_sensitivity(v[rule], v["truth"], 0.90)
        refer = t[rule] >= tau
        lo, hi = boot(lambda i: ss(t["truth"], refer, i), t["patient"])
        se, sp = ss(t["truth"], refer)
        out[{"mean": "mean", "min": "agree", "max": "either"}[rule]] = {
            "tau": tau, "sensitivity": se, "specificity": sp, "sens_ci95": [lo[0], hi[0]], "spec_ci95": [lo[1], hi[1]],
            "referral_rate": float(refer.mean())}
    out["grey"] = {}
    for a, b in ((0.97, 0.97), (0.95, 0.95), (0.93, 0.90)):     # band edges: val sensitivity / specificity targets
        lo_t = metrics.threshold_for_sensitivity(v["mean"], v["truth"], a)
        hi_t = max(thr_spec(v["mean"], v["truth"], b), lo_t)
        grey = (t["mean"] >= lo_t) & (t["mean"] < hi_t)
        dec = ~grey
        se_d, sp_d = ss(t["truth"][dec], (t["mean"] >= hi_t)[dec])
        se_a, sp_a = ss(t["truth"], t["mean"] >= lo_t)  # a borderline eye that stays borderline is referred
        out["grey"][f"{a:.2f}/{b:.2f}"] = {
            "lo": lo_t, "hi": hi_t, "retake_share": float(grey.mean()),
            "retake_share_val": float(((v["mean"] >= lo_t) & (v["mean"] < hi_t)).mean()),
            "referable_in_grey": float(t["truth"][grey].mean()) if grey.any() else None,
            "decided": {"sensitivity": se_d, "specificity": sp_d, "n": int(dec.sum())},
            "grey_referred": {"sensitivity": se_a, "specificity": sp_a, "referral_rate": float((t["mean"] >= lo_t).mean())}}
    (B / dst).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
