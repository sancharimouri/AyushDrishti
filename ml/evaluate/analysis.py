"""Every model on mBRSET, from saved per-photo predictions (no model is run here).

For each model (desktop-only, and the runs trained with mBRSET) and each inference variant
  single | flip (test-time flip) | fusion (mean of the photos of the same eye) | flip+fusion
the referable thresholds (sensitivity >= 0.90, Youden) are chosen on validation, then test is scored with
patient-cluster bootstrap 95% CIs. Choices (variant per model, then the best model) use validation QWK only.
Paired patient bootstrap gives test QWK / AUC differences between the best model and every other one.
Quality gate x DR: photos refused, accuracy on accepted photos, eye result fused from accepted photos only;
a photo flagged as referable is never refused (the app's rule).
Run: python ml/evaluate/analysis.py  ->  ml/build/results/analysis.json
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ayush import metrics, models  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
B = ROOT / "ml/build"
# model name -> job in ../run_kaggle.py (outputs in ml/build/output/<job>/run)
RUNS = {"mixed": "mixed", "mixed + phone-look": "mixed-phonelook", "phone only": "phone-only",
        "mixed, FDA off": "mixed-nofda", "mixed, seed 1": "mixed-seed1"}
MODELS = {"desktop only": B / "results/desktop_only", **{k: B / "output" / v / "run" for k, v in RUNS.items()}}
N_BOOT = 1000


def load(run, split, flip, meta):
    f = run / f"preds_{split}{'_flip' if flip else ''}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    keep = z["domain"] == "mbrset"
    ids = z["id"][keep]
    return {"id": ids, "grade": z["grade"][keep].astype(int), "probs": z["probs"][keep].astype(np.float64),
            "eye": np.array([meta[i]["eye"] for i in ids]), "patient": np.array([meta[i]["patient"] for i in ids])}


def fuse(d, mask=None):
    """Each photo gets the mean probabilities of its eye's photos (only photos in `mask`, e.g. gate-accepted)."""
    mask = np.ones(len(d["id"]), bool) if mask is None else mask
    out = d["probs"].copy()
    for e in np.unique(d["eye"]):
        sel = d["eye"] == e
        use = sel & mask
        if use.any():
            out[sel] = d["probs"][use].mean(0)
    return {**d, "probs": out}


def pred(probs):
    return models.grade_from_probs("coral", torch.from_numpy(probs)).numpy()


def ref_score(probs):
    return probs[:, metrics.REFERABLE:].sum(1)


def paired_diff(a, b, groups, stat, n=N_BOOT, seed=0):
    """Patient-cluster bootstrap of stat(a) - stat(b) on the same resampled patients: mean and 95% CI."""
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])
        va, vb = stat(a, idx), stat(b, idx)
        if va is not None and vb is not None:
            vals.append(va - vb)
    return {"diff": float(stat(a, np.arange(len(groups))) - stat(b, np.arange(len(groups)))),
            "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
            "p_le_0": float(np.mean(np.array(vals) <= 0))}


def main():
    meta = {r["id"]: r for r in csv.DictReader((B / "mbrset_cache/mbrset_meta.csv").open())}
    gate = json.loads((B / "results/gate/gate.json").read_text()) if (B / "results/gate/gate.json").exists() else None
    pr = dict(zip(*[np.load(B / "results/gate/p_reject.npz")[k] for k in ("id", "p_reject")])) if gate else {}
    out, chosen = {}, {}
    for name, run in MODELS.items():
        base = {s: {f: load(run, s, f, meta) for f in (False, True)} for s in ("val", "test")}
        if base["val"][False] is None or base["test"][False] is None:
            print("[skip]", name, "(no predictions yet)")
            continue
        res = {}
        for variant, flip, fusion in (("single", False, False), ("flip", True, False), ("fusion", False, True),
                                      ("flip+fusion", True, True)):
            v, t = base["val"][flip], base["test"][flip]
            if v is None or t is None:
                continue
            if fusion:
                v, t = fuse(v), fuse(t)
            yv = v["grade"]
            thr = {"sens90_on_val": metrics.threshold_for_sensitivity(ref_score(v["probs"]), yv >= 2, 0.90),
                   "youden_on_val": metrics.youden_threshold(ref_score(v["probs"]), yv >= 2)}
            # this model never saw mBRSET, so mBRSET-train photographs are unseen calibration data for it: a threshold from
            # train + val rests on ~5x more referable eyes than val alone (val: 42 referable patients)
            tr = load(run, "train", flip, meta) if name == "desktop only" else None
            if tr is not None:
                tv = fuse(tr) if fusion else tr
                sc = np.concatenate([ref_score(tv["probs"]), ref_score(v["probs"])])
                thr["sens90_on_trainval"] = metrics.threshold_for_sensitivity(sc, np.concatenate([tv["grade"], yv]) >= 2,
                                                                              0.90)
            res[variant] = {"val_qwk": metrics.qwk(yv, pred(v["probs"])),
                            "val_referable_auc": metrics.roc_auc(ref_score(v["probs"]), yv >= 2),
                            "test": metrics.report(t["grade"], pred(t["probs"]), t["probs"], t["patient"], thr,
                                                   n_boot=N_BOOT), "_t": t, "_thr": thr}
        best = max(res, key=lambda k: (round(res[k]["val_qwk"], 3), -list(res).index(k)))   # tie -> simpler
        chosen[name] = best
        out[name] = {"variants": {k: {kk: vv for kk, vv in r.items() if not kk.startswith("_")} for k, r in res.items()},
                     "chosen_variant_on_val": best, "_best": res[best]}
        t = res[best]["test"]
        print(f"{name:24s} variant {best:12s} val QWK {res[best]['val_qwk']:.3f} | test QWK {t['qwk']:.3f} "
              f"{t.get('qwk_ci95')} AUC {t['referable_auc']:.3f} sens/spec@sens90 "
              f"{t['referable_at']['sens90_on_val']['sensitivity']:.3f}/{t['referable_at']['sens90_on_val']['specificity']:.3f}")
    if not out:
        return
    winner = max(out, key=lambda k: out[k]["_best"]["val_qwk"])
    wt = out[winner]["_best"]["_t"]
    comparisons = {}
    for name, o in out.items():
        if name == winner:
            continue
        ot = o["_best"]["_t"]
        assert (ot["id"] == wt["id"]).all()
        qwk_stat = lambda d, idx: metrics.qwk(d["grade"][idx], pred(d["probs"][idx]))   # noqa: E731
        auc_stat = lambda d, idx: metrics.roc_auc(ref_score(d["probs"][idx]), d["grade"][idx] >= 2)   # noqa: E731
        comparisons[f"{winner} - {name}"] = {"qwk": paired_diff(wt, ot, wt["patient"], qwk_stat),
                                             "referable_auc": paired_diff(wt, ot, wt["patient"], auc_stat)}
    gate_res = {}
    probe, probe_thr = {}, None   # stage-2 linear probe (../train/quality_gate.py), threshold chosen on val
    gf = B / "output/quality-gate/run"
    if (gf / "scores.npz").exists():
        z = np.load(gf / "scores.npz")
        probe = dict(zip(z["id"], z["probe_logit"]))
        probe_thr = json.loads((gf / "gate_probe.json").read_text())["threshold_logit"]
    if gate:
        th = gate["thresholds"]["retuned_mbrset_val"]
        for name, o in out.items():
            t, thr = o["_best"]["_t"], o["_best"]["_thr"]["sens90_on_val"]
            base = {s: load(MODELS[name], "test", s, meta) for s in (False, True)}
            single = base["flip" in o["chosen_variant_on_val"]]
            m = [meta[i] for i in single["id"]]
            b = np.array([float(r["brightness"]) for r in m])
            lv = np.array([float(r["lapvar"]) for r in m])
            bad = np.array([r["quality"] == "no" for r in m])
            s1 = (b < th["brightness_min"]) | (b > th["brightness_max"]) | (lv < th["lapvar_min"])
            flagged = ref_score(single["probs"]) >= thr        # a photo that looks referable is never refused
            gates = {"retuned_threshold": s1 | ((np.array([pr[i] for i in single["id"]]) >= th["p_reject_threshold"])
                                                & ~flagged)}
            if probe:
                gates["linear_probe"] = (np.array([probe[i] for i in single["id"]]) >= probe_thr) & ~flagged
            gate_res[name] = {}
            for gname, refused in gates.items():
                acc = ~refused
                d = fuse(single, acc) if "fusion" in o["chosen_variant_on_val"] else single
                gate_res[name][gname] = {
                    "refused": float(refused.mean()), "good_refused": float(refused[~bad].mean()),
                    "bad_caught_graded": float(refused[bad].mean()) if bad.any() else None, "n_bad_graded": int(bad.sum()),
                    "referable_refused": float(refused[single["grade"] >= 2].mean()),
                    "accepted": metrics.report(d["grade"][acc], pred(d["probs"][acc]), d["probs"][acc],
                                               d["patient"][acc], o["_best"]["_thr"], n_boot=N_BOOT)}
    # fairness (optional extra): the winner's chosen variant by sex (dataset coding 0/1) and age band, test split
    fair = {}
    wb = out[winner]["_best"]
    t = wb["_t"]
    m = [meta[i] for i in t["id"]]
    age = np.array([float(r["age"].replace(">=", "").strip()) if r["age"] not in ("", "nan") else np.nan for r in m])
    groups = {"sex=0": np.array([r["sex"] == "0" for r in m]), "sex=1": np.array([r["sex"] == "1" for r in m]),
              "age<50": age < 50, "age50-64": (age >= 50) & (age < 65), "age>=65": age >= 65}
    for gname, sel in groups.items():
        if sel.sum() and (t["grade"][sel] >= 2).any() and (t["grade"][sel] < 2).any():
            fair[gname] = {"n": int(sel.sum()), "n_referable": int((t["grade"][sel] >= 2).sum()),
                           **metrics.report(t["grade"][sel], pred(t["probs"][sel]), t["probs"][sel], t["patient"][sel],
                                            {"sens90_on_val": wb["_thr"]["sens90_on_val"]}, n_boot=N_BOOT)}
    for o in out.values():
        o.pop("_best")
    (B / "results/analysis.json").write_text(json.dumps({"winner_on_val": winner, "chosen_variants": chosen, "models": out,
                                                    "paired_test_differences": comparisons, "gate_x_dr": gate_res,
                                                    "fairness_winner": fair},
                                                   indent=2, default=float))
    print("winner on val:", winner)
    for k, v in comparisons.items():
        print(f"  {k}: dQWK {v['qwk']['diff']:+.3f} {v['qwk']['ci95']}  dAUC {v['referable_auc']['diff']:+.3f} "
              f"{v['referable_auc']['ci95']}")
    for k, g in gate_res.items():
        for gn, v in g.items():
            print(f"  gate {k} [{gn}]: refused {v['refused']:.3f} good refused {v['good_refused']:.3f} referable "
                  f"refused {v['referable_refused']:.3f}; accepted QWK {v['accepted']['qwk']:.3f}")


if __name__ == "__main__":
    main()
