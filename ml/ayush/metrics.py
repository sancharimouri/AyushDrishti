"""Grading and screening metrics, with patient-cluster bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np

K = 5
REFERABLE = 2      # moderate NPDR or worse: the standard referral cut-off


def confusion(y, p, k=K):
    m = np.zeros((k, k), dtype=np.int64)
    np.add.at(m, (np.asarray(y), np.asarray(p)), 1)
    return m


def qwk(y, p, k=K) -> float:
    o = confusion(y, p, k).astype(float)
    if o.sum() == 0:
        return float("nan")
    w = (np.arange(k)[:, None] - np.arange(k)[None, :]) ** 2 / (k - 1) ** 2
    e = np.outer(o.sum(1), o.sum(0)) / o.sum()
    denom = (w * e).sum()
    return float(1 - (w * o).sum() / denom) if denom > 0 else float("nan")


def roc_auc(score, positive) -> float | None:
    """Rank-sum AUC with average ranks for ties."""
    score, positive = np.asarray(score, float), np.asarray(positive, bool)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    s = score[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def sens_spec(score, positive, threshold):
    score, positive = np.asarray(score), np.asarray(positive, bool)
    flagged = score >= threshold
    sens = float(flagged[positive].mean()) if positive.any() else None
    spec = float((~flagged[~positive]).mean()) if (~positive).any() else None
    return sens, spec


def threshold_for_sensitivity(score, positive, min_sens=0.90) -> float:
    """Highest threshold whose sensitivity is still >= min_sens (chosen on validation only)."""
    score, positive = np.asarray(score), np.asarray(positive, bool)
    for t in np.unique(score)[::-1]:
        if (score[positive] >= t).mean() >= min_sens:
            return float(t)
    return float(score.min())


def youden_threshold(score, positive) -> float:
    score, positive = np.asarray(score), np.asarray(positive, bool)
    best, best_t = -1, 0.5
    for t in np.quantile(score, np.linspace(0, 1, 401)):
        s, sp = sens_spec(score, positive, t)
        if s is not None and sp is not None and s + sp - 1 > best:
            best, best_t = s + sp - 1, float(t)
    return best_t


def per_class(y, p, k=K):
    m = confusion(y, p, k)
    out = {}
    for c in range(k):
        tp, fp, fn = m[c, c], m[:, c].sum() - m[c, c], m[c, :].sum() - m[c, c]
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out[c] = {"precision": float(prec), "recall": float(rec),
                  "f1": float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0, "support": int(m[c].sum())}
    return out


def bootstrap(stat, groups, n=1000, seed=0, *arrays):
    """Percentile 95% CI of stat(*arrays) resampling whole groups (patients) with replacement."""
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])
        v = stat(*[np.asarray(a)[idx] for a in arrays])
        if v is not None and not np.isnan(v):
            vals.append(v)
    if not vals:
        return None
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def report(y, pred, probs, groups, thresholds: dict, ci: bool = True, n_boot: int = 1000) -> dict:
    """Every reported metric for one model on one split."""
    y, pred, probs = np.asarray(y), np.asarray(pred), np.asarray(probs)
    ref_score, ref_pos = probs[:, REFERABLE:].sum(1), y >= REFERABLE
    any_score, any_pos = probs[:, 1:].sum(1), y >= 1
    m = confusion(y, pred)
    out = {
        "n": int(len(y)),
        "qwk": qwk(y, pred),
        "accuracy": float((y == pred).mean()) if len(y) else None,
        "macro_f1": float(np.mean([v["f1"] for v in per_class(y, pred).values()])),
        "per_class": per_class(y, pred),
        "confusion": m.tolist(),
        "referable_auc": roc_auc(ref_score, ref_pos),
        "any_dr_auc": roc_auc(any_score, any_pos),
        "referable_at": {},
    }
    for name, t in thresholds.items():
        s, sp = sens_spec(ref_score, ref_pos, t)
        out["referable_at"][name] = {"threshold": t, "sensitivity": s, "specificity": sp}
    if ci and len(y) > 20:
        out["qwk_ci95"] = bootstrap(lambda a, b: qwk(a, b), groups, n_boot, 0, y, pred)
        out["referable_auc_ci95"] = bootstrap(lambda s, p: roc_auc(s, p), groups, n_boot, 1, ref_score, ref_pos)
    return out


def _selftest():
    y = np.array([0, 1, 2, 3, 4, 0, 2])
    assert abs(qwk(y, y) - 1) < 1e-9
    assert qwk(y, np.zeros_like(y)) == 0.0
    assert roc_auc([0.1, 0.9], [0, 1]) == 1.0 and roc_auc([0.5, 0.5], [0, 1]) == 0.5
    s = np.array([0.1, 0.4, 0.6, 0.9]); pos = np.array([0, 0, 1, 1])
    assert threshold_for_sensitivity(s, pos, 1.0) == 0.6
    assert sens_spec(s, pos, 0.6) == (1.0, 1.0)
    ci = bootstrap(lambda a, b: qwk(a, b), np.arange(7), 200, 0, y, y)
    assert ci == [1.0, 1.0]
    print("metrics ok")


if __name__ == "__main__":
    _selftest()
