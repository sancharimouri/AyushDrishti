"""Quality gate, stage 2, adapted to phone photos by a linear probe (Kaggle CPU; small training).

The EyeQ gradability model (EfficientNet-B0) separates good from bad mBRSET photos (AUC 0.89), but at
a 5% false-refusal budget its fixed head catches only ~42% of the bad ones. A linear probe (logistic regression on
the frozen 1280-d penultimate features; Kumar et al., ICLR 2022: linear probing keeps pretrained features intact
and is robust with few labels) is trained on mbrset-TRAIN quality labels (final_quality: no = inadequate),
L2 strength chosen on mbrset-VAL AUC, threshold on VAL at <= 5% good photos refused, TEST scored once.
Inputs: the gradability checkpoint (model.pt) and the prep_mbrset.py cache (images + mbrset_meta.csv).
Out: /kaggle/working/run/{gate_probe.json, gate_probe.pt, metrics.json}
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ayush import metrics  # noqa: E402
from ayush.data import normalise, unzip_inputs  # noqa: E402
from ayush.gate import gate_input  # noqa: E402

BUDGET = 0.05


def main():
    out = Path("/kaggle/working/run")
    out.mkdir(parents=True, exist_ok=True)
    roots = unzip_inputs(Path("/kaggle/input"))
    from torchvision import models as tvm
    ck = torch.load(next(p for r in roots for p in r.rglob("model.pt")), map_location="cpu", weights_only=False)
    net = tvm.efficientnet_b0(weights=None)
    net.classifier[-1] = torch.nn.Linear(net.classifier[-1].in_features, len(ck["class_names"]))
    net.load_state_dict(ck["state_dict"])
    net.eval()
    rej = ck["class_names"].index("Reject")
    meta_p = next(p for r in roots for p in r.rglob("mbrset_meta.csv"))
    rows = list(csv.DictReader(meta_p.open()))
    feats, old = [], []
    torch.set_num_threads(4)
    with torch.no_grad():
        for k in range(0, len(rows), 32):
            xs = [gate_input(Image.open(meta_p.parent / r["path"]).convert("RGB")) for r in rows[k:k + 32]]
            x = normalise(torch.stack(xs))
            f = torch.flatten(net.avgpool(net.features(x)), 1)
            feats.append(f)
            old.append(net.classifier(f).softmax(1)[:, rej])
            if (k // 32) % 20 == 0:
                print(k, flush=True)
    X, p_old = torch.cat(feats).numpy(), torch.cat(old).numpy()
    split = np.array([r["split"] for r in rows])
    y = np.array([r["quality"] == "no" for r in rows])
    tr, va, te = split == "train", split == "val", split == "test"
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Z = (X - mu) / sd

    def fit(c):
        w = torch.zeros(Z.shape[1], requires_grad=True)
        b = torch.zeros(1, requires_grad=True)
        zt, yt = torch.from_numpy(Z[tr]).float(), torch.from_numpy(y[tr]).float()
        pos_w = (1 - yt.mean()) / yt.mean()                       # class-balanced
        opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(zt @ w + b, yt, pos_weight=pos_w) \
                + c * (w ** 2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        return w.detach().numpy(), float(b.detach())

    search = {}
    for c in (1e-2, 1e-1, 1.0, 3.0, 10.0, 30.0, 100.0):
        w, b = fit(c)
        search[c] = (metrics.roc_auc(Z[va] @ w + b, y[va]), w, b)
    c_best = max(search, key=lambda c: search[c][0])
    _, w, b = search[c_best]
    s = Z @ w + b

    def at_budget(score):
        thr = float(np.quantile(score[va][~y[va]], 1 - BUDGET))   # refuse <= 5% of good val photos
        r = {}
        for name, m in (("val", va), ("test", te)):
            ref = score[m] >= thr
            r[name] = {"good_refused": float(ref[~y[m]].mean()), "bad_caught": float(ref[y[m]].mean()),
                       "auc": metrics.roc_auc(score[m], y[m])}
        return thr, r

    thr_new, res_new = at_budget(s)
    thr_old, res_old = at_budget(p_old)
    report = {"probe": {"l2_on_val": c_best, "val_auc_by_l2": {str(k): v[0] for k, v in search.items()},
                        "threshold": thr_new, **res_new},
              "original_head_same_budget": {"threshold": thr_old, **res_old},
              "n": {"train": int(tr.sum()), "train_bad": int(y[tr].sum()), "val_bad": int(y[va].sum()),
                    "test_bad": int(y[te].sum())}}
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    (out / "gate_probe.json").write_text(json.dumps({"mean": mu.tolist(), "std": sd.tolist(), "w": w.tolist(), "b": b,
                                                     "threshold_logit": thr_new}))
    np.savez_compressed(out / "scores.npz", id=np.array([r["id"] for r in rows]), probe_logit=s, p_reject_old=p_old)
    print(json.dumps({k: v for k, v in report.items() if k != "probe"} | {"probe": {k: report["probe"][k] for k in
                                                                                    ("l2_on_val", "val", "test")}}, indent=1))


if __name__ == "__main__":
    main()
