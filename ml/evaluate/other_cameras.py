"""Cameras no model was trained on (inference only, CPU): nothing here is tuned.

  FD3611 (Bangladesh, smartphone-assisted photos, DR vs normal): AUC of P(any DR) and P(referable), DR flagged /
         normal cleared at each model's mBRSET-validation threshold.
  Chaksu test (Indian glaucoma clinic, Remidio phone camera + Bosch / Forus; no DR labels): referral rate with and
         without inference FDA (a proxy for false alarms) and quality-gate refusals.
Put FD3611.zip and Chaksu's Test.zip in data/external/. Run after quality_gate.py:
  python ml/evaluate/other_cameras.py [--limit N]  ->  ml/build/results/other_cameras.json
"""
import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ayush import fda, metrics, models  # noqa: E402
from ayush.data import normalise, preprocess, quality_stats  # noqa: E402
from ayush.gate import p_reject  # noqa: E402
from analysis import RUNS, MODELS  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
B = ROOT / "ml/build"
FD = ROOT / "data/external/FD3611.zip"
CHAKSU = ROOT / "data/external/Test.zip"
CLASSES = {"Normal": 0, "Diabetic_Retinopathy": 1, "Media_Hazy": 2}


def rgb_on_black(im: Image.Image) -> Image.Image:
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (0, 0, 0, 255))
        return Image.alpha_composite(bg, im).convert("RGB")
    return im.convert("RGB")


def load_models():
    out = {}
    o = ort.SessionOptions()
    o.add_session_config_entry("session.disable_quant_qdq", "1")
    dr = ort.InferenceSession(str(B / "assets_desktop/dr_int8.onnx"), sess_options=o, providers=["CPUExecutionProvider"])
    ch = json.loads((B / "results/desktop_only/choice.json").read_text())
    zv = np.load(B / "results/desktop_only/preds_val.npz")
    thr = metrics.threshold_for_sensitivity(zv["probs"][:, 2:].sum(1), zv["grade"] >= 2, 0.90)
    out["desktop only"] = dict(size=512, loss="coral", beta=ch["fda_infer_beta"], thr=thr,
                                   ref=torch.from_numpy(np.load(B / "results/desktop_only/fda_reference.npy")).float(),
                                   run=lambda x: torch.from_numpy(dr.run(None, {"image": x.numpy()})[0]))
    for name in RUNS:
        d = MODELS[name]
        if not (d / "model_fp32.pt").exists():
            print("[skip]", name, flush=True)
            continue
        m = json.loads((d / "metrics.json").read_text())
        ck = torch.load(d / "model_fp32.pt", map_location="cpu")
        net, _ = models.build(ck["loss"], pretrained=False)
        net.load_state_dict(ck["state_dict"])
        out[name] = dict(size=ck["size"], loss=ck["loss"], beta=m["fda_infer_beta"], thr=m["thresholds"]["sens90_on_val"],
                         ref=torch.from_numpy(np.load(d / "fda_reference.npy")).float(), run=net.eval())
    return out


def x01(sq):
    return torch.from_numpy(np.asarray(sq, np.float32).transpose(2, 0, 1) / 255)[None]


@torch.no_grad()
def probs(md, x, beta):
    return models.grade_probs(md["loss"], md["run"](normalise(fda.to_reference(x, md["ref"], beta)))).numpy()[0]


def score(ms, im, tags):
    sq = {s: x01(preprocess(im, s)) for s in {m["size"] for m in ms.values()}}
    return {n: {t: probs(m, sq[m["size"]], b) for t, b in tags(m).items()} for n, m in ms.items()}


def fd3611(ms, limit, n_boot):
    z = zipfile.ZipFile(FD)
    items = [(n, CLASSES[n.split("/")[1]]) for n in z.namelist()
             if n.count("/") == 2 and n.split("/")[1] in CLASSES and n.lower().endswith(".png")]
    items = [i for i in items if i[1] < 2]
    if limit:
        items = [it for c in (0, 1) for it in [i for i in items if i[1] == c][:limit]]
    pr = {n: [] for n in ms}
    for k, (name, _) in enumerate(items):
        res = score(ms, rgb_on_black(Image.open(io.BytesIO(z.read(name)))), lambda m: {"fda": m["beta"]})
        for n in ms:
            pr[n].append(res[n]["fda"])
        if (k + 1) % 250 == 0:
            print(f"[fd3611] {k + 1}/{len(items)}", flush=True)
    pos = np.array([c for _, c in items]) == 1
    g = np.array([Path(n).stem.split("_")[0] for n, _ in items])
    out = {"n": {"normal": int((~pos).sum()), "dr": int(pos.sum())}}
    for n, md in ms.items():
        p = np.array(pr[n])
        any_s, ref_s = p[:, 1:].sum(1), p[:, 2:].sum(1)
        sens, spec = metrics.sens_spec(ref_s, pos, md["thr"])
        out[n] = {"auc_any_dr": metrics.roc_auc(any_s, pos),
                  "auc_any_dr_ci95": metrics.bootstrap(lambda s, q: metrics.roc_auc(s, q), g, n_boot, 0, any_s, pos),
                  "auc_referable": metrics.roc_auc(ref_s, pos),
                  "dr_flagged_at_mbrset_val_thr": sens, "normal_cleared_at_mbrset_val_thr": spec}
        print("[fd3611]", n, {k: round(v, 3) for k, v in out[n].items() if isinstance(v, float)}, flush=True)
    return out


def chaksu(ms, limit):
    gate_cfg = json.loads((B / "results/gate/gate.json").read_text())["thresholds"]
    gate = ort.InferenceSession(str(B / "assets_desktop/gradability.onnx"), providers=["CPUExecutionProvider"])
    pf = B / "results/gate/gradability_probe.onnx"     # phone-adapted stage 2 (../export/export_gate.py), if built
    probe = ort.InferenceSession(str(pf), providers=["CPUExecutionProvider"]) if pf.exists() else None
    probe_thr = json.loads((pf.parent / "probe_threshold.json").read_text())["gradability_threshold"] if probe else None
    z = zipfile.ZipFile(CHAKSU)
    items = [n for n in z.namelist() if n.startswith("Test/1.0_Original_Fundus_Images/") and n.count("/") == 3
             and n.lower().endswith((".jpg", ".jpeg", ".png"))][: limit or None]
    rec = []
    for name in items:
        im = rgb_on_black(Image.open(io.BytesIO(z.read(name))))
        res = score(ms, im, lambda m: {"nofda": 0.0, "fda": m["beta"]})
        sq = preprocess(im, 512)
        b, lap = quality_stats(sq)
        rec.append(dict(device=name.split("/")[2], b=b, lap=lap, prej=float(p_reject(gate, sq)),
                        pprobe=float(p_reject(probe, sq)) if probe else None,
                        refer={n: {t: bool(v[2:].sum() >= ms[n]["thr"]) for t, v in r.items()} for n, r in res.items()}))
    out = {}
    for dev in sorted({r["device"] for r in rec}):
        rs = [r for r in rec if r["device"] == dev]
        b, lap, prej = (np.array([r[k] for r in rs]) for k in ("b", "lap", "prej"))
        d = {"n": len(rs), "referral_rate": {n: {t: float(np.mean([r["refer"][n][t] for r in rs])) for t in ("nofda", "fda")}
                                             for n in ms}, "gate_refused": {}}
        for gname, th in gate_cfg.items():
            if not isinstance(th, dict):
                continue
            s1 = (b < th["brightness_min"]) | (b > th["brightness_max"]) | (lap < th["lapvar_min"])
            for n in ms:   # stage 2 exempts photos this model flags as referable (app rule)
                flag = np.array([r["refer"][n]["fda"] for r in rs])
                s2 = (prej >= th["p_reject_threshold"]) & ~flag
                d["gate_refused"].setdefault(gname, {})[n] = {"stage1": float(s1.mean()), "stage2": float(s2.mean()),
                                                              "combined": float((s1 | s2).mean())}
        if probe:
            pp = np.array([r["pprobe"] for r in rs])
            for n in ms:
                flag = np.array([r["refer"][n]["fda"] for r in rs])
                d["gate_refused"].setdefault("linear_probe", {})[n] = {"combined": float(((pp >= probe_thr) & ~flag).mean())}
        out[dev] = d
        print("[chaksu]", dev, json.dumps({k: d[k] for k in ("n", "referral_rate")}), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    torch.set_num_threads(2)
    ms = load_models()
    print("[models]", {n: {k: m[k] for k in ("size", "beta", "thr")} for n, m in ms.items()}, flush=True)
    rep = {"models": {n: {k: m[k] for k in ("size", "loss", "beta", "thr")} for n, m in ms.items()},
           "chaksu": chaksu(ms, a.limit), "fd3611": fd3611(ms, a.limit, a.n_boot)}
    (B / "results" / ("other_cameras.json" if not a.limit else "other_cameras_smoke.json")).write_text(json.dumps(rep, indent=2, default=float))
    print("wrote", B / "results")


if __name__ == "__main__":
    main()
