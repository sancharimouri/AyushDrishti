"""Build the Android app's model files from one trained run (local CPU, no GPU needed).

    python ml/export/export_app.py ml/build/output/mixed/run models \
        --gate-dir ml/build/results/gate --rules ml/build/results/rules_int8.json

Writes to the output folder:
  preprocess.onnx  [1,3,S,S] RGB in [0,1] (retina-cropped, padded square, resized by the app) -> inference FDA
                   (reference amplitude, beta from validation) -> ImageNet normalisation (ONNX DFT op)
  dr_int8.onnx     INT8 grader, outputs `logits` [1,K] and `features` [1,576,s,s] (last block)
  explain.onnx     closed-form Grad-CAM++ for the referable-DR log-odds: features -> cam [1,s,s]. With a global
                   average pool dS/dA is the same at every pixel, so the gradient is exact without backprop
                   (checked against autograd here)
  gradability.onnx the quality gate: the EyeQ model (ml/build/gradability.onnx) or, with --gate-dir, the mBRSET probe
  app_config.json  thresholds, beta, grade names / actions, gate rule, per-eye rule
Without --gate-dir and --rules (the desktop-only baseline, into ml/build/assets_desktop) stage 1 of the gate is
calibrated from prep_desktop.py's manifest (--manifest).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ayush import fda, models, quant  # noqa: E402
from ayush.data import normalise, read_manifest  # noqa: E402
from ayush.gate import calibrate_stage1  # noqa: E402
from ayush.gradcam import gradcampp  # noqa: E402

GRADABILITY = Path(__file__).resolve().parents[1] / "build/gradability.onnx"
GRADES = [
    {"name": "No DR", "action": "Routine follow-up in 12 months", "referral": False},
    {"name": "Mild NPDR", "action": "Early monitoring and glycemic control (6-12 months)", "referral": False},
    {"name": "Moderate NPDR", "action": "Refer to Primary Health Centre (PHC) ophthalmologist", "referral": True},
    {"name": "Severe NPDR", "action": "Urgent specialist tertiary eye care referral", "referral": True},
    {"name": "Proliferative DR", "action": "Immediate emergency tertiary referral (risk of vision loss)", "referral": True},
]


class Pre(torch.nn.Module):
    def __init__(self, ref, beta):
        super().__init__()
        self.register_buffer("ref", ref)
        self.beta = beta

    def forward(self, x):
        return normalise(fda.to_reference(x, self.ref, self.beta))


def hardswish_grad(z):
    return torch.where(z < -3, torch.zeros_like(z), torch.where(z > 3, torch.ones_like(z), (2 * z + 3) / 6))


class Explain(torch.nn.Module):
    """features A [N,C,h,w] -> Grad-CAM++ map for S = referable log-odds (exact for a GAP head)."""

    def __init__(self, fc1_w, fc1_b, head, loss):
        super().__init__()
        self.register_buffer("w1", fc1_w)
        self.register_buffer("b1", fc1_b)
        self.loss = loss
        if loss == "ce":
            self.register_buffer("w2", head["weight"])
            self.register_buffer("b2", head["bias"])
        else:
            self.register_buffer("w2", head["fc.weight"])

    def forward(self, a):
        n, c, h, w = a.shape
        p = a.mean((2, 3))
        z = p @ self.w1.t() + self.b1
        hs = F.hardswish(z)
        if self.loss == "ce":
            logits = hs @ self.w2.t() + self.b2
            top, bot = logits[:, 2:].softmax(1), logits[:, :2].softmax(1)
            dlog = torch.cat([-bot, top], 1)                       # d(lse[2:] - lse[:2]) / dlogits
            dh = dlog @ self.w2
        else:
            dh = self.w2.expand(n, -1)                              # S = logit_1 = fc(h) + bias_1
        dp = (dh * hardswish_grad(z)) @ self.w1                     # [N, C]
        g = (dp / (h * w)).view(n, c, 1, 1)                         # dS/dA, the same at every pixel
        g2, g3 = g * g, g * g * g
        denom = 2 * g2 + (a * g3).sum((2, 3), keepdim=True)
        alpha = g2 / torch.where(denom != 0, denom, torch.ones_like(denom))
        wk = alpha * F.relu(g) * (h * w)                            # alpha, g constant over pixels
        return F.relu((wk * a).sum(1))


def embed_external_data(path: Path):
    """The dynamo exporter moves initializers >1 MB into <name>.data; the app loads models from bytes and cannot
    resolve that file (ORT: "External data path ... escapes working directory"). Re-save as one self-contained file."""
    import onnx
    om = onnx.load(str(path))                   # pulls external data into memory
    onnx.save(om, str(path), save_as_external_data=False)
    path.with_name(path.name + ".data").unlink(missing_ok=True)


def qat_with_features(qat):
    """Add the input of the global average pool (last feature map) as a second graph output."""
    g = qat.graph
    pool = next(n for n in g.nodes if n.op == "call_module" and n.target == "avgpool")
    out = next(n for n in g.nodes if n.op == "output")
    out.args = ((out.args[0], pool.args[0]),)
    qat.recompile()
    return qat


def eye_block(rules_path, band="0.95/0.95"):
    """Per-eye decision (app Pipeline.fuseEye): mean of 2 photos x (as taken, mirrored); thresholds chosen on mBRSET-val."""
    r = json.loads(Path(rules_path).read_text())
    g = r["grey"][band]
    return {"photos": 2, "flip": True, "refer_threshold": r["mean"]["tau"], "grey_zone": True,
            "grey_lo": g["lo"], "grey_hi": g["hi"],
            "rule": f"{r['model']}: refer if mean P(grade >= 2) >= refer_threshold (val sens 0.90); with grey_zone, "
                    f"[grey_lo, grey_hi) -> retake once, then refer (band {band}: val sens/spec)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("out")
    ap.add_argument("--manifest", default="", help="prep manifest.csv: calibrate quality stage 1 here")
    ap.add_argument("--gate-dir", default="", help="build/results/gate: phone-adapted gate (gradability_probe.onnx + "
                    "probe_threshold.json from export_gate.py, stage-1 thresholds from gate.json), mBRSET-val tuned")
    ap.add_argument("--rules", default="", help="build/results/rules_int8.json (referral_rules.py --int8): per-eye threshold and grey zone")
    a = ap.parse_args()
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m = json.loads((run / "metrics.json").read_text())
    loss, size, beta = m["loss"], m.get("size", m["args"]["size"]), m["fda_infer_beta"]   # continued-training runs keep size in args

    fp32, _ = models.build(loss, pretrained=False)
    fp32.load_state_dict(torch.load(run / "model_fp32.pt", map_location="cpu")["state_dict"])
    fp32.eval()
    deploy = m.get("deploy_int8", "qat_int8" if (run / "model_qat_state.pt").exists() else "w8_int8")   # chosen on val in train.py; runs without QAT get weight-only
    if deploy == "w8_int8":                     # weight-only INT8: float activations, int8 weights
        qat = torch.fx.symbolic_trace(quant.weight_quantised_copy(fp32).eval())
    else:
        qat = quant.prepare_qat(fp32, size)
        qat.load_state_dict(torch.load(run / "model_qat_state.pt", map_location="cpu"))
        quant.freeze_observers(qat)
    qat.eval()

    # 1. preprocess.onnx
    ref = torch.from_numpy(np.load(run / "fda_reference.npy"))
    pre = Pre(ref, beta).eval()
    x01 = torch.rand(1, 3, size, size)
    torch.onnx.export(pre, (x01,), str(out / "preprocess.onnx"), input_names=["image01"], output_names=["image"],
                      opset_version=20, dynamo=True)
    embed_external_data(out / "preprocess.onnx")

    # 2. dr_int8.onnx with features
    qf = qat_with_features(qat)
    import io
    import onnx
    buf = io.BytesIO()
    torch.onnx.export(qf, (torch.rand(1, 3, size, size),), buf, opset_version=quant.OPSET, input_names=["image"],
                      output_names=["logits", "features"], dynamo=False)
    om = onnx.load_from_string(buf.getvalue())
    if deploy == "w8_int8":
        quant.weight_only_onnx(om, str(out / "dr_int8.onnx"))
    else:
        assert quant.bias_overflow(om) < 2 ** 31 / 4
        om = quant.finalize_qdq(om)
        onnx.checker.check_model(om)
        onnx.save(om, str(out / "dr_int8.onnx"))

    # 3. explain.onnx from the QAT head's (fake-quantised) float weights
    mods = dict(qat.named_modules())
    def wq(name):
        mod = mods[name]
        return mod.weight_fake_quant(mod.weight).detach() if hasattr(mod, "weight_fake_quant") else mod.weight.detach()
    head = {"weight": wq("classifier.3"), "bias": mods["classifier.3"].bias.detach()} if loss == "ce" else \
        {"fc.weight": wq("classifier.3.fc")}
    ex = Explain(wq("classifier.0"), mods["classifier.0"].bias.detach(), head, loss).eval()
    with torch.no_grad():
        feat = qf(normalise(x01))[1]
    torch.onnx.export(ex, (feat,), str(out / "explain.onnx"), input_names=["features"], output_names=["cam"],
                      opset_version=20, dynamo=True)
    embed_external_data(out / "explain.onnx")

    # checks: preprocess parity; explain == autograd Grad-CAM++ on the FP32 model's own head
    import onnxruntime as ort
    xp = ort.InferenceSession(str(out / "preprocess.onnx")).run(None, {"image01": x01.numpy()})[0]
    _d = np.abs(xp - pre(x01).numpy()); print("preprocess parity max/p99.9", _d.max(), np.percentile(_d, 99.9))
    assert _d.max() < 5e-3, "preprocess parity"   # ORT DFT at non-power-of-2 sizes (224): ~2e-3 normalised = 0.13 of an 8-bit level
    fp_head = {"weight": fp32.classifier[3].weight.detach(), "bias": fp32.classifier[3].bias.detach()} if loss == "ce" \
        else {"fc.weight": fp32.classifier[3].fc.weight.detach()}
    ex_fp = Explain(fp32.classifier[0].weight.detach(), fp32.classifier[0].bias.detach(), fp_head, loss)
    fp32.classifier[2].p = 0.0
    rel, checked = 0.0, 0
    for seed in range(8):                       # only maps with signal count: an all-zero pair proves nothing
        xi = torch.rand(1, 3, size, size, generator=torch.Generator().manual_seed(seed))
        with torch.no_grad():
            a_fp = fp32.features(normalise(xi))
        cam_closed = F.interpolate(ex_fp(a_fp)[:, None], size=(size, size), mode="bilinear", align_corners=False)[0, 0]
        cam_auto = gradcampp(fp32, loss, xi)[0]
        if cam_auto.abs().max() > 1e-9:
            checked += 1
            rel = max(rel, float((cam_closed - cam_auto).abs().max() / cam_auto.abs().max()))
    assert checked and rel < 1e-3, f"closed-form Grad-CAM++ vs autograd: rel {rel}, non-trivial maps {checked}"
    shutil.copy(GRADABILITY, out / "gradability.onnx")
    stage1, gate_thr, gate_note = {}, 0.5, "EyeQ head, threshold 0.5 (EyePACS)"
    if a.gate_dir:   # gate adapted to a phone camera on mBRSET quality labels (val-tuned)
        gd = Path(a.gate_dir)
        shutil.copy(gd / "gradability_probe.onnx", out / "gradability.onnx")
        gate_thr = json.loads((gd / "probe_threshold.json").read_text())["gradability_threshold"]
        # the probe was tuned and tested ALONE (train/quality_gate.py, analysis.py gate_x_dr "linear_probe"), so stage 1 is
        # switched off (JSON-safe "no limit") to ship exactly the evaluated gate
        stage1 = {"brightness_min": -1e9, "brightness_max": 1e9, "lapvar_min": -1e9}
        gate_note = "linear probe on EyeQ features, fitted on mBRSET-train quality labels; threshold on mBRSET-val"
    elif a.manifest:
        stage1 = calibrate_stage1(read_manifest(a.manifest))
    (out / "app_config.json").write_text(json.dumps({
        "input_size": size, "fda_beta": beta, "head": loss, "grades": GRADES, "int8_variant": deploy,
        # weight-only model: ORT folds its int8 weights to float once at load (else ~2.5x slower per image)
        "dr_session_config": {"session.disable_quant_qdq": "1"} if deploy == "w8_int8" else {},
        "referable_threshold": m["thresholds"]["sens90_on_val"],
        "referable_rule": "P(grade >= 2) >= referable_threshold (chosen on validation for sensitivity >= 0.90)",
        "quality": {"stage1": stage1, "gradability_threshold": gate_thr, "gradability_size": 384, "stage2": gate_note,
                    "rule": "refuse if stage1 fails, or P(reject) >= gradability_threshold AND the DR model does not "
                            "flag referable"},
        "preprocessing": "RGB -> retina crop (luminance > 10) -> pad square (black) -> resize S (bilinear) -> [0,1] "
                         "-> preprocess.onnx -> dr_int8.onnx -> explain.onnx(features)",
        **({"eye": eye_block(a.rules)} if a.rules else {}),
        "source_run": run.name if run.name != "run" else run.parent.name}, indent=2))
    sizes = {p.name: round(p.stat().st_size / 1e6, 2) for p in out.glob("*.onnx")}
    print(json.dumps({"ok": True, "explain_vs_autograd_rel_err": rel, "maps_checked": checked, "sizes_mb": sizes}, indent=2))


if __name__ == "__main__":
    main()
