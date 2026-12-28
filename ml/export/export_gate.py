"""Bake the phone-adapted quality-gate probe (../train/quality_gate.py) into the gate ONNX, so the app needs no extra
code: output `probs` becomes [1 - p, p] with p = sigmoid(probe logit), `features` stays, and the app's
`gradability_threshold` is sigmoid(threshold_logit), chosen on mBRSET validation.

Run: python ml/export/export_gate.py  ->  ml/build/results/gate/gradability_probe.onnx (+ probe_threshold.json)
Check: the ONNX probe logit matches the training job's logit (scores.npz) on 40 mBRSET photos.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
from onnx import helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ayush.data import normalise  # noqa: E402
from ayush.gate import gate_input  # noqa: E402

B = Path(__file__).resolve().parents[1] / "build"
SRC = B / "gradability.onnx"          # the EyeQ gradability model (EfficientNet-B0, outputs probs + features)
GF = B / "output/quality-gate/run"
OUT = B / "results/gate/gradability_probe.onnx"


def main():
    p = json.loads((GF / "gate_probe.json").read_text())
    mu, sd, w = (np.array(p[k], np.float32) for k in ("mean", "std", "w"))
    m = onnx.load(SRC)
    g = m.graph
    old_probs = next(o for o in g.output if o.name == "probs")
    for n in g.node:                                    # rename the old head output, keep it internal
        n.output[:] = ["probs_eyeq" if o == "probs" else o for o in n.output]
    g.initializer.extend([numpy_helper.from_array((w / sd)[:, None], "probe_w"),
                          numpy_helper.from_array(np.array([p["b"] - float((w * mu / sd).sum())], np.float32), "probe_b"),
                          numpy_helper.from_array(np.array([1.0], np.float32), "one")])
    g.node.extend([helper.make_node("MatMul", ["features", "probe_w"], ["probe_mm"]),
                   helper.make_node("Add", ["probe_mm", "probe_b"], ["probe_logit"]),
                   helper.make_node("Sigmoid", ["probe_logit"], ["p_bad"]),
                   helper.make_node("Sub", ["one", "p_bad"], ["p_good"]),
                   helper.make_node("Concat", ["p_good", "p_bad"], ["probs"], axis=1)])
    g.output.remove(old_probs)
    g.output.insert(0, helper.make_tensor_value_info("probs", onnx.TensorProto.FLOAT, ["b", 2]))
    g.output.append(helper.make_tensor_value_info("probe_logit", onnx.TensorProto.FLOAT, ["b", 1]))
    onnx.checker.check_model(m)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, OUT)
    thr = float(1 / (1 + np.exp(-p["threshold_logit"])))
    (OUT.parent / "probe_threshold.json").write_text(json.dumps({"gradability_threshold": thr,
                                                                 "threshold_logit": p["threshold_logit"]}))
    # check against the training job's logits
    z = np.load(GF / "scores.npz")
    ref = dict(zip(z["id"], z["probe_logit"]))
    meta = list(csv.DictReader((B / "mbrset_cache/mbrset_meta.csv").open()))[:40]
    s = ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"])
    diffs = []
    for r in meta:
        t = normalise(gate_input(Image.open(B / "mbrset_cache" / r["path"]).convert("RGB"))[None]).numpy()
        diffs.append(abs(float(s.run(["probe_logit"], {"image": t})[0][0, 0]) - float(ref[r["id"]])))
    print(f"wrote {OUT.name}; threshold P(bad) {thr:.4f}; |logit - trained| median {np.median(diffs):.4f} "
          f"max {np.max(diffs):.4f}")
    assert np.median(diffs) < 0.05, "ONNX probe does not match the trained probe"


if __name__ == "__main__":
    main()
