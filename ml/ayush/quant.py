"""INT8: quantisation-aware training (QAT), post-training quantisation (PTQ) baseline, ONNX export.

QAT path (verified locally on torch 2.13 / onnxruntime 1.31):
  1. fold BatchNorm into the convolutions (FP32 model in eval mode). QAT fine-tuning starts from
     a converged model with frozen BN statistics, so folding first loses nothing, and it removes
     the BN-scale Mul that ONNX Runtime cannot fuse into an integer convolution.
  2. prepare_qat_fx with per-tensor asymmetric uint8 activations and per-channel symmetric int8
     weights (ONNX QDQ conventions; ONNX only allows int8 range -128..127). SE gates stay float
     (see qconfig_mapping); bias_overflow() checks every integer conv before export is trusted.
  3. fine-tune, then disable observers and export to ONNX QuantizeLinear/DequantizeLinear.
  4. finalize_qdq: per-tensor scales as scalars (ORT's QLinear fusions need them) and weights
     stored as int8, so the file is ~4x smaller and runs as integer kernels in ORT.
PTQ baseline: onnxruntime.quantize_static on the FP32 ONNX, same QDQ format, calibrated on
training images.
"""
from __future__ import annotations

import io

import numpy as np
import torch

OPSET = 17


def qconfig_mapping():
    from torch.ao.quantization import (FakeQuantize, HistogramObserver,
                                       MovingAveragePerChannelMinMaxObserver, QConfig, QConfigMapping)
    # Activations 7-bit (0..127): u8 x s8 products then cannot saturate the int16 intermediate of x86
    # AVX2 kernels without VNNI (255*127*2 > 32767), so the INT8 model gives the same answer on every
    # CPU, phones included. PyTorch's fbgemm default does the same (reduce_range); QAT absorbs it.
    # Ranges: histogram (MSE-optimal clipping), calibrated once before QAT and then fixed (calibrate()):
    # min/max ranges are set by a few huge-activation channels and erase the rest.
    act = FakeQuantize.with_args(observer=HistogramObserver, quant_min=0, quant_max=127,
                                 dtype=torch.quint8, qscheme=torch.per_tensor_affine, reduce_range=False)
    wt = FakeQuantize.with_args(observer=MovingAveragePerChannelMinMaxObserver, quant_min=-128, quant_max=127,
                                dtype=torch.qint8, qscheme=torch.per_channel_symmetric, ch_axis=0)
    # The squeeze-excitation gates (fc1/fc2: 1x1 convs on a pooled vector, ~0% of FLOPs) stay float:
    # pretrained fc2 has near-zero channels whose per-channel weight scale (~1e-6) makes ORT's int32
    # bias (bias / (s_in * s_w)) overflow by ~1000x, which silently corrupts integer inference.
    # The stem (features.0: its channel 11 reaches ~450 vs ~3 for the others) and the final layer (logits)
    # also stay float: both are tiny in FLOPs and were each alone enough to destroy the INT8 output.
    return (QConfigMapping().set_global(QConfig(activation=act, weight=wt))
            .set_module_name_regex(r"(.*\.)?fc[12]$", None)
            .set_module_name("features.0", None).set_module_name("classifier.3", None))


@torch.no_grad()
def calibrate(model: torch.nn.Module, batches) -> None:
    """Activation ranges from float activations on calibration batches, then fixed for QAT
    (weight observers keep tracking the weights)."""
    from torch.ao.quantization import FakeQuantize
    acts = [m for n, m in model.named_modules() if isinstance(m, FakeQuantize) and "weight_fake_quant" not in n]
    for m in acts:
        m.disable_fake_quant(); m.enable_observer()
    model.eval()
    for x in batches:
        model(x)
    for m in acts:
        m.disable_observer(); m.enable_fake_quant()


def prepare_qat(model: torch.nn.Module, size: int) -> torch.nn.Module:
    from torch.ao.quantization.quantize_fx import prepare_qat_fx
    from torch.fx.experimental.optimization import fuse
    model = model.cpu().eval()
    folded = fuse(model)
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in folded.modules()), "BN not folded"
    folded.train()
    return prepare_qat_fx(folded, qconfig_mapping(), (torch.rand(1, 3, size, size),))


def freeze_observers(model: torch.nn.Module) -> None:
    from torch.ao.quantization import disable_observer
    model.apply(disable_observer)


def export_onnx(model: torch.nn.Module, path: str, size: int) -> None:
    """Exports [N,3,size,size] normalised input -> logits. Works for FP32 and frozen-QAT models."""
    model = model.cpu().eval()
    buf = io.BytesIO()
    torch.onnx.export(model, (torch.rand(1, 3, size, size),), buf, opset_version=OPSET, input_names=["image"],
                      output_names=["logits"], dynamic_axes={"image": {0: "n"}, "logits": {0: "n"}}, dynamo=False)
    import onnx
    m = onnx.load_from_string(buf.getvalue())
    if any(n.op_type == "QuantizeLinear" for n in m.graph.node):
        ratio = bias_overflow(m)
        assert ratio < 2 ** 31 / 4, f"int32 bias would overflow in ORT (ratio {ratio:.3g})"
        m = finalize_qdq(m)
    onnx.checker.check_model(m)
    onnx.save(m, path)


def finalize_qdq(model):
    from onnx import numpy_helper as nh
    g = model.graph
    init = {i.name: i for i in g.initializer}
    # Identity aliases of initializers (the exporter adds one per shared qparam)
    alias = {n.output[0]: n.input[0] for n in g.node if n.op_type == "Identity" and n.input[0] in init}
    outs = {o.name for o in g.output}
    for n in list(g.node):
        if n.op_type == "Identity" and n.output[0] in alias and n.output[0] not in outs:
            g.node.remove(n)
    for n in g.node:
        for k, i in enumerate(n.input):
            if i in alias:
                n.input[k] = alias[i]
    # per-tensor scale / zero-point as scalars
    for n in g.node:
        if n.op_type in ("QuantizeLinear", "DequantizeLinear") and not any(a.name == "axis" for a in n.attribute):
            for name in n.input[1:]:
                t = init.get(name)
                if t is not None and list(t.dims) == [1]:
                    t.CopyFrom(nh.from_array(nh.to_array(t).reshape(()), name))
    # weights quantised offline: QuantizeLinear(initializer) -> int8 initializer
    drop = []
    for n in g.node:
        if n.op_type == "QuantizeLinear" and n.input[0] in init:
            w, s, zp = (nh.to_array(init[n.input[i]]) for i in range(3))
            axis = next((a.i for a in n.attribute if a.name == "axis"), 1)
            if s.ndim == 1 and s.size > 1:
                shape = [1] * w.ndim
                shape[axis] = -1
                s, zpb = s.reshape(shape), zp.reshape(shape)
            else:
                zpb = zp
            info = np.iinfo(zp.dtype)
            q = np.clip(np.rint(w / s) + zpb.astype(np.int32), info.min, info.max).astype(zp.dtype)
            g.initializer.append(nh.from_array(q, n.output[0]))
            drop.append(n)
    for n in drop:
        g.node.remove(n)
    used = {i for n in g.node for i in n.input}
    keep = [i for i in g.initializer if i.name in used]
    del g.initializer[:]
    g.initializer.extend(keep)
    return model


def weight_only_onnx(fp32_path, out_path: str) -> None:
    """W8A32: every Conv/Gemm/MatMul weight stored int8 (per-output-channel symmetric) + DequantizeLinear;
    activations stay float. ~4x smaller than FP32 with near-FP32 accuracy. Needed because the fine-tuned
    network has a few huge-activation channels (stem channel max ~450 vs ~3 elsewhere): per-tensor
    activation quantisation (full-integer W8A8) erases the small channels."""
    import onnx
    from onnx import helper, numpy_helper as nh
    m = onnx.load(fp32_path) if isinstance(fp32_path, str) else fp32_path
    g = m.graph
    init = {i.name: i for i in g.initializer}
    axis_of = {}
    for n in g.node:
        if n.op_type in ("Conv", "Gemm", "MatMul") and len(n.input) > 1 and n.input[1] in init:
            trans_b = next((a.i for a in n.attribute if a.name == "transB"), 0)
            # output-channel axis: Conv [out,...] 0; Gemm transB=1 [out,in] 0, else [in,out] 1; MatMul [in,out] 1
            axis_of[n.input[1]] = 0 if n.op_type == "Conv" or trans_b else 1
    deq = []
    for name, axis in axis_of.items():
        w = nh.to_array(init[name]).astype(np.float32)
        red = tuple(i for i in range(w.ndim) if i != axis)
        s = np.abs(w).max(axis=red) / 127.0
        s[s == 0] = 1.0
        shape = [1] * w.ndim
        shape[axis] = -1
        q = np.clip(np.rint(w / s.reshape(shape)), -127, 127).astype(np.int8)
        g.initializer.remove(init[name])
        g.initializer.extend([nh.from_array(q, name + "_q"), nh.from_array(s.astype(np.float32), name + "_s"),
                              nh.from_array(np.zeros_like(s, dtype=np.int8), name + "_zp")])
        deq.append(helper.make_node("DequantizeLinear", [name + "_q", name + "_s", name + "_zp"], [name],
                                    name=name + "_dq", axis=axis))
    nodes = deq + list(g.node)
    del g.node[:]
    g.node.extend(nodes)
    onnx.checker.check_model(m)
    onnx.save(m, out_path)


def ptq_onnx(fp32_path: str, out_path: str, calibration: list[np.ndarray]) -> None:
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(calibration)

        def get_next(self):
            x = next(self.it, None)
            return None if x is None else {"image": x}

    pre = out_path + ".pre.onnx"
    quant_pre_process(fp32_path, pre)
    # reduce_range (7-bit weights): ORT's own guard against the same AVX2 saturation, so PTQ and QAT
    # are both saturation-free and compared fairly; SE gates are kept float as in QAT.
    import onnx
    se = [n.name for n in onnx.load(fp32_path).graph.node if n.op_type == "Conv" and "/fc" in n.name]
    quantize_static(pre, out_path, Reader(), quant_format=QuantFormat.QDQ, per_channel=True, reduce_range=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, nodes_to_exclude=se)


def ort_session(path: str, threads: int = 0, float_compute: bool = False):
    """float_compute: for the weight-only model, fold its DequantizeLinear(int8 weight) into float weights
    at load time (ORT otherwise dequantises on every run: ~2.5x slower). Never for W8A8 models."""
    import onnxruntime as ort
    o = ort.SessionOptions()
    if float_compute:
        o.add_session_config_entry("session.disable_quant_qdq", "1")
    if threads:
        o.intra_op_num_threads = threads
    return ort.InferenceSession(path, sess_options=o, providers=["CPUExecutionProvider"])


def latency_ms(session, size: int, runs: int = 30) -> float:
    """Median single-image latency, single thread (a rough phone-CPU proxy, not a phone number)."""
    import time
    x = np.random.rand(1, 3, size, size).astype(np.float32)
    for _ in range(3):
        session.run(None, {"image": x})
    t = []
    for _ in range(runs):
        s = time.perf_counter()
        session.run(None, {"image": x})
        t.append((time.perf_counter() - s) * 1000)
    return float(np.median(t))


def bias_overflow(model) -> float:
    """Largest |bias| / (s_in * s_w) over quantised Conv/Gemm nodes (must be < 2^31 for ORT int32 bias)."""
    from onnx import numpy_helper as nh
    g = model.graph
    init = {i.name: nh.to_array(i) for i in g.initializer}
    prod = {o: n for n in g.node for o in n.output}
    worst = 0.0
    for n in g.node:
        if n.op_type in ("Conv", "Gemm") and len(n.input) > 2 and n.input[2] in init:
            dqx, dqw = prod.get(n.input[0]), prod.get(n.input[1])
            if dqx is not None and dqw is not None and dqx.op_type == dqw.op_type == "DequantizeLinear":
                s_in = float(init[dqx.input[1]].reshape(-1)[0])
                s_w = init[dqw.input[1]].reshape(-1)
                worst = max(worst, float((np.abs(init[n.input[2]]) / (s_in * s_w)).max()))
    return worst


@torch.no_grad()
def weight_quantised_copy(model: torch.nn.Module) -> torch.nn.Module:
    """PyTorch twin of weight_only_onnx (per-output-channel symmetric int8 weights, float activations),
    e.g. for Grad-CAM++ on exactly the deployed W8 model."""
    import copy
    m = copy.deepcopy(model)
    for mod in m.modules():
        if isinstance(mod, (torch.nn.Conv2d, torch.nn.Linear)):
            w = mod.weight
            s = w.abs().reshape(w.shape[0], -1).amax(1).clamp_min(1e-12) / 127.0
            s = s.reshape(-1, *([1] * (w.dim() - 1)))
            w.copy_(torch.clamp(torch.round(w / s), -127, 127) * s)
    return m
