"""Train (Kaggle GPU): MobileNetV3-Small DR grading -> QAT INT8 -> ONNX, scored once on test.

Order (nothing on the test split influences any choice):
  1. FP32 training on the train split of --domains, cross-domain FDA style randomisation,
     domain- and class-balanced sampling. Epoch chosen on validation: mean per-domain QWK.
  2. On validation only: referable-DR thresholds (sensitivity >= 0.90; Youden), inference-FDA
     beta (mean training amplitude as the reference style).
  3. QAT fine-tune of the chosen FP32 model (BN folded), INT8 ONNX export.
     PTQ baseline (ORT static, calibrated on train images) and FP32 ONNX for comparison.
  4. Test: every variant, every domain, in ONNX Runtime on CPU (the deployment runtime);
     FP32 also in PyTorch as a parity check. Patient-cluster bootstrap 95% CIs.

The main model warm-starts from the desktop-only run and continues on desktop + mBRSET, with half of every
epoch drawn from mBRSET and every choice made on mBRSET validation (options in ../run_kaggle.py).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ayush import fda, metrics, models, quant  # noqa: E402
from ayush.data import (FundusDataset, PhoneLook, eval_transform, normalise, read_manifest, train_transform,  # noqa: E402
                        unzip_inputs)

FDA_INFER_BETAS = (0.0, 0.005, 0.01, 0.02, 0.03)


def find_manifest(root: Path) -> Path:
    hits = sorted(h for r in unzip_inputs(root) for h in r.rglob("manifest.csv"))
    if not hits:
        raise SystemExit(f"[error] manifest.csv not found under {root}; attach the prep kernel output")
    return hits[0]


def loader(rows, root, domains, size, train, batch, workers, epoch_size=0, seed=0, share=None, phone_look=0.0):
    pl = PhoneLook(phone_look) if train and phone_look > 0 else None   # desktop photos only: mBRSET is a real phone
    ds = FundusDataset(rows, root, domains, train_transform(size) if train else eval_transform(size),
                       phone_look=pl, phone_domains=[d for d in domains if d != "mbrset"])
    if not train:
        return DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers, pin_memory=True)
    # balance: within a domain each class gets 1/sqrt(count); each domain's total mass ~ sqrt(domain size)
    from collections import Counter
    dom = Counter(r["domain"] for r in rows)
    cls = Counter((r["domain"], r["grade"]) for r in rows)
    mass = {d: sum(math.sqrt(n) for (dd, _), n in cls.items() if dd == d) for d in dom}
    w = [math.sqrt(dom[r["domain"]]) / mass[r["domain"]] / math.sqrt(cls[(r["domain"], r["grade"])]) for r in rows]
    if share:   # e.g. {"mbrset": 0.5}: that domain gets exactly this share of samples, the rest keep their ratios
        tot = {d: sum(x for x, r in zip(w, rows) if r["domain"] == d) for d in dom}
        rest = sum(v for d, v in tot.items() if d not in share)
        w = [x * (share[r["domain"]] / tot[r["domain"]] if r["domain"] in share else (1 - sum(share.values())) / rest)
             for x, r in zip(w, rows)]
    g = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(w, num_samples=epoch_size or len(rows), replacement=True, generator=g)
    return DataLoader(ds, batch_size=batch, sampler=sampler, num_workers=workers, pin_memory=True,
                      drop_last=True, persistent_workers=workers > 0)


@torch.no_grad()
def infer(model, dl, loss, device, reference=None, beta=0.0, amp=True, flip=False):
    """flip=True: test-time flip, class probabilities averaged over the photo and its mirror image."""
    model.eval()
    out, idx = [], []
    for x, _, _, i in dl:
        x = fda.to_reference(x.to(device, non_blocking=True), reference, beta)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            p = models.grade_probs(loss, model(normalise(x)).float())
            if flip:
                p = (p + models.grade_probs(loss, model(normalise(x.flip(3))).float())) / 2
        out.append(p.float().cpu())
        idx.append(i)
    probs = torch.cat(out)[torch.argsort(torch.cat(idx))]
    return probs.numpy(), models.grade_from_probs(loss, probs).numpy()


def dump_preds(path, rows, probs):
    """Per-photo class probabilities (for multi-photo fusion and the quality-gate study, done offline)."""
    np.savez_compressed(path, id=np.array([r["id"] for r in rows]), domain=np.array([r["domain"] for r in rows]),
                        grade=np.array([r["grade"] for r in rows]), probs=probs.astype(np.float32))


def ort_infer(session, dl, loss, reference=None, beta=0.0):
    out, idx = [], []
    for x, _, _, i in dl:
        x = normalise(fda.to_reference(x, reference, beta)).numpy()
        out.append(torch.from_numpy(session.run(None, {"image": x})[0]))
        idx.append(i)
    logits = torch.cat(out)[torch.argsort(torch.cat(idx))]
    return models.grade_probs(loss, logits).numpy(), models.predict_grade(loss, logits).numpy()


def val_score(rows, pred, domains):
    per = {}
    for d in domains:
        sel = [i for i, r in enumerate(rows) if r["domain"] == d]
        if sel:
            per[d] = metrics.qwk(np.array([rows[i]["grade"] for i in sel]), pred[sel])
    return float(np.mean(list(per.values()))), per


def evaluate(rows, probs, pred, thresholds, domains, n_boot):
    out = {}
    for d in list(domains) + ["pooled"]:
        sel = [i for i, r in enumerate(rows) if d == "pooled" or r["domain"] == d]
        if sel:
            out[d] = metrics.report(np.array([rows[i]["grade"] for i in sel]), pred[sel], probs[sel],
                                    np.array([rows[i]["patient"] for i in sel]), thresholds, n_boot=n_boot)
    out["macro_domain_qwk"] = float(np.mean([out[d]["qwk"] for d in domains if d in out]))
    return out


def forever(dl):
    while True:
        yield from dl


def train_epochs(model, dl_train, dl_val, val_rows, a, device, epochs, lr, log, tag, qat=False, styles=None):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    steps = epochs * len(dl_train)
    warm = 0 if qat else len(dl_train)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) if warm and s < warm else
                                              0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, steps - warm)))))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda" and not qat)
    gen = torch.Generator().manual_seed(a.seed)
    best, best_state, stale = -1.0, None, 0
    for epoch in range(1, epochs + 1):
        if qat and epoch == epochs:   # last QAT epoch: freeze quantisation ranges
            quant.freeze_observers(model)
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for x, y, d, _ in dl_train:
            x, y, d = x.to(device, non_blocking=True), y.to(device), d.to(device)
            if styles is None:   # style randomisation across the labelled camera domains
                x = fda.cross_domain_style(x, d, a.fda_p, beta_range=(0.005, a.fda_beta_max), generator=gen)
            else:                # unlabelled target-camera styles (cross-camera experiment)
                x = fda.target_style(x, next(styles)[0].to(device, non_blocking=True), a.fda_p, generator=gen)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda" and not qat):
                loss = models.loss_fn(a.loss, model(normalise(x)), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total, n = total + loss.item() * len(y), n + len(y)
        _, pred = infer(model, dl_val, a.loss, device, amp=not qat)
        score, per = val_score(val_rows, pred, a.domains)
        entry = {"phase": tag, "epoch": epoch, "train_loss": round(total / max(1, n), 4), "val_macro_qwk": round(score, 4),
                 "val_qwk": {k: round(v, 4) for k, v in per.items()}, "seconds": round(time.time() - t0)}
        log.append(entry)
        print(json.dumps(entry), flush=True)
        if best_state is None or score > best:   # NaN score (single-class val) still keeps a state
            best, best_state, stale = score, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if not qat and stale >= a.patience:
                print(f"[{tag}] early stop at epoch {epoch}")
                break
    return best, best_state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="/kaggle/input")
    ap.add_argument("--out", default="/kaggle/working/run")
    ap.add_argument("--loss", choices=["ce", "coral"], default="ce")
    ap.add_argument("--domains", default="eyepacs,aptos,idrid")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--epoch-size", type=int, default=40000)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--qat-epochs", type=int, default=4)
    ap.add_argument("--qat-lr", type=float, default=1e-4)
    ap.add_argument("--fda-p", type=float, default=0.5)
    ap.add_argument("--fda-beta-max", type=float, default=0.05, help="training FDA beta ~ U(0.005, max)")
    ap.add_argument("--phone-look", type=float, default=0.0, help="P(phone-look degradation) per desktop photo")
    ap.add_argument("--style-domains", default="", help="unlabelled target styles, e.g. aptos,idrid (train split images only)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="smoke: cap rows per split")
    ap.add_argument("--extra-manifest", default="", help="file name under --input (e.g. mbrset_manifest.csv): extra domain rows")
    ap.add_argument("--val-domains", default="", help="choose epochs, thresholds and beta on these domains' val only")
    ap.add_argument("--share", default="", help="fixed sample shares, e.g. mbrset=0.5")
    ap.add_argument("--warm-start", default="", help="file name under --input (a run's model_fp32.pt): init, then train")
    ap.add_argument("--init-fp32", default="", help="file name under --input (e.g. a train run's model_fp32.pt): skip FP32 training")
    a = ap.parse_args()
    a.domains = a.domains.split(",")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[env] torch {torch.__version__}, device {device}, {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")

    manifest = find_manifest(Path(a.input))
    root = manifest.parent
    allrows = read_manifest(manifest)
    if a.extra_manifest:
        extra = sorted(h for r in unzip_inputs(Path(a.input)) for h in r.rglob(a.extra_manifest))
        assert len(extra) == 1, f"--extra-manifest: need one match, got {extra}"
        for r in read_manifest(extra[0]):
            r["path"] = str(extra[0].parent / r["path"])     # absolute: root / abs == abs
            allrows.append(r)
    rows = [r for r in allrows if r["domain"] in a.domains]
    split = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    if a.val_domains:
        split["val"] = [r for r in split["val"] if r["domain"] in a.val_domains.split(",")]
    if a.limit:
        split = {s: v[: a.limit] for s, v in split.items()}
    print({s: len(v) for s, v in split.items()})
    all_domains = sorted({r["domain"] for r in allrows})   # test every domain, trained on or not
    test_rows = [r for r in allrows if r["split"] == "test"]
    if a.limit:
        test_rows = test_rows[: a.limit]

    share = {k: float(v) for k, v in (x.split("=") for x in a.share.split(","))} if a.share else None
    dl_train = loader(split["train"], root, a.domains, a.size, True, a.batch, a.workers, a.epoch_size, a.seed, share,
                      a.phone_look)
    dl_val = loader(split["val"], root, a.domains, a.size, False, a.batch * 2, a.workers)
    dl_test = loader(test_rows, root, all_domains, a.size, False, a.batch * 2, a.workers)

    styles = None
    if a.style_domains:
        sd = a.style_domains.split(",")
        style_rows = [r for r in allrows if r["domain"] in sd and r["split"] == "train"]   # labels unused
        print(f"[style] {len(style_rows)} unlabelled style images from {sd}")
        styles = forever(DataLoader(FundusDataset(style_rows, root, sd, train_transform(a.size)), batch_size=a.batch,
                                    shuffle=True, num_workers=max(1, a.workers // 2), drop_last=True))

    # ---------------- 1. FP32
    model, pretrained = models.build(a.loss)
    model.to(device)
    log = []
    if a.init_fp32:   # re-quantise a finished FP32 run: same weights, same validation choices
        found = sorted(Path(a.input).rglob(a.init_fp32))
        assert len(found) == 1, f"--init-fp32 {a.init_fp32}: need exactly one match under {a.input}, got {found}"
        src = found[0]
        state = torch.load(src, map_location="cpu")["state_dict"]
        model.load_state_dict(state)
        prev = src.parent / "metrics.json"
        if prev.exists():
            pm = json.loads(prev.read_text())
            log, best = [h for h in pm["history"] if h["phase"] == "fp32"], pm["val_best_macro_qwk_fp32"]
        else:
            best = val_score(split["val"], infer(model, dl_val, a.loss, device)[1], a.domains)[0]
        print(f"[fp32] loaded {src} (val macro QWK {best:.4f})")
    else:
        if a.warm_start:
            found = sorted(Path(a.input).rglob(a.warm_start))
            assert len(found) == 1, f"--warm-start {a.warm_start}: need exactly one match, got {found}"
            model.load_state_dict(torch.load(found[0], map_location="cpu")["state_dict"])
            print(f"[fp32] warm start from {found[0]}")
        best, state = train_epochs(model, dl_train, dl_val, split["val"], a, device, a.epochs, a.lr, log, "fp32",
                                   styles=styles)
    model.load_state_dict(state)
    torch.save({"state_dict": state, "loss": a.loss, "size": a.size}, out / "model_fp32.pt")

    # ---------------- 2. validation-only choices
    probs_v, pred_v = infer(model, dl_val, a.loss, device)
    yv = np.array([r["grade"] for r in split["val"]])
    ref_v = probs_v[:, metrics.REFERABLE:].sum(1)
    thresholds = {"sens90_on_val": metrics.threshold_for_sensitivity(ref_v, yv >= 2, 0.90),
                  "youden_on_val": metrics.youden_threshold(ref_v, yv >= 2)}
    ref_dl = loader(split["train"][:: max(1, len(split["train"]) // 2000)], root, a.domains, a.size, False, a.batch * 2, a.workers)
    reference = fda.mean_amplitude(x.to(device) for x, *_ in ref_dl).cpu()
    np.save(out / "fda_reference.npy", reference.numpy().astype(np.float32))
    refs = {"train_mean": reference}
    if a.val_domains:   # also try the target device's own mean style (its train photos)
        tgt = [r for r in split["train"] if r["domain"] in a.val_domains.split(",")]
        if tgt:
            tdl = loader(tgt[:: max(1, len(tgt) // 2000)], root, a.domains, a.size, False, a.batch * 2, a.workers)
            refs["target_mean"] = fda.mean_amplitude(x.to(device) for x, *_ in tdl).cpu()
    beta_scores = {}
    for rname, ref in refs.items():
        for beta in FDA_INFER_BETAS:
            if beta == 0 and rname != "train_mean":
                continue
            _, p = infer(model, dl_val, a.loss, device, ref, beta)
            beta_scores[f"{rname}@{beta}"] = val_score(split["val"], p, a.domains)[0]
    choice = max(beta_scores, key=beta_scores.get)
    ref_name, beta_infer = choice.split("@")[0], float(choice.split("@")[1])
    reference = refs[ref_name]
    np.save(out / "fda_reference.npy", reference.numpy().astype(np.float32))
    print(f"[val] thresholds {thresholds}; inference FDA {ref_name} beta {beta_infer} ({beta_scores})")
    dump_preds(out / "preds_val.npz", split["val"], infer(model, dl_val, a.loss, device, reference, beta_infer)[0])
    dump_preds(out / "preds_val_flip.npz", split["val"],
               infer(model, dl_val, a.loss, device, reference, beta_infer, flip=True)[0])

    probs_t, pred_t = infer(model, dl_test, a.loss, device, reference, beta_infer)
    probs_tf, pred_tf = infer(model, dl_test, a.loss, device, reference, beta_infer, flip=True)
    dump_preds(out / "preds_test.npz", test_rows, probs_t)
    dump_preds(out / "preds_test_flip.npz", test_rows, probs_tf)
    flip_result = evaluate(test_rows, probs_tf, pred_tf, thresholds, all_domains, a.n_boot)
    if a.qat_epochs == 0:   # experiment runs: FP32 only
        results = {"fp32_torch": evaluate(test_rows, probs_t, pred_t, thresholds, all_domains, a.n_boot),
                   "fp32_torch_flip": flip_result,
                   "fp32_torch_no_fda": evaluate(test_rows, *infer(model, dl_test, a.loss, device),
                                                 thresholds, all_domains, a.n_boot)}
        (out / "metrics.json").write_text(json.dumps({
            "loss": a.loss, "domains_trained": a.domains, "style_domains": a.style_domains, "fda_p": a.fda_p,
            "pretrained_imagenet": pretrained, "val_best_macro_qwk_fp32": best, "thresholds": thresholds,
            "fda_infer_beta": beta_infer, "fda_infer_reference": ref_name, "fda_beta_val_scores": beta_scores,
            "test": results, "history": log, "args": vars(a)}, indent=2))
        for k, v in results.items():
            print(k, {d: round(v[d]["qwk"], 4) for d in all_domains if d in v})
        return

    # ---------------- 3. INT8: QAT, PTQ, exports
    fp32_onnx, ptq_onnx, qat_onnx = (str(out / f) for f in ("model_fp32.onnx", "model_ptq_int8.onnx", "model_qat_int8.onnx"))
    quant.export_onnx(model, fp32_onnx, a.size)
    model.to(device)
    calib = []
    for x, *_ in loader(split["train"][:: max(1, len(split["train"]) // 256)], root, a.domains, a.size, False, 8, a.workers):
        calib.append(normalise(x).numpy())
    quant.ptq_onnx(fp32_onnx, ptq_onnx, calib)
    w8_onnx = str(out / "model_w8_int8.onnx")   # weight-only INT8 (activations float): the robust variant
    quant.weight_only_onnx(fp32_onnx, w8_onnx)
    qat_model = quant.prepare_qat(copy.deepcopy(model), a.size).to(device)
    quant.calibrate(qat_model, (torch.from_numpy(c).to(device) for c in calib))
    qat_best, qat_state = train_epochs(qat_model, dl_train, dl_val, split["val"], a, device, a.qat_epochs, a.qat_lr, log,
                                       "qat", qat=True, styles=styles)
    # keep the final epoch (observers frozen) so the exported ranges are the trained ones
    quant.freeze_observers(qat_model)
    torch.save(qat_model.state_dict(), out / "model_qat_state.pt")
    qat_error = None
    try:
        quant.export_onnx(qat_model, qat_onnx, a.size)
    except Exception as exc:   # e.g. int32 bias overflow: keep the run, deploy the weight-only model
        qat_error = f"{type(exc).__name__}: {exc}"
        print(f"[qat] export failed: {qat_error}", flush=True)
    # parity on the whole validation set: integer ONNX (deployment) vs the fake-quant PyTorch model
    qat_model.to(device)
    probs_tq, pred_tq = infer(qat_model, dl_val, a.loss, device, amp=False)
    parity = {"n": int(len(pred_tq)), "val_macro_qwk_torch_qat": val_score(split["val"], pred_tq, a.domains)[0]}
    if qat_error is None:
        probs_oq, pred_oq = ort_infer(quant.ort_session(qat_onnx), dl_val, a.loss)
        parity.update({"grade_agreement": float((pred_tq == pred_oq).mean()),
                       "max_abs_prob_diff": float(np.abs(probs_tq - probs_oq).max()),
                       "val_macro_qwk_onnx_int8": val_score(split["val"], pred_oq, a.domains)[0]})
    print(f"[qat] torch vs onnx parity {parity}")
    # deployment INT8 variant, chosen on VALIDATION: full-integer QAT if it keeps >= 98.5% of the FP32
    # val QWK (the "<1.5% drop" target), otherwise the weight-only model
    val_int8 = {"qat_int8": parity.get("val_macro_qwk_onnx_int8", -1.0),
                "w8_int8": val_score(split["val"], ort_infer(quant.ort_session(w8_onnx, float_compute=True), dl_val,
                                                             a.loss)[1], a.domains)[0]}
    deploy = "qat_int8" if val_int8["qat_int8"] >= 0.985 * best else "w8_int8"
    print(f"[int8] val macro QWK {val_int8} (fp32 {best:.4f}) -> deploy {deploy}", flush=True)

    # ---------------- 4. test, once
    yt_rows = test_rows
    results = {"fp32_torch": evaluate(yt_rows, probs_t, pred_t, thresholds, all_domains, a.n_boot),
               "fp32_torch_flip": flip_result}
    if beta_infer > 0:
        probs, pred = infer(model, dl_test, a.loss, device)
        results["fp32_torch_no_fda"] = evaluate(yt_rows, probs, pred, thresholds, all_domains, a.n_boot)
    sizes, latency = {}, {}
    variants = [("fp32_onnx", fp32_onnx), ("ptq_int8_onnx", ptq_onnx), ("w8_int8_onnx", w8_onnx)]
    variants += [("qat_int8_onnx", qat_onnx)] if qat_error is None else []
    for name, path in variants:
        session = quant.ort_session(path, float_compute=name == "w8_int8_onnx")
        probs, pred = ort_infer(session, dl_test, a.loss, reference, beta_infer)
        results[name] = evaluate(yt_rows, probs, pred, thresholds, all_domains, a.n_boot)
        sizes[name] = round(os.path.getsize(path) / 1e6, 3)
        latency[name] = quant.latency_ms(quant.ort_session(path, threads=1, float_compute=name == "w8_int8_onnx"), a.size)
        print(f"[test] {name}: macro-domain QWK {results[name]['macro_domain_qwk']:.4f}, {sizes[name]} MB, "
              f"{latency[name]:.1f} ms/img (1 CPU thread)", flush=True)
    base = results["fp32_onnx"]["macro_domain_qwk"]
    summary = {
        "loss": a.loss, "domains_trained": a.domains, "pretrained_imagenet": pretrained, "size": a.size,
        "val_best_macro_qwk_fp32": best, "val_best_macro_qwk_qat": qat_best,
        "thresholds": thresholds, "fda_infer_beta": beta_infer, "fda_infer_reference": ref_name,
        "fda_beta_val_scores": beta_scores, "onnx_mb": sizes, "latency_ms_1thread_cpu": latency, "qat_onnx_parity_val64": parity,
        "qwk_drop_vs_fp32_onnx_percent": {k: round(100 * (base - results[k]["macro_domain_qwk"]) / base, 3)
                                          for k, _ in variants[1:]},
        "val_macro_qwk_int8": val_int8, "deploy_int8": deploy, "qat_error": qat_error,
        "test": results, "history": log, "args": vars(a),
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    (out / "preprocessing.json").write_text(json.dumps({
        "steps": "RGB -> retina crop (luminance > 10, bounding box) -> pad to square (black) -> resize 512 (Lanczos)"
                 " -> [0,1] -> inference FDA (fda_reference.npy, beta) -> ImageNet mean/std -> NCHW",
        "size": a.size, "fda_beta": beta_infer, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
        "head": a.loss, "referable_threshold": thresholds["sens90_on_val"]}, indent=2))
    print(json.dumps({k: summary[k] for k in ("onnx_mb", "qwk_drop_vs_fp32_onnx_percent", "fda_infer_beta")}, indent=2))


if __name__ == "__main__":
    main()
