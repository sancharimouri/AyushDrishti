"""Federated learning (Kaggle GPU, simulated): FedAvg vs FedBN vs FedBN + differential privacy.

Clients = camera domains, each a stand-in for a clinic: eyepacs (US screening network),
aptos (Aravind, India), idrid (Nanded, India), mbrset (handheld camera, Brazil). Each uses only
its own train split; validation and test are per client.

Variants (--modes, run one after another in this kernel):
  fedavg     all parameters averaged (weighted by client size), BatchNorm in train mode
  fedbn      as fedavg but BatchNorm (weights, biases, running stats) never leaves the client
  dp:<eps>   FedBN + per-sample DP-SGD on every client (clip C, Gaussian noise, Poisson sampling),
             target (eps, delta=1/N_client) per client from the RDP accountant; eps=inf means the
             same pipeline with zero noise (the curve's non-private end point).
             For the guarantee to hold, BatchNorm runs in eval mode with the public ImageNet
             running statistics during DP steps: train-mode BN mixes samples within a batch and
             breaks per-sample sensitivity. BN affine parameters are still trained (with DP, like
             every other parameter) and kept local, so FedBN is pure post-processing.
Model selection: the round with the best mean per-client validation QWK; test scored once.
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
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ayush import metrics, models  # noqa: E402
from ayush.data import (FundusDataset, eval_transform, normalise, read_manifest, train_transform,  # noqa: E402
                        unzip_inputs)

CLIENTS = ["eyepacs", "aptos", "idrid"]


def is_bn(name: str, model) -> bool:
    mod = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
    return isinstance(mod, torch.nn.BatchNorm2d)


def shared_keys(model, mode):
    keys = list(model.state_dict().keys())
    return keys if mode == "fedavg" else [k for k in keys if not is_bn(k, model)]


def poisson_batches(n, q, steps, gen):
    for _ in range(steps):
        idx = torch.nonzero(torch.rand(n, generator=gen) < q).squeeze(1)
        yield idx


def dp_step(model, chunks, loss, clip, sigma, expected_batch, gen):
    """One DP-SGD step over a logical batch given as physical `chunks` [(x, y), ...]: per-sample grads
    (torch.func), clip each to `clip`, sum over ALL chunks, then add N(0, sigma*clip) once."""
    from torch.func import functional_call, grad, vmap
    params = {k: v.detach() for k, v in model.named_parameters() if v.requires_grad}
    buffers = {k: v.detach() for k, v in model.named_buffers()}

    def one(p, xi, yi):
        out = functional_call(model, (p, buffers), (xi.unsqueeze(0),))
        return models.loss_fn(loss, out, yi.unsqueeze(0))
    total = {k: torch.zeros_like(v) for k, v in params.items()}
    for x, y in chunks:
        g = vmap(grad(one), in_dims=(None, 0, 0), randomness="different")(params, x, y)
        norms = torch.sqrt(sum((v.reshape(len(x), -1) ** 2).sum(1) for v in g.values()))
        factor = (clip / (norms + 1e-6)).clamp(max=1.0)
        for k in total:
            total[k] += (g[k] * factor.view(-1, *[1] * (g[k].dim() - 1))).sum(0)
    for k, p in model.named_parameters():
        if k in total:
            noise = torch.randn(p.shape, generator=gen).to(p.device) * sigma * clip if sigma > 0 else 0
            p.grad = (total[k] + noise) / expected_batch


@torch.no_grad()
def predict(model, dl, loss, device):
    model.eval()
    probs, idx = [], []
    for x, _, _, i in dl:
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            probs.append(models.grade_probs(loss, model(normalise(x.to(device)))).float().cpu())
        idx.append(i)
    p = torch.cat(probs)[torch.argsort(torch.cat(idx))].numpy()
    return p, p.argmax(1) if loss == "ce" else (1 - np.cumsum(p, 1)[:, :-1] > 0.5).sum(1)


def run_variant(variant, a, data, device, log):
    mode, eps = (variant.split(":") + [None])[:2]
    dp = mode == "dp"
    eps = float(eps) if eps else None
    agg = "fedbn" if mode in ("fedbn", "dp") else "fedavg"
    gen = torch.Generator().manual_seed(a.seed)
    torch.manual_seed(a.seed)
    base, pretrained = models.build(a.loss)
    if a.warm_start:   # public-data model (e.g. EyePACS-only); its data must NOT be a DP client here
        found = sorted(Path(a.input).rglob(a.warm_start))
        assert len(found) == 1, f"--warm-start {a.warm_start}: need exactly one match, got {found}"
        base.load_state_dict(torch.load(found[0], map_location="cpu")["state_dict"])
        pretrained = f"warm:{a.warm_start}"
    if a.train_only:   # freeze everything except parameters under these prefixes (DP noise ~ #trainable)
        pre = tuple(a.train_only.split(","))
        for n, p in base.named_parameters():
            p.requires_grad_(n.startswith(pre))
        print(f"[{variant}] trainable params {sum(p.numel() for p in base.parameters() if p.requires_grad)}", flush=True)
    base.to(device)
    keys = shared_keys(base, agg)
    local = {c: copy.deepcopy(base.state_dict()) for c in CLIENTS}   # per-client full state (BN lives here)
    global_shared = {k: v.clone() for k, v in base.state_dict().items() if k in keys}
    sizes = {c: len(data[c]["train"]) for c in CLIENTS}
    weights = {c: sizes[c] / sum(sizes.values()) for c in CLIENTS}
    sigma, eps_spent, q = {}, {}, {}
    if dp:
        from opacus.accountants.utils import get_noise_multiplier
        for c in CLIENTS:
            q[c] = min(1.0, a.batch / sizes[c])
            steps = a.rounds * a.local_steps
            sigma[c] = 0.0 if eps is None or math.isinf(eps) else get_noise_multiplier(
                target_epsilon=eps, target_delta=1 / sizes[c], sample_rate=q[c], steps=steps, accountant="rdp")
        print(f"[{variant}] noise multipliers {sigma}", flush=True)
    best = (-1, None, None)
    for rnd in range(1, a.rounds + 1):
        t0 = time.time()
        lr = a.lr * 0.5 * (1 + math.cos(math.pi * (rnd - 1) / a.rounds))
        new_shared = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in global_shared.items()}
        for c in CLIENTS:
            model = base
            state = local[c]
            state.update({k: v.clone() for k, v in global_shared.items()})
            model.load_state_dict(state)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
            ds = data[c]["train_ds"]
            if dp:
                model.eval()   # BN uses fixed (public ImageNet) running stats: per-sample gradients stay per-sample
                # Poisson batches (each record in with prob q), split into physical chunks of max_physical and
                # loaded by parallel workers; the whole logical batch is clipped+summed before one noise draw.
                # An empty draw still takes a noise-only step.
                batches = list(poisson_batches(len(ds), q[c], a.local_steps, gen))
                chunked = [[b.tolist()[i:i + a.max_physical] for i in range(0, len(b), a.max_physical)] for b in batches]
                flat = [ch for cs in chunked for ch in cs]
                it = iter(DataLoader(ds, batch_sampler=flat, num_workers=a.workers, pin_memory=True)) if flat else None
                for cs in chunked:
                    chunks = []
                    for _ in cs:
                        x, y, _, _ = next(it)
                        chunks.append((normalise(x.to(device, non_blocking=True)), y.to(device)))
                    opt.zero_grad(set_to_none=True)
                    dp_step(model, chunks, a.loss, a.clip, sigma[c], q[c] * len(ds), gen)
                    opt.step()
            else:
                model.train()
                dl = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=len(ds) > a.batch)
                steps = 0
                while steps < a.local_steps:
                    for x, y, _, _ in dl:
                        x, y = x.to(device, non_blocking=True), y.to(device)
                        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                            l = models.loss_fn(a.loss, model(normalise(x)), y)
                        opt.zero_grad(set_to_none=True)
                        l.backward()
                        opt.step()
                        steps += 1
                        if steps >= a.local_steps:
                            break
            local[c] = {k: v.detach().clone() for k, v in model.state_dict().items()}
            for k in keys:
                new_shared[k] += weights[c] * local[c][k].float()
        global_shared = {k: v.to(global_shared[k].dtype) for k, v in new_shared.items()}
        # validation: each client evaluates the global shared params with its own local BN
        per = {}
        for c in CLIENTS:
            st = dict(local[c]); st.update(global_shared)
            base.load_state_dict(st)
            _, pred = predict(base, data[c]["val_dl"], a.loss, device)
            per[c] = metrics.qwk(np.array([r["grade"] for r in data[c]["val"]]), pred)
        score = float(np.mean(list(per.values())))
        entry = {"variant": variant, "round": rnd, "val_mean_qwk": round(score, 4),
                 "val_qwk": {k: round(v, 4) for k, v in per.items()}, "seconds": round(time.time() - t0)}
        log.append(entry)
        print(json.dumps(entry), flush=True)
        if score > best[0]:
            best = (score, copy.deepcopy(global_shared), copy.deepcopy(local))
    if dp:
        from opacus.accountants import RDPAccountant
        for c in CLIENTS:
            acc = RDPAccountant()
            if sigma[c] > 0:
                acc.history = [(sigma[c], q[c], a.rounds * a.local_steps)]
                eps_spent[c] = acc.get_epsilon(delta=1 / sizes[c])
            else:
                eps_spent[c] = float("inf")
    # test once, with the selected round
    score, gs, loc = best
    test = {}
    for c in CLIENTS:
        st = dict(loc[c]); st.update(gs)
        base.load_state_dict(st)
        probs, pred = predict(base, data[c]["test_dl"], a.loss, device)
        rows = data[c]["test"]
        y = np.array([r["grade"] for r in rows])
        test[c] = metrics.report(y, pred, probs, np.array([r["patient"] for r in rows]),
                                 {"youden_on_val": 0.5}, n_boot=a.n_boot)
    torch.save({"global_shared": gs, "local": loc}, Path(a.out) / f"{variant.replace(':', '_')}.pt")
    return {"variant": variant, "aggregation": agg, "dp": dp, "target_epsilon": eps,
            "noise_multiplier": sigma, "epsilon_spent": eps_spent, "delta": {c: 1 / sizes[c] for c in CLIENTS},
            "sample_rate": q, "client_weights": weights, "val_best_mean_qwk": score,
            "test": test, "test_mean_qwk": float(np.mean([test[c]["qwk"] for c in CLIENTS])),
            "pretrained_imagenet": pretrained}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="/kaggle/input")
    ap.add_argument("--out", default="/kaggle/working/fl")
    ap.add_argument("--modes", default="fedavg,fedbn")
    ap.add_argument("--loss", default="ce")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--rounds", type=int, default=25)
    ap.add_argument("--local-steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-physical", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--clients", default=",".join(CLIENTS), help="e.g. eyepacs,aptos,idrid,mbrset")
    ap.add_argument("--extra-manifest", default="", help="file name under --input (e.g. mbrset_manifest.csv)")
    ap.add_argument("--budget-hours", type=float, default=0, help="skip a variant that would not finish in time")
    ap.add_argument("--warm-start", default="", help="file name under --input (a run's model_fp32.pt): init all clients")
    ap.add_argument("--train-only", default="", help="comma param-name prefixes to train, rest frozen (e.g. features.12,classifier)")
    a = ap.parse_args()
    CLIENTS[:] = a.clients.split(",")          # module-level list, used throughout
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    roots = unzip_inputs(Path(a.input))
    manifest = sorted(h for r in roots for h in r.rglob("manifest.csv"))[0]
    root = manifest.parent
    rows = read_manifest(manifest)
    if a.extra_manifest:   # same convention as train.py: extra rows get absolute paths
        extra = sorted(h for r in roots for h in r.rglob(a.extra_manifest))
        if not extra:
            import zipfile
            for z in Path(a.input).rglob("*.zip"):
                zipfile.ZipFile(z).extractall("/tmp/extra")
            extra = sorted(Path("/tmp/extra").rglob(a.extra_manifest))
        assert len(extra) == 1, f"--extra-manifest: need one match, got {extra}"
        for r in read_manifest(extra[0]):
            r["path"] = str(extra[0].parent / r["path"])
            rows.append(r)
    data = {}
    for c in CLIENTS:
        d = {s: [r for r in rows if r["domain"] == c and r["split"] == s] for s in ("train", "val", "test")}
        if a.limit:
            d = {s: v[: a.limit] for s, v in d.items()}
        d["train_ds"] = FundusDataset(d["train"], root, CLIENTS, train_transform(a.size))
        d["val_dl"] = DataLoader(FundusDataset(d["val"], root, CLIENTS, eval_transform(a.size)), batch_size=128,
                                 num_workers=a.workers)
        d["test_dl"] = DataLoader(FundusDataset(d["test"], root, CLIENTS, eval_transform(a.size)), batch_size=128,
                                  num_workers=a.workers)
        data[c] = d
    print({c: {s: len(data[c][s]) for s in ("train", "val", "test")} for c in CLIENTS}, flush=True)
    results, log, skipped = [], [], []
    t_start, last = time.time(), 0.0
    for variant in a.modes.split(","):
        used = (time.time() - t_start) / 3600
        if a.budget_hours and used + 1.15 * last > a.budget_hours:
            skipped.append({"variant": variant, "reason": f"budget: {used:.2f} h used, last variant {last:.2f} h"})
            print(f"[skip] {variant}: {skipped[-1]['reason']}", flush=True)
            continue
        t_var = time.time()
        results.append(run_variant(variant, a, data, device, log))
        last = (time.time() - t_var) / 3600
        results[-1]["hours"] = round(last, 3)
        (out / "metrics.json").write_text(json.dumps({"results": results, "history": log, "args": vars(a),
                                                      "skipped": skipped}, indent=2))
        print(f"[done] {variant}: test mean QWK {results[-1]['test_mean_qwk']:.4f}", flush=True)


if __name__ == "__main__":
    main()
