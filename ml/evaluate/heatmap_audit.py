"""How accurate is Grad-CAM++ for our DR model? (Kaggle GPU; inference only, no training.)

The app shows a Grad-CAM++ heatmap for the referable-DR decision. Grad-CAM-family maps are debated:
  - Adebayo et al. 2018 (NeurIPS, "Sanity checks for saliency maps"): some maps barely change when the model's
    weights are randomised, so they cannot be explaining the model.
  - Draelos & Carin 2020 (HiResCAM): Grad-CAM's gradient averaging can highlight regions the model did not use.
  - Lerma & Lucas 2022: Grad-CAM++ is practically Grad-CAM computed with positive gradients only.
  - Arun et al. 2021 (Radiology: AI), Saporta et al. 2022 (Nat. Mach. Intell.): in medical images, saliency maps
    localise findings worse than simple baselines / humans, worst for small lesions.
  - Ayhan et al. 2022 (Med. Image Anal.): fundus DR saliency vs expert lesion annotations.
  - Tomsett et al. 2020 (AAAI), Rong et al. 2022 (ICML, ROAD): the evaluation metrics are themselves fragile
    (removed pixels leak shape; out-of-distribution fill), so several complementary metrics are used here.

Methods compared (target = referable-DR log-odds, CORAL logit for P(grade >= 2), the app's target):
  gradcampp (deployed), gradcam, gradcam_pos (Grad-CAM+ = positive gradients, Lerma & Lucas), hirescam,
  layercam, scorecam (gradient-free), integrated gradients (pixel level), occlusion (perturbation);
  baselines: random map, centre prior, and on IDRiD the expert lesion mask itself (oracle).
Measurements
  A localisation (plausibility): IDRiD segmentation set (81 photos, expert MA/HE/EX/SE masks): pointing game,
    lesion energy / lesion area (enrichment), pixel AUROC, lesion-component recall inside the top-20% map area
    (per lesion type: microaneurysms are 3-10 px, the CAM grid cell is 32 px), share of heat on the optic disc.
  B faithfulness: deletion (MoRF) and insertion AUC (Petsiuk et al. 2018) of P(referable), removed pixels filled
    with a blurred copy of the photo (black would be out of distribution); LeRF too, and the LeRF - MoRF gap,
    the order-consistent summary recommended by Rong et al. 2022. All against the random-map baseline.
  C sanity: cascading randomisation from the head down (Adebayo et al.): Spearman correlation of the map with
    the trained model's map (low = the map depends on the learned weights = good).
  D stability: flip equivariance; JPEG q50; weight-only INT8 (the deployed model) vs FP32 map correlation.
Images: IDRiD seg (A-D) + mBRSET test photos graded referable (B-D). Image-level bootstrap 95% CIs, and paired
bootstrap of each method minus Grad-CAM++.
Out: <out>/xai.json, <out>/examples.npz
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ayush import fda, metrics, models, quant  # noqa: E402
from ayush.data import normalise, read_manifest, unzip_inputs  # noqa: E402

LESIONS = ("MA", "HE", "EX", "SE")
CAM_METHODS = ("gradcampp", "gradcam", "gradcam_pos", "hirescam", "layercam")
ALL_METHODS = CAM_METHODS + ("scorecam", "intgrad", "occlusion", "random", "centre")


# ------------------------------------------------------------------ model + target
class Target(torch.nn.Module):
    """x in [0,1] -> referable log-odds; also exposes the last feature map (the CAM layer)."""

    def __init__(self, net, loss):
        super().__init__()
        self.net, self.loss = net, loss

    def forward(self, x, keep=False):
        f = self.net.features(normalise(x))
        if keep:
            self.act = f
        z = self.net.classifier(torch.flatten(self.net.avgpool(f), 1)).float()
        if self.loss == "coral":
            return z[:, 1]                                          # logit P(grade > 1) = P(referable)
        return torch.logsumexp(z[:, 2:], 1) - torch.logsumexp(z[:, :2], 1)

    def head(self, f):   # feature map -> target, for Score-CAM batches
        z = self.net.classifier(torch.flatten(self.net.avgpool(f), 1)).float()
        return z[:, 1] if self.loss == "coral" else torch.logsumexp(z[:, 2:], 1) - torch.logsumexp(z[:, :2], 1)


def up(cam, size):
    return F.interpolate(cam[:, None], size=size, mode="bilinear", align_corners=False)[:, 0]


def cam_family(t, x, kind):
    s = t(x, keep=True).sum()
    a = t.act
    g = torch.autograd.grad(s, a)[0]
    a, g = a.detach(), g.detach()
    if kind == "gradcam":
        w = g.mean((2, 3), keepdim=True)
        cam = (w * a).sum(1)
    elif kind == "gradcam_pos":                                     # Grad-CAM+ (Lerma & Lucas 2022)
        w = F.relu(g).mean((2, 3), keepdim=True)
        cam = (w * a).sum(1)
    elif kind == "gradcampp":                                       # as the app (ayush/gradcam.py, explain.onnx)
        g2, g3 = g ** 2, g ** 3
        denom = 2 * g2 + (a * g3).sum((2, 3), keepdim=True)
        alpha = g2 / torch.where(denom != 0, denom, torch.ones_like(denom))
        cam = ((alpha * F.relu(g)).sum((2, 3), keepdim=True) * a).sum(1)
    elif kind == "hirescam":
        cam = (g * a).sum(1)
    elif kind == "layercam":
        cam = (F.relu(g) * a).sum(1)
    return up(F.relu(cam), x.shape[-2:])[0]


def regime(t, x):
    """Checks of the global-average-pooling analysis: the gradient is constant over space within a channel, and the size of
    S_c*g_c (S_c = activation sum) decides whether Grad-CAM++ behaves like Grad-CAM+ (|S_c g_c| << 2) or like a
    sign-only sum of unit-mass activation maps (S_c g_c >> 2)."""
    s = t(x, keep=True).sum()
    a = t.act
    g = torch.autograd.grad(s, a)[0].detach()[0]
    a = a.detach()[0]
    gc = g.mean((1, 2))
    spread = float(((g.amax((1, 2)) - g.amin((1, 2))).abs().max() / (gc.abs().max() + 1e-12)))
    sg = (a.sum((1, 2)) * gc)[gc > 0]
    return {"grad_spatial_spread": spread, "pos_channels": float((gc > 0).float().mean()),
            "sg_median": float(sg.median()) if len(sg) else float("nan"),
            "sg_gt2_share": float((sg > 2).float().mean()) if len(sg) else float("nan"),
            "sg_abs_lt_0p2_share": float((sg.abs() < 0.2).float().mean()) if len(sg) else float("nan")}


@torch.no_grad()
def scorecam(t, x, bs=64):
    t(x, keep=True)
    a = t.act[0]                                                    # [C,h,w]
    m = up(a, x.shape[-2:])
    lo, hi = m.flatten(1).min(1)[0].view(-1, 1, 1), m.flatten(1).max(1)[0].view(-1, 1, 1)
    m = (m - lo) / (hi - lo + 1e-8)
    base = t(x).item()
    scores = []
    for i in range(0, len(m), bs):
        scores.append(t(x * m[i:i + bs, None]) - base)
    w = torch.cat(scores).softmax(0)
    return up(F.relu((w.view(-1, 1, 1) * a).sum(0, keepdim=True)), x.shape[-2:])[0]


def intgrad(t, x, steps=32):
    base = torch.zeros_like(x)
    total = torch.zeros_like(x)
    for k in range(1, steps + 1):
        xi = (base + k / steps * (x - base)).requires_grad_(True)
        total += torch.autograd.grad(t(xi).sum(), xi)[0]
    attr = ((x - base) * total / steps).sum(1).abs()[0]
    return F.avg_pool2d(attr[None, None], 9, 1, 4)[0, 0]          # light smoothing (pixel maps are speckled)


@torch.no_grad()
def occlusion(t, x, blur, patch=32, stride=16, bs=64):
    s = x.shape[-1]
    base = t(x).item()
    pos = [(i, j) for i in range(0, s - patch + 1, stride) for j in range(0, s - patch + 1, stride)]
    heat, cnt = torch.zeros(s, s, device=x.device), torch.zeros(s, s, device=x.device)
    for k in range(0, len(pos), bs):
        xs = x.repeat(len(pos[k:k + bs]), 1, 1, 1)
        for n, (i, j) in enumerate(pos[k:k + bs]):
            xs[n, :, i:i + patch, j:j + patch] = blur[0, :, i:i + patch, j:j + patch]
        drop = base - t(xs)
        for n, (i, j) in enumerate(pos[k:k + bs]):
            heat[i:i + patch, j:j + patch] += drop[n]
            cnt[i:i + patch, j:j + patch] += 1
    return F.relu(heat / cnt.clamp_min(1))


def saliency(method, t, x, blur, gen):
    s = x.shape[-1]
    if method in CAM_METHODS:
        return cam_family(t, x, method)
    if method == "scorecam":
        return scorecam(t, x)
    if method == "intgrad":
        return intgrad(t, x)
    if method == "occlusion":
        return occlusion(t, x, blur)
    if method == "random":
        r = torch.rand(1, 1, s // 32, s // 32, generator=gen).to(x.device)   # smooth random, CAM-like scale
        return up(r[:, 0], (s, s))[0]
    if method == "centre":
        yy, xx = torch.meshgrid(torch.arange(s, device=x.device), torch.arange(s, device=x.device), indexing="ij")
        return torch.exp(-((yy - s / 2) ** 2 + (xx - s / 2) ** 2) / (2 * (s / 5) ** 2)).float()
    raise ValueError(method)


# ------------------------------------------------------------------ measurements
def blurred(x):
    k = 31
    g = torch.exp(-((torch.arange(k, device=x.device) - k // 2) ** 2) / (2 * 10.0 ** 2))
    g = (g / g.sum()).view(1, 1, 1, k)
    y = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), g.expand(3, 1, 1, k), groups=3)
    y = F.conv2d(F.pad(y, (0, 0, k // 2, k // 2), mode="reflect"), g.view(1, 1, k, 1).expand(3, 1, k, 1), groups=3)
    return y


@torch.no_grad()
def curves(t, x, blur, sal, retina, gen, steps=20):
    """P(referable) as pixels are removed (MoRF / LeRF: blurred fill) or inserted (into the blurred photo), 5% of
    the retina per step. Returns AUCs (mean of the curve)."""
    idx = torch.nonzero(retina.flatten()).squeeze(1)
    noise = torch.rand(len(idx), generator=gen).to(x.device) * 1e-6 * (sal.max() + 1e-12)   # random tie-break
    order = idx[torch.argsort(sal.flatten()[idx] + noise, descending=True)]
    n = len(order)
    out = {}
    for name, seq, start, fill in (("deletion", order, x, blur), ("lerf", order.flip(0), x, blur),
                                   ("insertion", order, blur, x)):
        batch = []
        for k in range(steps + 1):
            m = torch.zeros(x.shape[-2] * x.shape[-1], device=x.device)
            m[seq[: int(n * k / steps)]] = 1
            m = m.view(1, 1, *x.shape[-2:])
            batch.append(start * (1 - m) + fill * m)
        p = torch.sigmoid(t(torch.cat(batch)))
        out[name] = float(p.mean())
    out["lerf_minus_morf"] = out["lerf"] - out["deletion"]
    out["p0"] = float(torch.sigmoid(t(x)).item())
    return out


def localisation(sal, masks, retina):
    c = sal * retina
    tot = c.sum() + 1e-12
    lesion = torch.zeros_like(retina)
    for code in LESIONS:
        if code in masks:
            lesion |= masks[code]
    inside = retina
    res = {"lesion_area_share": float(lesion[inside].float().mean())}
    res["energy_in_lesions"] = float((c * lesion).sum() / tot)
    res["enrichment"] = res["energy_in_lesions"] / max(res["lesion_area_share"], 1e-9)
    dil = F.max_pool2d(lesion[None, None].float(), 31, 1, 15)[0, 0] > 0
    iy, ix = np.unravel_index(int(torch.argmax(c)), c.shape)
    res["pointing_hit"] = bool(dil[iy, ix])
    res["pixel_auroc"] = metrics.roc_auc(c[inside].flatten().cpu().numpy(), lesion[inside].flatten().cpu().numpy())
    res["energy_on_optic_disc"] = float((c * masks["OD"]).sum() / tot) if "OD" in masks else None
    thr = torch.quantile(c[inside].float(), 0.80)
    top = (c >= thr) & inside
    for code in LESIONS:                                            # lesion components touched by the top 20%
        if code in masks and masks[code].any():
            from scipy import ndimage
            lab, k = ndimage.label(masks[code].cpu().numpy())
            hit = np.unique(lab[top.cpu().numpy() & (lab > 0)])
            res[f"recall_top20_{code}"] = float(len(hit[hit > 0]) / k) if k else None
    return res


def spearman(a, b, grid=24):
    a = F.adaptive_avg_pool2d(a[None, None], grid).flatten().cpu().numpy()
    b = F.adaptive_avg_pool2d(b[None, None], grid).flatten().cpu().numpy()
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def jpeg(x, q=50):
    import io
    im = Image.fromarray((x[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q)
    y = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"), dtype=np.float32) / 255
    return torch.from_numpy(y.transpose(2, 0, 1))[None].to(x.device)


def cascade(net):
    """Adebayo cascading randomisation, top-down: yields (layer name, model with that block and all above it
    re-initialised)."""
    m = copy.deepcopy(net)
    blocks = [("classifier", m.classifier)] + [(f"features.{i}", m.features[i]) for i in
                                                range(len(m.features) - 1, -1, -1)]
    g = torch.Generator().manual_seed(0)
    for name, blk in blocks:
        with torch.no_grad():
            for p in blk.parameters():
                p.copy_(torch.randn(p.shape, generator=g).to(p.device) * (p.std() if p.numel() > 1 and p.std() > 0 else 0.02))
        yield name, m


def ci(vals, n=1000, seed=0):
    v = np.array([x for x in vals if x is not None and not np.isnan(x)], float)
    if len(v) < 2:
        return None
    rng = np.random.default_rng(seed)
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return {"mean": float(v.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "n": int(len(v))}


def paired(a, b, n=1000, seed=0):
    a, b = np.array(a, float), np.array(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    d = a[ok] - b[ok]
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return {"diff": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="/kaggle/input")
    ap.add_argument("--out", default="/kaggle/working/xai")
    ap.add_argument("--run", required=True, help="substring of the run folder path holding model_fp32.pt + metrics.json")
    ap.add_argument("--mbrset", type=int, default=150, help="mBRSET test photos graded referable")
    ap.add_argument("--sanity", type=int, default=30, help="photos for the cascading randomisation test")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inp = Path(a.input)
    roots = unzip_inputs(inp)
    run = [p.parent for r in roots for p in r.rglob("model_fp32.pt") if a.run in str(p.parent)]
    assert len(run) == 1, run
    run = run[0]
    m = json.loads((run / "metrics.json").read_text())
    size, loss = m["args"]["size"], m["loss"]
    beta = m["fda_infer_beta"]
    ref = torch.from_numpy(np.load(run / "fda_reference.npy")).to(device)
    net, _ = models.build(loss, pretrained=False)
    net.load_state_dict(torch.load(run / "model_fp32.pt", map_location="cpu")["state_dict"])
    net = net.to(device).eval()
    with torch.no_grad():
        net8 = quant.weight_quantised_copy(net).eval()
    t, t8 = Target(net, loss).eval(), Target(net8, loss).eval()

    def load(path):
        x = torch.from_numpy(np.asarray(Image.open(path).convert("RGB"), dtype=np.float32).transpose(2, 0, 1) / 255)
        x = F.interpolate(x[None].to(device), size=(size, size), mode="bilinear", align_corners=False)
        return fda.to_reference(x, ref, beta).clamp(0, 1)

    items = []    # (source, id, x, masks)
    seg_man = [p for r in roots for p in r.rglob("idrid_seg_manifest.csv")]
    if seg_man:
        root = seg_man[0].parent
        rows = list(csv.DictReader(open(seg_man[0])))[: a.limit or None]
        for r in rows:
            x = load(root / r["path"])
            masks = {}
            for code in LESIONS + ("OD",):
                if r.get(code):
                    mk = torch.from_numpy(np.asarray(Image.open(root / r[code]).convert("L")) > 0).to(device)
                    masks[code] = F.interpolate(mk[None, None].float(), size=(size, size), mode="nearest")[0, 0].bool()
            seen = r["nearest_grading_split"] == "train" and int(r["nearest_distance"]) <= 24
            items.append(("idrid_seg", r["id"], x, masks, seen))
    mb = [p for r in roots for p in r.rglob("mbrset_manifest.csv")]
    if mb:
        rows = [r for r in read_manifest(mb[0]) if r["split"] == "test" and r["grade"] >= 2]
        rng = np.random.default_rng(0)
        rows = [rows[i] for i in sorted(rng.choice(len(rows), min(a.limit or a.mbrset, len(rows)), replace=False))]
        for r in rows:
            items.append(("mbrset_test_referable", r["id"], load(Path(r["path"]) if Path(r["path"]).is_absolute()
                                                                 else mb[0].parent / r["path"]), {}, False))
    print(f"[xai] run {run}, size {size}, beta {beta}; {len(items)} photos on {device}", flush=True)

    gen = torch.Generator().manual_seed(0)
    per = []      # one dict per (photo, method)
    examples = {}
    for k, (src, iid, x, masks, seen) in enumerate(items):
        retina = x[0].amax(0) > 10 / 255
        blur = blurred(x) * retina
        maps = {}
        for meth in ALL_METHODS:
            maps[meth] = saliency(meth, t, x, blur, gen).detach().float() * retina
        if masks:
            lesion = torch.zeros_like(retina)
            for code in LESIONS:
                if code in masks:
                    lesion |= masks[code]
            maps["oracle_lesion_mask"] = F.avg_pool2d(lesion[None, None].float(), 15, 1, 7)[0, 0] * retina
        cam8 = cam_family(t8, x, "gradcampp") * retina
        flipped = cam_family(t, x.flip(3), "gradcampp").flip(1) * retina
        jp = cam_family(t, jpeg(x), "gradcampp") * retina
        for meth, sal in maps.items():
            row = {"source": src, "id": iid, "method": meth, "seen_in_training": seen, **curves(t, x, blur, sal, retina, gen)}
            if masks:
                row.update(localisation(sal, masks, retina))
            per.append(row)
        per.append({"source": src, "id": iid, "method": "_regime", "seen_in_training": seen, **regime(t, x),
                    "rho_gradcam_hirescam": spearman(maps["gradcam"], maps["hirescam"]),
                    "rho_gradcampos_layercam": spearman(maps["gradcam_pos"], maps["layercam"]),
                    "rho_gradcampp_gradcampos": spearman(maps["gradcampp"], maps["gradcam_pos"]),
                    "rho_gradcampp_gradcam": spearman(maps["gradcampp"], maps["gradcam"])})
        per.append({"source": src, "id": iid, "method": "_stability_gradcampp", "seen_in_training": seen,
                    "int8_vs_fp32": spearman(cam8, maps["gradcampp"]), "flip_equivariance": spearman(flipped, maps["gradcampp"]),
                    "jpeg50": spearman(jp, maps["gradcampp"])})
        if len(examples) < 8 and (src == "idrid_seg" or len(examples) >= 4):
            examples[f"{iid}__image"] = (x[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            for meth in ("gradcampp", "gradcam", "hirescam", "scorecam", "occlusion", "intgrad"):
                examples[f"{iid}__{meth}"] = maps[meth].cpu().numpy().astype(np.float16)
        if (k + 1) % 20 == 0:
            print(f"[xai] {k + 1}/{len(items)}", flush=True)

    # C. cascading randomisation (sanity), on the first `sanity` photos of each source
    sanity = {}
    sub = [it for src in ("idrid_seg", "mbrset_test_referable") for it in [i for i in items if i[0] == src][: a.sanity]]
    base_maps = {(it[1], meth): saliency(meth, t, it[2], blurred(it[2]), torch.Generator().manual_seed(0)).detach()
                 for it in sub for meth in ("gradcampp", "gradcam", "hirescam", "scorecam", "intgrad", "occlusion")}
    for layer, rnd in cascade(net):
        tr = Target(rnd.eval(), loss).eval()
        for meth in ("gradcampp", "gradcam", "hirescam", "scorecam", "intgrad", "occlusion"):
            vals = [spearman(saliency(meth, tr, it[2], blurred(it[2]), torch.Generator().manual_seed(0)).detach(),
                             base_maps[(it[1], meth)]) for it in sub]
            sanity.setdefault(meth, {})[layer] = ci(vals)
        print(f"[sanity] {layer}", {mm: round(sanity[mm][layer]["mean"], 3) for mm in sanity}, flush=True)

    # summaries
    report = {"run": str(run), "size": size, "fda_beta": beta, "n_photos": {s: sum(1 for i in items if i[0] == s)
                                                                           for s in ("idrid_seg", "mbrset_test_referable")}}
    keys_faith = ("deletion", "insertion", "lerf", "lerf_minus_morf")
    keys_loc = ("pointing_hit", "energy_in_lesions", "enrichment", "pixel_auroc", "energy_on_optic_disc") + \
        tuple(f"recall_top20_{c}" for c in LESIONS)
    for src in ("idrid_seg", "mbrset_test_referable", "idrid_seg_unseen"):
        sel = [r for r in per if (r["source"] == src or (src == "idrid_seg_unseen" and r["source"] == "idrid_seg"
                                                          and not r["seen_in_training"]))]
        meths = sorted({r["method"] for r in sel if not r["method"].startswith("_")})
        block = {}
        for meth in meths:
            rs = [r for r in sel if r["method"] == meth]
            block[meth] = {k: ci([float(r[k]) if r.get(k) is not None else np.nan for r in rs])
                           for k in keys_faith + keys_loc if any(k in r for r in rs)}
        ref_rows = {r["id"]: r for r in sel if r["method"] == "gradcampp"}
        block["_paired_vs_gradcampp"] = {}
        for meth in meths:
            if meth == "gradcampp":
                continue
            rs = [r for r in sel if r["method"] == meth]
            block["_paired_vs_gradcampp"][meth] = {
                k: paired([float(r[k]) if r.get(k) is not None else np.nan for r in rs],
                          [float(ref_rows[r["id"]][k]) if ref_rows[r["id"]].get(k) is not None else np.nan for r in rs])
                for k in ("deletion", "insertion", "lerf_minus_morf", "pixel_auroc", "enrichment") if any(k in r for r in rs)}
        stab = [r for r in sel if r["method"] == "_stability_gradcampp"]
        block["_stability_gradcampp"] = {k: ci([r[k] for r in stab]) for k in ("int8_vs_fp32", "flip_equivariance", "jpeg50")} \
            if stab else None
        reg = [r for r in sel if r["method"] == "_regime"]
        block["_gap_analysis"] = {k: ci([r[k] for r in reg]) for k in reg[0] if k not in
                                  ("source", "id", "method", "seen_in_training")} if reg else None
        report[src] = block
    report["sanity_cascading_randomisation_spearman"] = sanity
    (out / "xai.json").write_text(json.dumps(report, indent=1, default=float))
    with open(out / "per_photo.csv", "w", newline="") as f:
        keys = sorted({k for r in per for k in r})
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(per)
    np.savez_compressed(out / "examples.npz", **examples)
    for src in ("idrid_seg", "mbrset_test_referable"):
        if src in report:
            print(src, {mm: (round(v["deletion"]["mean"], 3), round(v["insertion"]["mean"], 3),
                             round(v.get("pixel_auroc", {}) and v["pixel_auroc"]["mean"] or float("nan"), 3))
                        for mm, v in report[src].items() if not mm.startswith("_")}, flush=True)


if __name__ == "__main__":
    main()
