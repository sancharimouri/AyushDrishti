"""Grad-CAM++ of the referable-DR log-odds by autograd: the reference for the closed-form map the app runs."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .data import normalise


def referable_logodds(loss, logits):
    logits = logits.float()
    if loss == "coral":
        return logits[:, 1]
    return torch.logsumexp(logits[:, 2:], 1) - torch.logsumexp(logits[:, :2], 1)


def target_layer(model):
    """Output of the last feature block: FP32 -> features[-1]; FX/QAT graph -> its last features.* leaf."""
    if hasattr(model, "features") and isinstance(model.features, torch.nn.Sequential):
        return model.features[-1]
    import re
    leaves = [(tuple(int(t) for t in re.findall(r"\d+", n)), m) for n, m in model.named_modules()
              if re.fullmatch(r"features\.\d+\.\d+", n) and not list(m.children())]
    return max(leaves, key=lambda t: t[0])[1]   # graph order, not registration order


def gradcampp(model, loss, x):
    store = {}
    layer = target_layer(model)
    h = layer.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    x = x.clone().requires_grad_(True)
    score = referable_logodds(loss, model(normalise(x))).sum()
    h.remove()
    a = store["a"]
    g = torch.autograd.grad(score, a)[0]
    g2, g3 = g ** 2, g ** 3
    denom = 2 * g2 + (a * g3).sum((2, 3), keepdim=True)
    alpha = g2 / torch.where(denom != 0, denom, torch.ones_like(denom))
    w = (alpha * F.relu(g)).sum((2, 3), keepdim=True)
    cam = F.relu((w * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
    return cam.squeeze(1).detach()
