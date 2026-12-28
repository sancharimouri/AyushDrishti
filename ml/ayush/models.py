"""MobileNetV3-Small with a cross-entropy or CORAL (ordinal) head, and grade/score helpers."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_GRADES = 5


class CoralHead(nn.Module):
    """Rank-consistent ordinal head (Cao et al. 2020): one shared weight, K-1 biases.
    logit_k models P(grade > k)."""

    def __init__(self, in_features: int, num_grades: int = NUM_GRADES):
        super().__init__()
        self.fc = nn.Linear(in_features, 1, bias=False)
        self.bias = nn.Parameter(torch.zeros(num_grades - 1))

    def forward(self, x):
        return self.fc(x) + self.bias


def build(loss: str, pretrained: bool = True) -> tuple[nn.Module, bool]:
    from torchvision import models
    try:
        net = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
    except Exception as exc:   # no internet: say so loudly, it changes every number
        print(f"[warn] ImageNet weights unavailable ({type(exc).__name__}); training from scratch")
        net, pretrained = models.mobilenet_v3_small(weights=None), False
    in_features = net.classifier[3].in_features
    net.classifier[3] = nn.Linear(in_features, NUM_GRADES) if loss == "ce" else CoralHead(in_features)
    return net, pretrained


def loss_fn(loss: str, logits: torch.Tensor, grades: torch.Tensor) -> torch.Tensor:
    if loss == "ce":
        return F.cross_entropy(logits.float(), grades)
    levels = (grades.view(-1, 1) > torch.arange(NUM_GRADES - 1, device=grades.device).view(1, -1)).float()
    return F.binary_cross_entropy_with_logits(logits.float(), levels)


def grade_probs(loss: str, logits: torch.Tensor) -> torch.Tensor:
    """[B,5] class probabilities from either head."""
    logits = logits.float()
    if loss == "ce":
        return logits.softmax(1)
    gt = logits.sigmoid()                                   # P(grade > k), k = 0..3
    upper = torch.cat([torch.ones_like(gt[:, :1]), gt], 1)
    lower = torch.cat([gt, torch.zeros_like(gt[:, :1])], 1)
    return (upper - lower).clamp_min(0)


def predict_grade(loss: str, logits: torch.Tensor) -> torch.Tensor:
    if loss == "ce":
        return logits.argmax(1)
    return (logits.float().sigmoid() > 0.5).sum(1)


def grade_from_probs(loss: str, probs: torch.Tensor) -> torch.Tensor:
    """Grade from (possibly averaged, e.g. test-time flip or multi-photo) class probabilities, using the same
    rule as predict_grade: CORAL counts P(grade > k) > 0.5, CE takes the argmax."""
    if loss == "ce":
        return probs.argmax(1)
    gt = probs.flip(1).cumsum(1).flip(1)[:, 1:]             # P(grade > k), k = 0..3
    return (gt > 0.5).sum(1)


def at_least(probs: torch.Tensor, grade: int) -> torch.Tensor:
    """P(grade >= g): g=1 any DR, g=2 referable DR (moderate or worse)."""
    return probs[:, grade:].sum(1)
