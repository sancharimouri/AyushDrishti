"""Quality gate, shared pieces: the learned stage-2 input and score, and the stage-1 rule calibration."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from .data import normalise, retina_box

GATE_SIZE = 384


def gate_input(pil: Image.Image) -> torch.Tensor:
    """[3,384,384] in [0,1]: retina crop -> bilinear resize to a square (no padding)."""
    box = retina_box(pil)
    pil = (pil.crop(box) if box else pil).resize((GATE_SIZE, GATE_SIZE), Image.BILINEAR)
    return torch.from_numpy(np.asarray(pil, dtype=np.float32).transpose(2, 0, 1) / 255)


def p_reject(session, pil: Image.Image) -> float:
    """P(photo is not gradable) from an ONNX gate whose classes are (gradable, reject)."""
    return float(session.run(None, {"image": normalise(gate_input(pil)[None]).numpy()})[0][0, 1])


def calibrate_stage1(rows):
    """Stage-1 rule on EyePACS validation photos with EyeQ labels: catch the most "Reject" photos while
    refusing <= 5% of gradable ones (grid over brightness / Laplacian-variance percentiles)."""
    val_q = [r for r in rows if r["domain"] == "eyepacs" and r["split"] == "val" and r["eyeq_quality"] != ""]
    b = np.array([float(r["brightness"]) for r in val_q])
    lv = np.array([float(r["lapvar"]) for r in val_q])
    rej = np.array([int(r["eyeq_quality"]) == 2 for r in val_q], dtype=bool)
    best = (0.0, (-np.inf, np.inf, -np.inf))   # no EyeQ-labelled validation images: stage 1 refuses nothing
    for qb_lo in (0, .5, 1, 2, 3):
        for qb_hi in (100, 99.5, 99, 98):
            for ql in (0, .5, 1, 2, 3, 4):
                if not (~rej).any():
                    continue
                t = (np.percentile(b[~rej], qb_lo), np.percentile(b[~rej], qb_hi), np.percentile(lv[~rej], ql))
                refused = (b < t[0]) | (b > t[1]) | (lv < t[2])
                if rej.any() and refused[~rej].mean() <= 0.05 and refused[rej].mean() > best[0]:
                    best = (refused[rej].mean(), t)
    return {"brightness_min": float(best[1][0]), "brightness_max": float(best[1][1]), "lapvar_min": float(best[1][2]),
            "val_reject_caught": float(best[0]), "chosen_on": f"{len(val_q)} EyePACS validation images with EyeQ labels"}
