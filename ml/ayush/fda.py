"""Fourier Domain Adaptation (Yang & Soatto, CVPR 2020) for fundus images.

Low spatial frequencies of the amplitude spectrum carry camera "style" (illumination, colour
cast, contrast); the phase carries anatomy. Swapping the central (2b x 2b) amplitude window,
b = floor(beta * min(H, W)), restyles an image while keeping lesions.

Two uses:
  * training: each image takes the low-frequency amplitude of a random image from ANOTHER
    camera domain in the same batch (style randomisation across all training cameras);
  * inference: every image takes a reference amplitude (the training mean), mapping any camera,
    including a clip-on phone lens, onto the average training style. The reference and its beta
    are chosen on validation.
"""
from __future__ import annotations

import torch

RETINA_EPS = 10 / 255


def _spectrum(x: torch.Tensor):
    f = torch.fft.fftshift(torch.fft.fft2(x.float(), dim=(-2, -1)), dim=(-2, -1))
    return f.abs(), f.angle()


def _window(h: int, w: int, beta: float):
    b = max(1, int(min(h, w) * beta))
    cy, cx = h // 2, w // 2
    return slice(cy - b, cy + b), slice(cx - b, cx + b)


def swap_low_freq(x: torch.Tensor, amp_target: torch.Tensor, beta: float) -> torch.Tensor:
    """x: [B,3,H,W] in [0,1]; amp_target: [B,3,H,W] or [3,H,W] fftshifted amplitudes."""
    if beta <= 0:
        return x
    amp, pha = _spectrum(x)
    ys, xs = _window(x.shape[-2], x.shape[-1], beta)
    amp = amp.clone()
    amp[..., ys, xs] = amp_target.expand_as(amp)[..., ys, xs].to(amp)
    out = torch.fft.ifft2(torch.fft.ifftshift(torch.polar(amp, pha), dim=(-2, -1)), dim=(-2, -1)).real
    retina = (x.amax(dim=1, keepdim=True) > RETINA_EPS).to(out.dtype)   # keep the black frame black
    return (out.clamp(0, 1) * retina).to(x.dtype)


def cross_domain_style(x: torch.Tensor, domains: torch.Tensor, p: float, beta_range=(0.005, 0.05),
                       generator: torch.Generator | None = None) -> torch.Tensor:
    """Training augmentation: with probability p, restyle each image with a batch-mate from a
    different domain. Images with no other-domain batch-mate are left as they are."""
    b = x.shape[0]
    if p <= 0 or b < 2:
        return x
    other = (domains.view(-1, 1) != domains.view(1, -1)).float()
    has_other = other.sum(1) > 0
    chosen = torch.rand(b, generator=generator, device="cpu").to(x.device) < p
    apply = has_other & chosen
    if not apply.any():
        return x
    partner = torch.multinomial(other[apply], 1, generator=None).squeeze(1)   # each row has >= 1 candidate
    lo, hi = beta_range
    beta = float(lo + (hi - lo) * torch.rand(1, generator=generator).item())
    amp_partner, _ = _spectrum(x[partner])
    out = x.clone()
    out[apply] = swap_low_freq(x[apply], amp_partner, beta)
    return out


@torch.no_grad()
def mean_amplitude(batches) -> torch.Tensor:
    """Mean fftshifted amplitude [3,H,W] over an iterable of [B,3,H,W] tensors in [0,1]."""
    total, n = None, 0
    for x in batches:
        amp, _ = _spectrum(x)
        s = amp.sum(0)
        total = s if total is None else total + s
        n += x.shape[0]
    return total / n


def to_reference(x: torch.Tensor, reference: torch.Tensor | None, beta: float) -> torch.Tensor:
    """Inference-time FDA: map any camera onto the mean training style."""
    if reference is None or beta <= 0:
        return x
    return swap_low_freq(x, reference.to(x.device), beta)


def target_style(x: torch.Tensor, styles: torch.Tensor, p: float, beta_range=(0.005, 0.05),
                 generator: torch.Generator | None = None) -> torch.Tensor:
    """Classic FDA (unsupervised adaptation): restyle source images with UNLABELLED target-camera
    images. Used for the cross-camera experiment, and the form mBRSET phone images would take."""
    if p <= 0 or styles is None or len(styles) == 0:
        return x
    apply = (torch.rand(x.shape[0], generator=generator) < p).to(x.device)
    if not apply.any():
        return x
    pick = torch.randint(len(styles), (int(apply.sum()),), generator=generator).to(styles.device)
    lo, hi = beta_range
    beta = float(lo + (hi - lo) * torch.rand(1, generator=generator).item())
    amp, _ = _spectrum(styles[pick])
    out = x.clone()
    out[apply] = swap_low_freq(x[apply], amp, beta)
    return out
