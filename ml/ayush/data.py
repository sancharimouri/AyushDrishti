"""Fundus image preprocessing and datasets.

Every image goes through the same geometry: crop to the illuminated retina, pad to a square
(never stretch), resize. The prep job writes these once at CACHE_SIZE; training and evaluation
read the cached copies, and the phone app must apply `preprocess` identically.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

CACHE_SIZE = 512
GRADES = ["No_DR", "Mild", "Moderate", "Severe", "Proliferative"]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
RETINA_THRESHOLD = 10          # 8-bit luminance; pixels above it count as retina


def retina_box(image: Image.Image, threshold: int = RETINA_THRESHOLD, min_area_fraction: float = 0.10):
    """Bounding box of the illuminated retina, or None if implausibly small.

    Conservative on purpose: a crop
    that silently ate the retina would be worse than no crop.
    """
    array = np.asarray(image.convert("L"))
    mask = array > threshold
    if not mask.any():
        return None
    rows, cols = np.where(mask.any(axis=1))[0], np.where(mask.any(axis=0))[0]
    top, bottom, left, right = int(rows[0]), int(rows[-1]), int(cols[0]), int(cols[-1])
    if (bottom - top + 1) * (right - left + 1) < min_area_fraction * array.size:
        return None
    return left, top, right + 1, bottom + 1


def pad_square(image: Image.Image, fill=0) -> Image.Image:
    w, h = image.size
    side = max(w, h)
    canvas = Image.new(image.mode, (side, side), fill)
    canvas.paste(image, ((side - w) // 2, (side - h) // 2))
    return canvas


def preprocess(image: Image.Image, size: int = CACHE_SIZE, box=None, resample=Image.LANCZOS) -> Image.Image:
    """Retina crop -> pad to square -> resize. Pass `box` to apply an image's crop to its masks."""
    image = image.convert("RGB") if resample != Image.NEAREST else image
    if box is None and resample != Image.NEAREST:
        box = retina_box(image)
    if box is not None:
        image = image.crop(box)
    return pad_square(image).resize((size, size), resample)


def quality_stats(image: Image.Image) -> tuple[float, float]:
    """(mean retina brightness 0-255, Laplacian variance inside the retina) on the cached image.

    The cheap first stage of the quality check (no learned model); numpy only so the phone
    port is a few lines.
    """
    g = np.asarray(image.convert("L"), dtype=np.float32)
    mask = g > RETINA_THRESHOLD
    if mask.sum() < 100:
        return 0.0, 0.0
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    inner = mask[1:-1, 1:-1] & mask[:-2, 1:-1] & mask[2:, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:]
    return float(g[mask].mean()), float(lap[inner].var())


def dhash(image: Image.Image, size: int = 16) -> int:
    """size*size-bit difference hash: stable under resizing and re-encoding."""
    small = np.asarray(image.convert("L").resize((size + 1, size), Image.LANCZOS), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)


def read_manifest(path: str | Path) -> list[dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["grade"] = int(r["grade"])
    return rows


def unzip_inputs(root: Path) -> list[Path]:
    """Datasets uploaded as zips may arrive unextracted: unpack each once into /tmp/extra."""
    import zipfile
    extra = Path("/tmp/extra")
    for z in sorted(root.rglob("*.zip")):
        dest = extra / z.stem
        if not dest.exists():
            zipfile.ZipFile(z).extractall(dest)
    return [root, extra]


class PhoneLook:
    """Make a desktop fundus photo look as if a phone took it ("phone-look" augmentation).

    Degradations follow the fundus imaging degradation model of Shen et al. (IEEE TMI 2021, "Modeling and
    enhancing low-quality retinal fundus images": uneven illumination, blur, halo/spot artifacts), as used for
    domain generalisation in GDRNet (Che et al., MICCAI 2023), plus the phone sensor/pipeline steps those omit:
    vignetting, sensor noise, JPEG compression. All mild on purpose: strong blur erases microaneurysms
    (grade-1 evidence), so each step is drawn independently with probability 0.5 and kept small.
    FDA already changes colour style; this changes sharpness, light and noise, which FDA cannot.
    """

    def __init__(self, p: float = 0.5):
        self.p, self._rng, self._seed = p, None, None

    def __call__(self, image: Image.Image) -> Image.Image:
        seed = torch.initial_seed()   # differs per DataLoader worker (a forked numpy RNG would repeat)
        if self._seed != seed:
            self._rng, self._seed = np.random.default_rng(seed % 2 ** 63), seed
        rng = self._rng
        if rng.random() >= self.p:
            return image
        from PIL import ImageFilter
        import io
        x = np.asarray(image, dtype=np.float32) / 255.0
        h, w = x.shape[:2]
        mask = (x.max(axis=2) > RETINA_THRESHOLD / 255.0)[..., None]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cy, cx, rad = h / 2, w / 2, max(h, w) / 2
        r2 = ((yy - cy) ** 2 + (xx - cx) ** 2) / rad ** 2
        if rng.random() < 0.5:   # uneven illumination: one broad bright/dark lobe (light transmission disturbance)
            ly, lx = rng.uniform(0.2, 0.8) * h, rng.uniform(0.2, 0.8) * w
            lobe = np.exp(-((yy - ly) ** 2 + (xx - lx) ** 2) / (2 * (rng.uniform(0.3, 0.6) * rad) ** 2))
            x = x * (1 + rng.uniform(-0.25, 0.25) * lobe)[..., None]
        if rng.random() < 0.5:   # vignetting: small phone optics darken the rim
            x = x * (1 - rng.uniform(0.1, 0.35) * np.clip(r2, 0, 1))[..., None]
        if rng.random() < 0.3:   # glare / halo spot (reflection from cornea or lens)
            gy, gx = rng.uniform(0.25, 0.75) * h, rng.uniform(0.25, 0.75) * w
            spot = np.exp(-((yy - gy) ** 2 + (xx - gx) ** 2) / (2 * (rng.uniform(0.05, 0.15) * rad) ** 2))
            x = x + rng.uniform(0.05, 0.2) * spot[..., None]
        if rng.random() < 0.5:   # sensor noise (signal-dependent + read noise)
            s = rng.uniform(0.005, 0.02)
            x = x + rng.normal(0, 1, x.shape).astype(np.float32) * (s * np.sqrt(np.clip(x, 0, 1)) + s / 2)
        x = (np.clip(x, 0, 1) * mask * 255).round().astype(np.uint8)
        out = Image.fromarray(x)
        if rng.random() < 0.5:   # mild defocus / motion-free blur (0.3-1.0 px at the 512 cache scale)
            out = out.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
        if rng.random() < 0.5:   # phone JPEG pipeline
            buf = io.BytesIO()
            out.save(buf, "JPEG", quality=int(rng.integers(40, 86)))
            out = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
        return out


class FundusDataset(Dataset):
    """Cached images as float tensors in [0, 1] (normalisation happens on the GPU, after FDA).

    `phone_look`: optional PhoneLook applied (before `transform`) to rows whose domain is in `phone_domains`.
    """

    def __init__(self, rows: list[dict], root: str | Path, domains: list[str], transform=None,
                 phone_look=None, phone_domains=()):
        self.rows, self.root, self.transform = rows, Path(root), transform
        self.domain_index = {d: i for i, d in enumerate(domains)}
        self.phone_look, self.phone_domains = phone_look, set(phone_domains)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        image = Image.open(self.root / r["path"]).convert("RGB")
        if self.phone_look is not None and r["domain"] in self.phone_domains:
            image = self.phone_look(image)
        x = self.transform(image) if self.transform else torch.from_numpy(
            np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0)
        return x, r["grade"], self.domain_index[r["domain"]], i


def train_transform(size: int):
    from torchvision import transforms as T
    return T.Compose([
        T.RandomRotation(180, interpolation=T.InterpolationMode.BILINEAR, fill=0),
        T.RandomHorizontalFlip(),
        T.RandomResizedCrop(size, scale=(0.85, 1.0), ratio=(0.95, 1.05), antialias=True),
        # mild only: colour/contrast style is FDA's job, and strong jitter changes what "dark" means
        T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05),
        T.ToTensor(),
    ])


def eval_transform(size: int):
    from torchvision import transforms as T
    if size == CACHE_SIZE:
        return T.ToTensor()
    return T.Compose([T.Resize((size, size), antialias=True), T.ToTensor()])


def normalise(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std
