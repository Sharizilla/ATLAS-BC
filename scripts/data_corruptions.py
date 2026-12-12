"""Verify or fetch lightweight general retrieval probe datasets.

Writes under ``$ATLAS_DATA_ROOT`` (default: ``./data/retrieval``). Includes deterministic
visual corruption transforms aligned with cross-modal retrieval TTA protocols (TCR / REST).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.paths import get_data_root


SUPPORTED_DATASETS: Dict[str, str] = {
    "cub200": "Caltech-UCSD Birds 200-2011 (~1.1 GB, 200 fine-grained classes, 11,788 images)",
    "flickr30k": "Flickr30K image-text test split (~4.4 GB, 1,000 test images / 5,000 captions, TCR/REST protocol)",
    "domainnet": "DomainNet multi-style stream (Real -> Clipart -> Painting -> Sketch, non-rigid shift stress test)",
}


def apply_visual_corruption(img: Image.Image, corruption: str, severity: int = 3, seed: int = 0) -> Image.Image:
    """Deterministic PIL/NumPy image corruptions (no extra imagecorruptions dependency)."""
    if corruption == "clean":
        return img
    rng = np.random.default_rng(seed)
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0

    if corruption == "gaussian_noise":
        std = [0.04, 0.08, 0.12, 0.18, 0.25][severity - 1]
        arr = np.clip(arr + rng.normal(0.0, std, size=arr.shape), 0.0, 1.0)
        return Image.fromarray((arr * 255.0).astype(np.uint8))
    if corruption == "gaussian_blur":
        radius = [0.8, 1.4, 2.2, 3.2, 4.5][severity - 1]
        return img.convert("RGB").filter(ImageFilter.GaussianBlur(radius=radius))
    if corruption == "contrast":
        factor = [0.6, 0.45, 0.32, 0.22, 0.14][severity - 1]
        return ImageEnhance.Contrast(img.convert("RGB")).enhance(factor)
    if corruption == "brightness":
        factor = [1.25, 1.45, 1.70, 2.0, 2.35][severity - 1]
        return ImageEnhance.Brightness(img.convert("RGB")).enhance(factor)
    if corruption == "pixelate":
        scale = [0.75, 0.6, 0.45, 0.32, 0.22][severity - 1]
        w, h = img.size
        small = img.convert("RGB").resize((max(8, int(w * scale)), max(8, int(h * scale))), Image.Resampling.BILINEAR)
        return small.resize((w, h), Image.Resampling.NEAREST)
    raise ValueError(f"Unsupported corruption: {corruption}")


def verify_dataset(data_root: Path, name: str) -> bool:
    target = data_root / name
    exists = target.exists() and any(target.iterdir())
    status = "READY" if exists else "MISSING"
    print(f"[{status}] {name:10s} -> {target} | {SUPPORTED_DATASETS[name]}")
    return exists


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify general retrieval probe datasets.")
    parser.add_argument("--data_root", type=str, default=str(get_data_root()))
    parser.add_argument("--dataset", type=str, default="all", choices=["all", *SUPPORTED_DATASETS.keys()])
    parser.add_argument("--verify", action="store_true", help="Only verify local dataset availability.")
    args = parser.parse_args()

    data_root = get_data_root(args.data_root)
    names = list(SUPPORTED_DATASETS.keys()) if args.dataset == "all" else [args.dataset]
    ready_count = sum(verify_dataset(data_root, n) for n in names)
    print(f"Summary: {ready_count}/{len(names)} probe datasets ready under {data_root}")


if __name__ == "__main__":
    main()
