"""Offline-ready vision-language and vision encoders with dual-state LoRA switching.

Supports shared-backbone paired feature extraction (z_0, z_t) by toggling
alpha_LoRA in {0.0, 1.0} while keeping normalization statistics frozen
in eval mode.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DualStateLoRALinear(nn.Module):
    """Wraps nn.Linear with a switchable low-rank residual branch.

    When `lora_scale == 0.0`, reproduces the frozen base projection identically
    without duplicating base weights.
    """

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)

        self.rank = rank
        self.scaling = alpha / max(rank, 1)
        self.lora_scale = 1.0

        dev = base.weight.device
        dtype = base.weight.dtype
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, device=dev, dtype=dtype))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.lora_scale == 0.0:
            return out
        delta = F.linear(F.linear(x, self.lora_a), self.lora_b)
        return out + (self.lora_scale * self.scaling) * delta


def inject_dual_state_lora(
    model: nn.Module,
    target_substrings: Tuple[str, ...] = ("q_proj", "v_proj", "out_proj", "o_proj"),
    last_n_layers: int = 6,
    rank: int = 8,
    alpha: float = 16.0,
) -> List[DualStateLoRALinear]:
    """Freeze entire model and inject DualStateLoRALinear into late attention layers."""
    for p in model.parameters():
        p.requires_grad_(False)

    # Identify transformer block index across CLIP/SigLIP ('layers'), DINOv2 ('layer'), timm ('blocks')
    layer_indices = set()
    for name, _ in model.named_modules():
        parts = name.split(".")
        for i, part in enumerate(parts):
            if part in ("layers", "layer", "blocks") and i + 1 < len(parts) and parts[i + 1].isdigit():
                layer_indices.add(int(parts[i + 1]))

    allowed_layers = None
    if layer_indices:
        max_layer = max(layer_indices)
        allowed_layers = set(range(max(0, max_layer - last_n_layers + 1), max_layer + 1))

    injected: List[DualStateLoRALinear] = []
    for full_name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        # Skip torch.nn.MultiheadAttention internal out_proj (e.g. SigLIP head.attention.out_proj)
        if "head.attention" in full_name:
            continue
        if not any(full_name.endswith(s) for s in target_substrings):
            continue
        if allowed_layers is not None:
            parts = full_name.split(".")
            layer_id: Optional[int] = None
            for i, part in enumerate(parts):
                if part in ("layers", "layer", "blocks") and i + 1 < len(parts) and parts[i + 1].isdigit():
                    layer_id = int(parts[i + 1])
                    break
            if layer_id is not None and layer_id not in allowed_layers:
                continue

        parent_name, _, attr = full_name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        wrapped = DualStateLoRALinear(module, rank=rank, alpha=alpha)
        setattr(parent, attr, wrapped)
        injected.append(wrapped)

    return injected


def set_lora_scale(lora_modules: Iterable[DualStateLoRALinear], scale: float) -> None:
    for m in lora_modules:
        m.lora_scale = float(scale)


def _from_pretrained_dtype_kwarg(
    dtype: torch.dtype,
    version_str: Optional[str] = None,
) -> dict[str, torch.dtype]:
    """Select `dtype` (transformers >= 4.56) or `torch_dtype` (4.45–4.55) safely."""
    if version_str is None:
        import transformers

        version_str = getattr(transformers, "__version__", "0.0")
    nums: list[int] = []
    for part in str(version_str).split("."):
        digits = ""
        for ch in part:
            if ch.isdigit():
                digits += ch
            else:
                break
        if digits:
            nums.append(int(digits))
        if len(nums) >= 2:
            break
    ver = tuple(nums[:2]) if len(nums) >= 2 else (nums[0], 0) if nums else (0, 0)
    return {"dtype": dtype} if ver >= (4, 56) else {"torch_dtype": dtype}


def load_local_vl_backbone(
    model_dir: str,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    inject_lora: bool = True,
    rank: int = 8,
    alpha: float = 16.0,
    last_n_layers: int = 6,
):
    """Load CLIP, SigLIP2, or DINOv2 from a local directory or Hugging Face Hub ID."""
    from transformers import AutoModel, AutoProcessor

    dtype_kwarg = _from_pretrained_dtype_kwarg(dtype)
    path = Path(model_dir).expanduser()
    if path.exists():
        source = str(path.resolve())
        processor = AutoProcessor.from_pretrained(source, local_files_only=True)
        model = AutoModel.from_pretrained(source, local_files_only=True, **dtype_kwarg)
    else:
        processor = AutoProcessor.from_pretrained(model_dir)
        model = AutoModel.from_pretrained(model_dir, **dtype_kwarg)
    model.to(device)
    model.eval()

    lora_modules: List[DualStateLoRALinear] = []
    if inject_lora:
        vision_root = getattr(model, "vision_model", model)
        lora_modules = inject_dual_state_lora(
            vision_root,
            last_n_layers=last_n_layers,
            rank=rank,
            alpha=alpha,
        )
    return model, processor, lora_modules
