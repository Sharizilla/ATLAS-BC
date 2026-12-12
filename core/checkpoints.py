"""Checkpoint serialization and Hugging Face Hub loading for ATLAS-BC."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

from .atlas_transport import HierarchicalNonRigidAtlas
from .encoders import load_local_vl_backbone
from .paths import resolve_model_path
from .tta_engine import DualStateAdapterController


def _find_ln_param_names(model: nn.Module) -> Dict[str, nn.Parameter]:
    vision_root = getattr(model, "vision_model", model)
    prefix = "vision_model." if hasattr(model, "vision_model") and model.vision_model is not model else ""
    out: Dict[str, nn.Parameter] = {}
    for mod_name, mod in vision_root.named_modules():
        if isinstance(mod, nn.LayerNorm):
            for p_name, param in mod.named_parameters(recurse=False):
                full_key = f"{prefix}{mod_name}.{p_name}" if mod_name else f"{prefix}{p_name}"
                out[full_key] = param
    return out


@torch.no_grad()
def extract_adapter_state_dict(
    model: nn.Module,
    controller: DualStateAdapterController,
) -> Dict[str, torch.Tensor]:
    """Extract adapted LoRA or LayerNorm parameters as contiguous CPU fp32 tensors."""
    if getattr(controller, "_is_frozen", False):
        controller.set_adapted()

    state: Dict[str, torch.Tensor] = {}
    if controller.param_mode == "lora":
        for name, param in model.named_parameters():
            if name.endswith(".lora_a") or name.endswith(".lora_b"):
                state[name] = param.detach().to(device="cpu", dtype=torch.float32).contiguous().clone()
    elif controller.param_mode == "ln":
        ln_map = _find_ln_param_names(model)
        for name, param in ln_map.items():
            state[name] = param.detach().to(device="cpu", dtype=torch.float32).contiguous().clone()
    else:
        raise ValueError(f"Unsupported param_mode: {controller.param_mode}")

    if not state:
        raise RuntimeError(f"No adapter parameters found for param_mode={controller.param_mode!r}.")
    return state


@torch.no_grad()
def apply_adapter_state_dict(
    model: nn.Module,
    controller: DualStateAdapterController,
    state: Dict[str, torch.Tensor],
) -> None:
    """Load saved LoRA or LayerNorm tensors into an initialized model + controller."""
    if controller.param_mode == "lora":
        target_map = {
            name: param
            for name, param in model.named_parameters()
            if name.endswith(".lora_a") or name.endswith(".lora_b")
        }
    elif controller.param_mode == "ln":
        target_map = _find_ln_param_names(model)
    else:
        raise ValueError(f"Unsupported param_mode: {controller.param_mode}")

    missing = sorted(set(target_map.keys()) - set(state.keys()))
    unexpected = sorted(set(state.keys()) - set(target_map.keys()))
    if missing or unexpected:
        raise RuntimeError(f"Adapter state_dict mismatch: missing={missing}, unexpected={unexpected}")

    for name, param in target_map.items():
        src = state[name]
        if tuple(src.shape) != tuple(param.shape):
            raise ValueError(
                f"Adapter tensor shape mismatch for {name!r}: got {tuple(src.shape)}, expected {tuple(param.shape)}"
            )
        if not bool(torch.isfinite(src).all().item()):
            raise ValueError(f"Non-finite values in adapter tensor {name!r}")

    for name, param in target_map.items():
        param.data.copy_(state[name].to(device=param.device, dtype=param.dtype))

    if controller.param_mode == "ln":
        controller._ln_live_backup = [p.detach().clone() for p in controller._ln_params]
        controller._is_frozen = False
    else:
        controller.set_adapted()


def save_atlas_checkpoint(
    save_dir: Union[str, Path],
    model: nn.Module,
    controller: DualStateAdapterController,
    atlas: HierarchicalNonRigidAtlas,
    metadata: Dict[str, Any],
    eval_metrics: Dict[str, Any],
) -> None:
    """Save adapter weights, ATLAS-BC transport matrices, config, and metrics."""
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    adapter_state = extract_adapter_state_dict(model, controller)
    atlas_state = atlas.tensor_state_dict()

    safetensors_save_file(adapter_state, str(out_dir / "adapter.safetensors"))
    safetensors_save_file(atlas_state, str(out_dir / "atlas_transport.safetensors"))

    cfg = {
        "atlas_bc_version": "1.0.0",
        **metadata,
        "atlas_config": atlas.config_dict(),
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (out_dir / "eval_metrics.json").write_text(json.dumps(eval_metrics, indent=2) + "\n", encoding="utf-8")


def load_atlas_checkpoint(
    ckpt_dir: Union[str, Path],
    model_dir: Optional[str] = None,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[nn.Module, Any, DualStateAdapterController, HierarchicalNonRigidAtlas, Dict[str, Any]]:
    """Load an exported ATLAS-BC checkpoint directory and restore live encoder + transport."""
    cdir = Path(ckpt_dir)
    cfg = json.loads((cdir / "config.json").read_text(encoding="utf-8"))

    param_mode = cfg["param_mode"]
    backbone_ref = model_dir or resolve_model_path(cfg.get("backbone_key") or cfg["base_model_id"])
    inject_lora = param_mode == "lora"

    model, processor, lora_modules = load_local_vl_backbone(
        backbone_ref,
        device=device,
        dtype=dtype,
        inject_lora=inject_lora,
        rank=int(cfg.get("lora_rank", 8)),
        alpha=float(cfg.get("lora_alpha", 16.0)),
        last_n_layers=int(cfg.get("lora_last_n_layers", 6)),
    )
    controller = DualStateAdapterController(model, param_mode=param_mode, lora_modules=lora_modules)

    adapter_state = safetensors_load_file(str(cdir / "adapter.safetensors"), device="cpu")
    apply_adapter_state_dict(model, controller, adapter_state)

    atlas_state = safetensors_load_file(str(cdir / "atlas_transport.safetensors"), device="cpu")
    atlas = HierarchicalNonRigidAtlas.from_config_and_state(
        cfg["atlas_config"],
        atlas_state,
        device=device,
    )
    return model, processor, controller, atlas, cfg


def load_atlas_from_hub(
    checkpoint_name: str,
    repo_id: str = "Sanicee/ATLAS-BC",
    model_dir: Optional[str] = None,
    cache_dir: Optional[str] = None,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    token: Optional[Union[str, bool]] = None,
) -> Tuple[nn.Module, Any, DualStateAdapterController, HierarchicalNonRigidAtlas, Dict[str, Any]]:
    """Download a single named ATLAS-BC checkpoint from Hugging Face Hub and load it."""
    import os
    import sys

    env_disable = os.environ.get("NO_TQDM", "").strip().lower() in {"1", "true", "yes"}
    if not sys.stderr.isatty() or env_disable:
        from .progress import silence_external_progress

        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        silence_external_progress(True)

    from huggingface_hub import snapshot_download

    snap_root = Path(
        snapshot_download(
            repo_id=repo_id,
            allow_patterns=[f"{checkpoint_name}/*"],
            cache_dir=cache_dir,
            token=token,
        )
    )
    ckpt_dir = snap_root / checkpoint_name
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint folder {checkpoint_name!r} not found in {snap_root}")
    return load_atlas_checkpoint(ckpt_dir, model_dir=model_dir, device=device, dtype=dtype)
