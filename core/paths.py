"""Portable path and Hugging Face Hub resolution utilities for ATLAS-BC.

Reads optional environment variables:
  - ``ATLAS_DATA_ROOT``  (default: ``<repo>/data/retrieval``)
  - ``ATLAS_MODEL_ROOT`` (default: ``<repo>/models``)
  - ``ATLAS_OUT_DIR``    (default: ``<repo>/outputs``)
"""

from __future__ import annotations

import functools
import os
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]

_FALLBACK_CONFIG: Dict[str, Any] = {
    "project": {
        "data_root": "./data/retrieval",
        "model_root": "./models",
    },
    "models": {
        "clip_b16": "openai/clip-vit-base-patch16",
        "clip_l14": "openai/clip-vit-large-patch14",
        "siglip2_b16": "google/siglip2-base-patch16-256",
        "dinov2_b14": "facebook/dinov2-base",
    },
    "transport": {
        "beta": 0.95,
        "ns_steps": 20,
        "num_charts": 8,
        "tau": 12.0,
        "global_ridge": 0.05,
        "local_ridge": 0.35,
        "rel_ridge": 0.002,
        "gamma": 0.65,
        "kappa_max": 3.0,
        "gamma_pullback": 1.0,
        "kappa_pullback": 6.0,
        "center_cone": True,
    },
}


@functools.lru_cache(maxsize=1)
def load_default_config() -> Dict[str, Any]:
    """Load configs/default.yaml with safe built-in defaults."""
    cfg = {
        "project": dict(_FALLBACK_CONFIG["project"]),
        "models": dict(_FALLBACK_CONFIG["models"]),
        "transport": dict(_FALLBACK_CONFIG["transport"]),
    }
    cfg_path = PROJECT_ROOT / "configs" / "default.yaml"
    if cfg_path.exists():
        try:
            import yaml

            parsed = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            if isinstance(parsed, dict):
                for section in ("project", "models", "transport"):
                    if isinstance(parsed.get(section), dict):
                        cfg[section].update(parsed[section])
        except Exception as exc:
            warnings.warn(
                f"Failed to parse {cfg_path}; falling back to built-in defaults ({exc})",
                RuntimeWarning,
                stacklevel=2,
            )
    return cfg


def get_default_transport_config() -> Dict[str, Any]:
    """Return a fresh copy of the default transport hyperparameters."""
    return dict(load_default_config()["transport"])


def get_model_hub_ids() -> Dict[str, Tuple[str, str]]:
    """Build (local_subdir, hf_hub_id) mapping dynamically from configs/default.yaml."""
    models_cfg = load_default_config().get("models", {})
    mapping: Dict[str, Tuple[str, str]] = {}
    for key, hub_id in models_cfg.items():
        hub_str = str(hub_id)
        local_subdir = hub_str.rsplit("/", 1)[-1]
        mapping[str(key)] = (local_subdir, hub_str)
    return mapping


MODEL_HUB_IDS: Dict[str, Tuple[str, str]] = get_model_hub_ids()


def _resolve_repo_relative(path_str: str) -> Path:
    p = Path(path_str).expanduser()
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return p.resolve()


def get_data_root(override: Optional[str] = None) -> Path:
    if override:
        return Path(override).expanduser().resolve()
    env = os.environ.get("ATLAS_DATA_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    cfg_val = load_default_config()["project"].get("data_root", "./data/retrieval")
    return _resolve_repo_relative(str(cfg_val))


def get_model_root(override: Optional[str] = None) -> Path:
    if override:
        return Path(override).expanduser().resolve()
    env = os.environ.get("ATLAS_MODEL_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    cfg_val = load_default_config()["project"].get("model_root", "./models")
    return _resolve_repo_relative(str(cfg_val))


def get_out_dir(override: Optional[str] = None) -> Path:
    if override:
        return Path(override).expanduser().resolve()
    env = os.environ.get("ATLAS_OUT_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return PROJECT_ROOT / "outputs"


def resolve_model_path(model_key_or_path: str) -> str:
    """Resolve a backbone key, local path, or HF Hub ID to a loadable source."""
    candidate = Path(model_key_or_path).expanduser()
    if candidate.exists():
        return str(candidate.resolve())

    hub_ids = get_model_hub_ids()
    if model_key_or_path in hub_ids:
        local_subdir, hub_id = hub_ids[model_key_or_path]
        local_dir = get_model_root() / local_subdir
        if local_dir.exists():
            return str(local_dir.resolve())
        return hub_id

    for local_subdir, _hub_id in hub_ids.values():
        if model_key_or_path == local_subdir:
            local_dir = get_model_root() / local_subdir
            if local_dir.exists():
                return str(local_dir.resolve())
            return _hub_id

    return model_key_or_path


def resolve_data_path(path_str: str, data_root: Optional[Path] = None) -> Path:
    """Resolve an absolute or data-root-relative dataset file path."""
    p = Path(path_str).expanduser()
    if p.exists():
        return p
    root = data_root if data_root is not None else get_data_root()
    if p.is_absolute():
        parts = p.parts
        for marker in ("domainnet", "cub200", "flickr30k", "mscoco5k", "roxford5k", "sop"):
            if marker in parts:
                idx = parts.index(marker)
                rel = Path(*parts[idx:])
                cand = root / rel
                if cand.exists():
                    return cand
    return root / p
