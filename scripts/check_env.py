"""Verify Python environment, GPU availability, local models, and retrieval datasets."""

from __future__ import annotations

import argparse
import importlib
import json
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.paths import get_data_root, resolve_model_path

CFG_PATH = ROOT / "configs" / "default.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Python environment, GPU availability, models, and datasets.")
    parser.add_argument("--config", type=str, default=str(CFG_PATH), help="Path to YAML configuration file.")
    parser.add_argument("--data_root", type=str, default=None, help="Override $ATLAS_DATA_ROOT.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    report = {
        "python": sys.version.split()[0],
        "packages": {},
        "cuda": {},
        "models": {},
        "datasets": {},
        "disk_gb_free": round(shutil.disk_usage(str(ROOT)).free / (1024**3), 1),
    }

    required_pkgs = (
        "torch",
        "torchvision",
        "transformers",
        "huggingface_hub",
        "safetensors",
        "pyarrow",
        "numpy",
        "scipy",
        "PIL",
        "matplotlib",
        "yaml",
        "tqdm",
    )
    for pkg in required_pkgs:
        try:
            mod = importlib.import_module(pkg)
            report["packages"][pkg] = getattr(mod, "__version__", "installed")
        except Exception as exc:
            report["packages"][pkg] = f"MISSING ({type(exc).__name__})"

    try:
        faiss_mod = importlib.import_module("faiss")
        report["packages"]["faiss_optional"] = getattr(faiss_mod, "__version__", "installed")
    except Exception:
        report["packages"]["faiss_optional"] = "not installed (optional, needed only for 1M ANN benchmark)"

    import torch

    cuda_ok = torch.cuda.is_available()
    report["cuda"]["available"] = cuda_ok
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        report["cuda"]["device"] = props.name
        report["cuda"]["vram_gb"] = round(props.total_memory / (1024**3), 2)
    else:
        report["cuda"]["note"] = "No visible CUDA device in current session."

    for key in cfg.get("models", {}).keys():
        resolved = resolve_model_path(key)
        p = Path(resolved)
        is_local = p.exists() and any(p.iterdir())
        report["models"][key] = {
            "source": resolved,
            "local_ready": is_local,
            "ready": True if is_local else ("/" in resolved),
        }

    data_root = get_data_root(args.data_root)
    report["datasets"]["root"] = str(data_root)
    report["datasets"]["root_exists"] = data_root.exists()
    for ds in ("domainnet", "cub200", "flickr30k", "mscoco5k", "roxford5k", "sop"):
        dp = data_root / ds
        report["datasets"][ds] = {"path": str(dp), "ready": dp.exists() and any(dp.iterdir())}

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
