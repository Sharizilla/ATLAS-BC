"""Core modules for Manifold-Aware Streaming Backward-Compatible Retrieval.

Uses PEP 562 lazy attribute loading for heavy PyTorch/SciPy submodules so lightweight
path, environment, and asset scripts do not eagerly compile TorchScript kernels.
"""

from .paths import (
    MODEL_HUB_IDS,
    get_data_root,
    get_default_transport_config,
    get_model_root,
    get_out_dir,
    load_default_config,
    resolve_data_path,
    resolve_model_path,
)

_TRANSPORT_EXPORTS = {
    "ChainedPolarAligner",
    "DriftAdapterMLP",
    "GlobalAffineAligner",
    "GlobalOneHopPolar",
    "HierarchicalAtlasTransport",
    "HierarchicalNonRigidAtlas",
    "NaivePiecewisePolar",
    "OrthoResidualAdapter",
    "QDCGaussianOT",
    "cayley_retraction",
    "full_polar_conditioned",
    "newton_schulz_polar",
}

_METRICS_EXPORTS = {
    "compute_retrieval_metrics",
    "measure_boundary_tearing",
    "measure_nonrigid_folding",
}

_CHECKPOINT_EXPORTS = {
    "extract_adapter_state_dict",
    "apply_adapter_state_dict",
    "save_atlas_checkpoint",
    "load_atlas_checkpoint",
    "load_atlas_from_hub",
}


def __getattr__(name: str):
    if name in _TRANSPORT_EXPORTS:
        from . import atlas_transport as _atlas_transport

        return getattr(_atlas_transport, name)
    if name in _METRICS_EXPORTS:
        from . import drift_metrics as _drift_metrics

        return getattr(_drift_metrics, name)
    if name in _CHECKPOINT_EXPORTS:
        from . import checkpoints as _checkpoints

        return getattr(_checkpoints, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals().keys()) + __all__)


__all__ = [
    "newton_schulz_polar",
    "cayley_retraction",
    "full_polar_conditioned",
    "GlobalOneHopPolar",
    "GlobalAffineAligner",
    "DriftAdapterMLP",
    "NaivePiecewisePolar",
    "ChainedPolarAligner",
    "QDCGaussianOT",
    "OrthoResidualAdapter",
    "HierarchicalAtlasTransport",
    "HierarchicalNonRigidAtlas",
    "compute_retrieval_metrics",
    "measure_nonrigid_folding",
    "measure_boundary_tearing",
    "MODEL_HUB_IDS",
    "load_default_config",
    "get_default_transport_config",
    "get_data_root",
    "get_model_root",
    "get_out_dir",
    "resolve_data_path",
    "resolve_model_path",
    "extract_adapter_state_dict",
    "apply_adapter_state_dict",
    "save_atlas_checkpoint",
    "load_atlas_checkpoint",
    "load_atlas_from_hub",
]
