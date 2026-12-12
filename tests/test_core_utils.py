"""Pure-CPU unit tests for metrics, paths, progress, encoders, checkpoints, and TTA engine."""

from __future__ import annotations

import inspect
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn

from core.checkpoints import apply_adapter_state_dict, extract_adapter_state_dict, load_atlas_from_hub
from core.drift_metrics import (
    compute_retrieval_metrics,
    measure_boundary_tearing,
    measure_nonrigid_folding,
)
from core.encoders import _from_pretrained_dtype_kwarg, inject_dual_state_lora
from core.paths import (
    get_data_root,
    get_default_transport_config,
    get_out_dir,
    load_default_config,
    resolve_data_path,
    resolve_model_path,
)
from core.progress import (
    AdaptiveProgress,
    MetricsLogger,
    _sanitize_cli_arg,
    collect_run_metadata,
)
from core.tta_engine import DualStateAdapterController, tta_step


class _TinyVisionBlock(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.out_proj(self.q_proj(x) + self.v_proj(x))
        return self.norm(x + 0.1 * h)


class _TinyVisionModel(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_TinyVisionBlock(dim), _TinyVisionBlock(dim)])
        self.forward_calls = 0

    def get_image_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        self.forward_calls += 1
        h = pixel_values.mean(dim=(-2, -1))
        for blk in self.layers:
            h = blk(h)
        return h


class TestCoreUtilities(unittest.TestCase):
    def test_drift_metrics(self) -> None:
        q = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        g = q.clone()
        labels = torch.tensor([0, 1, 2])
        metrics = compute_retrieval_metrics(q, g, labels, labels, ks=(1, 2), exclude_self=False)
        self.assertAlmostEqual(metrics["R@1"], 100.0, places=4)
        self.assertAlmostEqual(metrics["mAP"], 100.0, places=4)

        g2 = torch.cat([q, q], dim=0)
        gl2 = torch.cat([labels, labels], dim=0)
        metrics_ex = compute_retrieval_metrics(q, g2[:3], labels, gl2[:3], ks=(1,), exclude_self=True)
        self.assertAlmostEqual(metrics_ex["R@1"], 0.0, places=4)

        torch.manual_seed(0)
        z0 = torch.nn.functional.normalize(torch.randn(64, 8), dim=-1)
        chart_ids = torch.arange(64) % 4
        fold = measure_nonrigid_folding(z0, z0, chart_ids)
        self.assertAlmostEqual(fold["raw_pair_cos"], 1.0, delta=1e-4)
        tear = measure_boundary_tearing(z0, z0, chart_ids, num_pairs=256)
        self.assertAlmostEqual(tear["align_pair_cos"], 1.0, delta=1e-4)

    def test_paths_and_config(self) -> None:
        cfg = load_default_config()
        self.assertIn("transport", cfg)
        tcfg = get_default_transport_config()
        self.assertEqual(tcfg["num_charts"], 8)
        self.assertEqual(tcfg["kappa_max"], 3.0)

        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(os.environ, {"ATLAS_DATA_ROOT": td, "ATLAS_OUT_DIR": td}):
                self.assertEqual(get_data_root(), Path(td).resolve())
                self.assertEqual(get_out_dir(), Path(td).resolve())
                rel_p = resolve_data_path("cub200/images.txt")
                self.assertEqual(rel_p, Path(td).resolve() / "cub200" / "images.txt")

        hub_fallback = resolve_model_path("nonexistent_local_key")
        self.assertEqual(hub_fallback, "nonexistent_local_key")

    def test_progress_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log_file = Path(td) / "metrics.jsonl"
            with MetricsLogger(log_file) as logger:
                rec = logger.log(1, {"loss": 0.25}, extra={"tag": "unit"})
            self.assertEqual(rec["step"], 1)
            self.assertTrue(log_file.exists())

        home_str = str(Path.home())
        sanitized = _sanitize_cli_arg(f"{home_str}/datasets/sample")
        self.assertFalse(sanitized.startswith(home_str))
        self.assertTrue(sanitized.startswith("~"))

        meta = collect_run_metadata(seed=123)
        self.assertEqual(meta["seed"], 123)
        self.assertNotIn("gpu_sm_clock_cap_mhz", meta)

        items = list(AdaptiveProgress([1, 2, 3], desc="test", no_tqdm=True, log_interval=2))
        self.assertEqual(items, [1, 2, 3])

    def test_encoder_dtype_selector_and_dual_state_lora(self) -> None:
        self.assertEqual(_from_pretrained_dtype_kwarg(torch.float32, "4.45.2"), {"torch_dtype": torch.float32})
        self.assertEqual(_from_pretrained_dtype_kwarg(torch.float32, "4.55.0"), {"torch_dtype": torch.float32})
        self.assertEqual(_from_pretrained_dtype_kwarg(torch.bfloat16, "4.56.0"), {"dtype": torch.bfloat16})
        self.assertEqual(_from_pretrained_dtype_kwarg(torch.bfloat16, "5.26.0"), {"dtype": torch.bfloat16})

        model = _TinyVisionModel(dim=16)
        x = torch.randn(4, 16, 4, 4)
        base_out = model.get_image_features(x).detach()
        lora_mods = inject_dual_state_lora(model, last_n_layers=2, rank=4, alpha=8.0)
        self.assertEqual(len(lora_mods), 6)
        with torch.no_grad():
            for m in lora_mods:
                m.lora_b.normal_(std=0.05)

        ctrl = DualStateAdapterController(model, param_mode="lora", lora_modules=lora_mods)
        ctrl.set_frozen()
        frozen_out = model.get_image_features(x).detach()
        self.assertTrue(torch.allclose(base_out, frozen_out, atol=1e-6))

        ctrl.set_adapted()
        adapted_out = model.get_image_features(x).detach()
        self.assertGreater((adapted_out - frozen_out).abs().max().item(), 1e-4)

        # Checkpoint round-trip on dummy model
        state = extract_adapter_state_dict(model, ctrl)
        ctrl.reset()
        apply_adapter_state_dict(model, ctrl, state)
        restored_out = model.get_image_features(x).detach()
        self.assertTrue(torch.allclose(adapted_out, restored_out, atol=1e-6))

        # Broadcast-compatible shape corruption or NaN values in adapter state_dict must raise ValueError
        first_k = next(iter(state))
        bad_shape = dict(state)
        bad_shape[first_k] = torch.ones((1, state[first_k].shape[-1]))
        with self.assertRaises(ValueError):
            apply_adapter_state_dict(model, ctrl, bad_shape)

        bad_nan = dict(state)
        bad_nan[first_k] = state[first_k].clone()
        bad_nan[first_k].view(-1)[0] = float("nan")
        with self.assertRaises(ValueError):
            apply_adapter_state_dict(model, ctrl, bad_nan)

        # DualStateAdapterController.set_frozen() must be strictly idempotent in 'ln' mode
        ln_model = _TinyVisionModel(dim=16)
        ln_ctrl = DualStateAdapterController(ln_model, param_mode="ln")
        frozen_ln_out = ln_model.get_image_features(x).detach()
        with torch.no_grad():
            for p in ln_ctrl.trainable_params:
                p.add_(0.25)
        live_ln_out = ln_model.get_image_features(x).detach()
        self.assertGreater((live_ln_out - frozen_ln_out).abs().max().item(), 1e-3)

        ln_ctrl.set_frozen()
        ln_ctrl.set_frozen()  # Second consecutive call must NOT overwrite _ln_live_backup
        self.assertTrue(torch.allclose(ln_model.get_image_features(x).detach(), frozen_ln_out, atol=1e-6))
        ln_ctrl.set_adapted()
        self.assertTrue(torch.allclose(ln_model.get_image_features(x).detach(), live_ln_out, atol=1e-6))

        # load_atlas_from_hub must expose `token` and forward it to snapshot_download
        sig = inspect.signature(load_atlas_from_hub)
        self.assertIn("token", sig.parameters)
        self.assertIsNone(sig.parameters["token"].default)

    def test_tta_step_all_objectives_and_forward_counts(self) -> None:
        torch.manual_seed(42)
        x = torch.randn(4, 16, 4, 4)
        protos = torch.nn.functional.normalize(torch.randn(10, 16), dim=-1)

        # Exact expected forward counts in model.get_image_features:
        # - tent: 1 (z0) + 1 (zt) + 1 (zt_post) = 3 (no x_flip forward!)
        # - sar_sam: 1 (z0) + 1 (loss1) + 1 (loss2) + 1 (zt_post) = 4 (no x_flip!)
        # - pure_visual: 1 (z0) + 1 (zt) + 1 (zt_flip_grad) + 1 (zt_post) = 4 (no redundant no_grad flip!)
        # - crossmodal_tcr / zeroshot_sar / pure_visual_proto: 1 (z0) + 1 (zt) + 1 (zt_flip) + 1 (zt_post) = 4
        expected_calls = {
            "tent": ("ln", 3),
            "sar_sam": ("ln", 4),
            "pure_visual": ("lora", 4),
            "crossmodal_tcr": ("lora", 4),
            "zeroshot_sar": ("lora", 4),
            "pure_visual_proto": ("lora", 4),
        }
        for obj, (pmode, exp_calls) in expected_calls.items():
            model = _TinyVisionModel(dim=16)
            lora_mods = inject_dual_state_lora(model, last_n_layers=2, rank=4, alpha=8.0) if pmode == "lora" else []
            ctrl = DualStateAdapterController(model, param_mode=pmode, lora_modules=lora_mods)
            opt = torch.optim.AdamW(ctrl.trainable_params, lr=1e-3)
            model.forward_calls = 0
            z0, zt, stats = tta_step(
                model,
                ctrl,
                opt,
                x,
                objective=obj,  # type: ignore[arg-type]
                prototypes=None if obj == "pure_visual" else protos,
                topk_cm=5,
            )
            self.assertEqual(model.forward_calls, exp_calls, msg=f"forward_calls mismatch for {obj}")
            self.assertEqual(z0.shape, (4, 16))
            self.assertEqual(zt.shape, (4, 16))
            self.assertTrue(torch.isfinite(z0).all() and torch.isfinite(zt).all())
            self.assertIn("loss", stats)
            self.assertIn("pair_cos", stats)


if __name__ == "__main__":
    unittest.main()
