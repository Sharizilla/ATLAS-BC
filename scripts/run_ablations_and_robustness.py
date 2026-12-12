"""Comprehensive ablation, hyperparameter sensitivity, and stream-order robustness suite.

Runs on RTX 3090 with CLIP ViT-B/16 LoRA (unified zero-tuning preset gamma=0.65, kappa_max=3.0):
  Part 1: 7-Way Component Ablation on DomainNet & CUB-200-C (exact paired trajectory replay).
  Part 2: 5-Axis Hyperparameter Sensitivity Sweep on DomainNet & CUB-200-C:
          gamma in {0.0, 0.35, 0.50, 0.65, 0.80, 1.0}
          kappa_max in {1.0, 2.0, 3.0, 5.0, 10.0, 100.0}
          M in {1, 4, 8, 16, 32}
          tau in {4.0, 8.0, 12.0, 24.0, hard(1e3)}
          beta in {0.90, 0.95, 0.97, 0.99}
          local_ridge in {0.0, 0.10, 0.35, 1.0, 3.0}
  Part 3: Stream-Order & Multi-Seed Robustness on DomainNet:
          - Forward stream: Clipart -> Painting -> Sketch
          - Reversed stream: Sketch -> Painting -> Clipart
          - 5-Seed shuffled & sequential streams (Seeds 42, 123, 2026, 7, 99) with mean +/- std.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from scipy import stats
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.atlas_transport import (
    DriftAdapterMLP,
    GlobalOneHopPolar,
    HierarchicalNonRigidAtlas,
    NaivePiecewisePolar,
)
from core.drift_metrics import compute_retrieval_metrics, measure_boundary_tearing
from core.encoders import load_local_vl_backbone
from core.paths import get_data_root, get_default_transport_config, get_out_dir, resolve_model_path
from core.progress import (
    AdaptiveProgress,
    MetricsLogger,
    add_progress_args,
    collect_run_metadata,
    gpu_peak_mem_mb,
    print_stage,
    reset_gpu_peak_mem,
    seed_everything,
    silence_external_progress,
)
from core.tta_engine import DualStateAdapterController, tta_step
from scripts.run_streaming_benchmarks import (
    CorruptedImageListDataset,
    build_vision_transform,
    encode_images,
    encode_texts,
    load_cub200,
    load_domainnet,
)
from scripts.run_extended_benchmarks import (
    ParquetBytesDataset,
    compute_qrel_metrics,
    encode_bytes_images,
    load_roxford5k,
)
from core.atlas_transport import spherical_kmeans_pp


def record_tta_trajectory(
    model: torch.nn.Module,
    controller: DualStateAdapterController,
    gallery_items: Sequence[Tuple[Path, int, str, int]],
    stream_items: Sequence[Tuple[Path, int, str, int]],
    query_items: Sequence[Tuple[Path, int, str, int]],
    prototypes: torch.Tensor,
    objective: str,
    lr: float,
    batch_size: int,
    device: str,
    dtype: torch.dtype,
    model_type: str = "clip",
    no_tqdm: bool = False,
    log_interval: int = 20,
    seed: int = 42,
    is_bytes: bool = False,
) -> Dict[str, object]:
    """Run one clean online TTA stream and record exact paired (z0_b, zt_b) batches."""
    seed_everything(seed)
    controller.reset()
    controller.set_frozen()

    if is_bytes:
        gal_z0, gal_y = encode_bytes_images(model, gallery_items, batch_size=128, device=device, dtype=dtype, model_type=model_type)
        qry_z0, qry_y = encode_bytes_images(model, query_items, batch_size=128, device=device, dtype=dtype, model_type=model_type)
        stream_ds = ParquetBytesDataset(stream_items, build_vision_transform(model_type))
    else:
        gal_z0, gal_y = encode_images(model, gallery_items, batch_size=128, device=device, dtype=dtype, model_type=model_type)
        qry_z0, qry_y = encode_images(model, query_items, batch_size=128, device=device, dtype=dtype, model_type=model_type)
        stream_ds = CorruptedImageListDataset(stream_items, build_vision_transform(model_type))

    optimizer = torch.optim.AdamW(controller.trainable_params, lr=lr, weight_decay=1e-4)
    stream_loader = DataLoader(stream_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    proto_dev = prototypes.to(device)

    batches: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    pbar = AdaptiveProgress(
        stream_loader,
        total=len(stream_loader),
        desc=f"traj:{model_type}:s{seed}",
        unit="batch",
        no_tqdm=no_tqdm,
        log_interval=max(log_interval, 20),
    )
    for imgs, lbls, _ in pbar:
        imgs = imgs.to(device, dtype=dtype, non_blocking=True)
        z0_b, zt_b, info = tta_step(
            model=model,
            controller=controller,
            optimizer=optimizer,
            pixel_values=imgs,
            objective=objective,
            prototypes=proto_dev,
        )
        batches.append((z0_b.cpu(), zt_b.cpu(), lbls.long()))
        pbar.set_postfix({"cos": info["pair_cos"]})

    controller.set_adapted()
    if is_bytes:
        qry_zt, _ = encode_bytes_images(model, query_items, batch_size=128, device=device, dtype=dtype, model_type=model_type)
        gal_zt_oracle, _ = encode_bytes_images(model, gallery_items, batch_size=128, device=device, dtype=dtype, model_type=model_type)
    else:
        qry_zt, _ = encode_images(model, query_items, batch_size=128, device=device, dtype=dtype, model_type=model_type)
        gal_zt_oracle, _ = encode_images(model, gallery_items, batch_size=128, device=device, dtype=dtype, model_type=model_type)

    return {
        "gal_z0": gal_z0,
        "gal_y": gal_y,
        "qry_z0": qry_z0,
        "qry_y": qry_y,
        "qry_zt": qry_zt,
        "gal_zt_oracle": gal_zt_oracle,
        "batches": batches,
    }


def eval_transport_on_trajectory(
    tr,
    traj: Dict[str, object],
    device: str,
    ref_chart_ids: Optional[torch.Tensor] = None,
    compute_mv: bool = True,
) -> Dict[str, object]:
    """Replay recorded paired batches through a transport operator and evaluate all metrics."""
    gal_z0 = traj["gal_z0"].to(device)
    gal_y = traj["gal_y"]
    qry_z0 = traj["qry_z0"].to(device)
    qry_y = traj["qry_y"]
    qry_zt = traj["qry_zt"].to(device)
    batches = traj["batches"]

    mv_mapped = []
    mv_labels = []
    for z0_b, zt_b, lbls in batches:
        z0_d = z0_b.to(device)
        zt_d = zt_b.to(device)
        tr.update(z0_d, zt_d)
        if compute_mv:
            mv_mapped.append(tr.map_t_to_0(zt_d).cpu())
            mv_labels.append(lbls)

    q_to_0 = tr.map_t_to_0(qry_zt)
    g_to_t = tr.map_0_to_t(gal_z0)
    out: Dict[str, object] = {
        "t20_pullback": compute_retrieval_metrics(q_to_0, gal_z0, qry_y, gal_y),
        "02t_forward": compute_retrieval_metrics(qry_zt, g_to_t, qry_y, gal_y),
    }
    if hasattr(tr, "map_t_to_0_adjoint"):
        q_adj = tr.map_t_to_0_adjoint(qry_zt)
        out["t20_adjoint"] = compute_retrieval_metrics(q_adj, gal_z0, qry_y, gal_y)
    else:
        out["t20_adjoint"] = out["t20_pullback"]
    if compute_mv:
        mv_gal = torch.cat(mv_mapped, dim=0).to(device)
        mv_y = torch.cat(mv_labels, dim=0)
        out["mv_index"] = compute_retrieval_metrics(qry_z0, mv_gal, qry_y, mv_y)
    if ref_chart_ids is not None:
        out["boundary_tearing"] = measure_boundary_tearing(qry_z0, q_to_0, ref_chart_ids)
    if hasattr(tr, "diagnostics"):
        out["diagnostics"] = tr.diagnostics()
    return out


def run_ablation_and_sensitivity(
    bench_name: str,
    traj: Dict[str, object],
    device: str,
) -> Dict[str, object]:
    gal_z0 = traj["gal_z0"].to(device)
    gal_y = traj["gal_y"]
    qry_z0 = traj["qry_z0"].to(device)
    qry_y = traj["qry_y"]
    qry_zt = traj["qry_zt"].to(device)
    gal_zt = traj["gal_zt_oracle"].to(device)
    dim = gal_z0.shape[-1]

    # Reference 8-chart assignment for boundary tearing diagnostic
    tcfg = get_default_transport_config()
    ref_atlas = HierarchicalNonRigidAtlas(dim=dim, device=device)
    ref_atlas.fit_anchors(gal_z0, seed=42)
    uc = F.normalize(qry_z0 - ref_atlas.cone_mean.unsqueeze(0), dim=-1)
    ref_chart_ids = (uc @ ref_atlas.anchors.T).argmax(dim=-1)

    anchors_base = {
        "source_only_eta0": compute_retrieval_metrics(qry_z0, gal_z0, qry_y, gal_y),
        "oracle_reindexed": compute_retrieval_metrics(qry_zt, gal_zt, qry_y, gal_y),
        "nocomp_zt_vs_z0": compute_retrieval_metrics(qry_zt, gal_z0, qry_y, gal_y),
    }

    # --- Part A: 7-Way Component Ablation (+ Drift-Adapter MLP) ---
    abl_configs = {
        "1_global_rigid_m1": lambda: GlobalOneHopPolar(dim=dim, device=device),
        "2_drift_adapter_mlp": lambda: DriftAdapterMLP(dim=dim, hidden_dim=256, lr=3e-3, steps_per_batch=3, device=device),
        "3_global_fullpolar_cond_m1": lambda: HierarchicalNonRigidAtlas(
            dim=dim, num_charts=1, device=device,
        ),
        "4_global_unclamped_m1": lambda: HierarchicalNonRigidAtlas(
            dim=dim, num_charts=1, gamma=1.0, kappa_max=100.0, gamma_pullback=1.0, kappa_pullback=100.0, device=device,
        ),
        "5_naive_piecewise_m8": lambda: NaivePiecewisePolar(
            dim=dim, num_charts=int(tcfg["num_charts"]), beta=float(tcfg["beta"]),
            ns_steps=int(tcfg["ns_steps"]), center_cone=bool(tcfg["center_cone"]), device=device,
        ),
        "6_ortho_atlas_m8_g0": lambda: HierarchicalNonRigidAtlas(
            dim=dim, gamma=0.0, kappa_max=1.0, gamma_pullback=0.0, kappa_pullback=1.0, device=device,
        ),
        "7_atlas_bc_full": lambda: HierarchicalNonRigidAtlas(
            dim=dim, device=device,
        ),
    }

    ablation: Dict[str, object] = {}
    for k, ctor in abl_configs.items():
        tr = ctor()
        if hasattr(tr, "fit_anchors"):
            tr.fit_anchors(gal_z0, seed=42)
        ablation[k] = eval_transport_on_trajectory(tr, traj, device=device, ref_chart_ids=ref_chart_ids, compute_mv=True)
        adj = ablation[k]["t20_adjoint"]
        fwd = ablation[k]["02t_forward"]
        mv = ablation[k]["mv_index"]
        print(
            f"  [Abl {bench_name}] {k:28s} | Adj R1/mAP={adj['R@1']:5.2f}/{adj['mAP']:5.2f} "
            f"| 0->t={fwd['R@1']:5.2f}/{fwd['mAP']:5.2f} | MV mAP={mv['mAP']:5.2f}",
            flush=True,
        )

    # --- Part B: Hyperparameter Sensitivity Sweeps ---
    sensitivity: Dict[str, Dict[str, object]] = {
        "gamma": {},
        "kappa_max": {},
        "num_charts_M": {},
        "tau": {},
        "beta": {},
        "local_ridge": {},
    }

    def _run_atlas(**kw):
        cfg = dict(dim=dim, device=device)
        cfg.update(kw)
        tr = HierarchicalNonRigidAtlas(**cfg)
        tr.fit_anchors(gal_z0, seed=42)
        return eval_transport_on_trajectory(tr, traj, device=device, ref_chart_ids=ref_chart_ids, compute_mv=False)

    for g in (0.0, 0.35, 0.50, 0.65, 0.80, 1.0):
        sensitivity["gamma"][str(g)] = _run_atlas(gamma=g)
    for kmax in (1.0, 2.0, 3.0, 5.0, 10.0, 100.0):
        sensitivity["kappa_max"][str(kmax)] = _run_atlas(kappa_max=kmax)
    for m_val in (1, 4, 8, 16, 32):
        sensitivity["num_charts_M"][str(m_val)] = _run_atlas(num_charts=m_val)
    for tau_val in (4.0, 8.0, 12.0, 24.0, 1000.0):
        key = "hard(1e3)" if tau_val >= 500 else str(tau_val)
        sensitivity["tau"][key] = _run_atlas(tau=tau_val)
    for b_val in (0.90, 0.95, 0.97, 0.99):
        sensitivity["beta"][str(b_val)] = _run_atlas(beta=b_val)
    for lr_val in (0.0, 0.10, 0.35, 1.0, 3.0):
        sensitivity["local_ridge"][str(lr_val)] = _run_atlas(local_ridge=lr_val)

    print(f"  [Sensitivity {bench_name}] Finished 30 hyperparameter sweep points.", flush=True)
    return {
        "benchmark": bench_name,
        "anchors": anchors_base,
        "ablation_7way": ablation,
        "sensitivity": sensitivity,
    }


def eval_order_run(
    tag: str,
    model: torch.nn.Module,
    controller: DualStateAdapterController,
    gal_real: Sequence[Tuple[object, int, str, int]],
    stream_seq: Sequence[Tuple[object, int, str, int]],
    qry_items: Sequence[Tuple[object, int, str, int]],
    proto_z0: torch.Tensor,
    device: str,
    dtype: torch.dtype,
    objective: str = "zeroshot_sar",
    lr: float = 3e-4,
    model_type: str = "clip",
    seed: int = 42,
    is_bytes: bool = False,
    rel_matrix: Optional[torch.Tensor] = None,
    no_tqdm: bool = False,
    log_interval: int = 20,
) -> Dict[str, object]:
    traj = record_tta_trajectory(
        model=model,
        controller=controller,
        gallery_items=gal_real,
        stream_items=stream_seq,
        query_items=qry_items,
        prototypes=proto_z0,
        objective=objective,
        lr=lr,
        batch_size=64,
        device=device,
        dtype=dtype,
        model_type=model_type,
        no_tqdm=no_tqdm,
        log_interval=log_interval,
        seed=seed,
        is_bytes=is_bytes,
    )
    gal_z0 = traj["gal_z0"].to(device)
    gal_y = traj["gal_y"]
    qry_z0 = traj["qry_z0"].to(device)
    qry_y = traj["qry_y"]
    qry_zt = traj["qry_zt"].to(device)
    gal_zt = traj["gal_zt_oracle"].to(device)
    dim = gal_z0.shape[-1]

    methods = {
        "global_m1": GlobalOneHopPolar(dim=dim, device=device),
        "drift_adapter_mlp": DriftAdapterMLP(dim=dim, hidden_dim=256, lr=3e-3, steps_per_batch=3, device=device),
        "atlas_bc": HierarchicalNonRigidAtlas(dim=dim, device=device),
    }
    methods["atlas_bc"].fit_anchors(gal_z0[: min(gal_z0.shape[0], 12000)], seed=42)

    if rel_matrix is not None:
        for z0_b, zt_b, _ in traj["batches"]:
            z0_d, zt_d = z0_b.to(device), zt_b.to(device)
            for tr in methods.values():
                tr.update(z0_d, zt_d)
        res = {
            "tag": tag,
            "source_only_eta0": compute_qrel_metrics(qry_z0, gal_z0, rel_matrix),
            "oracle_reindexed": compute_qrel_metrics(qry_zt, gal_zt, rel_matrix),
            "nocomp": compute_qrel_metrics(qry_zt, gal_z0, rel_matrix),
        }
        for name, tr in methods.items():
            q0 = tr.map_t_to_0(qry_zt)
            gt = tr.map_0_to_t(gal_z0)
            entry = {
                "t20_pullback": compute_qrel_metrics(q0, gal_z0, rel_matrix),
                "02t_forward": compute_qrel_metrics(qry_zt, gt, rel_matrix),
            }
            if hasattr(tr, "map_t_to_0_adjoint"):
                q_adj = tr.map_t_to_0_adjoint(qry_zt)
                entry["t20_adjoint"] = compute_qrel_metrics(q_adj, gal_z0, rel_matrix)
            else:
                entry["t20_adjoint"] = entry["t20_pullback"]
            res[name] = entry
    else:
        res = {
            "tag": tag,
            "source_only_eta0": compute_retrieval_metrics(qry_z0, gal_z0, qry_y, gal_y),
            "oracle_reindexed": compute_retrieval_metrics(qry_zt, gal_zt, qry_y, gal_y),
            "nocomp": compute_retrieval_metrics(qry_zt, gal_z0, qry_y, gal_y),
        }
        for name, tr in methods.items():
            res[name] = eval_transport_on_trajectory(tr, traj, device=device, compute_mv=True)

    a = res["atlas_bc"]["t20_adjoint"]
    g = res["global_m1"]["t20_pullback"]
    m = res["drift_adapter_mlp"]["t20_pullback"]
    o = res["oracle_reindexed"]
    print(
        f"  [Order/Seed {tag:28s}] Ora={o['R@1']:5.2f}/{o['mAP']:5.2f} | Glob={g['R@1']:5.2f}/{g['mAP']:5.2f} "
        f"| MLP={m['R@1']:5.2f}/{m['mAP']:5.2f} | ATLAS-BC Adj={a['R@1']:5.2f}/{a['mAP']:5.2f}",
        flush=True,
    )
    return res


def _summarize_seed_runs(runs: Dict[str, Dict[str, object]], include_mv: bool = True) -> Dict[str, Dict[str, object]]:
    def _agg(getter):
        vals = [getter(r) for r in runs.values()]
        return {"mean": round(statistics.mean(vals), 3), "std": round(statistics.stdev(vals), 3), "values": vals}

    out = {
        "oracle_R1": _agg(lambda r: r["oracle_reindexed"]["R@1"]),
        "oracle_mAP": _agg(lambda r: r["oracle_reindexed"]["mAP"]),
        "nocomp_R1": _agg(lambda r: r["nocomp"]["R@1"]),
        "nocomp_mAP": _agg(lambda r: r["nocomp"]["mAP"]),
        "global_m1_R1": _agg(lambda r: r["global_m1"]["t20_pullback"]["R@1"]),
        "global_m1_mAP": _agg(lambda r: r["global_m1"]["t20_pullback"]["mAP"]),
        "drift_adapter_mlp_R1": _agg(lambda r: r["drift_adapter_mlp"]["t20_pullback"]["R@1"]),
        "drift_adapter_mlp_mAP": _agg(lambda r: r["drift_adapter_mlp"]["t20_pullback"]["mAP"]),
        "atlas_bc_adj_R1": _agg(lambda r: r["atlas_bc"]["t20_adjoint"]["R@1"]),
        "atlas_bc_adj_mAP": _agg(lambda r: r["atlas_bc"]["t20_adjoint"]["mAP"]),
        "atlas_bc_02t_R1": _agg(lambda r: r["atlas_bc"]["02t_forward"]["R@1"]),
        "atlas_bc_02t_mAP": _agg(lambda r: r["atlas_bc"]["02t_forward"]["mAP"]),
    }
    if include_mv:
        out["atlas_bc_mv_mAP"] = _agg(lambda r: r["atlas_bc"]["mv_index"]["mAP"])
        out["global_m1_mv_mAP"] = _agg(lambda r: r["global_m1"]["mv_index"]["mAP"])
    # Paired two-sided t-test: ATLAS-BC Adjoint mAP vs Global M=1 mAP across seeds
    g_vals = out["global_m1_mAP"]["values"]
    a_vals = out["atlas_bc_adj_mAP"]["values"]
    if len(g_vals) >= 2:
        _, p_val = stats.ttest_rel(a_vals, g_vals)
        out["paired_ttest_atlas_vs_global_mAP_p"] = float(p_val) if p_val == p_val else 1.0
    return out


DEFAULT_SEEDS = (42, 123, 2026, 7, 99)


def run_multibench_5seeds(
    data_root: Path,
    device: str,
    dtype: torch.dtype,
    no_tqdm: bool = False,
    log_interval: int = 20,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    existing_runs: Optional[Dict[str, Dict[str, object]]] = None,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Run multi-seed variance checks across 3 additional core benchmarks."""
    corrs = ("gaussian_noise", "gaussian_blur", "contrast", "pixelate")
    existing_runs = existing_runs or {}
    all_runs: Dict[str, object] = {}
    all_summaries: Dict[str, object] = {}

    # 1. CUB-200-C CLIP-B/16 (shuffled stream + LoRA init seeds)
    print_stage(1, 3, f"{len(seeds)}-seed evaluation on CUB-200-C (CLIP-B/16 LoRA)")
    clip_m, clip_p, clip_l = load_local_vl_backbone(
        resolve_model_path("clip_b16"), device=device, dtype=dtype, inject_lora=True, rank=8, alpha=16.0, last_n_layers=6
    )
    clip_ctrl = DualStateAdapterController(clip_m, param_mode="lora", lora_modules=clip_l)

    cub_tr, cub_te, cub_classes = load_cub200(data_root)
    cub_prompts = [f"a photo of a {c}, a type of bird." for c in cub_classes]
    cub_proto = encode_texts(clip_m, clip_p, cub_prompts, device=device, model_type="clip")
    gal_cub = [(p, y, "clean", 0) for p, y in cub_tr]
    chunk = len(cub_te) // len(corrs)
    stream_cub = []
    for ci, c in enumerate(corrs):
        sl = cub_te[ci * chunk : (ci + 1) * chunk if ci < len(corrs) - 1 else len(cub_te)]
        stream_cub.extend([(p, y, c, 3) for p, y in sl])

    cub_runs = dict(existing_runs.get("cub200_c_clip_b16", {}))
    for seed in seeds:
        sk = f"seed_{seed}"
        if sk in cub_runs:
            continue
        rng = random.Random(seed)
        shuf = list(stream_cub)
        rng.shuffle(shuf)
        cub_runs[sk] = eval_order_run(
            f"cub_clip_b16_s{seed}", clip_m, clip_ctrl, gal_cub, shuf, stream_cub, cub_proto,
            device, dtype, objective="zeroshot_sar", lr=5e-5, model_type="clip", seed=seed,
            no_tqdm=no_tqdm, log_interval=log_interval,
        )
    all_runs["cub200_c_clip_b16"] = cub_runs
    all_summaries["cub200_c_clip_b16"] = _summarize_seed_runs(cub_runs, include_mv=True)

    # 2. ROxford5k-C CLIP-B/16 (pure visual, zero labels)
    print_stage(2, 3, f"{len(seeds)}-seed evaluation on ROxford5k-C (CLIP-B/16 Pure-Vis)")
    rx_c, rx_q, rx_rel = load_roxford5k(data_root)
    rx_gal = [(b, i, "clean", 0) for i, b in enumerate(rx_c)]
    ch_rx = len(rx_c) // len(corrs)
    rx_stream = []
    for ci, c in enumerate(corrs):
        sl = rx_c[ci * ch_rx : (ci + 1) * ch_rx if ci < len(corrs) - 1 else len(rx_c)]
        rx_stream.extend([(b, 0, c, 3) for b in sl])
    rx_qry = [(b, i, corrs[i % len(corrs)], 3) for i, b in enumerate(rx_q)]
    clip_ctrl.reset()
    clip_ctrl.set_frozen()
    rx_gz0, _ = encode_bytes_images(clip_m, rx_gal, batch_size=128, device=device, dtype=dtype, model_type="clip")
    rx_protos, _ = spherical_kmeans_pp(rx_gz0.to(device), num_charts=64, center_cone=True, seed=42)

    rx_runs = dict(existing_runs.get("roxford5k_c_clip_b16", {}))
    for seed in seeds:
        sk = f"seed_{seed}"
        if sk in rx_runs:
            continue
        rng = random.Random(seed)
        shuf = list(rx_stream)
        rng.shuffle(shuf)
        rx_runs[sk] = eval_order_run(
            f"roxford_clip_b16_s{seed}", clip_m, clip_ctrl, rx_gal, shuf, rx_qry, rx_protos,
            device, dtype, objective="pure_visual_proto", lr=8e-5, model_type="clip", seed=seed,
            is_bytes=True, rel_matrix=rx_rel, no_tqdm=no_tqdm, log_interval=log_interval,
        )
    all_runs["roxford5k_c_clip_b16"] = rx_runs
    all_summaries["roxford5k_c_clip_b16"] = _summarize_seed_runs(rx_runs, include_mv=False)

    del clip_m, clip_p, clip_l, clip_ctrl
    torch.cuda.empty_cache()

    # 3. DomainNet DINOv2-B/14 (pure visual, zero text)
    print_stage(3, 3, f"{len(seeds)}-seed evaluation on DomainNet (DINOv2-B/14 Pure-Vis)")
    dino_m, _, dino_l = load_local_vl_backbone(
        resolve_model_path("dinov2_b14"), device=device, dtype=dtype, inject_lora=True, rank=8, alpha=16.0, last_n_layers=6
    )
    dino_ctrl = DualStateAdapterController(dino_m, param_mode="lora", lora_modules=dino_l)
    by_dom, _ = load_domainnet(data_root)
    gal_real = [(p, y, "clean", 0) for p, y in by_dom["real"]["train"]]
    stream_dn = [(p, y, "clean", 0) for dom in ("clipart", "painting", "sketch") for p, y in by_dom[dom]["train"]]
    qry_dn = [(p, y, "clean", 0) for dom in ("clipart", "painting", "sketch") for p, y in by_dom[dom]["test"]]
    dino_ctrl.set_frozen()
    dino_gz0, _ = encode_images(dino_m, gal_real, batch_size=128, device=device, dtype=dtype, model_type="dinov2")
    dino_protos, _ = spherical_kmeans_pp(dino_gz0.to(device), num_charts=64, center_cone=False, seed=42)

    dino_runs = dict(existing_runs.get("domainnet_dinov2_b14", {}))
    for seed in seeds:
        sk = f"seed_{seed}"
        if sk in dino_runs:
            continue
        rng = random.Random(seed)
        shuf = list(stream_dn)
        rng.shuffle(shuf)
        dino_runs[sk] = eval_order_run(
            f"domainnet_dinov2_s{seed}", dino_m, dino_ctrl, gal_real, shuf, qry_dn, dino_protos,
            device, dtype, objective="pure_visual_proto", lr=8e-5, model_type="dinov2", seed=seed,
            no_tqdm=no_tqdm, log_interval=log_interval,
        )
    all_runs["domainnet_dinov2_b14"] = dino_runs
    all_summaries["domainnet_dinov2_b14"] = _summarize_seed_runs(dino_runs, include_mv=True)

    del dino_m, dino_l, dino_ctrl
    torch.cuda.empty_cache()
    return all_runs, all_summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="7-way ablation, 30-point sensitivity, and multi-benchmark 5-seed robustness suite.")
    parser.add_argument("--data_root", type=str, default=str(get_data_root()))
    parser.add_argument("--out", type=str, default=str(get_out_dir() / "ablations_and_robustness.json"))
    parser.add_argument("--include_multiseed", action="store_true", help="Also run 5-seed evaluation on CUB-200-C, ROxford5k-C, and DomainNet DINOv2.")
    parser.add_argument("--append_multiseed", action="store_true", help="Keep existing ablation/sensitivity data in --out and append multi-benchmark 5-seed results.")
    parser.add_argument("--extend_to_5seeds", action="store_true", help="Extend existing 3-seed JSON in-place with seeds (7, 99) across all 6 multi-seed protocols.")
    parser.add_argument("--only_cub", action="store_true", help="Selectively recompute all CUB-200-C ablations/sensitivity/5-seed blocks in --out while preserving other benchmarks.")
    add_progress_args(parser)
    args = parser.parse_args()

    seed_everything(42)
    silence_external_progress(args.no_tqdm)
    reset_gpu_peak_mem()
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    data_root = get_data_root(args.data_root)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    logger = MetricsLogger(out_path.parent / "metrics.jsonl")

    if args.only_cub and out_path.exists():
        report = json.loads(out_path.read_text(encoding="utf-8"))
        model_dir = resolve_model_path("clip_b16")
        model, processor, loras = load_local_vl_backbone(
            model_dir, device=device, dtype=dtype, inject_lora=True, rank=8, alpha=16.0, last_n_layers=6
        )
        controller = DualStateAdapterController(model, param_mode="lora", lora_modules=loras)

        cub_tr, cub_te, cub_classes = load_cub200(data_root)
        cub_prompts = [f"a photo of a {c}, a type of bird." for c in cub_classes]
        cub_proto = encode_texts(model, processor, cub_prompts, device=device, model_type="clip")
        gal_cub = [(p, y, "clean", 0) for p, y in cub_tr]
        corrs = ("gaussian_noise", "gaussian_blur", "contrast", "pixelate")
        chunk = len(cub_te) // len(corrs)
        stream_cub = []
        for ci, c in enumerate(corrs):
            sl = cub_te[ci * chunk : (ci + 1) * chunk if ci < len(corrs) - 1 else len(cub_te)]
            stream_cub.extend([(p, y, c, 3) for p, y in sl])

        print_stage(1, 3, "Recomputing CUB-200-C trajectory, 7-way ablation, and 30-pt sensitivity")
        traj_cub = record_tta_trajectory(
            model=model, controller=controller, gallery_items=gal_cub, stream_items=stream_cub,
            query_items=stream_cub, prototypes=cub_proto, objective="zeroshot_sar", lr=5e-5, batch_size=64,
            device=device, dtype=dtype, no_tqdm=args.no_tqdm, log_interval=args.log_interval, seed=42,
        )
        report["cub200_c_ablation_sensitivity"] = run_ablation_and_sensitivity("cub200_c", traj_cub, device=device)

        print_stage(2, 3, "Recomputing CUB-200-C sequential 5-seed robustness (uniform within-corruption shuffle)")
        cub_seq_runs = {}
        for seed in DEFAULT_SEEDS:
            rng = random.Random(seed)
            seq_cub = []
            for ci, c in enumerate(corrs):
                sl = cub_te[ci * chunk : (ci + 1) * chunk if ci < len(corrs) - 1 else len(cub_te)]
                c_items = [(p, y, c, 3) for p, y in sl]
                rng.shuffle(c_items)
                seq_cub.extend(c_items)
            cub_seq_runs[f"seed_{seed}"] = eval_order_run(
                f"cub_seq_seed_{seed}", model, controller, gal_cub, seq_cub, stream_cub, cub_proto,
                device, dtype, objective="zeroshot_sar", lr=5e-5, model_type="clip", seed=seed,
                no_tqdm=args.no_tqdm, log_interval=args.log_interval,
            )
        report.setdefault("sequential_5seeds", {})["cub200_c_clip_b16"] = cub_seq_runs
        report.setdefault("sequential_5seeds_summary", {})["cub200_c_clip_b16_seq"] = _summarize_seed_runs(cub_seq_runs, include_mv=True)

        print_stage(3, 3, "Recomputing CUB-200-C i.i.d. 5-seed robustness")
        cub_iid_runs = {}
        for seed in DEFAULT_SEEDS:
            rng = random.Random(seed)
            shuf = list(stream_cub)
            rng.shuffle(shuf)
            cub_iid_runs[f"seed_{seed}"] = eval_order_run(
                f"cub_clip_b16_s{seed}", model, controller, gal_cub, shuf, stream_cub, cub_proto,
                device, dtype, objective="zeroshot_sar", lr=5e-5, model_type="clip", seed=seed,
                no_tqdm=args.no_tqdm, log_interval=args.log_interval,
            )
        report.setdefault("multibench_5seeds", {})["cub200_c_clip_b16"] = cub_iid_runs
        report.setdefault("multibench_5seeds_summary", {})["cub200_c_clip_b16"] = _summarize_seed_runs(cub_iid_runs, include_mv=True)

        del model, processor, loras, controller
        torch.cuda.empty_cache()
        report["cub_recompute_elapsed_sec"] = round(time.perf_counter() - t0, 1)
        report["run_meta"] = collect_run_metadata(seed=42, repo_root=ROOT)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\n[DONE] Updated all CUB-200-C ablation/sensitivity/5-seed blocks -> {out_path} ({report['cub_recompute_elapsed_sec']}s)", flush=True)
        return

    if args.extend_to_5seeds and out_path.exists():
        report = json.loads(out_path.read_text(encoding="utf-8"))
        model_dir = resolve_model_path("clip_b16")
        model, processor, loras = load_local_vl_backbone(
            model_dir, device=device, dtype=dtype, inject_lora=True, rank=8, alpha=16.0, last_n_layers=6
        )
        controller = DualStateAdapterController(model, param_mode="lora", lora_modules=loras)

        by_dom, dn_classes = load_domainnet(data_root)
        dn_prompts = [f"a photo or drawing of a {c.replace('_', ' ')}." for c in dn_classes]
        dn_proto = encode_texts(model, processor, dn_prompts, device=device, model_type="clip")
        gal_real = [(p, y, "clean", 0) for p, y in by_dom["real"]["train"]]
        stream_fwd = [(p, y, "clean", 0) for dom in ("clipart", "painting", "sketch") for p, y in by_dom[dom]["train"]]
        qry_dn = [(p, y, "clean", 0) for dom in ("clipart", "painting", "sketch") for p, y in by_dom[dom]["test"]]

        cub_tr, cub_te, cub_classes = load_cub200(data_root)
        cub_prompts = [f"a photo of a {c}, a type of bird." for c in cub_classes]
        cub_proto = encode_texts(model, processor, cub_prompts, device=device, model_type="clip")
        gal_cub = [(p, y, "clean", 0) for p, y in cub_tr]
        corrs = ("gaussian_noise", "gaussian_blur", "contrast", "pixelate")
        chunk = len(cub_te) // len(corrs)
        stream_cub = []
        for ci, c in enumerate(corrs):
            sl = cub_te[ci * chunk : (ci + 1) * chunk if ci < len(corrs) - 1 else len(cub_te)]
            stream_cub.extend([(p, y, c, 3) for p, y in sl])

        seq_src = report.get("sequential_5seeds") or report.get("sequential_3seeds") or {}
        dn_seq_runs = dict(seq_src.get("domainnet_clip_b16", {}))
        for seed in DEFAULT_SEEDS:
            sk = f"seed_{seed}"
            if sk in dn_seq_runs:
                continue
            rng = random.Random(seed)
            seq_stream = []
            for dom in ("clipart", "painting", "sketch"):
                dom_items = [(p, y, "clean", 0) for p, y in by_dom[dom]["train"]]
                if seed != 42:
                    rng.shuffle(dom_items)
                seq_stream.extend(dom_items)
            dn_seq_runs[sk] = eval_order_run(
                f"dn_seq_seed_{seed}", model, controller, gal_real, seq_stream, qry_dn, dn_proto,
                device, dtype, no_tqdm=args.no_tqdm, log_interval=args.log_interval, seed=seed,
            )

        cub_seq_runs = dict(seq_src.get("cub200_c_clip_b16", {}))
        for seed in DEFAULT_SEEDS:
            sk = f"seed_{seed}"
            if sk in cub_seq_runs:
                continue
            rng = random.Random(seed)
            seq_cub = []
            for ci, c in enumerate(corrs):
                sl = cub_te[ci * chunk : (ci + 1) * chunk if ci < len(corrs) - 1 else len(cub_te)]
                c_items = [(p, y, c, 3) for p, y in sl]
                rng.shuffle(c_items)
                seq_cub.extend(c_items)
            cub_seq_runs[sk] = eval_order_run(
                f"cub_seq_seed_{seed}", model, controller, gal_cub, seq_cub, stream_cub, cub_proto,
                device, dtype, objective="zeroshot_sar", lr=5e-5, model_type="clip", seed=seed,
                no_tqdm=args.no_tqdm, log_interval=args.log_interval,
            )

        iid_src = report.get("domainnet_iid_5seeds") or report.get("domainnet_iid_3seeds") or {}
        iid_runs = dict(iid_src)
        for seed in DEFAULT_SEEDS:
            sk = f"seed_{seed}"
            if sk in iid_runs:
                continue
            rng = random.Random(seed)
            shuffled = list(stream_fwd)
            rng.shuffle(shuffled)
            iid_runs[sk] = eval_order_run(
                f"iid_seed_{seed}", model, controller, gal_real, shuffled, qry_dn, dn_proto,
                device, dtype, no_tqdm=args.no_tqdm, log_interval=args.log_interval, seed=seed,
            )

        del model, processor, loras, controller
        torch.cuda.empty_cache()

        mb_src = report.get("multibench_5seeds") or report.get("multibench_3seeds") or {}
        mb_runs, mb_sum = run_multibench_5seeds(
            data_root=data_root, device=device, dtype=dtype,
            no_tqdm=args.no_tqdm, log_interval=args.log_interval,
            seeds=DEFAULT_SEEDS, existing_runs=mb_src,
        )

        for legacy_k in (
            "sequential_3seeds", "sequential_3seeds_summary",
            "domainnet_iid_3seeds", "domainnet_iid_3seeds_summary",
            "multibench_3seeds", "multibench_3seeds_summary",
        ):
            report.pop(legacy_k, None)

        report["sequential_5seeds"] = {
            "domainnet_clip_b16": dn_seq_runs,
            "cub200_c_clip_b16": cub_seq_runs,
        }
        report["sequential_5seeds_summary"] = {
            "domainnet_clip_b16_seq": _summarize_seed_runs(dn_seq_runs, include_mv=True),
            "cub200_c_clip_b16_seq": _summarize_seed_runs(cub_seq_runs, include_mv=True),
        }
        report["domainnet_iid_5seeds"] = iid_runs
        report["domainnet_iid_5seeds_summary"] = _summarize_seed_runs(iid_runs, include_mv=True)
        report["multibench_5seeds"] = mb_runs
        report["multibench_5seeds_summary"] = mb_sum
        report["multiseed_elapsed_sec"] = round(time.perf_counter() - t0, 1)
        report["run_meta"] = collect_run_metadata(seed=42, repo_root=ROOT)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\n[DONE] Extended all 6 protocols to 5 seeds -> {out_path} ({report['multiseed_elapsed_sec']}s)", flush=True)
        return

    if args.append_multiseed and out_path.exists():
        report = json.loads(out_path.read_text(encoding="utf-8"))
        mb_runs, mb_sum = run_multibench_5seeds(
            data_root=data_root, device=device, dtype=dtype,
            no_tqdm=args.no_tqdm, log_interval=args.log_interval,
        )
        report["multibench_5seeds"] = mb_runs
        report["multibench_5seeds_summary"] = mb_sum
        report["multiseed_elapsed_sec"] = round(time.perf_counter() - t0, 1)
        report["run_meta"] = collect_run_metadata(seed=42, repo_root=ROOT)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\n[DONE] Appended multi-benchmark 5-seed results -> {out_path} ({report['multiseed_elapsed_sec']}s)", flush=True)
        return

    model_dir = resolve_model_path("clip_b16")
    model, processor, loras = load_local_vl_backbone(
        model_dir, device=device, dtype=dtype, inject_lora=True, rank=8, alpha=16.0, last_n_layers=6
    )
    controller = DualStateAdapterController(model, param_mode="lora", lora_modules=loras)

    # 1) DomainNet forward trajectory + ablation & sensitivity
    print_stage(1, 3, "DomainNet (CLIP-B/16 LoRA) trajectory, 7-way ablation, and sensitivity sweep")
    by_dom, dn_classes = load_domainnet(data_root)
    dn_prompts = [f"a photo or drawing of a {c.replace('_', ' ')}." for c in dn_classes]
    dn_proto = encode_texts(model, processor, dn_prompts, device=device, model_type="clip")
    gal_real = [(p, y, "clean", 0) for p, y in by_dom["real"]["train"]]
    stream_fwd = [(p, y, "clean", 0) for dom in ("clipart", "painting", "sketch") for p, y in by_dom[dom]["train"]]
    qry_dn = [(p, y, "clean", 0) for dom in ("clipart", "painting", "sketch") for p, y in by_dom[dom]["test"]]

    traj_dn = record_tta_trajectory(
        model=model, controller=controller, gallery_items=gal_real, stream_items=stream_fwd,
        query_items=qry_dn, prototypes=dn_proto, objective="zeroshot_sar", lr=3e-4, batch_size=64,
        device=device, dtype=dtype, no_tqdm=args.no_tqdm, log_interval=args.log_interval, seed=42,
    )
    dn_abl = run_ablation_and_sensitivity("domainnet", traj_dn, device=device)
    logger.log(1, {"domainnet_atlas_adj_mAP": dn_abl["ablation_7way"]["7_atlas_bc_full"]["t20_adjoint"]["mAP"]}, extra={"stage": "ablations_dn"})

    # 2) CUB-200-C trajectory + ablation & sensitivity
    print_stage(2, 3, "CUB-200-C (CLIP-B/16 LoRA) trajectory, 7-way ablation, and sensitivity sweep")
    cub_tr, cub_te, cub_classes = load_cub200(data_root)
    cub_prompts = [f"a photo of a {c}, a type of bird." for c in cub_classes]
    cub_proto = encode_texts(model, processor, cub_prompts, device=device, model_type="clip")
    gal_cub = [(p, y, "clean", 0) for p, y in cub_tr]
    corrs = ("gaussian_noise", "gaussian_blur", "contrast", "pixelate")
    chunk = len(cub_te) // len(corrs)
    stream_cub = []
    for ci, c in enumerate(corrs):
        sl = cub_te[ci * chunk : (ci + 1) * chunk if ci < len(corrs) - 1 else len(cub_te)]
        stream_cub.extend([(p, y, c, 3) for p, y in sl])

    traj_cub = record_tta_trajectory(
        model=model, controller=controller, gallery_items=gal_cub, stream_items=stream_cub,
        query_items=stream_cub, prototypes=cub_proto, objective="zeroshot_sar", lr=5e-5, batch_size=64,
        device=device, dtype=dtype, no_tqdm=args.no_tqdm, log_interval=args.log_interval, seed=42,
    )
    cub_abl = run_ablation_and_sensitivity("cub200_c", traj_cub, device=device)
    logger.log(2, {"cub200_c_atlas_adj_mAP": cub_abl["ablation_7way"]["7_atlas_bc_full"]["t20_adjoint"]["mAP"]}, extra={"stage": "ablations_cub"})

    # 3) Order, Sequential-Order 5-Seed & Shuffled i.i.d. 5-Seed Robustness on DomainNet & CUB-200-C
    print_stage(3, 3, "DomainNet & CUB-200-C stream-order, sequential 5-seed, and i.i.d. 5-seed robustness")
    stream_rev = [(p, y, "clean", 0) for dom in ("sketch", "painting", "clipart") for p, y in by_dom[dom]["train"]]
    rev_run = eval_order_run(
        "reverse_S_P_C", model, controller, gal_real, stream_rev, qry_dn, dn_proto,
        device, dtype, no_tqdm=args.no_tqdm, log_interval=args.log_interval, seed=42,
    )

    # Sequential-order 5-seed (preserves non-stationary domain transitions C->P->S, varies LoRA init + within-domain order)
    dn_seq_runs = {}
    for seed in DEFAULT_SEEDS:
        rng = random.Random(seed)
        seq_stream = []
        for dom in ("clipart", "painting", "sketch"):
            dom_items = [(p, y, "clean", 0) for p, y in by_dom[dom]["train"]]
            if seed != 42:
                rng.shuffle(dom_items)
            seq_stream.extend(dom_items)
        dn_seq_runs[f"seed_{seed}"] = eval_order_run(
            f"dn_seq_seed_{seed}", model, controller, gal_real, seq_stream, qry_dn, dn_proto,
            device, dtype, no_tqdm=args.no_tqdm, log_interval=args.log_interval, seed=seed,
        )

    cub_seq_runs = {}
    for seed in DEFAULT_SEEDS:
        rng = random.Random(seed)
        seq_cub = []
        for ci, c in enumerate(corrs):
            sl = cub_te[ci * chunk : (ci + 1) * chunk if ci < len(corrs) - 1 else len(cub_te)]
            c_items = [(p, y, c, 3) for p, y in sl]
            rng.shuffle(c_items)
            seq_cub.extend(c_items)
        cub_seq_runs[f"seed_{seed}"] = eval_order_run(
            f"cub_seq_seed_{seed}", model, controller, gal_cub, seq_cub, stream_cub, cub_proto,
            device, dtype, objective="zeroshot_sar", lr=5e-5, model_type="clip", seed=seed,
            no_tqdm=args.no_tqdm, log_interval=args.log_interval,
        )

    seq_summary = {
        "domainnet_clip_b16_seq": _summarize_seed_runs(dn_seq_runs, include_mv=True),
        "cub200_c_clip_b16_seq": _summarize_seed_runs(cub_seq_runs, include_mv=True),
    }

    iid_runs = {}
    for seed in DEFAULT_SEEDS:
        rng = random.Random(seed)
        shuffled = list(stream_fwd)
        rng.shuffle(shuffled)
        iid_runs[f"seed_{seed}"] = eval_order_run(
            f"iid_seed_{seed}", model, controller, gal_real, shuffled, qry_dn, dn_proto,
            device, dtype, no_tqdm=args.no_tqdm, log_interval=args.log_interval, seed=seed,
        )

    iid_summary = _summarize_seed_runs(iid_runs, include_mv=True)

    del model, processor, loras, controller
    torch.cuda.empty_cache()

    report = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "peak_vram_mb": round(gpu_peak_mem_mb(), 1),
        "domainnet_ablation_sensitivity": dn_abl,
        "cub200_c_ablation_sensitivity": cub_abl,
        "domainnet_order_reverse": rev_run,
        "sequential_5seeds": {
            "domainnet_clip_b16": dn_seq_runs,
            "cub200_c_clip_b16": cub_seq_runs,
        },
        "sequential_5seeds_summary": seq_summary,
        "domainnet_iid_5seeds": iid_runs,
        "domainnet_iid_5seeds_summary": iid_summary,
        "run_meta": collect_run_metadata(seed=42, repo_root=ROOT),
    }
    if args.include_multiseed:
        mb_runs, mb_sum = run_multibench_5seeds(
            data_root=data_root, device=device, dtype=dtype,
            no_tqdm=args.no_tqdm, log_interval=args.log_interval,
        )
        report["multibench_5seeds"] = mb_runs
        report["multibench_5seeds_summary"] = mb_sum
        report["elapsed_sec"] = round(time.perf_counter() - t0, 1)

    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved full ablation/sensitivity/seed suite -> {out_path} ({report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
