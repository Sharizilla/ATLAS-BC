"""Trajectory evolution, geometry diagnostics, qualitative case studies, and cross-backbone baselines.

Runs on a single RTX 3090 with a fixed ATLAS-BC preset (gamma=0.65, kappa_max=3.0, M=8):
  Part 1: Long-Horizon Trajectory Evolution (mAP(t) vs step t) on DomainNet (230 steps) &
          CUB-200-C (91 steps) comparing Chained Polar (step-to-step DeltaR_t chaining,
          validating Proposition 1(3) O(1)), Global M=1, QDC Gaussian OT (CoLLAs'25),
          Ortho-Residual Adapter (ECCV'24), Drift-Adapter MLP (EMNLP'25), Naive Piecewise, and ATLAS-BC.
          Also exports:
            - `outputs/geometry_diagnostics.json`: singular value spectrum, pairwise cosine
              cone-expansion histograms, and per-chart residual rotation norms for publication figures.
            - `outputs/qualitative_cases.json`: Top-5 retrieval case studies on DomainNet
              (Clipart/Painting/Sketch -> Real) & CUB-200-C contrasting Global M=1 / MLP / ATLAS-BC.
  Part 2: Cross-Backbone & Cross-Benchmark New-Baseline Matrix (DomainNet SigLIP2, DomainNet DINOv2,
          Flickr30K-C CLIP-B/16, ROxford5k-C CLIP-B/16) with ChainedPolar, QDCGaussianOT, OrthoResidual.
  Part 3: Missing Main-Table Cell: CUB-200-C on SigLIP 2 Base (768-D, LoRA) with all 10 methods.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.atlas_transport import (
    ChainedPolarAligner,
    DriftAdapterMLP,
    GlobalOneHopPolar,
    HierarchicalNonRigidAtlas,
    NaivePiecewisePolar,
    OrthoResidualAdapter,
    QDCGaussianOT,
    spherical_kmeans_pp,
)
from core.drift_metrics import compute_retrieval_metrics
from core.encoders import load_local_vl_backbone
from core.paths import get_data_root, get_default_transport_config, get_out_dir, resolve_model_path
from core.progress import (
    AdaptiveProgress,
    add_progress_args,
    collect_run_metadata,
    print_stage,
    reset_gpu_peak_mem,
    seed_everything,
    silence_external_progress,
)
from core.tta_engine import DualStateAdapterController, extract_image_emb, tta_step
from scripts.run_extended_benchmarks import (
    ParquetBytesDataset,
    compute_qrel_metrics,
    encode_bytes_images,
    load_roxford5k,
)
from scripts.run_streaming_benchmarks import (
    CorruptedImageListDataset,
    build_vision_transform,
    encode_images,
    encode_texts,
    load_cub200,
    load_domainnet,
    load_flickr30k,
)


def build_competitor_methods(dim: int, z0_warmup: torch.Tensor, device: str) -> Dict[str, object]:
    tcfg = get_default_transport_config()
    models: Dict[str, object] = {
        "chained_polar": ChainedPolarAligner(dim=dim, step_ridge=0.01, ns_steps=int(tcfg["ns_steps"]), device=device),
        "global_m1": GlobalOneHopPolar(dim=dim, device=device),
        "qdc_gaussian_ot": QDCGaussianOT(dim=dim, beta=float(tcfg["beta"]), reg=0.05, device=device),
        "ortho_residual": OrthoResidualAdapter(dim=dim, lr=1e-3, steps_per_batch=10, device=device),
        "drift_adapter_mlp": DriftAdapterMLP(dim=dim, hidden_dim=256, lr=3e-3, steps_per_batch=3, device=device),
        "naive_piecewise": NaivePiecewisePolar(
            dim=dim,
            num_charts=int(tcfg["num_charts"]),
            beta=float(tcfg["beta"]),
            ns_steps=int(tcfg["ns_steps"]),
            center_cone=bool(tcfg["center_cone"]),
            device=device,
        ),
        "atlas_bc": HierarchicalNonRigidAtlas(dim=dim, device=device),
    }
    models["naive_piecewise"].fit_anchors(z0_warmup, seed=42)
    models["atlas_bc"].fit_anchors(z0_warmup, seed=42)
    return models


@torch.no_grad()
def _mean_offdiag_cos(z: torch.Tensor, max_n: int = 1024) -> float:
    x = F.normalize(z[:max_n].float(), dim=-1)
    sim = x @ x.T
    n = x.shape[0]
    mask = ~torch.eye(n, dtype=torch.bool, device=x.device)
    return float(sim[mask].mean().item())


def _to_portable_data_path(p: Path) -> str:
    parts = p.parts
    for marker in ("domainnet", "cub200", "flickr30k", "mscoco5k", "roxford5k", "sop"):
        if marker in parts:
            idx = parts.index(marker)
            return Path(*parts[idx:]).as_posix()
    return p.name


@torch.no_grad()
def extract_qualitative_cases(
    bench_name: str,
    qry_items: Sequence[Tuple[Path, int, str, int]],
    gal_items: Sequence[Tuple[Path, int, str, int]],
    class_names: Sequence[str],
    gal_z0: torch.Tensor,
    qry_embs: Dict[str, torch.Tensor],
    qry_domains: Optional[Sequence[str]] = None,
    max_cases: int = 12,
    top_k: int = 5,
) -> List[Dict[str, object]]:
    """Mine real high-contrast Top-5 retrieval examples where ATLAS-BC wins at Rank-1."""
    g = F.normalize(gal_z0.float(), dim=-1)
    gal_y = torch.tensor([y for _, y, _, _ in gal_items], device=g.device)
    qry_y = torch.tensor([y for _, y, _, _ in qry_items], device=g.device)

    topk_idx: Dict[str, torch.Tensor] = {}
    topk_val: Dict[str, torch.Tensor] = {}
    hits_r1: Dict[str, torch.Tensor] = {}
    hits_r5_cnt: Dict[str, torch.Tensor] = {}
    for mname, q_e in qry_embs.items():
        q = F.normalize(q_e.float().to(g.device), dim=-1)
        sim = q @ g.T
        vals, idx = torch.topk(sim, k=top_k, dim=-1)
        topk_idx[mname] = idx.cpu()
        topk_val[mname] = vals.cpu()
        match = gal_y[idx] == qry_y.unsqueeze(1)
        hits_r1[mname] = match[:, 0].cpu()
        hits_r5_cnt[mname] = match.sum(dim=1).cpu()

    # Priority 1: ATLAS-BC Rank-1 hit AND >=3/5 Top-5 hits, while BOTH Global M=1 & Drift-Adapter MLP miss Rank-1
    # Priority 2: ATLAS-BC Rank-1 hit while Global M=1 OR MLP misses Rank-1 and ATLAS beats Global Top-5 count
    n_q = len(qry_items)
    cands_p1, cands_p2 = [], []
    for i in range(n_q):
        if not bool(hits_r1["atlas_bc_adj"][i]):
            continue
        a5 = int(hits_r5_cnt["atlas_bc_adj"][i])
        g1 = bool(hits_r1["global_m1"][i])
        m1 = bool(hits_r1["drift_adapter_mlp"][i])
        g5 = int(hits_r5_cnt["global_m1"][i])
        if (not g1) and (not m1) and a5 >= 3:
            cands_p1.append((a5 - g5, i))
        elif (not g1 or not m1) and a5 > g5:
            cands_p2.append((a5 - g5, i))

    cands_p1.sort(reverse=True)
    cands_p2.sort(reverse=True)
    ordered = [i for _, i in cands_p1] + [i for _, i in cands_p2]

    # Diversify across domains (if provided) and classes
    selected: List[int] = []
    seen_cls = set()
    dom_counts: Dict[str, int] = {}
    per_dom_cap = max(2, max_cases // max(len(set(qry_domains)), 1)) if qry_domains else max_cases

    for i in ordered:
        lbl = qry_items[i][1]
        if lbl in seen_cls:
            continue
        dom = qry_domains[i] if qry_domains else qry_items[i][2]
        if qry_domains and dom_counts.get(dom, 0) >= per_dom_cap:
            continue
        selected.append(i)
        seen_cls.add(lbl)
        dom_counts[dom] = dom_counts.get(dom, 0) + 1
        if len(selected) >= max_cases:
            break

    cases = []
    for i in selected:
        q_path, q_lbl, q_corr, _ = qry_items[i]
        dom = qry_domains[i] if qry_domains else q_corr
        rec: Dict[str, object] = {
            "benchmark": bench_name,
            "query_idx": i,
            "query_path": _to_portable_data_path(Path(q_path)),
            "query_label": int(q_lbl),
            "query_class": class_names[q_lbl] if q_lbl < len(class_names) else str(q_lbl),
            "query_domain_or_corruption": dom,
            "methods": {},
        }
        for mname in qry_embs:
            idxs = topk_idx[mname][i].tolist()
            vals = topk_val[mname][i].tolist()
            top5 = []
            for gi, sc in zip(idxs, vals):
                gp, gl, _, _ = gal_items[gi]
                top5.append(
                    {
                        "gallery_path": _to_portable_data_path(Path(gp)),
                        "label": int(gl),
                        "class": class_names[gl] if gl < len(class_names) else str(gl),
                        "score": round(float(sc), 4),
                        "correct": bool(gl == q_lbl),
                    }
                )
            rec["methods"][mname] = {
                "r1_correct": bool(hits_r1[mname][i]),
                "top5_hits": int(hits_r5_cnt[mname][i]),
                "top5": top5,
            }
        cases.append(rec)
    return cases


@torch.no_grad()
def extract_failure_cases(
    bench_name: str,
    qry_items: Sequence[Tuple[Path, int, str, int]],
    gal_items: Sequence[Tuple[Path, int, str, int]],
    class_names: Sequence[str],
    gal_z0: torch.Tensor,
    qry_embs: Dict[str, torch.Tensor],
    qry_domains: Optional[Sequence[str]] = None,
    max_cases: int = 4,
    top_k: int = 5,
) -> List[Dict[str, object]]:
    """Mine real failure cases where ATLAS-BC misses Rank-1 (<= 1/5 Top-5 hits)."""
    g = F.normalize(gal_z0.float(), dim=-1)
    gal_y = torch.tensor([y for _, y, _, _ in gal_items], device=g.device)
    qry_y = torch.tensor([y for _, y, _, _ in qry_items], device=g.device)

    topk_idx: Dict[str, torch.Tensor] = {}
    topk_val: Dict[str, torch.Tensor] = {}
    hits_r1: Dict[str, torch.Tensor] = {}
    hits_r5_cnt: Dict[str, torch.Tensor] = {}
    for mname, q_e in qry_embs.items():
        q = F.normalize(q_e.float().to(g.device), dim=-1)
        sim = q @ g.T
        vals, idx = torch.topk(sim, k=top_k, dim=-1)
        topk_idx[mname] = idx.cpu()
        topk_val[mname] = vals.cpu()
        match = gal_y[idx] == qry_y.unsqueeze(1)
        hits_r1[mname] = match[:, 0].cpu()
        hits_r5_cnt[mname] = match.sum(dim=1).cpu()

    # Prefer hard cases where ATLAS-BC Adjoint fails (<=1/5 hits) and Global >= ATLAS or Source-only also fails
    cands = []
    for i in range(len(qry_items)):
        if bool(hits_r1["atlas_bc_adj"][i]):
            continue
        a5 = int(hits_r5_cnt["atlas_bc_adj"][i])
        g5 = int(hits_r5_cnt["global_m1"][i])
        if a5 <= 1:
            cands.append((g5 - a5, -a5, i))
    cands.sort(reverse=True)

    selected: List[int] = []
    seen_cls = set()
    for _, _, i in cands:
        lbl = qry_items[i][1]
        if lbl in seen_cls:
            continue
        selected.append(i)
        seen_cls.add(lbl)
        if len(selected) >= max_cases:
            break

    cases = []
    for i in selected:
        q_path, q_lbl, q_corr, _ = qry_items[i]
        dom = qry_domains[i] if qry_domains else q_corr
        rec: Dict[str, object] = {
            "benchmark": bench_name,
            "query_idx": i,
            "query_path": _to_portable_data_path(Path(q_path)),
            "query_label": int(q_lbl),
            "query_class": class_names[q_lbl] if q_lbl < len(class_names) else str(q_lbl),
            "query_domain_or_corruption": dom,
            "methods": {},
        }
        for mname in qry_embs:
            idxs = topk_idx[mname][i].tolist()
            vals = topk_val[mname][i].tolist()
            top5 = []
            for gi, sc in zip(idxs, vals):
                gp, gl, _, _ = gal_items[gi]
                top5.append(
                    {
                        "gallery_path": _to_portable_data_path(Path(gp)),
                        "label": int(gl),
                        "class": class_names[gl] if gl < len(class_names) else str(gl),
                        "score": round(float(sc), 4),
                        "correct": bool(gl == q_lbl),
                    }
                )
            rec["methods"][mname] = {
                "r1_correct": bool(hits_r1[mname][i]),
                "top5_hits": int(hits_r5_cnt[mname][i]),
                "top5": top5,
            }
        cases.append(rec)
    return cases


@torch.no_grad()
def extract_geometry_viz_data(
    atlas: HierarchicalNonRigidAtlas,
    mlp: DriftAdapterMLP,
    g_m1: GlobalOneHopPolar,
    gal_z0: torch.Tensor,
    qry_z0: torch.Tensor,
    qry_zt: torch.Tensor,
    device: str,
) -> Dict[str, object]:
    """Export real singular spectrum, cone-expansion cosine histograms, and chart rotation norms."""
    eye = torch.eye(atlas.dim, device=device, dtype=torch.float32)
    bc = 1.0 - atlas.beta**atlas.step
    c_hat = atlas.c_t0 / bc
    g0_hat = atlas.g_00 / bc
    reg_g = atlas.global_ridge / atlas.dim
    w_raw = eye + torch.linalg.solve(g0_hat + reg_g * eye, c_hat.T - g0_hat).T

    s_raw = torch.linalg.svdvals(w_raw).cpu().tolist()
    s_cond = torch.linalg.svdvals(atlas.p_glob_02t).cpu().tolist()

    # Pairwise cosine histograms across 4,000 random pairs
    torch.manual_seed(42)
    n_pairs = 4000
    qi = torch.randint(0, qry_z0.shape[0], (n_pairs,), device=device)
    gi = torch.randint(0, gal_z0.shape[0], (n_pairs,), device=device)
    qi2 = (qi + torch.randint(1, max(qry_z0.shape[0], 2), (n_pairs,), device=device)) % max(qry_z0.shape[0], 1)

    gz0 = F.normalize(gal_z0.to(device).float(), dim=-1)
    qz0 = F.normalize(qry_z0.to(device).float(), dim=-1)
    qzt = F.normalize(qry_zt.to(device).float(), dim=-1)
    q_adj = atlas.map_t_to_0_adjoint(qzt)
    q_mlp = mlp.map_t_to_0(qzt)
    q_glob = g_m1.map_t_to_0(qzt)

    bins = torch.linspace(-0.2, 1.0, 49)

    def _hist(a: torch.Tensor, b: torch.Tensor, idx_a: torch.Tensor, idx_b: torch.Tensor) -> Dict[str, object]:
        sims = (a[idx_a] * b[idx_b]).sum(dim=-1).cpu()
        counts = torch.histc(sims, bins=48, min=-0.2, max=1.0).tolist()
        return {
            "mean": round(float(sims.mean().item()), 4),
            "std": round(float(sims.std().item()), 4),
            "counts": [int(c) for c in counts],
        }

    # Per-chart local residual rotation RMS deviation ||Q_m - I||_F / sqrt(d)
    chart_rms = (
        (atlas.w_loc_02t - eye.unsqueeze(0)).norm("fro", dim=(-2, -1)) / math.sqrt(atlas.dim)
    ).cpu().tolist()
    chart_spec = torch.linalg.matrix_norm(atlas.w_loc_02t - eye.unsqueeze(0), ord=2, dim=(-2, -1)).cpu().tolist()

    return {
        "dim": atlas.dim,
        "singular_values_raw": [round(x, 5) for x in s_raw],
        "singular_values_conditioned": [round(x, 5) for x in s_cond],
        "hist_bin_edges": [round(float(x), 4) for x in bins.tolist()],
        "cosine_histograms": {
            "source_z0_vs_g0": _hist(qz0, gz0, qi, gi),
            "adapted_zt_vs_g0_nocomp": _hist(qzt, gz0, qi, gi),
            "global_m1_vs_g0": _hist(q_glob, gz0, qi, gi),
            "drift_adapter_mlp_vs_g0": _hist(q_mlp, gz0, qi, gi),
            "atlas_bc_adj_vs_g0": _hist(q_adj, gz0, qi, gi),
            "cone_z0_vs_z0_self": _hist(qz0, qz0, qi, qi2),
            "cone_zt_vs_zt_self": _hist(qzt, qzt, qi, qi2),
        },
        "per_chart_local_dev_rms": [round(x, 5) for x in chart_rms],
        "per_chart_local_dev_spec": [round(x, 5) for x in chart_spec],
    }


def run_trajectory_benchmark(
    bench_name: str,
    model: torch.nn.Module,
    controller: DualStateAdapterController,
    gal_items: Sequence[Tuple[Path, int, str, int]],
    stream_items: Sequence[Tuple[Path, int, str, int]],
    qry_items: Sequence[Tuple[Path, int, str, int]],
    prototypes: torch.Tensor,
    objective: str,
    lr: float,
    batch_size: int,
    eval_every: int,
    oracle_steps: Sequence[int],
    device: str,
    dtype: torch.dtype,
    model_type: str = "clip",
    class_names: Optional[Sequence[str]] = None,
    qry_domains: Optional[Sequence[str]] = None,
    export_geometry: bool = False,
    no_tqdm: bool = False,
    log_interval: int = 10,
    all_oracle_steps: bool = True,
) -> Tuple[Dict[str, object], List[Dict[str, object]], Optional[Dict[str, object]]]:
    reset_gpu_peak_mem()
    t0 = time.perf_counter()
    seed_everything(42)
    controller.reset()
    controller.set_frozen()

    gal_z0, gal_y = encode_images(model, gal_items, batch_size=128, device=device, dtype=dtype, model_type=model_type)
    qry_z0, qry_y = encode_images(model, qry_items, batch_size=128, device=device, dtype=dtype, model_type=model_type)
    dim = gal_z0.shape[-1]
    gal_z0_d = gal_z0.to(device)
    qry_z0_d = qry_z0.to(device)

    methods = build_competitor_methods(dim=dim, z0_warmup=gal_z0_d, device=device)
    optimizer = torch.optim.AdamW(controller.trainable_params, lr=lr, weight_decay=1e-4)
    stream_ds = CorruptedImageListDataset(stream_items, build_vision_transform(model_type))
    stream_loader = DataLoader(stream_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    proto_dev = prototypes.to(device)
    total_steps = len(stream_loader)

    src_m = compute_retrieval_metrics(qry_z0_d, gal_z0_d, qry_y, gal_y)
    src_cone = _mean_offdiag_cos(qry_z0_d)
    boundary_set = set(oracle_steps) | {total_steps}
    eval_set = set(range(eval_every, total_steps, eval_every)) | boundary_set
    oracle_set = set(eval_set) if all_oracle_steps else boundary_set

    trajectory: List[Dict[str, object]] = [
        {
            "step": 0,
            "pair_cos": 1.0,
            "cone_cos_zt": round(src_cone, 4),
            "atlas_cond": 1.0,
            "oracle_reindexed": src_m,
            "nocomp": src_m,
            **{k: src_m for k in ("chained_polar", "global_m1", "qdc_gaussian_ot", "ortho_residual", "drift_adapter_mlp", "naive_piecewise", "atlas_bc_adj", "atlas_bc_02t")},
        }
    ]

    pbar = AdaptiveProgress(stream_loader, total=len(stream_loader), desc=f"traj:{bench_name}", unit="batch", no_tqdm=no_tqdm, log_interval=log_interval)
    for step_idx, (imgs, _, _) in enumerate(pbar, start=1):
        imgs = imgs.to(device, dtype=dtype, non_blocking=True)
        # Authentic previous-step state z_{t-1} right before gradient update for ChainedPolar
        controller.set_adapted()
        with torch.no_grad():
            z_prev_b = extract_image_emb(model, imgs).detach()

        z0_b, zt_b, info = tta_step(
            model=model, controller=controller, optimizer=optimizer,
            pixel_values=imgs, objective=objective, prototypes=proto_dev,
        )

        # Update all 7 methods online
        methods["chained_polar"].update_step(z_prev_b, zt_b)
        for name in ("global_m1", "qdc_gaussian_ot", "ortho_residual", "drift_adapter_mlp", "naive_piecewise", "atlas_bc"):
            methods[name].update(z0_b, zt_b)

        if step_idx in eval_set:
            controller.set_adapted()
            qry_zt, _ = encode_images(model, qry_items, batch_size=128, device=device, dtype=dtype, model_type=model_type)
            qry_zt_d = qry_zt.to(device)

            point: Dict[str, object] = {
                "step": step_idx,
                "pair_cos": round(float((qry_z0_d * qry_zt_d).sum(dim=-1).mean().item()), 4),
                "cone_cos_zt": round(_mean_offdiag_cos(qry_zt_d), 4),
                "atlas_cond": round(methods["atlas_bc"].diagnostics()["global_cond_02t"], 3),
                "nocomp": compute_retrieval_metrics(qry_zt_d, gal_z0_d, qry_y, gal_y),
            }
            if step_idx in oracle_set:
                gal_zt_ora, _ = encode_images(model, gal_items, batch_size=128, device=device, dtype=dtype, model_type=model_type)
                point["oracle_reindexed"] = compute_retrieval_metrics(qry_zt_d, gal_zt_ora.to(device), qry_y, gal_y)

            for name in ("chained_polar", "global_m1", "qdc_gaussian_ot", "ortho_residual", "drift_adapter_mlp", "naive_piecewise"):
                q0 = methods[name].map_t_to_0(qry_zt_d)
                point[name] = compute_retrieval_metrics(q0, gal_z0_d, qry_y, gal_y)

            q_adj = methods["atlas_bc"].map_t_to_0_adjoint(qry_zt_d)
            g_02t = methods["atlas_bc"].map_0_to_t(gal_z0_d)
            point["atlas_bc_adj"] = compute_retrieval_metrics(q_adj, gal_z0_d, qry_y, gal_y)
            point["atlas_bc_pullback"] = compute_retrieval_metrics(methods["atlas_bc"].map_t_to_0(qry_zt_d), gal_z0_d, qry_y, gal_y)
            point["atlas_bc_02t"] = compute_retrieval_metrics(qry_zt_d, g_02t, qry_y, gal_y)
            trajectory.append(point)

            print(
                f"  [{bench_name} t={step_idx:3d}/{total_steps}] cos={point['pair_cos']:.3f} | "
                f"Chain={point['chained_polar']['mAP']:5.2f} Glob={point['global_m1']['mAP']:5.2f} "
                f"QDC={point['qdc_gaussian_ot']['mAP']:5.2f} Orth={point['ortho_residual']['mAP']:5.2f} "
                f"MLP={point['drift_adapter_mlp']['mAP']:5.2f} ATLAS={point['atlas_bc_adj']['mAP']:5.2f}",
                flush=True,
            )

    # Final step qualitative cases & geometry viz data
    controller.set_adapted()
    qry_zt_final, _ = encode_images(model, qry_items, batch_size=128, device=device, dtype=dtype, model_type=model_type)
    qry_zt_d = qry_zt_final.to(device)

    cases = []
    failures = []
    if class_names is not None:
        qry_embs = {
            "source_eta0": qry_z0_d,
            "nocomp": qry_zt_d,
            "chained_polar": methods["chained_polar"].map_t_to_0(qry_zt_d),
            "global_m1": methods["global_m1"].map_t_to_0(qry_zt_d),
            "qdc_gaussian_ot": methods["qdc_gaussian_ot"].map_t_to_0(qry_zt_d),
            "drift_adapter_mlp": methods["drift_adapter_mlp"].map_t_to_0(qry_zt_d),
            "atlas_bc_adj": methods["atlas_bc"].map_t_to_0_adjoint(qry_zt_d),
        }
        cases = extract_qualitative_cases(
            bench_name=bench_name, qry_items=qry_items, gal_items=gal_items,
            class_names=class_names, gal_z0=gal_z0_d, qry_embs=qry_embs,
            qry_domains=qry_domains, max_cases=12 if bench_name == "domainnet" else 6,
        )
        failures = extract_failure_cases(
            bench_name=bench_name, qry_items=qry_items, gal_items=gal_items,
            class_names=class_names, gal_z0=gal_z0_d, qry_embs=qry_embs,
            qry_domains=qry_domains, max_cases=4,
        )

    geom = None
    if export_geometry:
        geom = extract_geometry_viz_data(
            atlas=methods["atlas_bc"], mlp=methods["drift_adapter_mlp"], g_m1=methods["global_m1"],
            gal_z0=gal_z0_d, qry_z0=qry_z0_d, qry_zt=qry_zt_d, device=device,
        )

    report = {
        "benchmark": bench_name,
        "model_type": model_type,
        "total_steps": total_steps,
        "source_only_eta0": src_m,
        "source_cone_cos": round(src_cone, 4),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "trajectory": trajectory,
        "final": trajectory[-1],
        "failure_cases": failures,
    }
    return report, cases, geom


def run_extra_baselines_single(
    bench_name: str,
    model: torch.nn.Module,
    controller: DualStateAdapterController,
    gal_items,
    stream_items,
    qry_items,
    prototypes: torch.Tensor,
    objective: str,
    lr: float,
    batch_size: int,
    device: str,
    dtype: torch.dtype,
    model_type: str,
    is_bytes: bool = False,
    rel_matrix: Optional[torch.Tensor] = None,
    extra_text_gallery: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    no_tqdm: bool = False,
    log_interval: int = 10,
) -> Dict[str, object]:
    """Run all 7 methods (incl. Chained, QDC, OrthoRes) cleanly on a single benchmark."""
    t0 = time.perf_counter()
    seed_everything(42)
    controller.reset()
    controller.set_frozen()

    if is_bytes:
        gal_z0, gal_y = encode_bytes_images(model, gal_items, batch_size=128, device=device, dtype=dtype, model_type=model_type)
        qry_z0, qry_y = encode_bytes_images(model, qry_items, batch_size=128, device=device, dtype=dtype, model_type=model_type)
        stream_ds = ParquetBytesDataset(stream_items, build_vision_transform(model_type))
    else:
        gal_z0, gal_y = encode_images(model, gal_items, batch_size=128, device=device, dtype=dtype, model_type=model_type)
        qry_z0, qry_y = encode_images(model, qry_items, batch_size=128, device=device, dtype=dtype, model_type=model_type)
        stream_ds = CorruptedImageListDataset(stream_items, build_vision_transform(model_type))

    dim = gal_z0.shape[-1]
    gal_z0_d = gal_z0.to(device)
    qry_z0_d = qry_z0.to(device)
    methods = build_competitor_methods(dim=dim, z0_warmup=gal_z0_d, device=device)

    optimizer = torch.optim.AdamW(controller.trainable_params, lr=lr, weight_decay=1e-4)
    stream_loader = DataLoader(stream_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    proto_dev = prototypes.to(device)

    mv_raw, mv_lbls = [], []
    mv_mapped: Dict[str, List[torch.Tensor]] = {k: [] for k in methods}

    pbar = AdaptiveProgress(
        stream_loader,
        total=len(stream_loader),
        desc=bench_name,
        unit="batch",
        no_tqdm=no_tqdm,
        log_interval=max(log_interval, 10),
    )
    for imgs, lbls, _ in pbar:
        imgs = imgs.to(device, dtype=dtype, non_blocking=True)
        controller.set_adapted()
        with torch.no_grad():
            z_prev_b = extract_image_emb(model, imgs).detach()
        z0_b, zt_b, _ = tta_step(
            model=model, controller=controller, optimizer=optimizer,
            pixel_values=imgs, objective=objective, prototypes=proto_dev,
        )
        mv_raw.append(zt_b.cpu())
        mv_lbls.append(lbls.long())
        methods["chained_polar"].update_step(z_prev_b, zt_b)
        mv_mapped["chained_polar"].append(methods["chained_polar"].map_t_to_0(zt_b).cpu())
        for name in ("global_m1", "qdc_gaussian_ot", "ortho_residual", "drift_adapter_mlp", "naive_piecewise", "atlas_bc"):
            methods[name].update(z0_b, zt_b)
            mv_mapped[name].append(methods[name].map_t_to_0(zt_b).cpu())

    controller.set_adapted()
    if is_bytes:
        qry_zt, _ = encode_bytes_images(model, qry_items, batch_size=128, device=device, dtype=dtype, model_type=model_type)
        gal_zt_ora, _ = encode_bytes_images(model, gal_items, batch_size=128, device=device, dtype=dtype, model_type=model_type)
    else:
        qry_zt, _ = encode_images(model, qry_items, batch_size=128, device=device, dtype=dtype, model_type=model_type)
        gal_zt_ora, _ = encode_images(model, gal_items, batch_size=128, device=device, dtype=dtype, model_type=model_type)

    qry_zt_d = qry_zt.to(device)
    gal_zt_d = gal_zt_ora.to(device)

    def _eval(q_e: torch.Tensor, g_e: torch.Tensor) -> Dict[str, float]:
        if rel_matrix is not None:
            return compute_qrel_metrics(q_e, g_e, rel_matrix)
        return compute_retrieval_metrics(q_e, g_e, qry_y, gal_y)

    t20: Dict[str, Dict[str, float]] = {
        "source_only_eta0": _eval(qry_z0_d, gal_z0_d),
        "oracle_reindexed": _eval(qry_zt_d, gal_zt_d),
        "nocomp": _eval(qry_zt_d, gal_z0_d),
    }
    fwd02t: Dict[str, Dict[str, float]] = {}
    cm_eval: Dict[str, Dict[str, Dict[str, float]]] = {}
    mv_eval: Dict[str, Dict[str, float]] = {}

    if rel_matrix is None:
        mv_y = torch.cat(mv_lbls, dim=0)
        mv_eval["nocomp_mv"] = compute_retrieval_metrics(qry_z0_d, torch.cat(mv_raw, dim=0).to(device), qry_y, mv_y)

    if extra_text_gallery is not None:
        txt_z0_d = extra_text_gallery[0].to(device)
        txt_y = extra_text_gallery[1]
        cm_eval["source_only_eta0"] = {
            "I2T": compute_retrieval_metrics(qry_z0_d, txt_z0_d, qry_y, txt_y),
            "T2I": compute_retrieval_metrics(txt_z0_d, qry_z0_d, txt_y, qry_y),
        }
        cm_eval["nocomp"] = {
            "I2T": compute_retrieval_metrics(qry_zt_d, txt_z0_d, qry_y, txt_y),
            "T2I": compute_retrieval_metrics(txt_z0_d, qry_zt_d, txt_y, qry_y),
            "T2I_MV": compute_retrieval_metrics(txt_z0_d, torch.cat(mv_raw, dim=0).to(device), txt_y, torch.cat(mv_lbls, dim=0)),
        }

    for name, tr in methods.items():
        q0 = tr.map_t_to_0(qry_zt_d)
        gt = tr.map_0_to_t(gal_z0_d)
        t20[name] = _eval(q0, gal_z0_d)
        fwd02t[name] = _eval(qry_zt_d, gt)
        if hasattr(tr, "map_t_to_0_adjoint"):
            q_adj = tr.map_t_to_0_adjoint(qry_zt_d)
            t20[f"{name}_adjoint"] = _eval(q_adj, gal_z0_d)
        if rel_matrix is None:
            mv_y = torch.cat(mv_lbls, dim=0)
            mv_eval[name] = compute_retrieval_metrics(qry_z0_d, torch.cat(mv_mapped[name], dim=0).to(device), qry_y, mv_y)
        if extra_text_gallery is not None:
            txt_z0_d = extra_text_gallery[0].to(device)
            txt_y = extra_text_gallery[1]
            cm_eval[name] = {
                "I2T": compute_retrieval_metrics(q0, txt_z0_d, qry_y, txt_y),
                "T2I": compute_retrieval_metrics(txt_z0_d, q0, txt_y, qry_y),
                "T2I_MV": compute_retrieval_metrics(txt_z0_d, torch.cat(mv_mapped[name], dim=0).to(device), txt_y, torch.cat(mv_lbls, dim=0)),
            }
            if hasattr(tr, "map_t_to_0_adjoint"):
                q_adj = tr.map_t_to_0_adjoint(qry_zt_d)
                cm_eval[f"{name}_adjoint"] = {
                    "I2T": compute_retrieval_metrics(q_adj, txt_z0_d, qry_y, txt_y),
                    "T2I": compute_retrieval_metrics(txt_z0_d, q_adj, txt_y, qry_y),
                }

    out = {
        "benchmark": bench_name,
        "model_type": model_type,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "pair_cos_end": round(float((qry_z0_d * qry_zt_d).sum(dim=-1).mean().item()), 4),
        "t20": t20,
        "02t": fwd02t,
        "mv_eval": mv_eval,
        "cross_modal": cm_eval,
    }
    if extra_text_gallery is not None:
        print(
            f"  [{bench_name}] I2T mAP: Chain={cm_eval['chained_polar']['I2T']['mAP']:.2f} "
            f"Glob={cm_eval['global_m1']['I2T']['mAP']:.2f} QDC={cm_eval['qdc_gaussian_ot']['I2T']['mAP']:.2f} "
            f"Orth={cm_eval['ortho_residual']['I2T']['mAP']:.2f} MLP={cm_eval['drift_adapter_mlp']['I2T']['mAP']:.2f} "
            f"ATLAS={cm_eval['atlas_bc']['I2T']['mAP']:.2f} | T2I_MV: Glob={cm_eval['global_m1']['T2I_MV']['mAP']:.2f} "
            f"QDC={cm_eval['qdc_gaussian_ot']['T2I_MV']['mAP']:.2f} ATLAS={cm_eval['atlas_bc']['T2I_MV']['mAP']:.2f}",
            flush=True,
        )
    else:
        print(
            f"  [{bench_name}] R1/mAP | Ora={t20['oracle_reindexed']['R@1']:.2f}/{t20['oracle_reindexed']['mAP']:.2f} "
            f"Chain={t20['chained_polar']['R@1']:.2f}/{t20['chained_polar']['mAP']:.2f} "
            f"Glob={t20['global_m1']['R@1']:.2f}/{t20['global_m1']['mAP']:.2f} "
            f"QDC={t20['qdc_gaussian_ot']['R@1']:.2f}/{t20['qdc_gaussian_ot']['mAP']:.2f} "
            f"Orth={t20['ortho_residual']['R@1']:.2f}/{t20['ortho_residual']['mAP']:.2f} "
            f"MLP={t20['drift_adapter_mlp']['R@1']:.2f}/{t20['drift_adapter_mlp']['mAP']:.2f} "
            f"ATLAS-Adj={t20['atlas_bc_adjoint']['R@1']:.2f}/{t20['atlas_bc_adjoint']['mAP']:.2f}",
            flush=True,
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Trajectory evolution, geometry viz, qualitative Top-5, and extra baselines.")
    parser.add_argument("--data_root", type=str, default=str(get_data_root()))
    parser.add_argument("--out_dir", type=str, default=str(get_out_dir()))
    parser.add_argument(
        "--only_matrix_keys",
        nargs="*",
        default=None,
        help="Optional subset of competitor_matrix keys to recompute in-place (e.g. domainnet_siglip2_b16 domainnet_dinov2_b14).",
    )
    parser.add_argument(
        "--only_part1",
        action="store_true",
        help="Run only Part 1 (trajectory evolution, geometry diagnostics, qualitative cases) without overwriting Part 2/3.",
    )
    parser.add_argument(
        "--sparse_oracle",
        action="store_true",
        help="Only evaluate Oracle at domain/corruption boundaries rather than at all trajectory checkpoints.",
    )
    add_progress_args(parser)
    args = parser.parse_args()

    seed_everything(42)
    silence_external_progress(args.no_tqdm)
    t_all = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    data_root = get_data_root(args.data_root)
    out_dir = get_out_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = collect_run_metadata(seed=42, repo_root=ROOT)

    # Load common datasets
    by_dom, dn_classes = load_domainnet(data_root)
    gal_real = [(p, y, "clean", 0) for p, y in by_dom["real"]["train"]]
    stream_dn = [(p, y, "clean", 0) for dom in ("clipart", "painting", "sketch") for p, y in by_dom[dom]["train"]]
    qry_dn, qry_dn_doms = [], []
    for dom in ("clipart", "painting", "sketch"):
        for p, y in by_dom[dom]["test"]:
            qry_dn.append((p, y, "clean", 0))
            qry_dn_doms.append(dom)

    cub_tr, cub_te, cub_classes = load_cub200(data_root)
    gal_cub = [(p, y, "clean", 0) for p, y in cub_tr]
    corrs = ("gaussian_noise", "gaussian_blur", "contrast", "pixelate")
    chunk_cub = len(cub_te) // len(corrs)
    stream_cub = []
    for ci, c in enumerate(corrs):
        sl = cub_te[ci * chunk_cub : (ci + 1) * chunk_cub if ci < len(corrs) - 1 else len(cub_te)]
        stream_cub.extend([(p, y, c, 3) for p, y in sl])

    if args.only_matrix_keys:
        mat_path = out_dir / "competitor_matrix.json"
        if not mat_path.exists():
            raise FileNotFoundError(f"--only_matrix_keys requires existing {mat_path}")
        extra_matrix = json.loads(mat_path.read_text(encoding="utf-8"))
        req = set(args.only_matrix_keys)
        dn_prompts = [f"a photo or drawing of a {c.replace('_', ' ')}." for c in dn_classes]
        if "domainnet_dinov2_b14" in req:
            seed_everything(42)
            dino_m, _, dino_l = load_local_vl_backbone(
                resolve_model_path("dinov2_b14"), device=device, dtype=dtype,
                inject_lora=True, rank=8, alpha=16.0, last_n_layers=6,
            )
            dino_ctrl = DualStateAdapterController(dino_m, param_mode="lora", lora_modules=dino_l)
            dino_ctrl.set_frozen()
            dino_gz0, _ = encode_images(dino_m, gal_real, batch_size=128, device=device, dtype=dtype, model_type="dinov2")
            dino_protos, _ = spherical_kmeans_pp(dino_gz0.to(device), num_charts=64, center_cone=False, seed=42)
            extra_matrix["domainnet_dinov2_b14"] = run_extra_baselines_single(
                bench_name="domainnet_dinov2_b14", model=dino_m, controller=dino_ctrl,
                gal_items=gal_real, stream_items=stream_dn, qry_items=qry_dn,
                prototypes=dino_protos, objective="pure_visual_proto", lr=8e-5, batch_size=64,
                device=device, dtype=dtype, model_type="dinov2",
                no_tqdm=args.no_tqdm, log_interval=args.log_interval,
            )
            del dino_m, dino_l, dino_ctrl
            torch.cuda.empty_cache()
        if "domainnet_siglip2_b16" in req:
            seed_everything(42)
            sig_m, sig_p, sig_l = load_local_vl_backbone(
                resolve_model_path("siglip2_b16"), device=device, dtype=dtype,
                inject_lora=True, rank=8, alpha=16.0, last_n_layers=6,
            )
            sig_ctrl = DualStateAdapterController(sig_m, param_mode="lora", lora_modules=sig_l)
            dn_proto_sig = encode_texts(sig_m, sig_p, dn_prompts, device=device, model_type="siglip")
            extra_matrix["domainnet_siglip2_b16"] = run_extra_baselines_single(
                bench_name="domainnet_siglip2_b16", model=sig_m, controller=sig_ctrl,
                gal_items=gal_real, stream_items=stream_dn, qry_items=qry_dn,
                prototypes=dn_proto_sig, objective="zeroshot_sar", lr=5e-5, batch_size=64,
                device=device, dtype=dtype, model_type="siglip",
                no_tqdm=args.no_tqdm, log_interval=args.log_interval,
            )
            del sig_m, sig_p, sig_l, sig_ctrl
            torch.cuda.empty_cache()
        extra_matrix["run_meta"] = meta
        mat_path.write_text(json.dumps(extra_matrix, indent=2) + "\n", encoding="utf-8")
        print(f"\nUpdated competitor_matrix keys {sorted(req)} -> {mat_path} ({time.perf_counter() - t_all:.1f}s)", flush=True)
        return

    # Part 1: Long-horizon trajectory evolution, geometry diagnostics, and qualitative cases (CLIP-B/16)
    print_stage(1, 3, "Trajectory evolution, geometry viz, and qualitative Top-5 cases (CLIP-B/16)")
    clip_m, clip_p, clip_l = load_local_vl_backbone(
        resolve_model_path("clip_b16"), device=device, dtype=dtype,
        inject_lora=True, rank=8, alpha=16.0, last_n_layers=6,
    )
    clip_ctrl = DualStateAdapterController(clip_m, param_mode="lora", lora_modules=clip_l)

    dn_prompts = [f"a photo or drawing of a {c.replace('_', ' ')}." for c in dn_classes]
    dn_proto_clip = encode_texts(clip_m, clip_p, dn_prompts, device=device, model_type="clip")

    rep_traj_dn, cases_dn, geom_dn = run_trajectory_benchmark(
        bench_name="domainnet", model=clip_m, controller=clip_ctrl,
        gal_items=gal_real, stream_items=stream_dn, qry_items=qry_dn,
        prototypes=dn_proto_clip, objective="zeroshot_sar", lr=3e-4, batch_size=64,
        eval_every=15, oracle_steps=(77, 153), device=device, dtype=dtype,
        model_type="clip", class_names=dn_classes, qry_domains=qry_dn_doms, export_geometry=True,
        no_tqdm=args.no_tqdm, log_interval=args.log_interval, all_oracle_steps=(not args.sparse_oracle),
    )

    cub_prompts = [f"a photo of a {c}, a type of bird." for c in cub_classes]
    cub_proto_clip = encode_texts(clip_m, clip_p, cub_prompts, device=device, model_type="clip")
    rep_traj_cub, cases_cub, _ = run_trajectory_benchmark(
        bench_name="cub200_c", model=clip_m, controller=clip_ctrl,
        gal_items=gal_cub, stream_items=stream_cub, qry_items=stream_cub,
        prototypes=cub_proto_clip, objective="zeroshot_sar", lr=5e-5, batch_size=64,
        eval_every=10, oracle_steps=(23, 46, 68), device=device, dtype=dtype,
        model_type="clip", class_names=cub_classes, qry_domains=None, export_geometry=False,
        no_tqdm=args.no_tqdm, log_interval=args.log_interval, all_oracle_steps=(not args.sparse_oracle),
    )

    dn_failures = rep_traj_dn.pop("failure_cases", [])
    cub_failures = rep_traj_cub.pop("failure_cases", [])
    (out_dir / "trajectory_evolution.json").write_text(
        json.dumps({"domainnet_clip_b16": rep_traj_dn, "cub200_c_clip_b16": rep_traj_cub, "run_meta": meta}, indent=2) + "\n",
        encoding="utf-8",
    )
    geom_out = dict(geom_dn) if isinstance(geom_dn, dict) else {}
    geom_out["run_meta"] = meta
    (out_dir / "geometry_diagnostics.json").write_text(
        json.dumps(geom_out, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "qualitative_cases.json").write_text(
        json.dumps(
            {
                "domainnet_cases": cases_dn,
                "cub200_c_cases": cases_cub,
                "domainnet_failure_cases": dn_failures,
                "cub200_c_failure_cases": cub_failures,
                "run_meta": meta,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"Saved trajectory evolution, geometry diagnostics, and {len(cases_dn)}+{len(cases_cub)} qualitative cases.", flush=True)
    if args.only_part1:
        del clip_m, clip_p, clip_l, clip_ctrl
        torch.cuda.empty_cache()
        print(f"Part 1 trajectory suite finished ({time.perf_counter() - t_all:.1f}s)", flush=True)
        return

    # Part 2: Cross-benchmark and cross-backbone competitor matrix
    print_stage(2, 3, "Cross-benchmark and cross-backbone competitor matrix (Chained, QDC, OrthoRes)")
    extra_matrix: Dict[str, object] = {}

    # 2a. Flickr30K-C CLIP-B/16
    fl_imgs, fl_caps, fl_cap_y = load_flickr30k(data_root)
    fl_txt_z0 = encode_texts(clip_m, clip_p, fl_caps, device=device, model_type="clip")
    fl_txt_y = torch.tensor(fl_cap_y, dtype=torch.long)
    fl_gal = [(p, y, "clean", 0) for p, y in fl_imgs]
    fl_stream = [(p, y, c, 3) for c in corrs for p, y in fl_imgs]
    fl_qry = [(p, y, corrs[i % len(corrs)], 3) for i, (p, y) in enumerate(fl_imgs)]
    extra_matrix["flickr30k_c_clip_b16"] = run_extra_baselines_single(
        bench_name="flickr30k_c_clip_b16", model=clip_m, controller=clip_ctrl,
        gal_items=fl_gal, stream_items=fl_stream, qry_items=fl_qry,
        prototypes=fl_txt_z0, objective="crossmodal_tcr", lr=3e-4, batch_size=64,
        device=device, dtype=dtype, model_type="clip", extra_text_gallery=(fl_txt_z0, fl_txt_y),
        no_tqdm=args.no_tqdm, log_interval=args.log_interval,
    )

    # 2b. ROxford5k-C CLIP-B/16 (pure visual, zero labels)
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
    extra_matrix["roxford5k_c_clip_b16"] = run_extra_baselines_single(
        bench_name="roxford5k_c_clip_b16", model=clip_m, controller=clip_ctrl,
        gal_items=rx_gal, stream_items=rx_stream, qry_items=rx_qry,
        prototypes=rx_protos, objective="pure_visual_proto", lr=8e-5, batch_size=64,
        device=device, dtype=dtype, model_type="clip", is_bytes=True, rel_matrix=rx_rel,
        no_tqdm=args.no_tqdm, log_interval=args.log_interval,
    )

    del clip_m, clip_p, clip_l, clip_ctrl
    torch.cuda.empty_cache()

    # DomainNet DINOv2-B/14 (pure visual)
    dino_m, _, dino_l = load_local_vl_backbone(
        resolve_model_path("dinov2_b14"), device=device, dtype=dtype,
        inject_lora=True, rank=8, alpha=16.0, last_n_layers=6,
    )
    dino_ctrl = DualStateAdapterController(dino_m, param_mode="lora", lora_modules=dino_l)
    dino_ctrl.set_frozen()
    dino_gz0, _ = encode_images(dino_m, gal_real, batch_size=128, device=device, dtype=dtype, model_type="dinov2")
    dino_protos, _ = spherical_kmeans_pp(dino_gz0.to(device), num_charts=64, center_cone=False, seed=42)
    extra_matrix["domainnet_dinov2_b14"] = run_extra_baselines_single(
        bench_name="domainnet_dinov2_b14", model=dino_m, controller=dino_ctrl,
        gal_items=gal_real, stream_items=stream_dn, qry_items=qry_dn,
        prototypes=dino_protos, objective="pure_visual_proto", lr=8e-5, batch_size=64,
        device=device, dtype=dtype, model_type="dinov2",
        no_tqdm=args.no_tqdm, log_interval=args.log_interval,
    )
    del dino_m, dino_l, dino_ctrl
    torch.cuda.empty_cache()

    # SigLIP 2 Base (768-D) on DomainNet + CUB-200-C
    print_stage(3, 3, "SigLIP 2 Base (768-D) on DomainNet (extra baselines) and CUB-200-C")
    sig_m, sig_p, sig_l = load_local_vl_backbone(
        resolve_model_path("siglip2_b16"), device=device, dtype=dtype,
        inject_lora=True, rank=8, alpha=16.0, last_n_layers=6,
    )
    sig_ctrl = DualStateAdapterController(sig_m, param_mode="lora", lora_modules=sig_l)

    dn_proto_sig = encode_texts(sig_m, sig_p, dn_prompts, device=device, model_type="siglip")
    extra_matrix["domainnet_siglip2_b16"] = run_extra_baselines_single(
        bench_name="domainnet_siglip2_b16", model=sig_m, controller=sig_ctrl,
        gal_items=gal_real, stream_items=stream_dn, qry_items=qry_dn,
        prototypes=dn_proto_sig, objective="zeroshot_sar", lr=5e-5, batch_size=64,
        device=device, dtype=dtype, model_type="siglip",
        no_tqdm=args.no_tqdm, log_interval=args.log_interval,
    )

    cub_proto_sig = encode_texts(sig_m, sig_p, cub_prompts, device=device, model_type="siglip")
    cub_sig_rep = run_extra_baselines_single(
        bench_name="cub200_c_siglip2_b16", model=sig_m, controller=sig_ctrl,
        gal_items=gal_cub, stream_items=stream_cub, qry_items=stream_cub,
        prototypes=cub_proto_sig, objective="zeroshot_sar", lr=5e-5, batch_size=64,
        device=device, dtype=dtype, model_type="siglip",
        no_tqdm=args.no_tqdm, log_interval=args.log_interval,
    )
    extra_matrix["cub200_c_siglip2_b16"] = cub_sig_rep
    cub_sig_out = dict(cub_sig_rep)
    cub_sig_out["run_meta"] = meta
    (out_dir / "cub200_c_siglip2_b16.json").write_text(json.dumps(cub_sig_out, indent=2) + "\n", encoding="utf-8")
    extra_out = dict(extra_matrix)
    extra_out["run_meta"] = meta
    (out_dir / "competitor_matrix.json").write_text(json.dumps(extra_out, indent=2) + "\n", encoding="utf-8")

    del sig_m, sig_p, sig_l, sig_ctrl
    torch.cuda.empty_cache()
    print(f"\nTrajectory, qualitative, and cross-backbone suite finished ({time.perf_counter() - t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
