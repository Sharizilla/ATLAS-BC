"""Real Partial Gallery Backfill vs. Zero-Reindexing ATLAS-BC Benchmark on RTX 3090.

Quantifies the exact accuracy vs. re-indexing wall-clock time / raw-image storage trade-off
across backfill fractions r in {0%, 5%, 10%, 25%, 50%, 75%, 100%} on:
  1. DomainNet (CLIP ViT-B/16 LoRA)
  2. CUB-200-C (CLIP ViT-B/16 LoRA)
  3. DomainNet (CLIP ViT-L/14 428M LoRA)

Compares four practical deployment strategies:
  - `naive_random_backfill`: refresh r% random gallery vectors to phi_t, leave (1-r)% at phi_0, query with z_t.
  - `global_m1_plus_random_backfill`: refresh r% random gallery vectors to phi_t, transport (1-r)% via Global M=1 (0->t).
  - `atlas_bc_0pct_adjoint`: Zero gallery refresh (0% backfill, 0s re-indexing, zero raw images retained), query G_0 via ATLAS-BC Adjoint.
  - `atlas_bc_hybrid_drift_backfill`: FastFill-style label-free drift-prioritized backfill (refresh top-r% highest-drift
    gallery items ranked by 1 - cos(g_0, T_{0->t}(g_0)), transport remaining (1-r)% via ATLAS-BC 0->t).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.atlas_transport import DriftAdapterMLP, GlobalOneHopPolar, HierarchicalNonRigidAtlas
from core.drift_metrics import compute_retrieval_metrics
from core.encoders import load_local_vl_backbone
from core.paths import get_data_root, get_out_dir, resolve_model_path
from core.progress import (
    AdaptiveProgress,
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

RATIOS = (0.0, 0.05, 0.10, 0.25, 0.50, 0.75, 1.0)


def evaluate_backfill_suite(
    bench_name: str,
    model_dir: str,
    gal_items: Sequence[Tuple[Path, int, str, int]],
    stream_items: Sequence[Tuple[Path, int, str, int]],
    qry_items: Sequence[Tuple[Path, int, str, int]],
    prompts: Sequence[str],
    lr: float,
    batch_size: int,
    imgs_per_sec_1m: float,
    device: str,
    dtype: torch.dtype,
    no_tqdm: bool = False,
    log_interval: int = 10,
) -> Dict[str, object]:
    reset_gpu_peak_mem()
    seed_everything(42)
    t0 = time.perf_counter()
    model, proc, loras = load_local_vl_backbone(
        model_dir, device=device, dtype=dtype, inject_lora=True, rank=8, alpha=16.0, last_n_layers=6
    )
    ctrl = DualStateAdapterController(model, param_mode="lora", lora_modules=loras)
    seed_everything(42)
    ctrl.reset()
    ctrl.set_frozen()

    proto = encode_texts(model, proc, prompts, device=device, model_type="clip")
    gal_z0, gal_y = encode_images(model, gal_items, batch_size=128, device=device, dtype=dtype, model_type="clip")
    qry_z0, qry_y = encode_images(model, qry_items, batch_size=128, device=device, dtype=dtype, model_type="clip")
    dim = gal_z0.shape[-1]

    gal_z0_d = gal_z0.to(device)
    qry_z0_d = qry_z0.to(device)

    g_m1 = GlobalOneHopPolar(dim=dim, device=device)
    atlas = HierarchicalNonRigidAtlas(dim=dim, device=device)
    atlas.fit_anchors(gal_z0_d, seed=42)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device == "cuda" else []):
        torch.manual_seed(42)
        mlp_fwd = DriftAdapterMLP(dim=dim, device=device)

    optimizer = torch.optim.AdamW(ctrl.trainable_params, lr=lr, weight_decay=1e-4)
    stream_ds = CorruptedImageListDataset(stream_items, build_vision_transform("clip"))
    stream_loader = DataLoader(stream_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    proto_dev = proto.to(device)

    for imgs, _, _ in AdaptiveProgress(stream_loader, total=len(stream_loader), desc=bench_name, unit="batch", no_tqdm=no_tqdm, log_interval=log_interval):
        imgs = imgs.to(device, dtype=dtype, non_blocking=True)
        z0_b, zt_b, _ = tta_step(model, ctrl, optimizer, imgs, objective="zeroshot_sar", prototypes=proto_dev)
        g_m1.update(z0_b, zt_b)
        atlas.update(z0_b, zt_b)
        # Train forward 0->t residual MLP (predict target zt_b from legacy input z0_b)
        mlp_fwd.update(zt_b, z0_b)

    ctrl.set_adapted()
    qry_zt, _ = encode_images(model, qry_items, batch_size=128, device=device, dtype=dtype, model_type="clip")
    gal_zt, _ = encode_images(model, gal_items, batch_size=128, device=device, dtype=dtype, model_type="clip")

    qry_zt_d = qry_zt.to(device)
    gal_zt_d = gal_zt.to(device)

    # Precompute transported galleries and Adjoint query (0% backfill)
    gal_g1_02t = g_m1.map_0_to_t(gal_z0_d)
    gal_at_02t = atlas.map_0_to_t(gal_z0_d)
    gal_mlp_02t = mlp_fwd.map_t_to_0(gal_z0_d)
    q_at_adj = atlas.map_t_to_0_adjoint(qry_zt_d)

    src_m = compute_retrieval_metrics(qry_z0_d, gal_z0_d, qry_y, gal_y)
    ora_m = compute_retrieval_metrics(qry_zt_d, gal_zt_d, qry_y, gal_y)
    at_adj_0pct = compute_retrieval_metrics(q_at_adj, gal_z0_d, qry_y, gal_y)
    g1_0pct = compute_retrieval_metrics(g_m1.map_t_to_0(qry_zt_d), gal_z0_d, qry_y, gal_y)
    mlp_fwd_0pct = compute_retrieval_metrics(qry_zt_d, gal_mlp_02t, qry_y, gal_y)

    # Label-free drift priority scores (independent per operator)
    drift_score = 1.0 - (gal_z0_d * gal_at_02t).sum(dim=-1)
    drift_order = torch.argsort(drift_score, descending=True)
    drift_score_g1 = 1.0 - (gal_z0_d * gal_g1_02t).sum(dim=-1)
    drift_order_g1 = torch.argsort(drift_score_g1, descending=True)
    drift_score_mlp = 1.0 - (gal_z0_d * gal_mlp_02t).sum(dim=-1)
    drift_order_mlp = torch.argsort(drift_score_mlp, descending=True)

    # Deterministic random permutation (averaged over 3 random backfill masks for smooth zero-noise curves)
    n_g = gal_z0_d.shape[0]
    rand_perms = []
    for sd in (42, 123, 2026):
        gen = torch.Generator(device=device)
        gen.manual_seed(sd)
        rand_perms.append(torch.randperm(n_g, generator=gen, device=device))

    def _avg_metrics(ms: List[Dict[str, float]]) -> Dict[str, float]:
        keys = ms[0].keys()
        return {k: round(sum(x[k] for x in ms) / len(ms), 2) for k in keys}

    curves: Dict[str, Dict[str, object]] = {}
    for r in RATIOS:
        k_ref = int(round(r * n_g))
        r_key = f"{int(round(r * 100))}%"

        naive_runs, g1_rand_runs, mlp_rand_runs, at_rand_runs = [], [], [], []
        for perm in rand_perms:
            mask = torch.zeros(n_g, dtype=torch.bool, device=device)
            if k_ref > 0:
                mask[perm[:k_ref]] = True
            gal_naive = torch.where(mask.unsqueeze(1), gal_zt_d, gal_z0_d)
            gal_g1_hyb = torch.where(mask.unsqueeze(1), gal_zt_d, gal_g1_02t)
            gal_mlp_hyb = torch.where(mask.unsqueeze(1), gal_zt_d, gal_mlp_02t)
            gal_at_hyb = torch.where(mask.unsqueeze(1), gal_zt_d, gal_at_02t)

            naive_runs.append(compute_retrieval_metrics(qry_zt_d, gal_naive, qry_y, gal_y))
            g1_rand_runs.append(compute_retrieval_metrics(qry_zt_d, gal_g1_hyb, qry_y, gal_y))
            mlp_rand_runs.append(compute_retrieval_metrics(qry_zt_d, gal_mlp_hyb, qry_y, gal_y))
            at_rand_runs.append(compute_retrieval_metrics(qry_zt_d, gal_at_hyb, qry_y, gal_y))

        # Drift-prioritized (FastFill-style) backfill using each method's own drift estimate
        mask_p = torch.zeros(n_g, dtype=torch.bool, device=device)
        mask_p_g1 = torch.zeros(n_g, dtype=torch.bool, device=device)
        mask_p_mlp = torch.zeros(n_g, dtype=torch.bool, device=device)
        if k_ref > 0:
            mask_p[drift_order[:k_ref]] = True
            mask_p_g1[drift_order_g1[:k_ref]] = True
            mask_p_mlp[drift_order_mlp[:k_ref]] = True
        gal_naive_prio = torch.where(mask_p.unsqueeze(1), gal_zt_d, gal_z0_d)
        gal_g1_prio = torch.where(mask_p_g1.unsqueeze(1), gal_zt_d, gal_g1_02t)
        gal_mlp_prio = torch.where(mask_p_mlp.unsqueeze(1), gal_zt_d, gal_mlp_02t)
        gal_at_prio = torch.where(mask_p.unsqueeze(1), gal_zt_d, gal_at_02t)

        m_naive_prio = compute_retrieval_metrics(qry_zt_d, gal_naive_prio, qry_y, gal_y)
        m_g1_prio = compute_retrieval_metrics(qry_zt_d, gal_g1_prio, qry_y, gal_y)
        m_mlp_prio = compute_retrieval_metrics(qry_zt_d, gal_mlp_prio, qry_y, gal_y)
        m_at_prio = compute_retrieval_metrics(qry_zt_d, gal_at_prio, qry_y, gal_y)

        sec_1m = (r * 1_000_000.0) / imgs_per_sec_1m
        curves[r_key] = {
            "ratio": r,
            "reindex_1m_sec": round(sec_1m, 1),
            "reindex_1m_min": round(sec_1m / 60.0, 2),
            "naive_random": _avg_metrics(naive_runs),
            "naive_drift_prio": {k: round(v, 2) for k, v in m_naive_prio.items()},
            "global_m1_random": _avg_metrics(g1_rand_runs),
            "global_m1_drift_prio": {k: round(v, 2) for k, v in m_g1_prio.items()},
            "forward_mlp_random": _avg_metrics(mlp_rand_runs),
            "forward_mlp_drift_prio": {k: round(v, 2) for k, v in m_mlp_prio.items()},
            "atlas_bc_random": _avg_metrics(at_rand_runs),
            "atlas_bc_drift_prio": {k: round(v, 2) for k, v in m_at_prio.items()},
        }
        print(
            f"  [{bench_name} r={r_key:4s} ({sec_1m/60:5.2f}m/1M)] "
            f"Naive={curves[r_key]['naive_random']['mAP']:5.2f} | "
            f"FwdMLP+BF={curves[r_key]['forward_mlp_drift_prio']['mAP']:5.2f} | "
            f"Glob+BF={curves[r_key]['global_m1_drift_prio']['mAP']:5.2f} | "
            f"ATLAS+BF(prio)={curves[r_key]['atlas_bc_drift_prio']['mAP']:5.2f}",
            flush=True,
        )

    print(
        f"  [{bench_name} ZERO-REINDEX 0.0m] ATLAS-BC Adjoint={at_adj_0pct['R@1']:.2f}/{at_adj_0pct['mAP']:.2f} "
        f"| FwdMLP(0->t)={mlp_fwd_0pct['R@1']:.2f}/{mlp_fwd_0pct['mAP']:.2f} "
        f"| Global M=1={g1_0pct['R@1']:.2f}/{g1_0pct['mAP']:.2f} | Oracle(100%)={ora_m['R@1']:.2f}/{ora_m['mAP']:.2f}",
        flush=True,
    )

    del model, proc, loras, ctrl
    torch.cuda.empty_cache()

    return {
        "benchmark": bench_name,
        "imgs_per_sec_1m": imgs_per_sec_1m,
        "source_only": {k: round(v, 2) for k, v in src_m.items()},
        "oracle_100pct": {k: round(v, 2) for k, v in ora_m.items()},
        "global_m1_0pct": {k: round(v, 2) for k, v in g1_0pct.items()},
        "forward_mlp_02t_0pct": {k: round(v, 2) for k, v in mlp_fwd_0pct.items()},
        "atlas_bc_0pct_adjoint": {k: round(v, 2) for k, v in at_adj_0pct.items()},
        "curves": curves,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "peak_vram_mb": round(gpu_peak_mem_mb(), 1),
    }


def _resolve_measured_ips(out_dir: Path) -> Tuple[float, float]:
    """Read measured single-GPU throughput from 1M scalability & ViT-L/14 logs when available."""
    ips_b16, ips_l14 = 1184.0, 298.0
    p_sc = out_dir / "scalability_1m_benchmark.json"
    if p_sc.exists():
        try:
            d = json.loads(p_sc.read_text(encoding="utf-8"))
            ips_b16 = float(d["part_b_1m_end_to_end"]["reindex_cost_clip_b16"]["measured_gpu_throughput_imgs_per_sec"])
        except Exception:
            pass
    p_l14 = out_dir / "vitl14_throughput.json"
    if p_l14.exists():
        try:
            d = json.loads(p_l14.read_text(encoding="utf-8"))
            ips_l14 = float(d["imgs_per_sec"])
        except Exception:
            pass
    return ips_b16, ips_l14


def main() -> None:
    parser = argparse.ArgumentParser(description="Partial gallery backfill (0%-100%) vs zero-reindexing ATLAS-BC.")
    parser.add_argument("--data_root", type=str, default=str(get_data_root()))
    parser.add_argument("--out", type=str, default=str(get_out_dir() / "partial_backfill.json"))
    parser.add_argument("--only_keys", nargs="*", default=None, help="Optional subset of keys to recompute in-place.")
    add_progress_args(parser)
    args = parser.parse_args()

    seed_everything(42)
    silence_external_progress(args.no_tqdm)

    t_all = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    data_root = get_data_root(args.data_root)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ips_b16, ips_l14 = _resolve_measured_ips(out_path.parent)

    by_dom, dn_classes = load_domainnet(data_root)
    dn_prompts = [f"a photo or drawing of a {c.replace('_', ' ')}." for c in dn_classes]
    gal_real = [(p, y, "clean", 0) for p, y in by_dom["real"]["train"]]
    stream_dn = [(p, y, "clean", 0) for dom in ("clipart", "painting", "sketch") for p, y in by_dom[dom]["train"]]
    qry_dn = [(p, y, "clean", 0) for dom in ("clipart", "painting", "sketch") for p, y in by_dom[dom]["test"]]

    cub_tr, cub_te, cub_classes = load_cub200(data_root)
    cub_prompts = [f"a photo of a {c}, a type of bird." for c in cub_classes]
    gal_cub = [(p, y, "clean", 0) for p, y in cub_tr]
    corrs = ("gaussian_noise", "gaussian_blur", "contrast", "pixelate")
    chunk = len(cub_te) // len(corrs)
    stream_cub = []
    for ci, c in enumerate(corrs):
        sl = cub_te[ci * chunk : (ci + 1) * chunk if ci < len(corrs) - 1 else len(cub_te)]
        stream_cub.extend([(p, y, c, 3) for p, y in sl])

    if args.only_keys:
        res = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
        req = set(args.only_keys)
        if "domainnet_clip_b16" in req:
            print_stage(1, 3, f"Partial backfill DomainNet CLIP-B/16 (ips={ips_b16:.1f} img/s)")
            res["domainnet_clip_b16"] = evaluate_backfill_suite(
                "domainnet_clip_b16", resolve_model_path("clip_b16"),
                gal_real, stream_dn, qry_dn, dn_prompts, lr=3e-4, batch_size=64,
                imgs_per_sec_1m=ips_b16, device=device, dtype=dtype,
                no_tqdm=args.no_tqdm, log_interval=args.log_interval,
            )
        if "cub200_c_clip_b16" in req:
            print_stage(2, 3, f"Partial backfill CUB-200-C CLIP-B/16 (ips={ips_b16:.1f} img/s)")
            res["cub200_c_clip_b16"] = evaluate_backfill_suite(
                "cub200_c_clip_b16", resolve_model_path("clip_b16"),
                gal_cub, stream_cub, stream_cub, cub_prompts, lr=5e-5, batch_size=64,
                imgs_per_sec_1m=ips_b16, device=device, dtype=dtype,
                no_tqdm=args.no_tqdm, log_interval=args.log_interval,
            )
        if "domainnet_clip_l14" in req:
            print_stage(3, 3, f"Partial backfill DomainNet CLIP-L/14 (ips={ips_l14:.1f} img/s)")
            res["domainnet_clip_l14"] = evaluate_backfill_suite(
                "domainnet_clip_l14", resolve_model_path("clip_l14"),
                gal_real, stream_dn, qry_dn, dn_prompts, lr=1e-4, batch_size=32,
                imgs_per_sec_1m=ips_l14, device=device, dtype=dtype,
                no_tqdm=args.no_tqdm, log_interval=args.log_interval,
            )
        res["run_meta"] = collect_run_metadata(seed=42, repo_root=ROOT)
        out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"\n[DONE] Updated Partial Backfill keys {sorted(req)} -> {out_path}", flush=True)
        return

    print_stage(1, 3, f"Partial backfill DomainNet CLIP-B/16 (ips={ips_b16:.1f} img/s)")
    res_dn_b16 = evaluate_backfill_suite(
        "domainnet_clip_b16", resolve_model_path("clip_b16"),
        gal_real, stream_dn, qry_dn, dn_prompts, lr=3e-4, batch_size=64,
        imgs_per_sec_1m=ips_b16, device=device, dtype=dtype,
        no_tqdm=args.no_tqdm, log_interval=args.log_interval,
    )
    print_stage(2, 3, f"Partial backfill CUB-200-C CLIP-B/16 (ips={ips_b16:.1f} img/s)")
    res_cub_b16 = evaluate_backfill_suite(
        "cub200_c_clip_b16", resolve_model_path("clip_b16"),
        gal_cub, stream_cub, stream_cub, cub_prompts, lr=5e-5, batch_size=64,
        imgs_per_sec_1m=ips_b16, device=device, dtype=dtype,
        no_tqdm=args.no_tqdm, log_interval=args.log_interval,
    )
    print_stage(3, 3, f"Partial backfill DomainNet CLIP-L/14 (ips={ips_l14:.1f} img/s)")
    res_dn_l14 = evaluate_backfill_suite(
        "domainnet_clip_l14", resolve_model_path("clip_l14"),
        gal_real, stream_dn, qry_dn, dn_prompts, lr=1e-4, batch_size=32,
        imgs_per_sec_1m=ips_l14, device=device, dtype=dtype,
        no_tqdm=args.no_tqdm, log_interval=args.log_interval,
    )
    res = {
        "domainnet_clip_b16": res_dn_b16,
        "cub200_c_clip_b16": res_cub_b16,
        "domainnet_clip_l14": res_dn_l14,
        "total_elapsed_sec": round(time.perf_counter() - t_all, 1),
        "run_meta": collect_run_metadata(seed=42, repo_root=ROOT),
    }
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved Partial Backfill benchmark -> {out_path} ({res['total_elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
