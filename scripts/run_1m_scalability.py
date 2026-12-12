"""1M-Scale Vector Database Latency, Memory & Distractor Accuracy Benchmark.

Runs cleanly on a single RTX 3090 24 GB GPU:
  Part A: CUDA-event micro-benchmark of update(B=64), single-query adjoint(B=1),
          batched adjoint(B=64), and state VRAM across d in {512, 768, 1024} and
          M in {1, 4, 8, 16, 32}, plus Global M=1 and Drift-Adapter MLP baselines.
  Part B: Real 1,000,000-vector frozen legacy gallery (4,900 DomainNet Real +
          995,100 empirical-covariance cone-matched distractors in fp16 VRAM):
          - Measures end-to-end 1M ANN scan + ATLAS-BC query overhead (ms/query, QPS).
          - Measures real RTX 3090 image encoding throughput to quantify 1M re-indexing cost.
          - Evaluates 1M-scale retrieval accuracy (R@1, R@5, R@10, mAP@100) for Source-Only,
            NoComp, Global M=1, Drift-Adapter MLP, and ATLAS-BC Adjoint (zero re-indexing).
  Part C: Real FAISS 1M approximate nearest-neighbor (ANN) benchmarks
          (IVF1024-Flat, IVF1024-PQ64, HNSW32) when `faiss` is installed, reporting
          ANN Recall@10 vs. exact search, mAP@100, and query QPS without re-indexing.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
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
)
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
from core.tta_engine import DualStateAdapterController, extract_image_emb, tta_step
from scripts.run_streaming_benchmarks import (
    CorruptedImageListDataset,
    build_vision_transform,
    encode_images,
    encode_texts,
    load_domainnet,
)


def cuda_time_ms(fn, warmup: int = 10, iters: int = 40) -> Dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    p95_idx = min(len(times) - 1, int(0.95 * len(times)))
    return {
        "mean_ms": round(statistics.mean(times), 4),
        "median_ms": round(statistics.median(times), 4),
        "p95_ms": round(times[p95_idx], 4),
    }


def tensor_bytes_of_object(obj) -> int:
    total = 0
    seen = set()
    for v in vars(obj).values():
        if isinstance(v, torch.Tensor) and id(v) not in seen:
            seen.add(id(v))
            total += v.numel() * v.element_size()
        elif isinstance(v, torch.nn.Module):
            for p in v.parameters():
                if id(p) not in seen:
                    seen.add(id(p))
                    total += p.numel() * p.element_size()
            for b in v.buffers():
                if id(b) not in seen:
                    seen.add(id(b))
                    total += b.numel() * b.element_size()
    return total


def benchmark_latency_grid(device: str) -> Dict[str, object]:
    print("=== [Part A] CUDA Latency & Memory Scaling Grid (d x M) ===", flush=True)
    grid: Dict[str, Dict[str, object]] = {}
    torch.manual_seed(42)

    for d in (512, 768, 1024):
        z_warm = F.normalize(torch.randn(1024, d, device=device), dim=-1)
        z0_b = F.normalize(torch.randn(64, d, device=device), dim=-1)
        zt_b = F.normalize(z0_b + 0.15 * torch.randn(64, d, device=device), dim=-1)
        q1 = F.normalize(torch.randn(1, d, device=device), dim=-1)
        q64 = F.normalize(torch.randn(64, d, device=device), dim=-1)

        d_res: Dict[str, object] = {}

        # Baseline 1: Global M=1
        g1 = GlobalOneHopPolar(dim=d, device=device)
        upd_g = cuda_time_ms(lambda: g1.update(z0_b, zt_b), warmup=5, iters=30)
        q1_g = cuda_time_ms(lambda: g1.map_t_to_0(q1), warmup=10, iters=50)
        q64_g = cuda_time_ms(lambda: g1.map_t_to_0(q64), warmup=10, iters=50)
        d_res["global_m1"] = {
            "update_b64_ms": upd_g["mean_ms"],
            "query_b1_us": round(q1_g["mean_ms"] * 1000.0, 2),
            "query_b64_per_q_us": round(q64_g["mean_ms"] * 1000.0 / 64.0, 2),
            "state_mb": round(tensor_bytes_of_object(g1) / (1024**2), 3),
        }

        # Baseline 2: Drift-Adapter MLP
        mlp = DriftAdapterMLP(dim=d, hidden_dim=256, lr=3e-3, steps_per_batch=3, device=device)
        upd_m = cuda_time_ms(lambda: mlp.update(z0_b, zt_b), warmup=5, iters=30)
        q1_m = cuda_time_ms(lambda: mlp.map_t_to_0(q1), warmup=10, iters=50)
        q64_m = cuda_time_ms(lambda: mlp.map_t_to_0(q64), warmup=10, iters=50)
        d_res["drift_adapter_mlp"] = {
            "update_b64_ms": upd_m["mean_ms"],
            "query_b1_us": round(q1_m["mean_ms"] * 1000.0, 2),
            "query_b64_per_q_us": round(q64_m["mean_ms"] * 1000.0 / 64.0, 2),
            "state_mb": round(tensor_bytes_of_object(mlp) / (1024**2), 3),
        }

        # ATLAS-BC across M in {1, 4, 8, 16, 32}
        d_res["atlas_bc_by_M"] = {}
        for m_val in (1, 4, 8, 16, 32):
            tr = HierarchicalNonRigidAtlas(
                dim=d, num_charts=m_val, device=device
            )
            tr.fit_anchors(z_warm, seed=42)
            upd = cuda_time_ms(lambda: tr.update(z0_b, zt_b), warmup=5, iters=25)
            qa1 = cuda_time_ms(lambda: tr.map_t_to_0_adjoint(q1), warmup=10, iters=50)
            qa64 = cuda_time_ms(lambda: tr.map_t_to_0_adjoint(q64), warmup=10, iters=50)
            qp64 = cuda_time_ms(lambda: tr.map_t_to_0(q64), warmup=10, iters=50)
            d_res["atlas_bc_by_M"][str(m_val)] = {
                "update_b64_ms": upd["mean_ms"],
                "update_b64_p95_ms": upd["p95_ms"],
                "adjoint_b1_us": round(qa1["mean_ms"] * 1000.0, 2),
                "adjoint_b64_per_q_us": round(qa64["mean_ms"] * 1000.0 / 64.0, 2),
                "pullback_b64_per_q_us": round(qp64["mean_ms"] * 1000.0 / 64.0, 2),
                "state_mb": round(tensor_bytes_of_object(tr) / (1024**2), 3),
            }
            print(
                f"  d={d:4d} M={m_val:2d} | upd={upd['mean_ms']:6.2f}ms | adj(B=1)={qa1['mean_ms']*1e3:6.1f}us "
                f"| adj(B=64)={qa64['mean_ms']*1e3/64:5.2f}us/q | state={d_res['atlas_bc_by_M'][str(m_val)]['state_mb']:5.1f}MB",
                flush=True,
            )
        grid[f"d{d}"] = d_res
    return grid


@torch.no_grad()
def evaluate_1m_retrieval(
    queries: torch.Tensor,
    qry_y: torch.Tensor,
    gal_1m_fp16: torch.Tensor,
    real_gal_y: torch.Tensor,
    top_k: int = 100,
    q_chunk: int = 64,
    db_chunk: int = 250_000,
    return_top10: bool = False,
) -> Dict[str, float] | Tuple[Dict[str, float], np.ndarray]:
    """Exact top-K retrieval over a 1,000,000-vector fp16 GPU index (O(1) extra VRAM)."""
    device = gal_1m_fp16.device
    n_q = queries.shape[0]
    n_db = gal_1m_fp16.shape[0]
    n_real = real_gal_y.shape[0]

    # Pre-count total positives per class in real gallery
    real_y_dev = real_gal_y.to(device)
    qry_y_dev = qry_y.to(device)
    max_cls = int(max(real_y_dev.max().item(), qry_y_dev.max().item())) + 1
    class_counts = torch.bincount(real_y_dev, minlength=max_cls)

    r1_hits = 0.0
    r5_hits = 0.0
    r10_hits = 0.0
    ap_sum = 0.0
    valid_q = 0
    top10_chunks: List[np.ndarray] = []

    for qs in range(0, n_q, q_chunk):
        qe = min(qs + q_chunk, n_q)
        qb = queries[qs:qe].to(device=device, dtype=torch.float16)
        qy = qry_y_dev[qs:qe]

        best_scores = None
        best_indices = None
        for ds in range(0, n_db, db_chunk):
            de = min(ds + db_chunk, n_db)
            sim = qb @ gal_1m_fp16[ds:de].T  # [qc, db_chunk] in fp16
            vals, idx = torch.topk(sim, k=top_k, dim=-1)
            idx = idx + ds
            if best_scores is None:
                best_scores, best_indices = vals, idx
            else:
                comb_s = torch.cat([best_scores, vals], dim=-1)
                comb_i = torch.cat([best_indices, idx], dim=-1)
                top_s, sel = torch.topk(comb_s, k=top_k, dim=-1)
                best_scores = top_s
                best_indices = torch.gather(comb_i, 1, sel)

        if return_top10:
            top10_chunks.append(best_indices[:, :10].cpu().numpy())

        # Map indices: real items have label in [0..max_cls-1], distractors have label -1
        is_real = best_indices < n_real
        safe_idx = best_indices.clamp_max(n_real - 1)
        top_labels = torch.where(is_real, real_y_dev[safe_idx], torch.full_like(best_indices, -1))
        matches = (top_labels == qy.unsqueeze(1)).float()  # [qc, top_k]

        r1_hits += float(matches[:, :1].any(dim=1).float().sum().item())
        r5_hits += float(matches[:, :5].any(dim=1).float().sum().item())
        r10_hits += float(matches[:, :10].any(dim=1).float().sum().item())

        # Compute mAP@100 normalized by min(num_positives, top_k)
        ranks = torch.arange(1, top_k + 1, device=device, dtype=torch.float32).unsqueeze(0)
        cum_rel = matches.cumsum(dim=1)
        prec_at_k = cum_rel / ranks
        total_pos = class_counts[qy].clamp_min(1).clamp_max(top_k).float()
        ap_batch = (prec_at_k * matches).sum(dim=1) / total_pos
        ap_sum += float(ap_batch.sum().item())
        valid_q += (qe - qs)

    metrics = {
        "R@1": round(100.0 * r1_hits / valid_q, 2),
        "R@5": round(100.0 * r5_hits / valid_q, 2),
        "R@10": round(100.0 * r10_hits / valid_q, 2),
        "mAP@100": round(100.0 * ap_sum / valid_q, 2),
    }
    if return_top10:
        return metrics, np.concatenate(top10_chunks, axis=0)
    return metrics


def _score_ids_cpu(
    indices: np.ndarray,
    qry_y_np: np.ndarray,
    real_y_np: np.ndarray,
    class_counts_np: np.ndarray,
    exact_top10: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    n_q, top_k = indices.shape
    n_real = real_y_np.shape[0]
    valid_mask = (indices >= 0) & (indices < n_real)
    safe_idx = np.clip(indices, 0, n_real - 1)
    top_labels = np.where(valid_mask, real_y_np[safe_idx], -1)
    matches = (top_labels == qry_y_np[:, None]).astype(np.float32)

    r1 = float(matches[:, :1].any(axis=1).mean() * 100.0)
    r5 = float(matches[:, :5].any(axis=1).mean() * 100.0)
    r10 = float(matches[:, :10].any(axis=1).mean() * 100.0)

    ranks = np.arange(1, top_k + 1, dtype=np.float32)[None, :]
    cum_rel = np.cumsum(matches, axis=1)
    prec_at_k = cum_rel / ranks
    total_pos = np.clip(class_counts_np[qry_y_np], 1, top_k).astype(np.float32)
    map_100 = float(((prec_at_k * matches).sum(axis=1) / total_pos).mean() * 100.0)

    res = {
        "R@1": round(r1, 2),
        "R@5": round(r5, 2),
        "R@10": round(r10, 2),
        "mAP@100": round(map_100, 2),
    }
    if exact_top10 is not None:
        recalls = []
        for qi in range(n_q):
            ex_set = set(exact_top10[qi].tolist())
            ann_set = set(indices[qi, :10].tolist())
            recalls.append(len(ex_set & ann_set) / 10.0)
        res["ann_recall_at_10_vs_exact"] = round(100.0 * float(np.mean(recalls)), 2)
    return res


def benchmark_faiss_1m_ann(
    gal_1m_cpu: np.ndarray,
    real_gal_y: torch.Tensor,
    qry_y: torch.Tensor,
    qry_methods_cpu: Dict[str, np.ndarray],
    exact_top10: Dict[str, np.ndarray],
) -> Dict[str, object]:
    """Benchmark real FAISS 1M approximate nearest-neighbor indices (IVF-Flat, IVF-PQ, HNSW)."""
    try:
        import faiss
    except ImportError:
        print("  [FAISS] faiss not installed; skipping real ANN Part C benchmark.", flush=True)
        return {"available": False}

    print("=== [Part C] Real FAISS 1M ANN Benchmark (IVF1024-Flat, IVF1024-PQ64, HNSW32) ===", flush=True)
    n_db, dim = gal_1m_cpu.shape
    threads = min(os.cpu_count() or 8, 20)
    faiss.omp_set_num_threads(threads)

    real_y_np = real_gal_y.cpu().numpy()
    qry_y_np = qry_y.cpu().numpy()
    max_cls = int(max(real_y_np.max(), qry_y_np.max())) + 1
    class_counts_np = np.bincount(real_y_np, minlength=max_cls)

    # Uniformly sample 65,536 vectors spanning real + distractor space for IVF k-means training
    step_tr = max(n_db // 65536, 1)
    train_vecs = np.ascontiguousarray(gal_1m_cpu[::step_tr][:65536], dtype=np.float32)

    specs = [
        ("ivf1024_flat", "IVF1024,Flat", 32, 0),
        ("ivf1024_pq64", "IVF1024,PQ64", 32, 0),
        ("hnsw32", "HNSW32", 0, 64),
    ]

    results: Dict[str, object] = {
        "available": True,
        "faiss_version": getattr(faiss, "__version__", "unknown"),
        "omp_threads": threads,
        "num_vectors": int(n_db),
        "dim": int(dim),
        "indices": {},
    }

    q_bench_all = qry_methods_cpu["atlas_bc_adjoint"]
    q64_bench = np.ascontiguousarray(q_bench_all[:64], dtype=np.float32)
    q1_bench = np.ascontiguousarray(q_bench_all[:1], dtype=np.float32)

    for idx_key, factory_str, nprobe, ef_search in specs:
        t_build0 = time.perf_counter()
        if idx_key == "hnsw32":
            index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = 40
            index.hnsw.efSearch = ef_search
            est_mem_mb = round((n_db * dim * 4 + n_db * 32 * 2 * 4) / (1024**2), 1)
        else:
            index = faiss.index_factory(dim, factory_str, faiss.METRIC_INNER_PRODUCT)
            index.train(train_vecs)
            index.nprobe = nprobe
            est_mem_mb = round((n_db * 64) / (1024**2), 1) if "PQ64" in factory_str else round((n_db * dim * 4) / (1024**2), 1)

        index.add(gal_1m_cpu)
        build_sec = round(time.perf_counter() - t_build0, 2)

        probe_schedule = [nprobe, 128] if idx_key != "hnsw32" else [None]
        for cur_np in probe_schedule:
            if cur_np is not None:
                index.nprobe = cur_np
            out_key = f"{idx_key}_np{cur_np}" if (cur_np is not None and cur_np != nprobe) else idx_key
            lbl_suffix = f" np={cur_np}" if cur_np is not None else ""

            # Warmup & CPU query search timing
            _ = index.search(q64_bench, 100)
            b64_times = []
            for _ in range(15):
                ts = time.perf_counter()
                _ = index.search(q64_bench, 100)
                b64_times.append((time.perf_counter() - ts) * 1000.0)
            b1_times = []
            for qi in range(50):
                qv = np.ascontiguousarray(q_bench_all[qi : qi + 1], dtype=np.float32)
                ts = time.perf_counter()
                _ = index.search(qv, 100)
                b1_times.append((time.perf_counter() - ts) * 1000.0)
            b64_ms = round(statistics.mean(b64_times), 3)
            b1_ms = round(statistics.mean(b1_times), 3)
            qps_b64 = round(64.0 / (max(b64_ms, 1e-6) / 1000.0), 1)

            acc_by_method: Dict[str, object] = {}
            for mname, q_arr in qry_methods_cpu.items():
                _, ann_ids = index.search(q_arr, 100)
                acc_by_method[mname] = _score_ids_cpu(
                    ann_ids,
                    qry_y_np,
                    real_y_np,
                    class_counts_np,
                    exact_top10=exact_top10[mname],
                )

            at = acc_by_method["atlas_bc_adjoint"]
            gl = acc_by_method["global_m1_rigid"]
            mlp_m = acc_by_method["drift_adapter_mlp"]
            print(
                f"  [FAISS {factory_str:14s}{lbl_suffix:7s}] build={build_sec:5.1f}s mem~{est_mem_mb:6.1f}MB "
                f"B1={b1_ms:5.2f}ms B64={b64_ms:5.2f}ms ({qps_b64:7.1f} QPS) | "
                f"MLP mAP={mlp_m['mAP@100']:5.2f} Glob mAP={gl['mAP@100']:5.2f} "
                f"ATLAS mAP={at['mAP@100']:5.2f} (Recall@10 vs Exact={at['ann_recall_at_10_vs_exact']:5.1f}%)",
                flush=True,
            )

            results["indices"][out_key] = {
                "factory": factory_str,
                "nprobe": cur_np,
                "ef_search": ef_search if ef_search > 0 else None,
                "build_sec": build_sec,
                "est_index_mem_mb": est_mem_mb,
                "b1_search_ms": b1_ms,
                "b64_search_ms": b64_ms,
                "b64_qps": qps_b64,
                "methods": acc_by_method,
            }
        del index
        gc.collect()

    return results


def benchmark_1m_end_to_end(
    device: str,
    data_root: Optional[Path] = None,
    no_tqdm: bool = False,
    log_interval: int = 10,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    print("=== [Part B] Real 1,000,000-Vector Cone-Matched Index Benchmark ===", flush=True)
    dtype = torch.bfloat16
    data_root = get_data_root(str(data_root) if data_root is not None else None)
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

    # Measure real CLIP-B/16 image encoding throughput on RTX 3090 (bf16, B=128)
    controller.set_frozen()
    ds_bench = CorruptedImageListDataset(gal_real[:1280], build_vision_transform("clip"))
    loader_bench = DataLoader(ds_bench, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
    # Preload 8 batches onto GPU to measure pure GPU forward throughput (upper bound on speed, conservative for re-indexing savings)
    gpu_batches = []
    for imgs, _, _ in loader_bench:
        gpu_batches.append(imgs.to(device, dtype=dtype))
        if len(gpu_batches) >= 8:
            break
    torch.cuda.synchronize()
    t_enc0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(3):
            for b_im in gpu_batches:
                _ = extract_image_emb(model, b_im)
    torch.cuda.synchronize()
    t_enc_s = time.perf_counter() - t_enc0
    n_enc_imgs = 3 * sum(b.shape[0] for b in gpu_batches)
    imgs_per_sec_b16 = n_enc_imgs / t_enc_s
    reindex_1m_b16_sec = 1_000_000.0 / imgs_per_sec_b16
    del gpu_batches
    torch.cuda.empty_cache()

    # Encode frozen Real gallery & test queries, then run online DomainNet TTA stream
    gal_z0, gal_y = encode_images(model, gal_real, batch_size=128, device=device, dtype=dtype)
    qry_z0, qry_y = encode_images(model, qry_dn, batch_size=128, device=device, dtype=dtype)
    dim = gal_z0.shape[-1]

    g_m1 = GlobalOneHopPolar(dim=dim, device=device)
    mlp = DriftAdapterMLP(dim=dim, hidden_dim=256, lr=3e-3, steps_per_batch=3, device=device)
    atlas = HierarchicalNonRigidAtlas(dim=dim, device=device)
    atlas.fit_anchors(gal_z0.to(device), seed=42)

    optimizer = torch.optim.AdamW(controller.trainable_params, lr=3e-4, weight_decay=1e-4)
    stream_ds = CorruptedImageListDataset(stream_fwd, build_vision_transform("clip"))
    stream_loader = DataLoader(stream_ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    proto_dev = dn_proto.to(device)
    pbar = AdaptiveProgress(
        stream_loader,
        total=len(stream_loader),
        desc="1m_stream_tta",
        unit="batch",
        no_tqdm=no_tqdm,
        log_interval=max(log_interval, 20),
    )
    for imgs, _, _ in pbar:
        imgs = imgs.to(device, dtype=dtype, non_blocking=True)
        z0_b, zt_b, info = tta_step(model, controller, optimizer, imgs, objective="zeroshot_sar", prototypes=proto_dev)
        g_m1.update(z0_b, zt_b)
        mlp.update(z0_b, zt_b)
        atlas.update(z0_b, zt_b)
        pbar.set_postfix({"cos": info["pair_cos"], "mem_mb": round(gpu_peak_mem_mb(), 0)})

    controller.set_adapted()
    qry_zt, _ = encode_images(model, qry_dn, batch_size=128, device=device, dtype=dtype)
    gal_zt_ora, _ = encode_images(model, gal_real, batch_size=128, device=device, dtype=dtype)

    # Free backbone before allocating 1M fp16 index + 768-D fp16 timing index
    del model, optimizer, controller
    torch.cuda.empty_cache()

    # Build realistic 1,000,000 x 512 fp16 gallery: 4,900 real + 995,100 empirical-covariance cone-matched distractors
    n_total = 1_000_000
    n_real = gal_z0.shape[0]
    n_dist = n_total - n_real
    gal_real_d = gal_z0.to(device)
    mu = gal_real_d.mean(dim=0, keepdim=True)
    centered = gal_real_d - mu
    cov = (centered.T @ centered) / max(n_real - 1, 1) + 1e-4 * torch.eye(dim, device=device)
    chol = torch.linalg.cholesky(cov)

    gal_1m = torch.empty((n_total, dim), device=device, dtype=torch.float16)
    gal_1m[:n_real] = gal_real_d.half()
    torch.manual_seed(2026)
    chunk_gen = 100_000
    for s in range(0, n_dist, chunk_gen):
        e = min(s + chunk_gen, n_dist)
        eps = torch.randn(e - s, dim, device=device)
        syn = F.normalize(mu + eps @ chol.T, dim=-1)
        gal_1m[n_real + s : n_real + e] = syn.half()

    index_512_mb = round(gal_1m.numel() * gal_1m.element_size() / (1024**2), 1)
    print(f"  Built 1,000,000 x {dim} fp16 cone-matched frozen index ({index_512_mb} MB VRAM)", flush=True)

    # Measure 1M exact top-100 scan latency + ATLAS-BC Adjoint overhead (B=1 and B=64)
    q1_d = qry_zt[:1].to(device)
    q64_d = qry_zt[:64].to(device)

    def _scan_only(q_fp16):
        s = q_fp16 @ gal_1m.T
        return torch.topk(s, k=100, dim=-1)

    scan_b1 = cuda_time_ms(lambda: _scan_only(q1_d.half()), warmup=5, iters=30)
    proj_b1 = cuda_time_ms(lambda: atlas.map_t_to_0_adjoint(q1_d), warmup=10, iters=50)
    e2e_b1 = cuda_time_ms(lambda: _scan_only(atlas.map_t_to_0_adjoint(q1_d).half()), warmup=5, iters=30)

    scan_b64 = cuda_time_ms(lambda: _scan_only(q64_d.half()), warmup=5, iters=20)
    proj_b64 = cuda_time_ms(lambda: atlas.map_t_to_0_adjoint(q64_d), warmup=10, iters=50)
    e2e_b64 = cuda_time_ms(lambda: _scan_only(atlas.map_t_to_0_adjoint(q64_d).half()), warmup=5, iters=20)

    # Evaluate 1M-scale exact fp16 retrieval accuracy + collect query embeddings & exact top-10 IDs for FAISS ANN
    qry_zt_d = qry_zt.to(device)
    qry_tensors = {
        "source_only_eta0": qry_z0.to(device),
        "nocomp_zt_vs_G0": qry_zt_d,
        "global_m1_rigid": g_m1.map_t_to_0(qry_zt_d),
        "drift_adapter_mlp": mlp.map_t_to_0(qry_zt_d),
        "atlas_bc_adjoint": atlas.map_t_to_0_adjoint(qry_zt_d),
    }
    acc_1m: Dict[str, Dict[str, float]] = {}
    exact_top10: Dict[str, np.ndarray] = {}
    qry_cpu_np: Dict[str, np.ndarray] = {}
    for k, q_t in qry_tensors.items():
        m_dict, top10_ids = evaluate_1m_retrieval(q_t, qry_y, gal_1m, gal_y, return_top10=True)
        acc_1m[k] = m_dict
        exact_top10[k] = top10_ids
        qry_cpu_np[k] = np.ascontiguousarray(F.normalize(q_t.float(), dim=-1).cpu().numpy(), dtype=np.float32)
    for k, v in acc_1m.items():
        print(f"  [1M-Scale Exact fp16] {k:20s} | R@1={v['R@1']:5.2f} R@5={v['R@5']:5.2f} R@10={v['R@10']:5.2f} mAP@100={v['mAP@100']:5.2f}", flush=True)

    # Snapshot 1M x 512 gallery to host float32 before freeing GPU index
    gal_1m_cpu = np.ascontiguousarray(gal_1m.float().cpu().numpy(), dtype=np.float32)

    # Also measure 1,000,000 x 768 fp16 index scan latency & VRAM footprint (ViT-L/14 & SigLIP2 scale)
    del gal_1m
    torch.cuda.empty_cache()
    gal_1m_768 = torch.randn((1_000_000, 768), device=device, dtype=torch.float16)
    index_768_mb = round(gal_1m_768.numel() * gal_1m_768.element_size() / (1024**2), 1)
    atlas_768 = HierarchicalNonRigidAtlas(dim=768, device=device)
    atlas_768.fit_anchors(F.normalize(torch.randn(512, 768, device=device), dim=-1), seed=42)
    q64_768 = F.normalize(torch.randn(64, 768, device=device), dim=-1)
    scan_768_b64 = cuda_time_ms(lambda: torch.topk(q64_768.half() @ gal_1m_768.T, k=100, dim=-1), warmup=5, iters=20)
    proj_768_b64 = cuda_time_ms(lambda: atlas_768.map_t_to_0_adjoint(q64_768), warmup=10, iters=50)
    atlas_768_vram_mb = round(tensor_bytes_of_object(atlas_768) / (1024.0 ** 2), 2)
    del gal_1m_768, atlas_768, q64_768
    torch.cuda.empty_cache()

    part_c_faiss = benchmark_faiss_1m_ann(
        gal_1m_cpu=gal_1m_cpu,
        real_gal_y=gal_y,
        qry_y=qry_y,
        qry_methods_cpu=qry_cpu_np,
        exact_top10=exact_top10,
    )
    del gal_1m_cpu
    gc.collect()

    # Evaluate matched-protocol 1M Oracle upper bound (4,900 adapted phi_t gallery + 995,100 covariance-matched distractors)
    gal_ora_d = gal_zt_ora.to(device)
    mu_o = gal_ora_d.mean(dim=0, keepdim=True)
    cen_o = gal_ora_d - mu_o
    cov_o = (cen_o.T @ cen_o) / max(n_real - 1, 1) + 1e-4 * torch.eye(dim, device=device)
    chol_o = torch.linalg.cholesky(cov_o)
    gal_1m_ora = torch.empty((n_total, dim), device=device, dtype=torch.float16)
    gal_1m_ora[:n_real] = gal_ora_d.half()
    torch.manual_seed(2026)
    for s in range(0, n_dist, chunk_gen):
        e = min(s + chunk_gen, n_dist)
        eps_o = torch.randn(e - s, dim, device=device)
        syn_o = F.normalize(mu_o + eps_o @ chol_o.T, dim=-1)
        gal_1m_ora[n_real + s : n_real + e] = syn_o.half()
    m_ora_1m = evaluate_1m_retrieval(qry_zt_d, qry_y, gal_1m_ora, gal_y, return_top10=False)
    acc_1m["oracle_reindexed_1m"] = m_ora_1m
    print(
        f"  [1M-Scale Exact fp16] {'oracle_reindexed_1m':20s} | R@1={m_ora_1m['R@1']:5.2f} "
        f"R@5={m_ora_1m['R@5']:5.2f} R@10={m_ora_1m['R@10']:5.2f} mAP@100={m_ora_1m['mAP@100']:5.2f}",
        flush=True,
    )
    del gal_1m_ora, gal_ora_d, gal_zt_ora
    torch.cuda.empty_cache()

    part_b = {
        "reindex_cost_clip_b16": {
            "measured_gpu_throughput_imgs_per_sec": round(imgs_per_sec_b16, 1),
            "full_1m_reindex_gpu_sec": round(reindex_1m_b16_sec, 1),
            "full_1m_reindex_gpu_min": round(reindex_1m_b16_sec / 60.0, 2),
            "atlas_bc_reindex_sec": 0.0,
        },
        "index_1m_d512_fp16": {
            "index_vram_mb": index_512_mb,
            "atlas_state_vram_mb": round(tensor_bytes_of_object(atlas) / (1024**2), 2),
            "b1_scan_only_ms": scan_b1["mean_ms"],
            "b1_atlas_proj_ms": proj_b1["mean_ms"],
            "b1_e2e_ms": e2e_b1["mean_ms"],
            "b1_overhead_pct": round(100.0 * proj_b1["mean_ms"] / max(scan_b1["mean_ms"], 1e-6), 2),
            "b64_scan_only_ms": scan_b64["mean_ms"],
            "b64_atlas_proj_ms": proj_b64["mean_ms"],
            "b64_e2e_ms": e2e_b64["mean_ms"],
            "b64_qps": round(64.0 / (e2e_b64["mean_ms"] / 1000.0), 1),
            "b64_overhead_pct": round(100.0 * proj_b64["mean_ms"] / max(scan_b64["mean_ms"], 1e-6), 2),
        },
        "index_1m_d768_fp16": {
            "index_vram_mb": index_768_mb,
            "atlas_state_vram_mb": atlas_768_vram_mb,
            "b64_scan_only_ms": scan_768_b64["mean_ms"],
            "b64_atlas_proj_ms": proj_768_b64["mean_ms"],
            "b64_overhead_pct": round(100.0 * proj_768_b64["mean_ms"] / max(scan_768_b64["mean_ms"], 1e-6), 2),
        },
        "accuracy_1m_cone_matched_domainnet": acc_1m,
    }
    return part_b, part_c_faiss


def main() -> None:
    parser = argparse.ArgumentParser(description="1M-scale vector DB latency, VRAM, and real FAISS ANN accuracy benchmark.")
    parser.add_argument("--data_root", type=str, default=str(get_data_root()))
    parser.add_argument("--out", type=str, default=str(get_out_dir() / "scalability_1m_benchmark.json"))
    add_progress_args(parser)
    args = parser.parse_args()

    seed_everything(42)
    silence_external_progress(args.no_tqdm)
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_root = get_data_root(args.data_root)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print_stage(1, 3, "Measuring CUDA latency and memory grid (d x M)")
    reset_gpu_peak_mem()
    part_a = benchmark_latency_grid(device)
    part_a_peak_mb = round(gpu_peak_mem_mb(), 1)

    print_stage(2, 3, "Running 1,000,000-vector cone-matched fp16 exact scan and real FAISS ANN benchmarks")
    reset_gpu_peak_mem()
    part_b, part_c = benchmark_1m_end_to_end(device, data_root=data_root, no_tqdm=args.no_tqdm, log_interval=args.log_interval)
    part_b_peak_mb = round(gpu_peak_mem_mb(), 1)
    print_stage(3, 3, "Writing consolidated 1M scalability report")

    report = {
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "part_a_latency_memory_grid": part_a,
        "part_a_peak_vram_mb": part_a_peak_mb,
        "part_b_1m_end_to_end": part_b,
        "part_c_real_faiss_ann": part_c,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "peak_vram_mb": part_b_peak_mb,
        "run_meta": collect_run_metadata(seed=42, repo_root=ROOT),
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved 1M scalability benchmark -> {out_path} ({report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
