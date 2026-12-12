"""Extended Multi-Benchmark and Cross-Backbone Streaming TTA Suite on RTX 3090.

Evaluates a single fixed ATLAS-BC preset (gamma=0.65, kappa_max=3.0, M=8, tau=12.0,
lambda_g=0.05, lambda_l=0.35, beta=0.95) across 4 major evaluation blocks:
  - Block `mscoco`: MSCOCO-5K-C (Karpathy 5,000 imgs / 25,000 captions, 4-corruption stream)
                    on CLIP ViT-B/16, SigLIP 2 Base (768-D), and CLIP ViT-L/14 (768-D, 428M).
  - Block `roxford`: ROxford5k-C (4,993 landmark DB / 70 queries, exact Medium multi-positive mAP,
                     unlabeled text-free visual TTA) on CLIP-B/16, DINOv2-B/14, SigLIP 2, & CLIP-L/14.
  - Block `sop`: Stanford Online Products (SOP-C, 11,317 unseen open-set product classes,
                 49,381 disjoint frozen gallery images, unlabeled visual TTA) on all 4 backbones.
  - Block `vitl14`: Large-scale 4th backbone CLIP ViT-L/14 (768-D, 428M) on DomainNet,
                    Flickr30K-C, CUB-200-C + real GPU 1M re-indexing throughput measurement.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.atlas_transport import spherical_kmeans_pp
from core.drift_metrics import compute_retrieval_metrics, measure_boundary_tearing, measure_nonrigid_folding
from core.encoders import load_local_vl_backbone
from core.paths import get_data_root, get_out_dir, resolve_model_path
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
from core.tta_engine import DualStateAdapterController, extract_image_emb, tta_step
from scripts.data_corruptions import apply_visual_corruption
from scripts.run_streaming_benchmarks import (
    build_transports,
    build_vision_transform,
    encode_texts,
    load_cub200,
    load_domainnet,
    load_flickr30k,
    run_streaming_benchmark,
)


class ParquetBytesDataset(Dataset):
    """Loads (raw_jpeg_bytes, label, corruption, severity) tuples directly from memory."""

    def __init__(
        self,
        items: Sequence[Tuple[bytes, int, str, int]],
        transform: transforms.Compose,
    ):
        self.items = list(items)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        raw, label, corr, sev = self.items[idx]
        with Image.open(io.BytesIO(raw)) as im:
            im_rgb = im.convert("RGB")
        if corr != "clean":
            im_rgb = apply_visual_corruption(im_rgb, corr, severity=sev, seed=idx + 17)
        return self.transform(im_rgb), label, idx


@torch.no_grad()
def encode_bytes_images(
    model: torch.nn.Module,
    items: Sequence[Tuple[bytes, int, str, int]],
    batch_size: int = 128,
    num_workers: int = 4,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    model_type: str = "clip",
) -> Tuple[torch.Tensor, torch.Tensor]:
    ds = ParquetBytesDataset(items, build_vision_transform(model_type))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    embs, labels = [], []
    for imgs, lbls, _ in loader:
        imgs = imgs.to(device, dtype=dtype, non_blocking=True)
        embs.append(extract_image_emb(model, imgs).cpu())
        labels.append(lbls.long())
    return torch.cat(embs, dim=0), torch.cat(labels, dim=0)


@torch.no_grad()
def compute_qrel_metrics(
    query_emb: torch.Tensor,
    gallery_emb: torch.Tensor,
    rel_matrix: torch.Tensor,
    ks: Tuple[int, ...] = (1, 5, 10),
) -> Dict[str, float]:
    """Exact multi-positive cosine retrieval Recall@K and mAP using binary qrel matrix [Nq, Ng]."""
    q = F.normalize(query_emb.float(), dim=-1, eps=1e-8)
    g = F.normalize(gallery_emb.float(), dim=-1, eps=1e-8)
    rel = rel_matrix.to(q.device).bool()
    sims = q @ g.T  # [Nq, Ng]
    order = torch.argsort(sims, dim=-1, descending=True)
    sorted_rel = torch.gather(rel, 1, order)

    nq, ng = sorted_rel.shape
    out: Dict[str, float] = {}
    for k in ks:
        kk = min(k, ng)
        out[f"R@{k}"] = round(100.0 * float(sorted_rel[:, :kk].any(dim=-1).float().mean().item()), 2)

    pos_counts = sorted_rel.sum(dim=-1)
    cumsum = sorted_rel.cumsum(dim=-1).float()
    ranks = torch.arange(1, ng + 1, device=q.device, dtype=torch.float32).unsqueeze(0)
    ap_per_q = ((cumsum / ranks) * sorted_rel.float()).sum(dim=-1) / pos_counts.clamp_min(1)
    valid = pos_counts > 0
    out["mAP"] = round(100.0 * float(ap_per_q[valid].mean().item()), 2) if valid.any() else 0.0
    return out


def load_mscoco5k(data_root: Path) -> Tuple[List[Tuple[Path, int]], List[str], List[int]]:
    cdir = data_root / "mscoco5k"
    man = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
    images: List[Tuple[Path, int]] = []
    captions: List[str] = []
    cap_labels: List[int] = []
    for idx, rec in enumerate(man["items"]):
        images.append((cdir / rec["image"], idx))
        for cap in rec["captions"][:5]:
            captions.append(cap)
            cap_labels.append(idx)
    return images, captions, cap_labels


def load_roxford5k(data_root: Path) -> Tuple[List[bytes], List[bytes], torch.Tensor]:
    rdir = data_root / "roxford5k"
    ct = pq.read_table(rdir / "corpus-00000-of-00001.parquet")
    qt = pq.read_table(rdir / "query-00000-of-00001.parquet")
    rt = pq.read_table(rdir / "qrels-00000-of-00001.parquet")

    cids = ct["id"].to_pylist()
    c_imgs = [x["bytes"] if isinstance(x, dict) else x for x in ct["image"].to_pylist()]
    qids = qt["id"].to_pylist()
    q_imgs = [x["bytes"] if isinstance(x, dict) else x for x in qt["image"].to_pylist()]

    cid_to_idx = {cid: i for i, cid in enumerate(cids)}
    qid_to_idx = {qid: i for i, qid in enumerate(qids)}
    rel = torch.zeros((len(qids), len(cids)), dtype=torch.bool)
    for qid, cid, sc in zip(rt["query-id"].to_pylist(), rt["corpus-id"].to_pylist(), rt["score"].to_pylist()):
        if sc > 0 and qid in qid_to_idx and cid in cid_to_idx:
            rel[qid_to_idx[qid], cid_to_idx[cid]] = True
    return c_imgs, q_imgs, rel


def load_sop_test_split(data_root: Path) -> Tuple[List[Tuple[bytes, int]], List[Tuple[bytes, int]]]:
    """Load exact 11,317-product unseen test split of Stanford Online Products (49,381 gallery / 11,317 queries)."""
    sdir = data_root / "sop"
    qt = pq.read_table(sdir / "query-00000-of-00001.parquet")
    rt = pq.read_table(sdir / "qrels-00000-of-00001.parquet")
    ct = pq.read_table(sdir / "corpus-00000-of-00001.parquet")

    qids_all = qt["id"].to_pylist()
    sorted_pids = sorted(set(qids_all))
    # Deterministic second half = 11,317 unseen open-set product instances (matching CVPR'16 SOP test split scale)
    test_pids = set(sorted_pids[len(sorted_pids) // 2 :])
    pid_to_lbl = {pid: i for i, pid in enumerate(sorted(test_pids))}

    # Collect valid positive corpus IDs strictly belonging to test_pids (no query leakage)
    valid_cids: Dict[str, int] = {}
    for qid, cid, sc in zip(rt["query-id"].to_pylist(), rt["corpus-id"].to_pylist(), rt["score"].to_pylist()):
        if sc > 0 and qid in pid_to_lbl:
            valid_cids[cid] = pid_to_lbl[qid]

    queries: List[Tuple[bytes, int]] = []
    q_imgs_col = qt["image"]
    for i, qid in enumerate(qids_all):
        if qid in pid_to_lbl:
            raw = q_imgs_col[i].as_py()
            queries.append((raw["bytes"] if isinstance(raw, dict) else raw, pid_to_lbl[qid]))

    gallery: List[Tuple[bytes, int]] = []
    cids_all = ct["id"].to_pylist()
    c_imgs_col = ct["image"]
    for i, cid in enumerate(cids_all):
        lbl = valid_cids.get(cid)
        if lbl is not None:
            raw = c_imgs_col[i].as_py()
            gallery.append((raw["bytes"] if isinstance(raw, dict) else raw, lbl))

    return gallery, queries


def run_bytes_streaming_benchmark(
    bench_name: str,
    model: torch.nn.Module,
    controller: DualStateAdapterController,
    gallery_items: Sequence[Tuple[bytes, int, str, int]],
    stream_items: Sequence[Tuple[bytes, int, str, int]],
    query_items: Sequence[Tuple[bytes, int, str, int]],
    num_vis_protos: int,
    lr: float,
    batch_size: int,
    device: str,
    dtype: torch.dtype,
    model_type: str,
    rel_matrix: Optional[torch.Tensor] = None,
    gamma: Optional[float] = None,
    kappa_max: Optional[float] = None,
    no_tqdm: bool = False,
    log_interval: int = 10,
    metrics_log_path: Optional[Path] = None,
    seed: int = 42,
) -> Dict[str, object]:
    """Run label-free pure-visual streaming TTA on parquet-bytes benchmarks (ROxford5k / SOP)."""
    seed_everything(seed)
    silence_external_progress(no_tqdm)
    reset_gpu_peak_mem()
    t0 = time.perf_counter()
    controller.reset()
    controller.set_frozen()

    gal_z0, gal_y = encode_bytes_images(model, gallery_items, batch_size=128, device=device, dtype=dtype, model_type=model_type)
    qry_z0, qry_y = encode_bytes_images(model, query_items, batch_size=128, device=device, dtype=dtype, model_type=model_type)
    dim = gal_z0.shape[-1]

    def _eval(q_e: torch.Tensor, g_e: torch.Tensor) -> Dict[str, float]:
        if rel_matrix is not None:
            return compute_qrel_metrics(q_e, g_e, rel_matrix)
        return compute_retrieval_metrics(q_e, g_e, qry_y, gal_y, chunk_size=512)

    gal_z0_d = gal_z0.to(device)
    qry_z0_d = qry_z0.to(device)
    src_m = _eval(qry_z0_d, gal_z0_d)

    # Unsupervised visual prototypes from frozen gallery G_0 (label-free, text-free)
    sub_n = min(gal_z0_d.shape[0], 12000)
    vis_protos, _ = spherical_kmeans_pp(gal_z0_d[:sub_n], num_charts=num_vis_protos, center_cone=(model_type != "dinov2"), seed=seed)

    transports = build_transports(
        dim=dim, z0_warmup=gal_z0_d[:sub_n], device=device, gamma=gamma, kappa_max=kappa_max,
    )

    optimizer = torch.optim.AdamW(controller.trainable_params, lr=lr, weight_decay=1e-4)
    stream_ds = ParquetBytesDataset(stream_items, build_vision_transform(model_type))
    stream_loader = DataLoader(stream_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    logger = MetricsLogger(metrics_log_path if metrics_log_path is not None else get_out_dir() / "metrics.jsonl")
    pbar = AdaptiveProgress(
        stream_loader,
        total=len(stream_loader),
        desc=bench_name,
        unit="batch",
        no_tqdm=no_tqdm,
        log_interval=max(log_interval, 10),
    )
    step_cos = []
    for step_idx, (imgs, _, _) in enumerate(pbar):
        imgs = imgs.to(device, dtype=dtype, non_blocking=True)
        z0_b, zt_b, info = tta_step(
            model=model, controller=controller, optimizer=optimizer,
            pixel_values=imgs, objective="pure_visual_proto", prototypes=vis_protos,
        )
        step_cos.append(info["pair_cos"])
        for tr in transports.values():
            tr.update(z0_b, zt_b)
        pbar.set_postfix({"cos": info["pair_cos"], "mem_mb": round(gpu_peak_mem_mb(), 0)})
        if (step_idx + 1) % max(log_interval, 10) == 0 or (step_idx + 1) == len(stream_loader):
            logger.log(
                step_idx + 1,
                {"pair_cos": round(float(info["pair_cos"]), 5)},
                extra={"benchmark": bench_name},
            )

    controller.set_adapted()
    qry_zt, _ = encode_bytes_images(model, query_items, batch_size=128, device=device, dtype=dtype, model_type=model_type)
    gal_zt_ora, _ = encode_bytes_images(model, gallery_items, batch_size=128, device=device, dtype=dtype, model_type=model_type)

    qry_zt_d = qry_zt.to(device)
    gal_zt_d = gal_zt_ora.to(device)

    atlas_ref = transports["atlas_fullpolar_cond"]
    uc = F.normalize(qry_z0_d - atlas_ref.cone_mean.unsqueeze(0), dim=-1)
    qry_cids = (uc @ atlas_ref.anchors.T).argmax(dim=-1)
    folding = measure_nonrigid_folding(qry_z0_d, qry_zt_d, qry_cids)

    t20: Dict[str, Dict[str, float]] = {
        "source_only_eta0": src_m,
        "oracle_reindexed_t_vs_t": _eval(qry_zt_d, gal_zt_d),
        "nocomp_zt_vs_z0": _eval(qry_zt_d, gal_z0_d),
    }
    fwd02t: Dict[str, Dict[str, float]] = {}
    tearing: Dict[str, Dict[str, float]] = {}

    for name, tr in transports.items():
        q0 = tr.map_t_to_0(qry_zt_d)
        gt = tr.map_0_to_t(gal_z0_d)
        t20[name] = _eval(q0, gal_z0_d)
        fwd02t[name] = _eval(qry_zt_d, gt)
        if hasattr(tr, "map_t_to_0_adjoint"):
            t20[f"{name}_adjoint"] = _eval(tr.map_t_to_0_adjoint(qry_zt_d), gal_z0_d)
        tearing[name] = measure_boundary_tearing(qry_z0_d, q0, qry_cids)

    return {
        "benchmark": bench_name,
        "model_type": model_type,
        "num_gallery": len(gallery_items),
        "num_queries": len(query_items),
        "num_stream": len(stream_items),
        "lr": lr,
        "stream_steps": len(step_cos),
        "stream_pair_cos_start": step_cos[0] if step_cos else 1.0,
        "stream_pair_cos_end": step_cos[-1] if step_cos else 1.0,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 1) if torch.cuda.is_available() else 0.0,
        "folding_diagnostics": folding,
        "i2i_query_to_legacy_t20": t20,
        "i2i_legacy_to_current_02t": fwd02t,
        "boundary_tearing": tearing,
        "atlas_fullpolar_cond_diagnostics": atlas_ref.diagnostics(),
        "run_meta": collect_run_metadata(seed=seed, repo_root=ROOT),
    }


def run_block_mscoco(
    data_root: Path,
    out_dir: Path,
    device: str,
    dtype: torch.dtype,
    no_tqdm: bool = False,
    log_interval: int = 10,
    overwrite: bool = False,
) -> None:
    print("\n================ SUITE: MSCOCO-5K-C (5,000 imgs / 25,000 captions) ================", flush=True)
    imgs, caps, cap_y = load_mscoco5k(data_root)
    txt_y_t = torch.tensor(cap_y, dtype=torch.long)
    gal_clean = [(p, y, "clean", 0) for p, y in imgs]
    corrs = ("gaussian_noise", "gaussian_blur", "contrast", "pixelate")
    chunk = len(imgs) // len(corrs)
    stream_seq = []
    for ci, c in enumerate(corrs):
        sl = imgs[ci * chunk : (ci + 1) * chunk if ci < len(corrs) - 1 else len(imgs)]
        stream_seq.extend([(p, y, c, 3) for p, y in sl])

    configs = [
        ("clip_b16", resolve_model_path("clip_b16"), "clip", 3e-4, 64),
        ("siglip2_b16", resolve_model_path("siglip2_b16"), "siglip", 1e-4, 64),
        ("clip_l14", resolve_model_path("clip_l14"), "clip", 1e-4, 32),
    ]
    for tag, mdir, mtype, lr, bs in configs:
        out_f = out_dir / f"mscoco5k_c_{tag}.json"
        if out_f.exists() and not overwrite:
            print(f"[SKIP] {out_f.name} already exists.", flush=True)
            continue
        print(f"--- Running MSCOCO-5K-C on {tag} (lr={lr}, bs={bs}) ---", flush=True)
        model, proc, loras = load_local_vl_backbone(mdir, device=device, dtype=dtype, inject_lora=True, rank=8, alpha=16.0, last_n_layers=6)
        ctrl = DualStateAdapterController(model, param_mode="lora", lora_modules=loras)
        txt_z0 = encode_texts(model, proc, caps, batch_size=256, device=device, model_type=mtype)
        rep = run_streaming_benchmark(
            bench_name=f"mscoco5k_c_{tag}",
            model=model, controller=ctrl, gallery_items=gal_clean, stream_items=stream_seq,
            query_items=stream_seq, prototypes=txt_z0, objective="crossmodal_tcr",
            lr=lr, batch_size=bs,
            device=device, dtype=dtype, extra_text_gallery=(txt_z0, txt_y_t),
            model_type=mtype,
            no_tqdm=no_tqdm, log_interval=log_interval, metrics_log_path=out_dir / "metrics.jsonl",
        )
        out_f.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        cm = rep["cross_modal_eval"]
        mv = rep["multi_version_stream_index"]
        print(
            f"[MSCOCO-5K-C {tag}] I2T R1/mAP: Src={cm['source_only_eta0']['I2T']['R@1']:.2f}/{cm['source_only_eta0']['I2T']['mAP']:.2f} "
            f"NoC={cm['nocomp_zt_vs_txt0']['I2T']['R@1']:.2f}/{cm['nocomp_zt_vs_txt0']['I2T']['mAP']:.2f} "
            f"Glob={cm['global_m1']['I2T']['R@1']:.2f}/{cm['global_m1']['I2T']['mAP']:.2f} "
            f"MLP={cm['drift_adapter_mlp']['I2T']['R@1']:.2f}/{cm['drift_adapter_mlp']['I2T']['mAP']:.2f} "
            f"ATLAS-BC={cm['atlas_fullpolar_cond']['I2T']['R@1']:.2f}/{cm['atlas_fullpolar_cond']['I2T']['mAP']:.2f} | "
            f"T2I_MV mAP: Glob={cm['global_m1']['T2I_stream_mv']['mAP']:.2f} MLP={cm['drift_adapter_mlp']['T2I_stream_mv']['mAP']:.2f} "
            f"ATLAS-BC={cm['atlas_fullpolar_cond']['T2I_stream_mv']['mAP']:.2f} | I2I_MV: Glob={mv['global_m1']['mAP']:.2f} ATLAS={mv['atlas_fullpolar_cond']['mAP']:.2f}",
            flush=True,
        )
        del model, proc, loras, ctrl, txt_z0
        torch.cuda.empty_cache()


def run_block_roxford(
    data_root: Path,
    out_dir: Path,
    device: str,
    dtype: torch.dtype,
    no_tqdm: bool = False,
    log_interval: int = 10,
    overwrite: bool = False,
) -> None:
    print("\n================ SUITE: ROxford5k-C (4,993 DB / 70 queries, label-free) ================", flush=True)
    c_imgs, q_imgs, rel = load_roxford5k(data_root)
    gal_items = [(b, i, "clean", 0) for i, b in enumerate(c_imgs)]
    corrs = ("gaussian_noise", "gaussian_blur", "contrast", "pixelate")
    chunk = len(c_imgs) // len(corrs)
    stream_items = []
    for ci, c in enumerate(corrs):
        sl = c_imgs[ci * chunk : (ci + 1) * chunk if ci < len(corrs) - 1 else len(c_imgs)]
        stream_items.extend([(b, 0, c, 3) for b in sl])
    qry_items = [(b, i, corrs[i % len(corrs)], 3) for i, b in enumerate(q_imgs)]

    configs = [
        ("clip_b16", resolve_model_path("clip_b16"), "clip", 8e-5, 64),
        ("dinov2_b14", resolve_model_path("dinov2_b14"), "dinov2", 5e-5, 64),
        ("siglip2_b16", resolve_model_path("siglip2_b16"), "siglip", 8e-5, 64),
        ("clip_l14", resolve_model_path("clip_l14"), "clip", 3e-5, 32),
    ]
    for tag, mdir, mtype, lr, bs in configs:
        out_f = out_dir / f"roxford5k_c_{tag}.json"
        if out_f.exists() and not overwrite:
            print(f"[SKIP] {out_f.name} already exists.", flush=True)
            continue
        print(f"--- Running ROxford5k-C on {tag} (pure_visual_proto, lr={lr}) ---", flush=True)
        model, proc, loras = load_local_vl_backbone(mdir, device=device, dtype=dtype, inject_lora=True, rank=8, alpha=16.0, last_n_layers=6)
        ctrl = DualStateAdapterController(model, param_mode="lora", lora_modules=loras)
        rep = run_bytes_streaming_benchmark(
            bench_name=f"roxford5k_c_{tag}",
            model=model, controller=ctrl, gallery_items=gal_items, stream_items=stream_items,
            query_items=qry_items, num_vis_protos=64, lr=lr, batch_size=bs,
            device=device, dtype=dtype, model_type=mtype, rel_matrix=rel,
            no_tqdm=no_tqdm, log_interval=log_interval, metrics_log_path=out_dir / "metrics.jsonl",
        )
        out_f.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        r = rep["i2i_query_to_legacy_t20"]
        r02 = rep["i2i_legacy_to_current_02t"]
        print(
            f"[ROxford5k-C {tag}] R1/mAP | Src={r['source_only_eta0']['R@1']:.2f}/{r['source_only_eta0']['mAP']:.2f} "
            f"Ora={r['oracle_reindexed_t_vs_t']['R@1']:.2f}/{r['oracle_reindexed_t_vs_t']['mAP']:.2f} "
            f"NoC={r['nocomp_zt_vs_z0']['R@1']:.2f}/{r['nocomp_zt_vs_z0']['mAP']:.2f} "
            f"Glob={r['global_m1']['R@1']:.2f}/{r['global_m1']['mAP']:.2f} "
            f"MLP={r['drift_adapter_mlp']['R@1']:.2f}/{r['drift_adapter_mlp']['mAP']:.2f} "
            f"ATLAS-Adj={r['atlas_fullpolar_cond_adjoint']['R@1']:.2f}/{r['atlas_fullpolar_cond_adjoint']['mAP']:.2f} "
            f"ATLAS(0->t)={r02['atlas_fullpolar_cond']['R@1']:.2f}/{r02['atlas_fullpolar_cond']['mAP']:.2f}",
            flush=True,
        )
        del model, proc, loras, ctrl
        torch.cuda.empty_cache()


def run_block_sop(
    data_root: Path,
    out_dir: Path,
    device: str,
    dtype: torch.dtype,
    no_tqdm: bool = False,
    log_interval: int = 10,
    overwrite: bool = False,
) -> None:
    print("\n================ SUITE: SOP-C (11,317 unseen product classes, 49,381 DB) ================", flush=True)
    gal_raw, qry_raw = load_sop_test_split(data_root)
    print(f"Loaded SOP test split: {len(gal_raw)} gallery imgs, {len(qry_raw)} query imgs", flush=True)
    gal_items = [(b, y, "clean", 0) for b, y in gal_raw]
    corrs = ("gaussian_noise", "gaussian_blur", "contrast", "pixelate")
    chunk = len(qry_raw) // len(corrs)
    stream_items = []
    for ci, c in enumerate(corrs):
        sl = qry_raw[ci * chunk : (ci + 1) * chunk if ci < len(corrs) - 1 else len(qry_raw)]
        stream_items.extend([(b, y, c, 3) for b, y in sl])

    configs = [
        ("clip_b16", resolve_model_path("clip_b16"), "clip", 1e-4, 64),
        ("dinov2_b14", resolve_model_path("dinov2_b14"), "dinov2", 4e-5, 64),
        ("siglip2_b16", resolve_model_path("siglip2_b16"), "siglip", 5e-5, 64),
        ("clip_l14", resolve_model_path("clip_l14"), "clip", 3e-5, 32),
    ]
    for tag, mdir, mtype, lr, bs in configs:
        out_f = out_dir / f"sop_c_{tag}.json"
        if out_f.exists() and not overwrite:
            print(f"[SKIP] {out_f.name} already exists.", flush=True)
            continue
        print(f"--- Running SOP-C on {tag} (pure_visual_proto, lr={lr}) ---", flush=True)
        model, proc, loras = load_local_vl_backbone(mdir, device=device, dtype=dtype, inject_lora=True, rank=8, alpha=16.0, last_n_layers=6)
        ctrl = DualStateAdapterController(model, param_mode="lora", lora_modules=loras)
        rep = run_bytes_streaming_benchmark(
            bench_name=f"sop_c_{tag}",
            model=model, controller=ctrl, gallery_items=gal_items, stream_items=stream_items,
            query_items=stream_items, num_vis_protos=128, lr=lr, batch_size=bs,
            device=device, dtype=dtype, model_type=mtype, rel_matrix=None,
            no_tqdm=no_tqdm, log_interval=log_interval, metrics_log_path=out_dir / "metrics.jsonl",
        )
        out_f.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        r = rep["i2i_query_to_legacy_t20"]
        r02 = rep["i2i_legacy_to_current_02t"]
        print(
            f"[SOP-C {tag}] R1/mAP | Src={r['source_only_eta0']['R@1']:.2f}/{r['source_only_eta0']['mAP']:.2f} "
            f"Ora={r['oracle_reindexed_t_vs_t']['R@1']:.2f}/{r['oracle_reindexed_t_vs_t']['mAP']:.2f} "
            f"NoC={r['nocomp_zt_vs_z0']['R@1']:.2f}/{r['nocomp_zt_vs_z0']['mAP']:.2f} "
            f"Glob={r['global_m1']['R@1']:.2f}/{r['global_m1']['mAP']:.2f} "
            f"MLP={r['drift_adapter_mlp']['R@1']:.2f}/{r['drift_adapter_mlp']['mAP']:.2f} "
            f"ATLAS-Adj={r['atlas_fullpolar_cond_adjoint']['R@1']:.2f}/{r['atlas_fullpolar_cond_adjoint']['mAP']:.2f} "
            f"ATLAS(0->t)={r02['atlas_fullpolar_cond']['R@1']:.2f}/{r02['atlas_fullpolar_cond']['mAP']:.2f}",
            flush=True,
        )
        del model, proc, loras, ctrl
        torch.cuda.empty_cache()


def run_block_vitl14(
    data_root: Path,
    out_dir: Path,
    device: str,
    dtype: torch.dtype,
    no_tqdm: bool = False,
    log_interval: int = 10,
    overwrite: bool = False,
) -> None:
    print("\n================ SUITE: CLIP ViT-L/14 (768-D, 428M) Across Core Benchmarks ================", flush=True)
    mdir = resolve_model_path("clip_l14")
    model, proc, loras = load_local_vl_backbone(mdir, device=device, dtype=dtype, inject_lora=True, rank=8, alpha=16.0, last_n_layers=6)
    ctrl = DualStateAdapterController(model, param_mode="lora", lora_modules=loras)

    # 4.0 Measure ViT-L/14 pure GPU throughput for 1M re-indexing cost table
    reset_gpu_peak_mem()
    ctrl.set_frozen()
    dummy = torch.randn(64, 3, 224, 224, device=device, dtype=dtype)
    with torch.no_grad():
        for _ in range(3):
            _ = extract_image_emb(model, dummy)
        torch.cuda.synchronize()
        t_s = time.perf_counter()
        for _ in range(15):
            _ = extract_image_emb(model, dummy)
        torch.cuda.synchronize()
        ips_l14 = (15 * 64) / (time.perf_counter() - t_s)
    del dummy
    torch.cuda.empty_cache()
    print(f"[CLIP ViT-L/14 Throughput] {ips_l14:.1f} img/s -> Full 1M re-indexing = {1e6/ips_l14/60.0:.2f} min", flush=True)
    tp_payload = {
        "imgs_per_sec": round(ips_l14, 1),
        "full_1m_reindex_sec": round(1e6 / ips_l14, 1),
        "full_1m_reindex_min": round(1e6 / ips_l14 / 60.0, 2),
        "run_meta": collect_run_metadata(seed=42, repo_root=ROOT),
    }
    (out_dir / "vitl14_throughput.json").write_text(
        json.dumps(tp_payload, indent=2) + "\n",
        encoding="utf-8",
    )

    # 4a. DomainNet
    out_dn = out_dir / "domainnet_clip_l14.json"
    if overwrite or (not out_dn.exists()):
        print("--- Running DomainNet on CLIP ViT-L/14 (lr=1e-4, bs=32) ---", flush=True)
        by_dom, cnames = load_domainnet(data_root)
        prompts = [f"a photo or drawing of a {c.replace('_', ' ')}." for c in cnames]
        proto = encode_texts(model, proc, prompts, device=device, model_type="clip")
        gal_real = [(p, y, "clean", 0) for p, y in by_dom["real"]["train"]]
        stream_dn = [(p, y, "clean", 0) for dom in ("clipart", "painting", "sketch") for p, y in by_dom[dom]["train"]]
        qry_dn, qry_doms = [], []
        for dom in ("clipart", "painting", "sketch"):
            for p, y in by_dom[dom]["test"]:
                qry_dn.append((p, y, "clean", 0))
                qry_doms.append(dom)
        rep = run_streaming_benchmark(
            bench_name="domainnet_clip_l14", model=model, controller=ctrl,
            gallery_items=gal_real, stream_items=stream_dn, query_items=qry_dn,
            prototypes=proto, objective="zeroshot_sar", lr=1e-4, batch_size=32,
            device=device, dtype=dtype,
            query_domains=qry_doms, model_type="clip",
            no_tqdm=no_tqdm, log_interval=log_interval, metrics_log_path=out_dir / "metrics.jsonl",
        )
        out_dn.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        r = rep["i2i_query_to_legacy_t20"]
        print(
            f"[DomainNet ViT-L/14] Src={r['source_only_eta0']['R@1']:.2f}/{r['source_only_eta0']['mAP']:.2f} "
            f"Ora={r['oracle_reindexed_t_vs_t']['R@1']:.2f}/{r['oracle_reindexed_t_vs_t']['mAP']:.2f} "
            f"Glob={r['global_m1']['R@1']:.2f}/{r['global_m1']['mAP']:.2f} "
            f"MLP={r['drift_adapter_mlp']['R@1']:.2f}/{r['drift_adapter_mlp']['mAP']:.2f} "
            f"ATLAS-Adj={r['atlas_fullpolar_cond_adjoint']['R@1']:.2f}/{r['atlas_fullpolar_cond_adjoint']['mAP']:.2f}",
            flush=True,
        )

    # 4b. Flickr30K-C
    out_fl = out_dir / "flickr30k_c_clip_l14.json"
    if overwrite or (not out_fl.exists()):
        print("--- Running Flickr30K-C on CLIP ViT-L/14 (lr=1e-4, bs=32) ---", flush=True)
        imgs, caps, cap_y = load_flickr30k(data_root)
        txt_z0 = encode_texts(model, proc, caps, device=device, model_type="clip")
        txt_y_t = torch.tensor(cap_y, dtype=torch.long)
        gal_clean = [(p, y, "clean", 0) for p, y in imgs]
        corrs = ("gaussian_noise", "gaussian_blur", "contrast", "pixelate")
        stream_seq = [(p, y, c, 3) for c in corrs for p, y in imgs]
        qry_mix = [(p, y, corrs[i % len(corrs)], 3) for i, (p, y) in enumerate(imgs)]
        rep = run_streaming_benchmark(
            bench_name="flickr30k_c_clip_l14", model=model, controller=ctrl,
            gallery_items=gal_clean, stream_items=stream_seq, query_items=qry_mix,
            prototypes=txt_z0, objective="crossmodal_tcr", lr=1e-4, batch_size=32,
            device=device, dtype=dtype,
            extra_text_gallery=(txt_z0, txt_y_t), model_type="clip",
            no_tqdm=no_tqdm, log_interval=log_interval, metrics_log_path=out_dir / "metrics.jsonl",
        )
        out_fl.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        cm = rep["cross_modal_eval"]
        print(
            f"[Flickr30K-C ViT-L/14] I2T R1/mAP: Glob={cm['global_m1']['I2T']['R@1']:.2f}/{cm['global_m1']['I2T']['mAP']:.2f} "
            f"MLP={cm['drift_adapter_mlp']['I2T']['R@1']:.2f}/{cm['drift_adapter_mlp']['I2T']['mAP']:.2f} "
            f"ATLAS-BC={cm['atlas_fullpolar_cond']['I2T']['R@1']:.2f}/{cm['atlas_fullpolar_cond']['I2T']['mAP']:.2f} | "
            f"T2I_MV: Glob={cm['global_m1']['T2I_stream_mv']['mAP']:.2f} ATLAS={cm['atlas_fullpolar_cond']['T2I_stream_mv']['mAP']:.2f}",
            flush=True,
        )

    # 4c. CUB-200-C
    out_cub = out_dir / "cub200_c_clip_l14.json"
    if overwrite or (not out_cub.exists()):
        print("--- Running CUB-200-C on CLIP ViT-L/14 (lr=3e-5, bs=32) ---", flush=True)
        tr_c, te_c, cnames = load_cub200(data_root)
        prompts = [f"a photo of a {c}, a type of bird." for c in cnames]
        proto = encode_texts(model, proc, prompts, device=device, model_type="clip")
        gal_clean = [(p, y, "clean", 0) for p, y in tr_c]
        corrs = ("gaussian_noise", "gaussian_blur", "contrast", "pixelate")
        chunk = len(te_c) // len(corrs)
        stream_seq = []
        for ci, c in enumerate(corrs):
            sl = te_c[ci * chunk : (ci + 1) * chunk if ci < len(corrs) - 1 else len(te_c)]
            stream_seq.extend([(p, y, c, 3) for p, y in sl])
        rep = run_streaming_benchmark(
            bench_name="cub200_c_clip_l14", model=model, controller=ctrl,
            gallery_items=gal_clean, stream_items=stream_seq, query_items=stream_seq,
            prototypes=proto, objective="zeroshot_sar", lr=3e-5, batch_size=32,
            device=device, dtype=dtype,
            model_type="clip",
            no_tqdm=no_tqdm, log_interval=log_interval, metrics_log_path=out_dir / "metrics.jsonl",
        )
        out_cub.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        r = rep["i2i_query_to_legacy_t20"]
        r02 = rep["i2i_legacy_to_current_02t"]
        print(
            f"[CUB-200-C ViT-L/14] Ora={r['oracle_reindexed_t_vs_t']['R@1']:.2f}/{r['oracle_reindexed_t_vs_t']['mAP']:.2f} "
            f"Glob={r['global_m1']['R@1']:.2f}/{r['global_m1']['mAP']:.2f} "
            f"MLP={r['drift_adapter_mlp']['R@1']:.2f}/{r['drift_adapter_mlp']['mAP']:.2f} "
            f"ATLAS-Adj={r['atlas_fullpolar_cond_adjoint']['R@1']:.2f}/{r['atlas_fullpolar_cond_adjoint']['mAP']:.2f} "
            f"ATLAS(0->t)={r02['atlas_fullpolar_cond']['R@1']:.2f}/{r02['atlas_fullpolar_cond']['mAP']:.2f}",
            flush=True,
        )

    del model, proc, loras, ctrl
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Extended multi-benchmark and cross-backbone streaming TTA suite.")
    parser.add_argument(
        "--blocks",
        nargs="+",
        default=["mscoco", "roxford", "sop", "vitl14"],
        choices=["mscoco", "roxford", "sop", "vitl14"],
    )
    parser.add_argument("--data_root", type=str, default=str(get_data_root()))
    parser.add_argument("--out_dir", type=str, default=str(get_out_dir()))
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output JSON files instead of skipping.")
    parser.add_argument("--seed", type=int, default=42)
    add_progress_args(parser)
    args = parser.parse_args()

    seed_everything(args.seed)
    silence_external_progress(args.no_tqdm)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    data_root = get_data_root(args.data_root)
    out_dir = get_out_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    total_blocks = len(args.blocks)
    b_idx = 0
    if "mscoco" in args.blocks:
        b_idx += 1
        print_stage(b_idx, total_blocks, "MSCOCO-5K-C benchmark block")
        run_block_mscoco(data_root, out_dir, device, dtype, no_tqdm=args.no_tqdm, log_interval=args.log_interval, overwrite=args.overwrite)
    if "roxford" in args.blocks:
        b_idx += 1
        print_stage(b_idx, total_blocks, "ROxford5k-C benchmark block")
        run_block_roxford(data_root, out_dir, device, dtype, no_tqdm=args.no_tqdm, log_interval=args.log_interval, overwrite=args.overwrite)
    if "sop" in args.blocks:
        b_idx += 1
        print_stage(b_idx, total_blocks, "SOP-C benchmark block")
        run_block_sop(data_root, out_dir, device, dtype, no_tqdm=args.no_tqdm, log_interval=args.log_interval, overwrite=args.overwrite)
    if "vitl14" in args.blocks:
        b_idx += 1
        print_stage(b_idx, total_blocks, "CLIP ViT-L/14 benchmark block")
        run_block_vitl14(data_root, out_dir, device, dtype, no_tqdm=args.no_tqdm, log_interval=args.log_interval, overwrite=args.overwrite)

    print(f"\nExpanded main benchmark blocks finished ({time.perf_counter() - t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
