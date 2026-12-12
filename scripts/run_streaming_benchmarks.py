"""Real-data streaming retrieval and backward-compatibility benchmark runner.

Evaluates general visual and cross-modal retrieval benchmarks:
  1. `flickr30k_c`     : Cross-modal image-text continual corruption stream (1,000 imgs / 5,000 captions).
  2. `cub200_c`        : Fine-grained 200-species bird retrieval under sequential corruptions.
  3. `domainnet_stream`: Non-rigid multi-style stream (Real frozen DB <- Clipart -> Painting -> Sketch).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.atlas_transport import (
    DriftAdapterMLP,
    GlobalAffineAligner,
    GlobalOneHopPolar,
    HierarchicalAtlasTransport,
    HierarchicalNonRigidAtlas,
    NaivePiecewisePolar,
)
from core.drift_metrics import (
    compute_retrieval_metrics,
    measure_boundary_tearing,
    measure_nonrigid_folding,
)
from core.encoders import load_local_vl_backbone
from core.paths import get_data_root, get_default_transport_config, get_out_dir, resolve_model_path
from core.progress import (
    AdaptiveProgress,
    MetricsLogger,
    add_progress_args,
    attach_run_meta,
    collect_run_metadata,
    gpu_peak_mem_mb,
    reset_gpu_peak_mem,
    seed_everything,
    silence_external_progress,
)
from core.tta_engine import (
    DualStateAdapterController,
    extract_image_emb,
    extract_text_emb,
    tta_step,
)
from scripts.data_corruptions import apply_visual_corruption


CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def build_vision_transform(model_type: str = "clip") -> transforms.Compose:
    if model_type == "siglip":
        return transforms.Compose(
            [
                transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        )
    if model_type == "dinov2":
        return transforms.Compose(
            [
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(CLIP_MEAN, CLIP_STD),
        ]
    )


class CorruptedImageListDataset(Dataset):
    """Loads (path, label, corruption, severity) tuples with deterministic visual corruptions."""

    def __init__(
        self,
        items: Sequence[Tuple[Path, int, str, int]],
        transform: transforms.Compose,
    ):
        self.items = list(items)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, label, corr, sev = self.items[idx]
        with Image.open(path) as im:
            im_rgb = im.convert("RGB")
        if corr != "clean":
            im_rgb = apply_visual_corruption(im_rgb, corr, severity=sev, seed=idx + 17)
        tensor = self.transform(im_rgb)
        return tensor, label, idx


@torch.no_grad()
def encode_images(
    model: torch.nn.Module,
    items: Sequence[Tuple[Path, int, str, int]],
    batch_size: int = 128,
    num_workers: int = 4,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    model_type: str = "clip",
) -> Tuple[torch.Tensor, torch.Tensor]:
    ds = CorruptedImageListDataset(items, build_vision_transform(model_type))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    embs, labels = [], []
    for imgs, lbls, _ in loader:
        imgs = imgs.to(device, dtype=dtype, non_blocking=True)
        z = extract_image_emb(model, imgs)
        embs.append(z.cpu())
        labels.append(lbls.long())
    return torch.cat(embs, dim=0), torch.cat(labels, dim=0)


@torch.no_grad()
def encode_texts(
    model: torch.nn.Module,
    processor,
    texts: Sequence[str],
    batch_size: int = 256,
    device: str = "cuda",
    model_type: str = "clip",
) -> torch.Tensor:
    embs = []
    for start in range(0, len(texts), batch_size):
        chunk = list(texts[start : start + batch_size])
        if model_type == "siglip":
            tok = processor(
                text=[t.lower() for t in chunk],
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=64,
            )
        else:
            tok = processor(text=chunk, return_tensors="pt", padding=True, truncation=True, max_length=77)
        input_ids = tok["input_ids"].to(device)
        attn = tok.get("attention_mask") if model_type != "siglip" else None
        if attn is not None:
            attn = attn.to(device)
        z = extract_text_emb(model, input_ids, attn)
        embs.append(z.cpu())
    return torch.cat(embs, dim=0)


def build_transports(
    dim: int,
    z0_warmup: torch.Tensor,
    num_charts: Optional[int] = None,
    tau: Optional[float] = None,
    lambda_reg: Optional[float] = None,
    beta: Optional[float] = None,
    device: str = "cpu",
    gamma: Optional[float] = None,
    kappa_max: Optional[float] = None,
) -> Dict[str, object]:
    tcfg = get_default_transport_config()
    eff_charts = int(tcfg["num_charts"] if num_charts is None else num_charts)
    eff_tau = float(tcfg["tau"] if tau is None else tau)
    eff_local_ridge = float(tcfg["local_ridge"] if lambda_reg is None else lambda_reg)
    eff_beta = float(tcfg["beta"] if beta is None else beta)
    eff_gamma = float(tcfg["gamma"] if gamma is None else gamma)
    eff_kappa = float(tcfg["kappa_max"] if kappa_max is None else kappa_max)
    eff_ns = int(tcfg["ns_steps"])
    eff_center = bool(tcfg["center_cone"])

    models: Dict[str, object] = {
        "global_m1": GlobalOneHopPolar(
            dim=dim, beta=eff_beta, ns_steps=eff_ns, rel_ridge=float(tcfg["rel_ridge"]), device=device
        ),
        "global_affine": GlobalAffineAligner(dim=dim, beta=eff_beta, ridge=1e-2, device=device),
        "drift_adapter_mlp": DriftAdapterMLP(dim=dim, hidden_dim=256, lr=3e-3, steps_per_batch=3, device=device),
        "naive_piecewise": NaivePiecewisePolar(
            dim=dim, num_charts=eff_charts, beta=eff_beta, ns_steps=eff_ns, center_cone=eff_center, device=device
        ),
        "atlas_shrinkage_polar": HierarchicalAtlasTransport(
            dim=dim,
            num_charts=eff_charts,
            beta=eff_beta,
            tau=eff_tau,
            lambda_reg=eff_local_ridge,
            mode="shrinkage_polar",
            ns_steps=eff_ns,
            center_cone=eff_center,
            device=device,
        ),
        "atlas_fullpolar_cond": HierarchicalNonRigidAtlas(
            dim=dim,
            num_charts=eff_charts,
            beta=eff_beta,
            tau=eff_tau,
            global_ridge=float(tcfg["global_ridge"]),
            local_ridge=eff_local_ridge,
            rel_ridge=float(tcfg["rel_ridge"]),
            gamma=eff_gamma,
            kappa_max=eff_kappa,
            gamma_pullback=float(tcfg["gamma_pullback"]),
            kappa_pullback=float(tcfg["kappa_pullback"]),
            local_affine=False,
            center_cone=eff_center,
            ns_steps=eff_ns,
            device=device,
        ),
        "atlas_fullpolar_unclamped": HierarchicalNonRigidAtlas(
            dim=dim,
            num_charts=eff_charts,
            beta=eff_beta,
            tau=eff_tau,
            global_ridge=float(tcfg["global_ridge"]),
            local_ridge=eff_local_ridge,
            rel_ridge=float(tcfg["rel_ridge"]),
            gamma=1.0,
            kappa_max=100.0,
            gamma_pullback=1.0,
            kappa_pullback=100.0,
            local_affine=False,
            center_cone=eff_center,
            ns_steps=eff_ns,
            device=device,
        ),
    }
    for name in (
        "naive_piecewise",
        "atlas_shrinkage_polar",
        "atlas_fullpolar_cond",
        "atlas_fullpolar_unclamped",
    ):
        models[name].fit_anchors(z0_warmup, seed=42)
    return models


def run_streaming_benchmark(
    bench_name: str,
    model: torch.nn.Module,
    controller: DualStateAdapterController,
    gallery_items: Sequence[Tuple[Path, int, str, int]],
    stream_items: Sequence[Tuple[Path, int, str, int]],
    query_items: Sequence[Tuple[Path, int, str, int]],
    prototypes: Optional[torch.Tensor],
    objective: str,
    lr: float,
    batch_size: int,
    num_charts: Optional[int] = None,
    tau: Optional[float] = None,
    lambda_reg: Optional[float] = None,
    beta: Optional[float] = None,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    extra_text_gallery: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    query_domains: Optional[Sequence[str]] = None,
    model_type: str = "clip",
    gamma: Optional[float] = None,
    kappa_max: Optional[float] = None,
    no_tqdm: bool = False,
    log_interval: int = 10,
    metrics_log_path: Optional[Path] = None,
    seed: int = 42,
) -> Dict[str, object]:
    """Execute one streaming TTA backward-compatibility benchmark."""
    seed_everything(seed)
    silence_external_progress(no_tqdm)
    reset_gpu_peak_mem()
    controller.reset()
    controller.set_frozen()

    t_start = time.perf_counter()
    # 1. Encode frozen legacy gallery G_0 (never re-indexed during online operation)
    gal_z0, gal_y = encode_images(model, gallery_items, batch_size=128, device=device, dtype=dtype, model_type=model_type)
    qry_z0, qry_y = encode_images(model, query_items, batch_size=128, device=device, dtype=dtype, model_type=model_type)
    dim = gal_z0.shape[-1]

    # Source-Only baseline (eta=0)
    src_i2i = compute_retrieval_metrics(qry_z0.to(device), gal_z0.to(device), qry_y, gal_y)
    src_cm = {}
    if extra_text_gallery is not None:
        txt_z0, txt_y = extra_text_gallery
        src_cm = {
            "I2T": compute_retrieval_metrics(qry_z0.to(device), txt_z0.to(device), qry_y, txt_y),
            "T2I": compute_retrieval_metrics(txt_z0.to(device), qry_z0.to(device), txt_y, qry_y),
        }

    # 2. Initialize all transport methods on frozen gallery embeddings (no raw images retained)
    transports = build_transports(
        dim=dim,
        z0_warmup=gal_z0.to(device),
        num_charts=num_charts,
        tau=tau,
        lambda_reg=lambda_reg,
        beta=beta,
        device=device,
        gamma=gamma,
        kappa_max=kappa_max,
    )

    # 3. Single-pass online TTA stream
    optimizer = torch.optim.AdamW(controller.trainable_params, lr=lr, weight_decay=1e-4)
    stream_ds = CorruptedImageListDataset(stream_items, build_vision_transform(model_type))
    stream_loader = DataLoader(stream_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    proto_dev = prototypes.to(device) if prototypes is not None else None
    step_cos_log: List[float] = []
    # Collect streaming multi-version embeddings mapped into canonical space phi_0 as they arrive
    mv_raw_embs: List[torch.Tensor] = []
    mv_labels: List[torch.Tensor] = []
    mv_mapped: Dict[str, List[torch.Tensor]] = {k: [] for k in transports}

    logger = MetricsLogger(metrics_log_path if metrics_log_path is not None else get_out_dir() / "metrics.jsonl")
    pbar = AdaptiveProgress(
        stream_loader,
        total=len(stream_loader),
        desc=bench_name,
        unit="batch",
        no_tqdm=no_tqdm,
        log_interval=max(log_interval, 10),
    )
    for step_idx, (imgs, lbls, _) in enumerate(pbar):
        imgs = imgs.to(device, dtype=dtype, non_blocking=True)
        z0_b, zt_b, info = tta_step(
            model=model,
            controller=controller,
            optimizer=optimizer,
            pixel_values=imgs,
            objective=objective,
            prototypes=proto_dev,
        )
        step_cos_log.append(info["pair_cos"])
        mv_raw_embs.append(zt_b.cpu())
        mv_labels.append(lbls.long())

        for name, tr in transports.items():
            tr.update(z0_b, zt_b)
            mv_mapped[name].append(tr.map_t_to_0(zt_b).cpu())

        pbar.set_postfix({"cos": info["pair_cos"], "mem_mb": round(gpu_peak_mem_mb(), 0)})
        if (step_idx + 1) % max(log_interval, 10) == 0 or (step_idx + 1) == len(stream_loader):
            logger.log(
                step_idx + 1,
                {"pair_cos": round(float(info["pair_cos"]), 5)},
                extra={"benchmark": bench_name},
            )

    # 4. Evaluate final adapted encoder phi_T
    controller.set_adapted()
    qry_zt, _ = encode_images(model, query_items, batch_size=128, device=device, dtype=dtype, model_type=model_type)
    gal_zt_oracle, _ = encode_images(model, gallery_items, batch_size=128, device=device, dtype=dtype, model_type=model_type)

    # Non-rigid folding diagnostics on held-out paired (qry_z0, qry_zt)
    atlas_ref = transports["atlas_shrinkage_polar"]
    # Assign each query to frozen chart anchor for folding diagnosis
    uc = F.normalize(qry_z0.to(device) - atlas_ref.cone_mean.unsqueeze(0), dim=-1)
    qry_chart_ids = (uc @ atlas_ref.anchors.T).argmax(dim=-1)
    folding = measure_nonrigid_folding(qry_z0.to(device), qry_zt.to(device), qry_chart_ids)

    # Retrieval evaluation: Query-to-Legacy (t -> 0) and Legacy-to-Current (0 -> t)
    gal_z0_d = gal_z0.to(device)
    qry_zt_d = qry_zt.to(device)
    qry_z0_d = qry_z0.to(device)

    i2i_t20: Dict[str, Dict[str, float]] = {
        "source_only_eta0": src_i2i,
        "oracle_reindexed_t_vs_t": compute_retrieval_metrics(qry_zt_d, gal_zt_oracle.to(device), qry_y, gal_y),
        "nocomp_zt_vs_z0": compute_retrieval_metrics(qry_zt_d, gal_z0_d, qry_y, gal_y),
    }
    i2i_02t: Dict[str, Dict[str, float]] = {}
    tearing: Dict[str, Dict[str, float]] = {}
    cm_eval: Dict[str, Dict[str, Dict[str, float]]] = {}
    if extra_text_gallery is not None:
        txt_z0_d = extra_text_gallery[0].to(device)
        txt_y = extra_text_gallery[1]
        cm_eval["source_only_eta0"] = src_cm
        cm_eval["nocomp_zt_vs_txt0"] = {
            "I2T": compute_retrieval_metrics(qry_zt_d, txt_z0_d, qry_y, txt_y),
            "T2I_final_img": compute_retrieval_metrics(txt_z0_d, qry_zt_d, txt_y, qry_y),
            "T2I_stream_mv": compute_retrieval_metrics(
                txt_z0_d, torch.cat(mv_raw_embs, dim=0).to(device), txt_y, torch.cat(mv_labels, dim=0)
            ),
        }

    # Multi-version streaming index evaluation (query frozen gal_z0 -> multi-version stream gallery)
    mv_gal_y = torch.cat(mv_labels, dim=0)
    mv_eval: Dict[str, Dict[str, float]] = {
        "nocomp_mv": compute_retrieval_metrics(
            qry_z0_d, torch.cat(mv_raw_embs, dim=0).to(device), qry_y, mv_gal_y
        )
    }

    for name, tr in transports.items():
        q_to_0 = tr.map_t_to_0(qry_zt_d)
        g_to_t = tr.map_0_to_t(gal_z0_d)
        i2i_t20[name] = compute_retrieval_metrics(q_to_0, gal_z0_d, qry_y, gal_y)
        i2i_02t[name] = compute_retrieval_metrics(qry_zt_d, g_to_t, qry_y, gal_y)
        if hasattr(tr, "map_t_to_0_adjoint"):
            q_adj = tr.map_t_to_0_adjoint(qry_zt_d)
            i2i_t20[f"{name}_adjoint"] = compute_retrieval_metrics(q_adj, gal_z0_d, qry_y, gal_y)
        tearing[name] = measure_boundary_tearing(qry_z0_d, q_to_0, qry_chart_ids)
        mv_eval[name] = compute_retrieval_metrics(
            qry_z0_d, torch.cat(mv_mapped[name], dim=0).to(device), qry_y, mv_gal_y
        )
        if extra_text_gallery is not None:
            txt_z0_d = extra_text_gallery[0].to(device)
            txt_y = extra_text_gallery[1]
            cm_eval[name] = {
                "I2T": compute_retrieval_metrics(q_to_0, txt_z0_d, qry_y, txt_y),
                "T2I_final_img": compute_retrieval_metrics(txt_z0_d, q_to_0, txt_y, qry_y),
                "T2I_stream_mv": compute_retrieval_metrics(
                    txt_z0_d, torch.cat(mv_mapped[name], dim=0).to(device), txt_y, mv_gal_y
                ),
            }
            if hasattr(tr, "map_t_to_0_adjoint"):
                q_adj = tr.map_t_to_0_adjoint(qry_zt_d)
                cm_eval[f"{name}_adjoint"] = {
                    "I2T": compute_retrieval_metrics(q_adj, txt_z0_d, qry_y, txt_y),
                    "T2I_final_img": compute_retrieval_metrics(txt_z0_d, q_adj, txt_y, qry_y),
                }

    # Per-domain breakdown if provided (e.g. DomainNet clipart / painting / sketch)
    per_domain: Dict[str, Dict[str, Dict[str, float]]] = {}
    if query_domains is not None:
        dom_arr = list(query_domains)
        for dom in sorted(set(dom_arr)):
            idx = torch.tensor([i for i, d in enumerate(dom_arr) if d == dom], dtype=torch.long)
            per_domain[dom] = {
                "source_only_eta0": compute_retrieval_metrics(qry_z0_d[idx], gal_z0_d, qry_y[idx], gal_y),
                "oracle_reindexed": compute_retrieval_metrics(qry_zt_d[idx], gal_zt_oracle.to(device), qry_y[idx], gal_y),
                "nocomp": compute_retrieval_metrics(qry_zt_d[idx], gal_z0_d, qry_y[idx], gal_y),
            }
            for name, tr in transports.items():
                q_dom = tr.map_t_to_0(qry_zt_d[idx])
                per_domain[dom][name] = compute_retrieval_metrics(q_dom, gal_z0_d, qry_y[idx], gal_y)
                if hasattr(tr, "map_t_to_0_adjoint"):
                    q_dom_adj = tr.map_t_to_0_adjoint(qry_zt_d[idx])
                    per_domain[dom][f"{name}_adjoint"] = compute_retrieval_metrics(q_dom_adj, gal_z0_d, qry_y[idx], gal_y)

    elapsed_s = time.perf_counter() - t_start
    return {
        "benchmark": bench_name,
        "objective": objective,
        "param_mode": controller.param_mode,
        "lr": lr,
        "num_charts": num_charts,
        "tau": tau,
        "lambda_reg": lambda_reg,
        "stream_steps": len(step_cos_log),
        "stream_pair_cos_start": step_cos_log[0] if step_cos_log else 1.0,
        "stream_pair_cos_end": step_cos_log[-1] if step_cos_log else 1.0,
        "stream_pair_cos_min": min(step_cos_log) if step_cos_log else 1.0,
        "elapsed_sec": round(elapsed_s, 1),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 1) if torch.cuda.is_available() else 0.0,
        "folding_diagnostics": folding,
        "i2i_query_to_legacy_t20": i2i_t20,
        "i2i_legacy_to_current_02t": i2i_02t,
        "multi_version_stream_index": mv_eval,
        "cross_modal_eval": cm_eval,
        "per_domain_t20": per_domain,
        "boundary_tearing": tearing,
        "atlas_polar_diagnostics": transports["atlas_shrinkage_polar"].diagnostics(),
        "atlas_fullpolar_cond_diagnostics": transports["atlas_fullpolar_cond"].diagnostics(),
        "atlas_fullpolar_unclamped_diagnostics": transports["atlas_fullpolar_unclamped"].diagnostics(),
        "run_meta": collect_run_metadata(seed=seed, repo_root=ROOT),
    }


def load_flickr30k(data_root: Path) -> Tuple[List[Tuple[Path, int]], List[str], List[int]]:
    fdir = data_root / "flickr30k"
    img_dir = fdir / "images"
    cap_dir = fdir / "captions"
    img_files = sorted(img_dir.iterdir())
    images: List[Tuple[Path, int]] = []
    captions: List[str] = []
    cap_labels: List[int] = []
    for idx, p in enumerate(img_files):
        stem = p.stem
        txt_path = cap_dir / f"{stem}.txt"
        if not txt_path.exists():
            continue
        lines = [ln.strip() for ln in txt_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        images.append((p, idx))
        for ln in lines[:5]:
            captions.append(ln)
            cap_labels.append(idx)
    return images, captions, cap_labels


def load_cub200(
    data_root: Path,
    shuffle_test: bool = True,
    seed: int = 42,
) -> Tuple[List[Tuple[Path, int]], List[Tuple[Path, int]], List[str]]:
    base = data_root / "cub200" / "CUB_200_2011"
    if not (base / "images.txt").exists():
        cands = list((data_root / "cub200").rglob("images.txt"))
        if not cands:
            raise FileNotFoundError(f"CUB_200_2011 images.txt not found under {data_root / 'cub200'}")
        base = cands[0].parent

    id_to_rel = {}
    for ln in (base / "images.txt").read_text(encoding="utf-8").splitlines():
        img_id, rel = ln.strip().split()
        id_to_rel[int(img_id)] = rel

    id_to_cls = {}
    for ln in (base / "image_class_labels.txt").read_text(encoding="utf-8").splitlines():
        img_id, cls_id = ln.strip().split()
        id_to_cls[int(img_id)] = int(cls_id) - 1

    id_to_train = {}
    for ln in (base / "train_test_split.txt").read_text(encoding="utf-8").splitlines():
        img_id, is_tr = ln.strip().split()
        id_to_train[int(img_id)] = int(is_tr) == 1

    class_names = []
    for ln in (base / "classes.txt").read_text(encoding="utf-8").splitlines():
        _, cname = ln.strip().split()
        clean = cname.split(".", 1)[-1].replace("_", " ")
        class_names.append(clean)

    train_items, test_items = [], []
    for img_id in sorted(id_to_rel):
        tup = (base / "images" / id_to_rel[img_id], id_to_cls[img_id])
        if id_to_train[img_id]:
            train_items.append(tup)
        else:
            test_items.append(tup)
    if shuffle_test:
        random.Random(seed).shuffle(test_items)
    return train_items, test_items, class_names


def load_domainnet(data_root: Path) -> Tuple[Dict[str, Dict[str, List[Tuple[Path, int]]]], List[str]]:
    ddir = data_root / "domainnet"
    manifest = json.loads((ddir / "manifest.json").read_text(encoding="utf-8"))
    by_dom: Dict[str, Dict[str, List[Tuple[Path, int]]]] = {}
    for rec in manifest["records"]:
        dom, spl = rec["domain"], rec["split"]
        by_dom.setdefault(dom, {}).setdefault(spl, []).append((ddir / rec["path"], int(rec["label"])))
    return by_dom, manifest["class_names"]


def main() -> None:
    tcfg = get_default_transport_config()
    parser = argparse.ArgumentParser(description="Streaming retrieval backward-compatibility benchmark runner.")
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=["flickr30k_c", "cub200_c", "domainnet_stream"],
        choices=["flickr30k_c", "cub200_c", "domainnet_stream"],
    )
    parser.add_argument("--model_dir", type=str, default="clip_b16")
    parser.add_argument("--data_root", type=str, default=str(get_data_root()))
    parser.add_argument("--param_mode", type=str, default="lora", choices=["lora", "ln"])
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_charts", type=int, default=int(tcfg["num_charts"]))
    parser.add_argument("--tau", type=float, default=float(tcfg["tau"]))
    parser.add_argument("--lambda_reg", type=float, default=float(tcfg["local_ridge"]))
    parser.add_argument("--beta", type=float, default=float(tcfg["beta"]))
    parser.add_argument("--gamma", type=float, default=float(tcfg["gamma"]))
    parser.add_argument("--kappa_max", type=float, default=float(tcfg["kappa_max"]))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default=str(get_out_dir()))
    add_progress_args(parser)
    args = parser.parse_args()

    seed_everything(args.seed)
    silence_external_progress(args.no_tqdm)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    data_root = get_data_root(args.data_root)
    out_dir = get_out_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_mkey = str(args.model_dir).lower()
    resolved_model = resolve_model_path(args.model_dir)
    res_mname = Path(resolved_model).name.lower()
    if "dinov2" in raw_mkey or "dinov2" in res_mname:
        raise ValueError(
            "Pure-visual DINOv2 has no text encoder for text-prototype benchmarks; "
            "use scripts/run_visual_and_plugin_benchmarks.py or scripts/run_extended_benchmarks.py instead."
        )
    inject_lora = args.param_mode == "lora"
    model, processor, loras = load_local_vl_backbone(
        resolved_model, device=device, dtype=dtype, inject_lora=inject_lora, rank=8, alpha=16.0, last_n_layers=6
    )
    model_type = "siglip" if ("siglip" in raw_mkey or "siglip" in res_mname) else "clip"
    if model_type == "siglip":
        backbone_tag = "siglip2_b16"
    elif "l14" in raw_mkey or "large-patch14" in res_mname:
        backbone_tag = "clip_l14"
    else:
        backbone_tag = "clip_b16"
    tag = f"{backbone_tag}_{args.param_mode}"
    controller = DualStateAdapterController(model, param_mode=args.param_mode, lora_modules=loras)

    all_reports = {}

    if "flickr30k_c" in args.benchmarks:
        print(f"=== Running Benchmark 1: Flickr30K-C Cross-Modal Streaming TTA ({tag}) ===", flush=True)
        imgs, caps, cap_y = load_flickr30k(data_root)
        txt_z0 = encode_texts(model, processor, caps, device=device, model_type=model_type)
        txt_y_t = torch.tensor(cap_y, dtype=torch.long)

        gal_clean = [(p, y, "clean", 0) for p, y in imgs]
        corrs = ("gaussian_noise", "gaussian_blur", "contrast", "pixelate")
        stream_seq = [(p, y, c, 3) for c in corrs for p, y in imgs]
        qry_mix = [(p, y, corrs[i % len(corrs)], 3) for i, (p, y) in enumerate(imgs)]

        rep = run_streaming_benchmark(
            bench_name="flickr30k_c",
            model=model,
            controller=controller,
            gallery_items=gal_clean,
            stream_items=stream_seq,
            query_items=qry_mix,
            prototypes=txt_z0,
            objective="crossmodal_tcr",
            lr=args.lr,
            batch_size=args.batch_size,
            num_charts=args.num_charts,
            tau=args.tau,
            lambda_reg=args.lambda_reg,
            beta=args.beta,
            device=device,
            dtype=dtype,
            extra_text_gallery=(txt_z0, txt_y_t),
            model_type=model_type,
            gamma=args.gamma,
            kappa_max=args.kappa_max,
            no_tqdm=args.no_tqdm,
            log_interval=args.log_interval,
            metrics_log_path=out_dir / "metrics.jsonl",
            seed=args.seed,
        )
        all_reports["flickr30k_c"] = rep
        (out_dir / f"flickr30k_c_{tag}.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        cm = rep["cross_modal_eval"]
        print(
            f"[Flickr30K-C {tag}] I2T R1/mAP: Glob={cm['global_m1']['I2T']['R@1']:.2f}/{cm['global_m1']['I2T']['mAP']:.2f} "
            f"MLP={cm['drift_adapter_mlp']['I2T']['R@1']:.2f}/{cm['drift_adapter_mlp']['I2T']['mAP']:.2f} "
            f"Cond={cm['atlas_fullpolar_cond']['I2T']['R@1']:.2f}/{cm['atlas_fullpolar_cond']['I2T']['mAP']:.2f} | "
            f"T2I_MV mAP: Glob={cm['global_m1']['T2I_stream_mv']['mAP']:.2f} "
            f"MLP={cm['drift_adapter_mlp']['T2I_stream_mv']['mAP']:.2f} "
            f"Cond={cm['atlas_fullpolar_cond']['T2I_stream_mv']['mAP']:.2f}",
            flush=True,
        )

    if "cub200_c" in args.benchmarks:
        print(f"=== Running Benchmark 2: CUB-200-2011 Fine-Grained Corrupted Stream ({tag}) ===", flush=True)
        train_items, test_items, class_names = load_cub200(data_root)
        prompts = [f"a photo of a {c}, a type of bird." for c in class_names]
        proto_z0 = encode_texts(model, processor, prompts, device=device, model_type=model_type)

        gal_clean = [(p, y, "clean", 0) for p, y in train_items]
        corrs = ("gaussian_noise", "gaussian_blur", "contrast", "pixelate")
        chunk = len(test_items) // len(corrs)
        stream_seq = []
        for ci, c in enumerate(corrs):
            sl = test_items[ci * chunk : (ci + 1) * chunk if ci < len(corrs) - 1 else len(test_items)]
            stream_seq.extend([(p, y, c, 3) for p, y in sl])

        rep = run_streaming_benchmark(
            bench_name="cub200_c",
            model=model,
            controller=controller,
            gallery_items=gal_clean,
            stream_items=stream_seq,
            query_items=stream_seq,
            prototypes=proto_z0,
            objective="zeroshot_sar",
            lr=args.lr,
            batch_size=args.batch_size,
            num_charts=args.num_charts,
            tau=args.tau,
            lambda_reg=args.lambda_reg,
            beta=args.beta,
            device=device,
            dtype=dtype,
            model_type=model_type,
            gamma=args.gamma,
            kappa_max=args.kappa_max,
            no_tqdm=args.no_tqdm,
            log_interval=args.log_interval,
            metrics_log_path=out_dir / "metrics.jsonl",
            seed=args.seed,
        )
        all_reports["cub200_c"] = rep
        (out_dir / f"cub200_c_{tag}.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        r = rep["i2i_query_to_legacy_t20"]
        r02 = rep["i2i_legacy_to_current_02t"]
        print(
            f"[CUB-200-C {tag}] R1/mAP | Ora={r['oracle_reindexed_t_vs_t']['R@1']:.2f}/{r['oracle_reindexed_t_vs_t']['mAP']:.2f} "
            f"Glob={r['global_m1']['R@1']:.2f}/{r['global_m1']['mAP']:.2f} "
            f"MLP(inv)={r['drift_adapter_mlp']['R@1']:.2f}/{r['drift_adapter_mlp']['mAP']:.2f} "
            f"Cond-Adj={r['atlas_fullpolar_cond_adjoint']['R@1']:.2f}/{r['atlas_fullpolar_cond_adjoint']['mAP']:.2f} "
            f"Uncl-Adj={r['atlas_fullpolar_unclamped_adjoint']['R@1']:.2f}/{r['atlas_fullpolar_unclamped_adjoint']['mAP']:.2f} "
            f"Cond(0->t)={r02['atlas_fullpolar_cond']['R@1']:.2f}/{r02['atlas_fullpolar_cond']['mAP']:.2f}",
            flush=True,
        )

    if "domainnet_stream" in args.benchmarks:
        print(f"=== Running Benchmark 3: DomainNet Multi-Style Stream ({tag}) ===", flush=True)
        by_dom, class_names = load_domainnet(data_root)
        prompts = [f"a photo or drawing of a {c.replace('_', ' ')}." for c in class_names]
        proto_z0 = encode_texts(model, processor, prompts, device=device, model_type=model_type)

        gal_real = [(p, y, "clean", 0) for p, y in by_dom["real"]["train"]]
        stream_seq = []
        for dom in ("clipart", "painting", "sketch"):
            stream_seq.extend([(p, y, "clean", 0) for p, y in by_dom[dom]["train"]])

        qry_items, qry_doms = [], []
        for dom in ("clipart", "painting", "sketch"):
            for p, y in by_dom[dom]["test"]:
                qry_items.append((p, y, "clean", 0))
                qry_doms.append(dom)

        rep = run_streaming_benchmark(
            bench_name="domainnet_stream",
            model=model,
            controller=controller,
            gallery_items=gal_real,
            stream_items=stream_seq,
            query_items=qry_items,
            prototypes=proto_z0,
            objective="zeroshot_sar",
            lr=args.lr,
            batch_size=args.batch_size,
            num_charts=args.num_charts,
            tau=args.tau,
            lambda_reg=args.lambda_reg,
            beta=args.beta,
            device=device,
            dtype=dtype,
            query_domains=qry_doms,
            model_type=model_type,
            gamma=args.gamma,
            kappa_max=args.kappa_max,
            no_tqdm=args.no_tqdm,
            log_interval=args.log_interval,
            metrics_log_path=out_dir / "metrics.jsonl",
            seed=args.seed,
        )
        all_reports["domainnet_stream"] = rep
        (out_dir / f"domainnet_{tag}.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        r = rep["i2i_query_to_legacy_t20"]
        r02 = rep["i2i_legacy_to_current_02t"]
        print(
            f"[DomainNet {tag}] R1/mAP | Ora={r['oracle_reindexed_t_vs_t']['R@1']:.2f}/{r['oracle_reindexed_t_vs_t']['mAP']:.2f} "
            f"Glob={r['global_m1']['R@1']:.2f}/{r['global_m1']['mAP']:.2f} "
            f"MLP(inv)={r['drift_adapter_mlp']['R@1']:.2f}/{r['drift_adapter_mlp']['mAP']:.2f} "
            f"Cond-Adj={r['atlas_fullpolar_cond_adjoint']['R@1']:.2f}/{r['atlas_fullpolar_cond_adjoint']['mAP']:.2f} "
            f"Uncl-Adj={r['atlas_fullpolar_unclamped_adjoint']['R@1']:.2f}/{r['atlas_fullpolar_unclamped_adjoint']['mAP']:.2f} "
            f"Cond(0->t)={r02['atlas_fullpolar_cond']['R@1']:.2f}/{r02['atlas_fullpolar_cond']['mAP']:.2f}",
            flush=True,
        )

    summary_path = out_dir / f"streaming_summary_{tag}.json"
    if summary_path.exists():
        try:
            merged_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(merged_summary, dict):
                merged_summary.update(all_reports)
                all_reports = merged_summary
        except Exception:
            pass
    attach_run_meta(all_reports, seed=args.seed, repo_root=ROOT)
    summary_path.write_text(json.dumps(all_reports, indent=2), encoding="utf-8")
    print(f"Saved streaming summary -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
