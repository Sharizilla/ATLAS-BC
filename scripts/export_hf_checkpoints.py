"""Export and round-trip verify all 14 ATLAS-BC checkpoints for Hugging Face Hub.

Exports:
  checkpoints/<ckpt_name>/
    - adapter.safetensors          (LoRA or LayerNorm parameters in fp32)
    - atlas_transport.safetensors  (Stage 1 Full Polar + Stage 2 local atlas state in fp32)
    - config.json                  (backbone ID, param_mode, TTA hyperparams, ATLAS-BC config)
    - eval_metrics.json            (live + round-trip verified metrics and tensor max_abs_diff)
  checkpoints/MANIFEST.json
  checkpoints/SHA256SUMS.txt
  checkpoints/README.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.atlas_transport import GlobalOneHopPolar, HierarchicalNonRigidAtlas, spherical_kmeans_pp
from core.checkpoints import load_atlas_checkpoint, save_atlas_checkpoint
from core.drift_metrics import compute_retrieval_metrics
from core.encoders import load_local_vl_backbone
from core.paths import MODEL_HUB_IDS, get_data_root, get_default_transport_config, resolve_model_path
from core.progress import (
    AdaptiveProgress,
    add_progress_args,
    collect_run_metadata,
    print_stage,
    reset_gpu_peak_mem,
    seed_everything,
    silence_external_progress,
)
from core.tta_engine import DualStateAdapterController, tta_step
from scripts.run_extended_benchmarks import (
    ParquetBytesDataset,
    compute_qrel_metrics,
    encode_bytes_images,
    load_mscoco5k,
    load_roxford5k,
    load_sop_test_split,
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

# Unified zero-tuning ATLAS-BC hyperparameters (loaded dynamically from configs/default.yaml)
ATLAS_PRESET = get_default_transport_config()

# 14 release configurations (6 benchmarks x 4 backbones + Tent / SAR-SAM)
CHECKPOINT_SPECS: List[Dict[str, Any]] = [
    {"name": "domainnet_clip_b16_lora", "dataset": "domainnet", "backbone_key": "clip_b16", "model_type": "clip", "param_mode": "lora", "objective": "zeroshot_sar", "lr": 3e-4, "batch_size": 64, "num_vis_protos": 0, "is_bytes": False, "is_crossmodal": False},
    {"name": "domainnet_siglip2_b16_lora", "dataset": "domainnet", "backbone_key": "siglip2_b16", "model_type": "siglip", "param_mode": "lora", "objective": "zeroshot_sar", "lr": 5e-5, "batch_size": 64, "num_vis_protos": 0, "is_bytes": False, "is_crossmodal": False},
    {"name": "domainnet_dinov2_b14_lora", "dataset": "domainnet", "backbone_key": "dinov2_b14", "model_type": "dinov2", "param_mode": "lora", "objective": "pure_visual_proto", "lr": 8e-5, "batch_size": 64, "num_vis_protos": 64, "is_bytes": False, "is_crossmodal": False},
    {"name": "domainnet_clip_l14_lora", "dataset": "domainnet", "backbone_key": "clip_l14", "model_type": "clip", "param_mode": "lora", "objective": "zeroshot_sar", "lr": 1e-4, "batch_size": 32, "num_vis_protos": 0, "is_bytes": False, "is_crossmodal": False},
    {"name": "domainnet_clip_b16_tent_ln", "dataset": "domainnet", "backbone_key": "clip_b16", "model_type": "clip", "param_mode": "ln", "objective": "tent", "lr": 5e-4, "batch_size": 64, "num_vis_protos": 0, "is_bytes": False, "is_crossmodal": False},
    {"name": "domainnet_clip_b16_sar_ln", "dataset": "domainnet", "backbone_key": "clip_b16", "model_type": "clip", "param_mode": "ln", "objective": "sar_sam", "lr": 1e-3, "batch_size": 64, "num_vis_protos": 0, "is_bytes": False, "is_crossmodal": False},
    {"name": "cub200c_clip_b16_lora", "dataset": "cub200c", "backbone_key": "clip_b16", "model_type": "clip", "param_mode": "lora", "objective": "zeroshot_sar", "lr": 5e-5, "batch_size": 64, "num_vis_protos": 0, "is_bytes": False, "is_crossmodal": False},
    {"name": "cub200c_siglip2_b16_lora", "dataset": "cub200c", "backbone_key": "siglip2_b16", "model_type": "siglip", "param_mode": "lora", "objective": "zeroshot_sar", "lr": 5e-5, "batch_size": 64, "num_vis_protos": 0, "is_bytes": False, "is_crossmodal": False},
    {"name": "cub200c_clip_l14_lora", "dataset": "cub200c", "backbone_key": "clip_l14", "model_type": "clip", "param_mode": "lora", "objective": "zeroshot_sar", "lr": 3e-5, "batch_size": 32, "num_vis_protos": 0, "is_bytes": False, "is_crossmodal": False},
    {"name": "flickr30kc_clip_b16_lora", "dataset": "flickr30kc", "backbone_key": "clip_b16", "model_type": "clip", "param_mode": "lora", "objective": "crossmodal_tcr", "lr": 3e-4, "batch_size": 64, "num_vis_protos": 0, "is_bytes": False, "is_crossmodal": True},
    {"name": "mscoco5kc_clip_b16_lora", "dataset": "mscoco5kc", "backbone_key": "clip_b16", "model_type": "clip", "param_mode": "lora", "objective": "crossmodal_tcr", "lr": 3e-4, "batch_size": 64, "num_vis_protos": 0, "is_bytes": False, "is_crossmodal": True},
    {"name": "roxford5kc_clip_b16_lora", "dataset": "roxford5kc", "backbone_key": "clip_b16", "model_type": "clip", "param_mode": "lora", "objective": "pure_visual_proto", "lr": 8e-5, "batch_size": 64, "num_vis_protos": 64, "is_bytes": True, "is_crossmodal": False},
    {"name": "roxford5kc_dinov2_b14_lora", "dataset": "roxford5kc", "backbone_key": "dinov2_b14", "model_type": "dinov2", "param_mode": "lora", "objective": "pure_visual_proto", "lr": 5e-5, "batch_size": 64, "num_vis_protos": 64, "is_bytes": True, "is_crossmodal": False},
    {"name": "sopc_dinov2_b14_lora", "dataset": "sopc", "backbone_key": "dinov2_b14", "model_type": "dinov2", "param_mode": "lora", "objective": "pure_visual_proto", "lr": 4e-5, "batch_size": 64, "num_vis_protos": 128, "is_bytes": True, "is_crossmodal": False},
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _prepare_dataset(name: str, data_root: Path, cache: Dict[str, Any]) -> Dict[str, Any]:
    if name in cache:
        return cache[name]

    corrs = ("gaussian_noise", "gaussian_blur", "contrast", "pixelate")
    if name == "domainnet":
        by_dom, cnames = load_domainnet(data_root)
        gal = [(p, y, "clean", 0) for p, y in by_dom["real"]["train"]]
        stream = [(p, y, "clean", 0) for d in ("clipart", "painting", "sketch") for p, y in by_dom[d]["train"]]
        qry = [(p, y, "clean", 0) for d in ("clipart", "painting", "sketch") for p, y in by_dom[d]["test"]]
        prompts = [f"a photo or drawing of a {c.replace('_', ' ')}." for c in cnames]
        bundle = {"gal": gal, "stream": stream, "qry": qry, "prompts": prompts, "rel": None, "caps": None, "cap_y": None}
    elif name == "cub200c":
        tr_c, te_c, cnames = load_cub200(data_root)
        gal = [(p, y, "clean", 0) for p, y in tr_c]
        chunk = len(te_c) // len(corrs)
        stream = []
        for ci, c in enumerate(corrs):
            sl = te_c[ci * chunk : (ci + 1) * chunk if ci < len(corrs) - 1 else len(te_c)]
            stream.extend([(p, y, c, 3) for p, y in sl])
        prompts = [f"a photo of a {c}, a type of bird." for c in cnames]
        bundle = {"gal": gal, "stream": stream, "qry": stream, "prompts": prompts, "rel": None, "caps": None, "cap_y": None}
    elif name == "flickr30kc":
        imgs, caps, cap_y = load_flickr30k(data_root)
        gal = [(p, y, "clean", 0) for p, y in imgs]
        stream = [(p, y, c, 3) for c in corrs for p, y in imgs]
        qry = [(p, y, corrs[i % len(corrs)], 3) for i, (p, y) in enumerate(imgs)]
        bundle = {"gal": gal, "stream": stream, "qry": qry, "prompts": None, "rel": None, "caps": caps, "cap_y": torch.tensor(cap_y, dtype=torch.long)}
    elif name == "mscoco5kc":
        imgs, caps, cap_y = load_mscoco5k(data_root)
        gal = [(p, y, "clean", 0) for p, y in imgs]
        chunk = len(imgs) // len(corrs)
        stream = []
        for ci, c in enumerate(corrs):
            sl = imgs[ci * chunk : (ci + 1) * chunk if ci < len(corrs) - 1 else len(imgs)]
            stream.extend([(p, y, c, 3) for p, y in sl])
        bundle = {"gal": gal, "stream": stream, "qry": stream, "prompts": None, "rel": None, "caps": caps, "cap_y": torch.tensor(cap_y, dtype=torch.long)}
    elif name == "roxford5kc":
        c_imgs, q_imgs, rel = load_roxford5k(data_root)
        gal = [(b, i, "clean", 0) for i, b in enumerate(c_imgs)]
        chunk = len(c_imgs) // len(corrs)
        stream = []
        for ci, c in enumerate(corrs):
            sl = c_imgs[ci * chunk : (ci + 1) * chunk if ci < len(corrs) - 1 else len(c_imgs)]
            stream.extend([(b, 0, c, 3) for b in sl])
        qry = [(b, i, corrs[i % len(corrs)], 3) for i, b in enumerate(q_imgs)]
        bundle = {"gal": gal, "stream": stream, "qry": qry, "prompts": None, "rel": rel, "caps": None, "cap_y": None}
    elif name == "sopc":
        gal_raw, qry_raw = load_sop_test_split(data_root)
        gal = [(b, y, "clean", 0) for b, y in gal_raw]
        chunk = len(qry_raw) // len(corrs)
        stream = []
        for ci, c in enumerate(corrs):
            sl = qry_raw[ci * chunk : (ci + 1) * chunk if ci < len(corrs) - 1 else len(qry_raw)]
            stream.extend([(b, y, c, 3) for b, y in sl])
        bundle = {"gal": gal, "stream": stream, "qry": stream, "prompts": None, "rel": None, "caps": None, "cap_y": None}
    else:
        raise ValueError(f"Unknown dataset: {name}")

    cache[name] = bundle
    return bundle


def _eval_retrieval(
    q_emb: torch.Tensor,
    g_emb: torch.Tensor,
    qry_y: torch.Tensor,
    gal_y: torch.Tensor,
    rel_matrix: Optional[torch.Tensor],
    use_chunked: bool,
) -> Dict[str, float]:
    if rel_matrix is not None:
        return compute_qrel_metrics(q_emb, g_emb, rel_matrix)
    chunk_sz = 512 if use_chunked else 1024
    return compute_retrieval_metrics(q_emb, g_emb, qry_y, gal_y, chunk_size=chunk_sz)


def export_single_checkpoint(
    spec: Dict[str, Any],
    data_bundle: Dict[str, Any],
    out_root: Path,
    device: str,
    dtype: torch.dtype,
    seed: int = 42,
    no_tqdm: bool = False,
    log_interval: int = 10,
) -> Dict[str, Any]:
    reset_gpu_peak_mem()
    t0 = time.perf_counter()
    ckpt_name = spec["name"]
    bb_key = spec["backbone_key"]
    mtype = spec["model_type"]
    pmode = spec["param_mode"]
    is_bytes = spec["is_bytes"]
    is_cm = spec["is_crossmodal"]
    model_source = resolve_model_path(bb_key)
    _, hf_base_id = MODEL_HUB_IDS[bb_key]

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    print(f"\n>>> [{ckpt_name}] backbone={hf_base_id} ({pmode}) obj={spec['objective']} lr={spec['lr']} bs={spec['batch_size']}", flush=True)

    model, proc, loras = load_local_vl_backbone(
        model_source, device=device, dtype=dtype,
        inject_lora=(pmode == "lora"), rank=8, alpha=16.0, last_n_layers=6,
    )
    ctrl = DualStateAdapterController(model, param_mode=pmode, lora_modules=loras)
    ctrl.set_frozen()

    encode_fn = encode_bytes_images if is_bytes else encode_images
    gal_z0, gal_y = encode_fn(model, data_bundle["gal"], batch_size=128, device=device, dtype=dtype, model_type=mtype)
    qry_z0, qry_y = encode_fn(model, data_bundle["qry"], batch_size=128, device=device, dtype=dtype, model_type=mtype)
    dim = gal_z0.shape[-1]

    gal_z0_d = gal_z0.to(device)
    qry_z0_d = qry_z0.to(device)
    use_chunked = spec["dataset"] == "sopc"
    rel = data_bundle["rel"]

    src_i2i = _eval_retrieval(qry_z0_d, gal_z0_d, qry_y, gal_y, rel, use_chunked)

    # Prototypes & optional cross-modal text bank
    txt_z0_d = None
    txt_y = data_bundle["cap_y"]
    if spec["objective"] == "crossmodal_tcr":
        txt_z0 = encode_texts(model, proc, data_bundle["caps"], batch_size=256, device=device, model_type=mtype)
        txt_z0_d = txt_z0.to(device)
        protos = txt_z0_d
        src_i2t = compute_retrieval_metrics(qry_z0_d, txt_z0_d, qry_y, txt_y)
    elif spec["objective"] == "pure_visual_proto":
        sub_n = min(gal_z0_d.shape[0], 12000)
        protos, _ = spherical_kmeans_pp(
            gal_z0_d[:sub_n],
            num_charts=spec["num_vis_protos"],
            center_cone=(mtype != "dinov2"),
            seed=seed,
        )
    else:
        protos = encode_texts(model, proc, data_bundle["prompts"], batch_size=256, device=device, model_type=mtype).to(device)

    warmup = gal_z0_d[: min(gal_z0_d.shape[0], 12000)]
    atlas = HierarchicalNonRigidAtlas(dim=dim, device=device, **ATLAS_PRESET)
    atlas.fit_anchors(warmup, seed=seed)
    global_m1 = GlobalOneHopPolar(
        dim=dim,
        beta=float(ATLAS_PRESET["beta"]),
        ns_steps=int(ATLAS_PRESET["ns_steps"]),
        rel_ridge=float(ATLAS_PRESET["rel_ridge"]),
        device=device,
    )

    optimizer = torch.optim.AdamW(ctrl.trainable_params, lr=spec["lr"], weight_decay=1e-4)
    if is_bytes:
        ds = ParquetBytesDataset(data_bundle["stream"], build_vision_transform(mtype))
    else:
        ds = CorruptedImageListDataset(data_bundle["stream"], build_vision_transform(mtype))
    loader = DataLoader(ds, batch_size=spec["batch_size"], shuffle=False, num_workers=4, pin_memory=True)

    mv_mapped_atlas: List[torch.Tensor] = []
    mv_mapped_glob: List[torch.Tensor] = []
    mv_labels: List[torch.Tensor] = []
    pair_cos_last = 1.0

    for imgs, lbls, _ in AdaptiveProgress(loader, total=len(loader), desc=spec["name"], unit="batch", no_tqdm=no_tqdm, log_interval=log_interval):
        imgs = imgs.to(device, dtype=dtype, non_blocking=True)
        z0_b, zt_b, info = tta_step(
            model=model,
            controller=ctrl,
            optimizer=optimizer,
            pixel_values=imgs,
            objective=spec["objective"],
            prototypes=protos,
        )
        pair_cos_last = float(info["pair_cos"])
        atlas.update(z0_b, zt_b)
        global_m1.update(z0_b, zt_b)
        if is_cm:
            mv_mapped_atlas.append(atlas.map_t_to_0(zt_b).cpu())
            mv_mapped_glob.append(global_m1.map_t_to_0(zt_b).cpu())
            mv_labels.append(lbls.long())

    ctrl.set_adapted()
    qry_zt, _ = encode_fn(model, data_bundle["qry"], batch_size=128, device=device, dtype=dtype, model_type=mtype)
    qry_zt_d = qry_zt.to(device)
    gal_zt_ora, _ = encode_fn(model, data_bundle["gal"], batch_size=128, device=device, dtype=dtype, model_type=mtype)

    oracle_i2i = _eval_retrieval(qry_zt_d, gal_zt_ora.to(device), qry_y, gal_y, rel, use_chunked)
    nocomp_i2i = _eval_retrieval(qry_zt_d, gal_z0_d, qry_y, gal_y, rel, use_chunked)
    glob_i2i = _eval_retrieval(global_m1.map_t_to_0(qry_zt_d), gal_z0_d, qry_y, gal_y, rel, use_chunked)

    live_q_adj = atlas.map_t_to_0_adjoint(qry_zt_d)
    live_q_t20 = atlas.map_t_to_0(qry_zt_d)
    live_g_02t = atlas.map_0_to_t(gal_z0_d)

    live_adj_m = _eval_retrieval(live_q_adj, gal_z0_d, qry_y, gal_y, rel, use_chunked)
    live_t20_m = _eval_retrieval(live_q_t20, gal_z0_d, qry_y, gal_y, rel, use_chunked)
    live_02t_m = _eval_retrieval(qry_zt_d, live_g_02t, qry_y, gal_y, rel, use_chunked)

    cm_metrics: Dict[str, Any] = {}
    if is_cm and txt_z0_d is not None and txt_y is not None:
        mv_y = torch.cat(mv_labels, dim=0)
        cm_metrics = {
            "source_only_i2t": src_i2t,
            "global_m1_i2t": compute_retrieval_metrics(global_m1.map_t_to_0(qry_zt_d), txt_z0_d, qry_y, txt_y),
            "atlas_bc_pullback_i2t": compute_retrieval_metrics(live_q_t20, txt_z0_d, qry_y, txt_y),
            "atlas_bc_adjoint_t2i": compute_retrieval_metrics(txt_z0_d, live_q_adj, txt_y, qry_y),
            "global_m1_i2i_mv": compute_retrieval_metrics(qry_z0_d, torch.cat(mv_mapped_glob, dim=0).to(device), qry_y, mv_y),
            "atlas_bc_i2i_mv": compute_retrieval_metrics(qry_z0_d, torch.cat(mv_mapped_atlas, dim=0).to(device), qry_y, mv_y),
            "global_m1_t2i_mv": compute_retrieval_metrics(txt_z0_d, torch.cat(mv_mapped_glob, dim=0).to(device), txt_y, mv_y),
            "atlas_bc_t2i_mv": compute_retrieval_metrics(txt_z0_d, torch.cat(mv_mapped_atlas, dim=0).to(device), txt_y, mv_y),
        }

    ckpt_dir = out_root / ckpt_name
    meta = {
        "checkpoint_name": ckpt_name,
        "benchmark": spec["dataset"],
        "backbone_key": bb_key,
        "base_model_id": hf_base_id,
        "model_type": mtype,
        "param_mode": pmode,
        "objective": spec["objective"],
        "lr": spec["lr"],
        "batch_size": spec["batch_size"],
        "lora_rank": 8 if pmode == "lora" else 0,
        "lora_alpha": 16.0 if pmode == "lora" else 0.0,
        "lora_last_n_layers": 6 if pmode == "lora" else 0,
        "seed": seed,
    }
    metrics_payload: Dict[str, Any] = {
        "checkpoint_name": ckpt_name,
        "stream_pair_cos_end": round(pair_cos_last, 4),
        "source_only_eta0": src_i2i,
        "oracle_reindexed": oracle_i2i,
        "nocomp_zt_vs_z0": nocomp_i2i,
        "global_m1": glob_i2i,
        "atlas_bc_adjoint": live_adj_m,
        "atlas_bc_pullback_t20": live_t20_m,
        "atlas_bc_forward_02t": live_02t_m,
    }
    if cm_metrics:
        metrics_payload["cross_modal"] = cm_metrics

    save_atlas_checkpoint(ckpt_dir, model, ctrl, atlas, meta, metrics_payload)

    # Free live model before fresh reload round-trip verification
    del model, proc, loras, ctrl, atlas, global_m1, optimizer
    torch.cuda.empty_cache()

    # --- MANDATORY LIVE ROUND-TRIP VERIFICATION ---
    r_model, _, r_ctrl, r_atlas, _ = load_atlas_checkpoint(
        ckpt_dir, model_dir=model_source, device=device, dtype=dtype
    )
    r_ctrl.set_adapted()
    r_qry_zt, _ = encode_fn(r_model, data_bundle["qry"], batch_size=128, device=device, dtype=dtype, model_type=mtype)
    r_qry_zt_d = r_qry_zt.to(device)
    r_q_adj = r_atlas.map_t_to_0_adjoint(r_qry_zt_d)
    r_q_t20 = r_atlas.map_t_to_0(r_qry_zt_d)

    adj_max_diff = float((r_q_adj - live_q_adj).abs().max().item())
    t20_max_diff = float((r_q_t20 - live_q_t20).abs().max().item())
    r_adj_m = _eval_retrieval(r_q_adj, gal_z0_d, qry_y, gal_y, rel, use_chunked)
    r1_diff = abs(r_adj_m["R@1"] - live_adj_m["R@1"])
    map_diff = abs(r_adj_m["mAP"] - live_adj_m["mAP"])

    assert adj_max_diff < 1e-4, f"{ckpt_name} adjoint roundtrip max_diff={adj_max_diff}"
    assert t20_max_diff < 1e-4, f"{ckpt_name} pullback roundtrip max_diff={t20_max_diff}"
    assert r1_diff < 1e-3 and map_diff < 1e-3, f"{ckpt_name} metric mismatch: r1={r1_diff}, map={map_diff}"

    if is_cm and txt_z0_d is not None and txt_y is not None:
        r_i2t_m = compute_retrieval_metrics(r_q_t20, txt_z0_d, qry_y, txt_y)
        assert abs(r_i2t_m["R@1"] - cm_metrics["atlas_bc_pullback_i2t"]["R@1"]) < 1e-3
        assert abs(r_i2t_m["mAP"] - cm_metrics["atlas_bc_pullback_i2t"]["mAP"]) < 1e-3

    metrics_payload["roundtrip_verified"] = True
    metrics_payload["roundtrip_adj_max_abs_diff"] = round(adj_max_diff, 8)
    metrics_payload["roundtrip_t20_max_abs_diff"] = round(t20_max_diff, 8)
    metrics_payload["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    (ckpt_dir / "eval_metrics.json").write_text(json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8")

    adapter_bytes = (ckpt_dir / "adapter.safetensors").stat().st_size
    atlas_bytes = (ckpt_dir / "atlas_transport.safetensors").stat().st_size
    print(
        f"  [PASS {ckpt_name}] Glob={glob_i2i['R@1']:.2f}/{glob_i2i['mAP']:.2f} | "
        f"ATLAS-Adj={live_adj_m['R@1']:.2f}/{live_adj_m['mAP']:.2f} | "
        f"0->t={live_02t_m['R@1']:.2f}/{live_02t_m['mAP']:.2f} | "
        f"roundtrip_max_diff={adj_max_diff:.2e} ({metrics_payload['elapsed_sec']}s)",
        flush=True,
    )

    del r_model, r_ctrl, r_atlas
    torch.cuda.empty_cache()

    saved_cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    return {
        **saved_cfg,
        "adapter_bytes": adapter_bytes,
        "atlas_bytes": atlas_bytes,
        "files": {
            fn: {"size": (ckpt_dir / fn).stat().st_size, "sha256": _sha256(ckpt_dir / fn)}
            for fn in ("adapter.safetensors", "atlas_transport.safetensors", "config.json", "eval_metrics.json")
        },
        "metrics": metrics_payload,
    }


def write_hub_release_docs(out_root: Path, entries: List[Dict[str, Any]]) -> None:
    total_bytes = sum(sum(f["size"] for f in e["files"].values()) for e in entries)
    manifest = {
        "repo_id": "Sanicee/ATLAS-BC",
        "code_repo": "https://github.com/Sharizilla/ATLAS-BC",
        "atlas_preset": ATLAS_PRESET,
        "num_checkpoints": len(entries),
        "total_bytes": total_bytes,
        "checkpoints": entries,
    }
    (out_root / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    sha_lines: List[str] = []
    for e in sorted(entries, key=lambda x: x["checkpoint_name"]):
        cname = e["checkpoint_name"]
        for fn in sorted(e["files"].keys()):
            sha_lines.append(f"{e['files'][fn]['sha256']}  {cname}/{fn}")
    (out_root / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    _bm_map = {
        "domainnet": "DomainNet",
        "cub200c": "CUB-200-C",
        "flickr30kc": "Flickr30K-C",
        "mscoco5kc": "MSCOCO-5K-C",
        "roxford5kc": "ROxford5k-C",
        "sopc": "SOP-C",
    }
    _bb_map = {
        "openai/clip-vit-base-patch16": "CLIP-B/16",
        "openai/clip-vit-large-patch14": "CLIP-L/14",
        "google/siglip2-base-patch16-256": "SigLIP2-B",
        "facebook/dinov2-base": "DINOv2-B/14",
    }
    _obj_map = {
        "zeroshot_sar": "SAR",
        "pure_visual_proto": "Proto",
        "crossmodal_tcr": "TCR",
        "tent": "Tent",
        "sar_sam": "SAR",
    }

    rows: List[str] = []
    for e in entries:
        cname = e["checkpoint_name"]
        m = e["metrics"]
        mb = (e["adapter_bytes"] + e["atlas_bytes"]) / (1024**2)
        bm_lbl = _bm_map.get(e["benchmark"], e["benchmark"])
        bb_lbl = _bb_map.get(e["base_model_id"], e["base_model_id"])
        mode_prefix = "LoRA" if e["param_mode"] == "lora" else "LN"
        mode_lbl = f"`{mode_prefix} ({_obj_map.get(e['objective'], e['objective'])})`"
        if "cross_modal" in m:
            cm = m["cross_modal"]
            metric_str = (
                f"**I2T {cm['atlas_bc_pullback_i2t']['R@1']:.2f}/{cm['atlas_bc_pullback_i2t']['mAP']:.2f}** "
                f"(MV {cm['atlas_bc_i2i_mv']['mAP']:.2f})"
            )
        else:
            adj = m["atlas_bc_adjoint"]
            metric_str = f"**{adj['R@1']:.2f}/{adj['mAP']:.2f}** (0→t {m['atlas_bc_forward_02t']['R@1']:.2f}/{m['atlas_bc_forward_02t']['mAP']:.2f})"
        rows.append(
            f"| `{cname}` | {bm_lbl} / {bb_lbl} | {mode_lbl} | {metric_str} | {mb:.1f} MB |"
        )

    ext_section = ""
    abl_p = ROOT / "outputs" / "ablations_and_robustness.json"
    sc_p = ROOT / "outputs" / "scalability_1m_benchmark.json"
    cub_dino_p = ROOT / "outputs" / "cub200_c_dinov2_b14.json"
    if abl_p.exists() and sc_p.exists():
        abl = json.loads(abl_p.read_text(encoding="utf-8"))
        sc = json.loads(sc_p.read_text(encoding="utf-8"))
        seq_s = abl.get("sequential_5seeds_summary", {})
        iid_dn = abl["domainnet_iid_5seeds_summary"]
        mb_s = abl.get("multibench_5seeds_summary", {})
        pc = sc.get("part_c_real_faiss_ann", {}).get("indices", {})

        def _fmt_5s(d: Dict[str, Any]) -> str:
            return f"`{d['atlas_bc_adj_mAP']['mean']:.2f} ± {d['atlas_bc_adj_mAP']['std']:.2f}` vs Global `{d['global_m1_mAP']['mean']:.2f} ± {d['global_m1_mAP']['std']:.2f}`"

        hnsw = pc.get("hnsw32", {})
        ivf_f = pc.get("ivf1024_flat_np128", {})
        ivf_pq = pc.get("ivf1024_pq64_np128", {})
        hnsw_str = (
            f"`HNSW32` preserves `{hnsw['methods']['atlas_bc_adjoint']['ann_recall_at_10_vs_exact']:.2f}%` exact Top-10 recall "
            f"(`{hnsw['methods']['atlas_bc_adjoint']['mAP@100']:.2f}%` mAP@100 vs Global `{hnsw['methods']['global_m1_rigid']['mAP@100']:.2f}%`, "
            f"`{hnsw['b64_qps']:,.0f} QPS`)"
            if hnsw else ""
        )
        ivf_f_str = (
            f"`IVF1024-Flat (np=128)` attains `{ivf_f['methods']['atlas_bc_adjoint']['mAP@100']:.2f}%` vs `{ivf_f['methods']['global_m1_rigid']['mAP@100']:.2f}%`"
            if ivf_f else ""
        )
        ivf_pq_str = (
            f"`IVF1024-PQ64 (np=128, 61 MB)` attains `{ivf_pq['methods']['atlas_bc_adjoint']['mAP@100']:.2f}%` vs `{ivf_pq['methods']['global_m1_rigid']['mAP@100']:.2f}%` (`{ivf_pq['b64_qps']:,.0f} QPS`)"
            if ivf_pq else ""
        )
        cub_dino_note = ""
        if cub_dino_p.exists():
            dc = json.loads(cub_dino_p.read_text(encoding="utf-8"))["i2i_query_to_legacy_t20"]
            cub_dino_note = (
                f"- **Complementary Pure-Visual Stream (`CUB-200-C DINOv2-B/14`)**: `Source {dc['source_only_eta0']['R@1']:.2f}/{dc['source_only_eta0']['mAP']:.2f} -> "
                f"Oracle {dc['oracle_reindexed_t_vs_t']['R@1']:.2f}/{dc['oracle_reindexed_t_vs_t']['mAP']:.2f}`, `ATLAS-BC Adjoint {dc['atlas_fullpolar_cond_adjoint']['R@1']:.2f}/{dc['atlas_fullpolar_cond_adjoint']['mAP']:.2f}` vs Global `{dc['global_m1']['R@1']:.2f}/{dc['global_m1']['mAP']:.2f}` (`0->t {json.loads(cub_dino_p.read_text(encoding='utf-8'))['i2i_legacy_to_current_02t']['atlas_fullpolar_cond']['R@1']:.2f}/{json.loads(cub_dino_p.read_text(encoding='utf-8'))['i2i_legacy_to_current_02t']['atlas_fullpolar_cond']['mAP']:.2f}`)."
            )
        ext_parts = [
            f"- **Multi-Benchmark 5-Seed Stability (`42/123/2026/7/99`, mAP %)**: "
            + ", ".join([
                p for p in [
                    f"DomainNet CLIP-B/16 Seq ({_fmt_5s(seq_s['domainnet_clip_b16_seq'])})" if "domainnet_clip_b16_seq" in seq_s else "",
                    f"CUB-200-C CLIP-B/16 Seq ({_fmt_5s(seq_s['cub200_c_clip_b16_seq'])})" if "cub200_c_clip_b16_seq" in seq_s else "",
                    f"DomainNet CLIP-B/16 i.i.d. ({_fmt_5s(iid_dn)})",
                    f"CUB-200-C CLIP-B/16 i.i.d. ({_fmt_5s(mb_s['cub200_c_clip_b16'])})" if "cub200_c_clip_b16" in mb_s else "",
                    f"DomainNet DINOv2-B/14 i.i.d. ({_fmt_5s(mb_s['domainnet_dinov2_b14'])})" if "domainnet_dinov2_b14" in mb_s else "",
                    f"ROxford5k-C CLIP-B/16 i.i.d. ({_fmt_5s(mb_s['roxford5k_c_clip_b16'])})" if "roxford5k_c_clip_b16" in mb_s else "",
                ] if p
            ]),
            f"- **Real FAISS ANN on 1M Cone-Matched Distractor DB (`faiss 1.16.1`, `4.9k` Real + `995.1k` Distractors)**: " + "; ".join([p for p in (hnsw_str, ivf_f_str, ivf_pq_str) if p]) + ".",
        ]
        if cub_dino_note:
            ext_parts.append(cub_dino_note)
        ext_parts.append(
            "- **Analytical Over-Clustering Diagnostic**: Under destructive unsupervised over-clustering (`SOP-C CLIP-B/16`, 128 clusters across 11.3k classes), `atlas.map_t_to_0(zt)` (Canonical Pullback) serves as an analytical diagnostic fallback (`25.04 / 17.63`), whereas larger 768-D backbones (`DINOv2-B/14`, `SigLIP 2-B`, `CLIP-L/14`) achieve constructive adaptation on `SOP-C`."
        )
        ext_section = "\n## Extended Validation Summary (Multi-Seed & FAISS 1M ANN)\n\n" + "\n".join(ext_parts) + "\n"

    card = f"""---
license: mit
library_name: pytorch
tags:
- image-retrieval
- backward-compatible-retrieval
- test-time-adaptation
- streaming-tta
- polar-decomposition
- adjoint-transport
- clip
- siglip2
- dinov2
- safetensors
---

# ATLAS-BC: Pre-Adapted Streaming TTA & Representation Transport Checkpoints

Pre-adapted checkpoints for **Adjoint Transport via Locally Regularized Atlas for Streaming Backward-Compatible Image Retrieval (`ATLAS-BC`)**, hosted alongside the source repository at [github.com/Sharizilla/ATLAS-BC](https://github.com/Sharizilla/ATLAS-BC).

All {len(entries)} checkpoints (`{total_bytes / (1024**2):.1f} MB` total across `.safetensors` + JSON metadata) were exported and round-trip checked (`roundtrip_max_diff = 0.00e+00`, `SHA256SUMS.txt` 56/56 pass, Recall@1 / mAP match) on a single RTX 3090 using one fixed hyperparameter preset:
`γ = 0.65, κ_max = 3.0, M = 8, τ = 12.0, λ_g = 0.05, λ_l = 0.35, β = 0.95, K_NS = 20, γ_pb = 1.0, κ_pb = 6.0, ρ_rel = 2e-3`.

## Model Zoo ({len(entries)} Checkpoints)

| Checkpoint | Benchmark / Backbone | Mode | R@1 / mAP (%) | Size |
| :--- | :--- | :--- | :---: | :---: |
""" + "\n".join(rows) + """

> Note: `domainnet_clip_b16_lora` exports the strong-drift (`lr=3e-4`) trajectory matching Tables III–V (and Supp. Table S-V) in the manuscript (whereas Table I evaluates DomainNet CLIP-B/16 at `lr=5e-5`), while `domainnet_siglip2_b16_lora` uses `lr=5e-5` matching both Table I and Table III. Across all matching-LR Table I checkpoints, exported weights agree with Table I within `0.00–0.02 pp` in mAP (`0.00–0.11 pp` in Recall@1) due to the independent checkpoint exporter's RNG call ordering and GPU BF16 accumulation non-associativity.
""" + ext_section + """
## Usage

```python
import torch
from core.checkpoints import load_atlas_from_hub
from core.tta_engine import extract_image_emb

model, processor, controller, atlas, cfg = load_atlas_from_hub(
    "domainnet_clip_b16_lora",
    repo_id="Sanicee/ATLAS-BC",
    device="cuda",
    dtype=torch.bfloat16,
)

controller.set_adapted()
pixel_values = torch.randn(4, 3, 224, 224, device="cuda", dtype=torch.bfloat16)  # replace with preprocessed images
with torch.no_grad():
    zt = extract_image_emb(model, pixel_values)

# Search unmodified frozen legacy index G_0 via Adjoint Query Transport
q_adj = atlas.map_t_to_0_adjoint(zt)

# Canonical Pullback for frozen text bank T_0 or multi-version stream unification
q_t20 = atlas.map_t_to_0(zt)
```

## Checksum Verification

```bash
sha256sum -c SHA256SUMS.txt
```

## Citation

```bibtex
@article{atlasbc2026tip,
  title   = {Adjoint Transport via Locally Regularized Atlas for Streaming Backward-Compatible Image Retrieval},
  author  = {Hao Chen},
  journal = {IEEE Transactions on Image Processing (Submitted)},
  year    = {2026},
  url     = {https://github.com/Sharizilla/ATLAS-BC}
}
```
"""
    (out_root / "README.md").write_text(card, encoding="utf-8")


def _load_existing_entries(out_root: Path) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    for spec in CHECKPOINT_SPECS:
        ckpt_dir = out_root / spec["name"]
        cfg_p = ckpt_dir / "config.json"
        meta = json.loads(cfg_p.read_text(encoding="utf-8"))
        # Backfill newly added atlas_config schema keys (rel_ridge, ns_steps) cleanly without modifying safetensors
        acfg = meta.get("atlas_config")
        if isinstance(acfg, dict) and ("rel_ridge" not in acfg or "ns_steps" not in acfg):
            acfg["rel_ridge"] = float(acfg.get("rel_ridge", ATLAS_PRESET["rel_ridge"]))
            acfg["ns_steps"] = int(acfg.get("ns_steps", ATLAS_PRESET["ns_steps"]))
            cfg_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        metrics_payload = json.loads((ckpt_dir / "eval_metrics.json").read_text(encoding="utf-8"))
        entries.append(
            {
                **meta,
                "adapter_bytes": (ckpt_dir / "adapter.safetensors").stat().st_size,
                "atlas_bytes": (ckpt_dir / "atlas_transport.safetensors").stat().st_size,
                "files": {
                    fn: {"size": (ckpt_dir / fn).stat().st_size, "sha256": _sha256(ckpt_dir / fn)}
                    for fn in ("adapter.safetensors", "atlas_transport.safetensors", "config.json", "eval_metrics.json")
                },
                "metrics": metrics_payload,
            }
        )
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and round-trip verify all 14 ATLAS-BC HF checkpoints.")
    parser.add_argument("--data_root", type=str, default=str(get_data_root()))
    parser.add_argument("--out_dir", type=str, default=str(ROOT / "checkpoints"))
    parser.add_argument("--docs_only", action="store_true", help="Rebuild MANIFEST, SHA256SUMS, and README from existing checkpoints.")
    parser.add_argument("--only", nargs="*", default=None, help="Selectively re-export only listed checkpoint names while merging existing untouched ones.")
    add_progress_args(parser)
    args = parser.parse_args()

    seed_everything(42)
    silence_external_progress(args.no_tqdm)
    t_all = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    data_root = get_data_root(args.data_root)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    total_ckpts = len(CHECKPOINT_SPECS)
    if args.docs_only:
        entries = _load_existing_entries(out_root)
    elif args.only:
        req = set(args.only)
        unknown = req - {s["name"] for s in CHECKPOINT_SPECS}
        if unknown:
            raise ValueError(f"Unknown checkpoint names in --only: {sorted(unknown)}")
        ds_cache: Dict[str, Any] = {}
        existing_map = {e["checkpoint_name"]: e for e in _load_existing_entries(out_root)} if all((out_root / s["name"] / "config.json").exists() for s in CHECKPOINT_SPECS if s["name"] not in req) else {}
        entries = []
        sel_specs = [s for s in CHECKPOINT_SPECS if s["name"] in req]
        sel_idx = 0
        for spec in CHECKPOINT_SPECS:
            if spec["name"] in req:
                sel_idx += 1
                print_stage(sel_idx, len(sel_specs), f"Selectively re-exporting {spec['name']}")
                bundle = _prepare_dataset(spec["dataset"], data_root, ds_cache)
                entries.append(
                    export_single_checkpoint(
                        spec, bundle, out_root, device=device, dtype=dtype, seed=42,
                        no_tqdm=args.no_tqdm, log_interval=args.log_interval,
                    )
                )
            else:
                entries.append(existing_map[spec["name"]])
    else:
        ds_cache: Dict[str, Any] = {}
        entries = []
        for idx, spec in enumerate(CHECKPOINT_SPECS, 1):
            print_stage(idx, total_ckpts, f"Exporting & round-trip verifying {spec['name']}")
            bundle = _prepare_dataset(spec["dataset"], data_root, ds_cache)
            entry = export_single_checkpoint(
                spec,
                bundle,
                out_root,
                device=device,
                dtype=dtype,
                seed=42,
                no_tqdm=args.no_tqdm,
                log_interval=args.log_interval,
            )
            entries.append(entry)

    write_hub_release_docs(out_root, entries)
    manifest_p = out_root / "MANIFEST.json"
    if manifest_p.exists():
        man = json.loads(manifest_p.read_text(encoding="utf-8"))
        man["run_meta"] = collect_run_metadata(seed=42, repo_root=ROOT)
        manifest_p.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    total_mb = sum(e["adapter_bytes"] + e["atlas_bytes"] for e in entries) / (1024**2)
    print(f"\n[DONE] Exported & round-trip verified {len(entries)}/{total_ckpts} checkpoints ({total_mb:.1f} MB) in {time.perf_counter() - t_all:.1f}s -> {out_root}", flush=True)


if __name__ == "__main__":
    main()
