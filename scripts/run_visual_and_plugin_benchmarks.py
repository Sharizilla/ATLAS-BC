"""Cross-backbone pure-visual (DINOv2 ViT-B/14) and TTA plug-in (Tent / SAR) suite.

Evaluates:
  1. Pure-visual backbone: `facebook/dinov2-base` (768-D, label-free visual anchors)
     on DomainNet and CUB-200-C using unsupervised k-means++ frozen visual prototypes
     from G_0 with Dual-State LoRA.
  2. TTA plug-in compatibility on CLIP ViT-B/16 (LayerNorm):
     Attaches ATLAS-BC onto Tent (ICLR'21) and SAR-SAM (ICLR'23).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.atlas_transport import spherical_kmeans_pp
from core.encoders import load_local_vl_backbone
from core.paths import get_data_root, get_default_transport_config, get_out_dir, resolve_model_path
from core.progress import add_progress_args, print_stage, seed_everything, silence_external_progress
from core.tta_engine import DualStateAdapterController
from scripts.run_streaming_benchmarks import (
    encode_images,
    encode_texts,
    load_cub200,
    load_domainnet,
    run_streaming_benchmark,
)


def main() -> None:
    tcfg = get_default_transport_config()
    parser = argparse.ArgumentParser(description="DINOv2 pure-visual and Tent/SAR TTA plug-in evaluation suite.")
    parser.add_argument("--data_root", type=str, default=str(get_data_root()))
    parser.add_argument("--out_dir", type=str, default=str(get_out_dir()))
    parser.add_argument("--gamma", type=float, default=float(tcfg["gamma"]))
    parser.add_argument("--kappa_max", type=float, default=float(tcfg["kappa_max"]))
    parser.add_argument("--only_cub_dinov2", action="store_true", help="Run only pure-visual DINOv2 on CUB-200-C.")
    add_progress_args(parser)
    args = parser.parse_args()

    seed_everything(42)
    silence_external_progress(args.no_tqdm)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    data_root = get_data_root(args.data_root)
    out_dir = get_out_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Part 1: Pure-Visual DINOv2 ViT-B/14 (768-D, label-free)
    # ------------------------------------------------------------------
    print_stage(1, 2, "Pure-visual DINOv2 ViT-B/14 (768-D) on DomainNet and CUB-200-C")
    dino_model, _, dino_loras = load_local_vl_backbone(
        resolve_model_path("dinov2_b14"),
        device=device,
        dtype=dtype,
        inject_lora=True,
        rank=8,
        alpha=16.0,
        last_n_layers=6,
    )
    print(f"Loaded DINOv2-base with {len(dino_loras)} Dual-State LoRA modules.", flush=True)
    dino_ctrl = DualStateAdapterController(dino_model, param_mode="lora", lora_modules=dino_loras)

    # DomainNet with DINOv2 (unsupervised 64-cluster visual anchors from frozen Real G_0)
    by_dom, class_names_dn = load_domainnet(data_root)
    gal_real = [(p, y, "clean", 0) for p, y in by_dom["real"]["train"]]
    stream_dn = [(p, y, "clean", 0) for dom in ("clipart", "painting", "sketch") for p, y in by_dom[dom]["train"]]
    qry_dn, qry_dn_doms = [], []
    for dom in ("clipart", "painting", "sketch"):
        for p, y in by_dom[dom]["test"]:
            qry_dn.append((p, y, "clean", 0))
            qry_dn_doms.append(dom)

    if not args.only_cub_dinov2:
        dino_ctrl.set_frozen()
        gal_dino_z0, _ = encode_images(dino_model, gal_real, batch_size=128, device=device, dtype=dtype, model_type="dinov2")
        vis_anchors_dn, _ = spherical_kmeans_pp(gal_dino_z0.to(device), num_charts=64, center_cone=False, seed=42)

        rep_dino_dn = run_streaming_benchmark(
            bench_name="domainnet_dinov2_pure_visual",
            model=dino_model,
            controller=dino_ctrl,
            gallery_items=gal_real,
            stream_items=stream_dn,
            query_items=qry_dn,
            prototypes=vis_anchors_dn,
            objective="pure_visual_proto",
            lr=8e-5,
            batch_size=64,
            device=device,
            dtype=dtype,
            query_domains=qry_dn_doms,
            model_type="dinov2",
            gamma=args.gamma,
            kappa_max=args.kappa_max,
            no_tqdm=args.no_tqdm,
            log_interval=args.log_interval,
            metrics_log_path=out_dir / "metrics.jsonl",
        )
        (out_dir / "domainnet_dinov2_b14.json").write_text(json.dumps(rep_dino_dn, indent=2) + "\n", encoding="utf-8")
        r = rep_dino_dn["i2i_query_to_legacy_t20"]
        r02 = rep_dino_dn["i2i_legacy_to_current_02t"]
        mv = rep_dino_dn["multi_version_stream_index"]
        print(
            f"[DINOv2 DomainNet] cos_end={rep_dino_dn['stream_pair_cos_end']:.3f} | "
            f"Src={r['source_only_eta0']['R@1']:.2f}/{r['source_only_eta0']['mAP']:.2f} "
            f"Ora={r['oracle_reindexed_t_vs_t']['R@1']:.2f}/{r['oracle_reindexed_t_vs_t']['mAP']:.2f} "
            f"NoC={r['nocomp_zt_vs_z0']['R@1']:.2f}/{r['nocomp_zt_vs_z0']['mAP']:.2f} "
            f"Glob={r['global_m1']['R@1']:.2f}/{r['global_m1']['mAP']:.2f} "
            f"MLP(inv)={r['drift_adapter_mlp']['R@1']:.2f}/{r['drift_adapter_mlp']['mAP']:.2f} "
            f"Cond-Adj={r['atlas_fullpolar_cond_adjoint']['R@1']:.2f}/{r['atlas_fullpolar_cond_adjoint']['mAP']:.2f} "
            f"Cond(0->t)={r02['atlas_fullpolar_cond']['R@1']:.2f}/{r02['atlas_fullpolar_cond']['mAP']:.2f} | "
            f"MV mAP: NoC={mv['nocomp_mv']['mAP']:.2f} Glob={mv['global_m1']['mAP']:.2f} Ours={mv['atlas_fullpolar_cond']['mAP']:.2f}",
            flush=True,
        )

    # CUB-200-C with DINOv2 (pure visual, no text encoder)
    tr_cub, te_cub, _ = load_cub200(data_root)
    gal_cub = [(p, y, "clean", 0) for p, y in tr_cub]
    corrs = ("gaussian_noise", "gaussian_blur", "contrast", "pixelate")
    chunk = len(te_cub) // len(corrs)
    stream_cub = []
    for ci, c in enumerate(corrs):
        sl = te_cub[ci * chunk : (ci + 1) * chunk if ci < len(corrs) - 1 else len(te_cub)]
        stream_cub.extend([(p, y, c, 3) for p, y in sl])

    dino_ctrl.reset()
    dino_ctrl.set_frozen()
    gal_cub_z0, _ = encode_images(dino_model, gal_cub, batch_size=128, device=device, dtype=dtype, model_type="dinov2")
    vis_anchors_cub, _ = spherical_kmeans_pp(gal_cub_z0.to(device), num_charts=64, center_cone=False, seed=42)

    rep_dino_cub = run_streaming_benchmark(
        bench_name="cub200_c_dinov2_pure_visual",
        model=dino_model,
        controller=dino_ctrl,
        gallery_items=gal_cub,
        stream_items=stream_cub,
        query_items=stream_cub,
        prototypes=vis_anchors_cub,
        objective="pure_visual_proto",
        lr=8e-5,
        batch_size=64,
        device=device,
        dtype=dtype,
        model_type="dinov2",
        gamma=args.gamma,
        kappa_max=args.kappa_max,
        no_tqdm=args.no_tqdm,
        log_interval=args.log_interval,
        metrics_log_path=out_dir / "metrics.jsonl",
    )
    (out_dir / "cub200_c_dinov2_b14.json").write_text(json.dumps(rep_dino_cub, indent=2) + "\n", encoding="utf-8")
    r = rep_dino_cub["i2i_query_to_legacy_t20"]
    r02 = rep_dino_cub["i2i_legacy_to_current_02t"]
    mv = rep_dino_cub["multi_version_stream_index"]
    print(
        f"[DINOv2 CUB-200-C] cos_end={rep_dino_cub['stream_pair_cos_end']:.3f} | "
        f"Src={r['source_only_eta0']['R@1']:.2f}/{r['source_only_eta0']['mAP']:.2f} "
        f"Ora={r['oracle_reindexed_t_vs_t']['R@1']:.2f}/{r['oracle_reindexed_t_vs_t']['mAP']:.2f} "
        f"NoC={r['nocomp_zt_vs_z0']['R@1']:.2f}/{r['nocomp_zt_vs_z0']['mAP']:.2f} "
        f"Glob={r['global_m1']['R@1']:.2f}/{r['global_m1']['mAP']:.2f} "
        f"MLP(inv)={r['drift_adapter_mlp']['R@1']:.2f}/{r['drift_adapter_mlp']['mAP']:.2f} "
        f"Cond-Adj={r['atlas_fullpolar_cond_adjoint']['R@1']:.2f}/{r['atlas_fullpolar_cond_adjoint']['mAP']:.2f} "
        f"Cond(0->t)={r02['atlas_fullpolar_cond']['R@1']:.2f}/{r02['atlas_fullpolar_cond']['mAP']:.2f} | "
        f"MV mAP: NoC={mv['nocomp_mv']['mAP']:.2f} Glob={mv['global_m1']['mAP']:.2f} Ours={mv['atlas_fullpolar_cond']['mAP']:.2f}",
        flush=True,
    )

    del dino_model
    torch.cuda.empty_cache()

    if args.only_cub_dinov2:
        print("DINOv2 CUB-200-C stress test complete.", flush=True)
        return

    # ------------------------------------------------------------------
    # Part 2: Drop-In Plug-In onto Tent (ICLR'21) & SAR (ICLR'23)
    # ------------------------------------------------------------------
    print_stage(2, 2, "Drop-in plug-in onto Tent (ICLR'21) and SAR-SAM (ICLR'23) on DomainNet")
    clip_model, clip_proc, _ = load_local_vl_backbone(
        resolve_model_path("clip_b16"),
        device=device,
        dtype=dtype,
        inject_lora=False,
    )
    clip_ln_ctrl = DualStateAdapterController(clip_model, param_mode="ln")
    prompts_dn = [f"a photo or drawing of a {c.replace('_', ' ')}." for c in class_names_dn]
    proto_dn = encode_texts(clip_model, clip_proc, prompts_dn, device=device, model_type="clip")

    for obj_name, lr_val in (("tent", 5e-4), ("sar_sam", 1e-3)):
        rep_plug = run_streaming_benchmark(
            bench_name=f"domainnet_plugin_{obj_name}",
            model=clip_model,
            controller=clip_ln_ctrl,
            gallery_items=gal_real,
            stream_items=stream_dn,
            query_items=qry_dn,
            prototypes=proto_dn,
            objective=obj_name,
            lr=lr_val,
            batch_size=64,
            device=device,
            dtype=dtype,
            query_domains=qry_dn_doms,
            model_type="clip",
            gamma=args.gamma,
            kappa_max=args.kappa_max,
            no_tqdm=args.no_tqdm,
            log_interval=args.log_interval,
            metrics_log_path=out_dir / "metrics.jsonl",
        )
        (out_dir / f"domainnet_plugin_{obj_name}.json").write_text(json.dumps(rep_plug, indent=2) + "\n", encoding="utf-8")
        r = rep_plug["i2i_query_to_legacy_t20"]
        r02 = rep_plug["i2i_legacy_to_current_02t"]
        mv = rep_plug["multi_version_stream_index"]
        print(
            f"[Plug-In {obj_name:7s} DomainNet] cos_end={rep_plug['stream_pair_cos_end']:.3f} | "
            f"Ora={r['oracle_reindexed_t_vs_t']['R@1']:.2f}/{r['oracle_reindexed_t_vs_t']['mAP']:.2f} "
            f"NoC={r['nocomp_zt_vs_z0']['R@1']:.2f}/{r['nocomp_zt_vs_z0']['mAP']:.2f} "
            f"Glob={r['global_m1']['R@1']:.2f}/{r['global_m1']['mAP']:.2f} "
            f"MLP(inv)={r['drift_adapter_mlp']['R@1']:.2f}/{r['drift_adapter_mlp']['mAP']:.2f} "
            f"Cond-Adj={r['atlas_fullpolar_cond_adjoint']['R@1']:.2f}/{r['atlas_fullpolar_cond_adjoint']['mAP']:.2f} "
            f"Cond(0->t)={r02['atlas_fullpolar_cond']['R@1']:.2f}/{r02['atlas_fullpolar_cond']['mAP']:.2f} | "
            f"MV mAP: NoC={mv['nocomp_mv']['mAP']:.2f} Glob={mv['global_m1']['mAP']:.2f} Ours={mv['atlas_fullpolar_cond']['mAP']:.2f}",
            flush=True,
        )

    print("DINOv2 and Tent/SAR plug-in suite complete.", flush=True)


if __name__ == "__main__":
    main()
