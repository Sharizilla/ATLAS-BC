"""Extended empirical diagnostics for ATLAS-BC on a single RTX 3090.

Measures three supplementary diagnostics under the exact fixed
preset (gamma=0.65, kappa_max=3.0, M=8, tau=12.0, lambda_g=0.05, lambda_l=0.35, beta=0.95):
  1. Online Gradient Competitor Tuning Sensitivity (Ortho-Residual & Drift-MLP across
     steps_per_batch and AdamW lr) on identical paired DomainNet & CUB-200-C trajectories.
  2. Three Orthogonal Micro-Ablations:
     - Eq. (6) cone-centering (`center_cone=True` vs `False`)
     - Relative spectral safeguard (`rel_ridge=2e-3` vs `0.0`)
     - Small-batch transport stability (`B_trans in {1, 4, 8, 64}` with effective-window
       matched EMA decay and exact orthogonality residual checks).
  3. End-to-End Streaming Batch Update Wall-Clock Breakdown:
     Separates pure TTA gradient step, frozen phi_0 forward pass, post-update phi_t
     forward pass, and ATLAS-BC matrix update (CLIP-B/16 B=64 & CLIP-L/14 B=32).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.atlas_transport import (
    DriftAdapterMLP,
    GlobalOneHopPolar,
    HierarchicalNonRigidAtlas,
    OrthoResidualAdapter,
    newton_schulz_polar,
)
from core.drift_metrics import compute_retrieval_metrics
from core.encoders import load_local_vl_backbone
from core.paths import get_data_root, get_default_transport_config, get_out_dir, resolve_model_path
from core.progress import (
    add_progress_args,
    collect_run_metadata,
    print_stage,
    reset_gpu_peak_mem,
    seed_everything,
    silence_external_progress,
)
from core.tta_engine import DualStateAdapterController, extract_image_emb
from scripts.run_ablations_and_robustness import eval_transport_on_trajectory, record_tta_trajectory
from scripts.run_streaming_benchmarks import encode_texts, load_cub200, load_domainnet


def run_competitor_tuning_grid(
    traj_dn: Dict[str, object],
    traj_cub: Dict[str, object],
    device: str,
) -> Dict[str, object]:
    """Grid search steps_per_batch and lr for online gradient baselines on identical trajectories."""
    dim = int(traj_dn["gal_z0"].shape[-1])
    ortho_cfgs = [
        (3, 5e-3),
        (10, 1e-3),
        (10, 5e-3),
        (10, 2e-2),
        (25, 5e-3),
    ]
    mlp_cfgs = [
        (3, 1e-3),
        (3, 3e-3),
        (10, 1e-3),
        (10, 3e-3),
    ]

    results: Dict[str, object] = {}
    for bkey, traj in (("domainnet_clip_b16", traj_dn), ("cub200_c_clip_b16", traj_cub)):
        gal_z0 = traj["gal_z0"].to(device)
        gal_y = traj["gal_y"]
        qry_z0 = traj["qry_z0"].to(device)
        qry_y = traj["qry_y"]
        qry_zt = traj["qry_zt"].to(device)
        gal_zt = traj["gal_zt_oracle"].to(device)

        g_m1 = GlobalOneHopPolar(dim=dim, device=device)
        g_rep = eval_transport_on_trajectory(g_m1, traj, device=device, compute_mv=False)
        atlas = HierarchicalNonRigidAtlas(dim=dim, device=device)
        atlas.fit_anchors(gal_z0, seed=42)
        at_rep = eval_transport_on_trajectory(atlas, traj, device=device, compute_mv=False)

        ortho_grid: List[Dict[str, object]] = []
        for steps, lr_v in ortho_cfgs:
            seed_everything(42)
            tr = OrthoResidualAdapter(dim=dim, lr=lr_v, steps_per_batch=steps, device=device)
            t0 = time.perf_counter()
            rep = eval_transport_on_trajectory(tr, traj, device=device, compute_mv=False)
            dt_ms = (time.perf_counter() - t0) * 1000.0 / max(len(traj["batches"]), 1)
            ortho_grid.append(
                {
                    "steps": steps,
                    "lr": lr_v,
                    "R@1": rep["t20_pullback"]["R@1"],
                    "mAP": rep["t20_pullback"]["mAP"],
                    "ms_per_batch": round(dt_ms, 2),
                }
            )

        mlp_grid: List[Dict[str, object]] = []
        for steps, lr_v in mlp_cfgs:
            seed_everything(42)
            tr = DriftAdapterMLP(dim=dim, hidden_dim=256, lr=lr_v, steps_per_batch=steps, device=device)
            t0 = time.perf_counter()
            rep = eval_transport_on_trajectory(tr, traj, device=device, compute_mv=False)
            dt_ms = (time.perf_counter() - t0) * 1000.0 / max(len(traj["batches"]), 1)
            mlp_grid.append(
                {
                    "steps": steps,
                    "lr": lr_v,
                    "R@1": rep["t20_pullback"]["R@1"],
                    "mAP": rep["t20_pullback"]["mAP"],
                    "ms_per_batch": round(dt_ms, 2),
                }
            )

        results[bkey] = {
            "source_eta0": compute_retrieval_metrics(qry_z0, gal_z0, qry_y, gal_y),
            "oracle": compute_retrieval_metrics(qry_zt, gal_zt, qry_y, gal_y),
            "global_m1": g_rep["t20_pullback"],
            "atlas_bc_adj": at_rep["t20_adjoint"],
            "ortho_residual_grid": ortho_grid,
            "drift_mlp_grid": mlp_grid,
        }
    return results


def run_micro_ablations(
    traj_dn: Dict[str, object],
    traj_cub: Dict[str, object],
    device: str,
) -> Dict[str, object]:
    """Run three micro-ablations: center_cone, rel_ridge, and small-batch stability."""
    dim = int(traj_dn["gal_z0"].shape[-1])
    eye = torch.eye(dim, device=device, dtype=torch.float32)

    tcfg = get_default_transport_config()
    out: Dict[str, object] = {}
    for bkey, traj in (("domainnet_clip_b16", traj_dn), ("cub200_c_clip_b16", traj_cub)):
        gal_z0 = traj["gal_z0"].to(device)
        res_b: Dict[str, object] = {}

        # 1) center_cone ablation
        for cc in (True, False):
            at = HierarchicalNonRigidAtlas(dim=dim, center_cone=cc, device=device)
            at.fit_anchors(gal_z0, seed=42)
            rep = eval_transport_on_trajectory(at, traj, device=device, compute_mv=True)
            rep["diagnostics"] = at.diagnostics()
            res_b[f"center_cone_{str(cc).lower()}"] = rep

        # 2) rel_ridge ablation (default rel_ridge vs 0.0 on local polar charts)
        at_rr = HierarchicalNonRigidAtlas(dim=dim, center_cone=True, device=device)
        at_rr.fit_anchors(gal_z0, seed=42)
        for z0_b, zt_b, _ in traj["batches"]:
            at_rr.update(z0_b.to(device), zt_b.to(device))
        bc = 1.0 - at_rr.beta**at_rr.step
        reg_l = at_rr.local_ridge / (at_rr.num_charts * at_rr.dim)
        qry_zt = traj["qry_zt"].to(device)
        gal_y, qry_y = traj["gal_y"], traj["qry_y"]
        for rr in (float(tcfg["rel_ridge"]), 0.0):
            if rr == 0.0:
                at_rr.w_loc_t20 = newton_schulz_polar(at_rr.m_res_t20 / bc, steps=at_rr.ns_steps, ridge=reg_l, rel_ridge=0.0)
                at_rr.w_loc_02t = newton_schulz_polar(at_rr.m_res_02t / bc, steps=at_rr.ns_steps, ridge=reg_l, rel_ridge=0.0)
            qtq = torch.bmm(at_rr.w_loc_02t.transpose(-1, -2), at_rr.w_loc_02t)
            orth_err = float((qtq - eye.unsqueeze(0)).norm("fro", dim=(-2, -1)).max().item())
            res_b[f"rel_ridge_{rr}"] = {
                "t20_adjoint": compute_retrieval_metrics(at_rr.map_t_to_0_adjoint(qry_zt), gal_z0, qry_y, gal_y),
                "02t_forward": compute_retrieval_metrics(qry_zt, at_rr.map_0_to_t(gal_z0), qry_y, gal_y),
                "max_orth_err": orth_err,
            }

        # 3) Small-batch streaming transport update stability (B_trans in {1, 4, 8, 64})
        # Use an evenly spaced 16-batch (<=1,024 samples) order-preserving sub-stream so B=1 runs in ~15s on GPU
        n_tot = len(traj["batches"])
        pick_idx = sorted(set(int(round(i * (n_tot - 1) / 15.0)) for i in range(min(16, n_tot))))
        sub_batches = [traj["batches"][i] for i in pick_idx]
        sb_res: Dict[str, object] = {}
        for bs_tr in (1, 4, 8, 64):
            beta_eff = float(tcfg["beta"]) ** (bs_tr / 64.0)
            at_sb = HierarchicalNonRigidAtlas(dim=dim, beta=beta_eff, center_cone=True, device=device)
            at_sb.fit_anchors(gal_z0, seed=42)
            max_orth = 0.0
            for z0_b, zt_b, _ in sub_batches:
                z0_d = z0_b.to(device)
                zt_d = zt_b.to(device)
                for st in range(0, z0_d.shape[0], bs_tr):
                    at_sb.update(z0_d[st : st + bs_tr], zt_d[st : st + bs_tr])
                    qtq = torch.bmm(at_sb.w_loc_02t.transpose(-1, -2), at_sb.w_loc_02t)
                    err = float((qtq - eye.unsqueeze(0)).norm("fro", dim=(-2, -1)).max().item())
                    if err > max_orth:
                        max_orth = err
            sb_res[f"B_{bs_tr}"] = {
                "t20_adjoint": compute_retrieval_metrics(at_sb.map_t_to_0_adjoint(qry_zt), gal_z0, qry_y, gal_y),
                "02t_forward": compute_retrieval_metrics(qry_zt, at_sb.map_0_to_t(gal_z0), qry_y, gal_y),
                "max_orth_err_across_stream": max_orth,
            }
        res_b["small_batch_transport"] = sb_res
        out[bkey] = res_b

    return out


def measure_e2e_update_breakdown(device: str, dtype: torch.dtype) -> Dict[str, object]:
    """Measure end-to-end streaming batch update latency (pure TTA + phi_0 + phi_t + ATLAS-BC)."""
    out: Dict[str, object] = {}
    specs = [
        ("clip_b16_d512_b64", "clip_b16", 64, 121),
        ("clip_l14_d768_b32", "clip_l14", 32, 121),
    ]
    for tag, mkey, bs, n_cls in specs:
        model, _, loras = load_local_vl_backbone(
            resolve_model_path(mkey), device=device, dtype=dtype, inject_lora=True, rank=8, alpha=16.0, last_n_layers=6
        )
        ctrl = DualStateAdapterController(model, param_mode="lora", lora_modules=loras)
        opt = torch.optim.AdamW(ctrl.trainable_params, lr=5e-5, weight_decay=1e-4)
        ctrl.set_frozen()
        with torch.no_grad():
            dummy_x = torch.randn(bs, 3, 224, 224, device=device, dtype=dtype)
            z_probe = extract_image_emb(model, dummy_x)
        dim = z_probe.shape[-1]
        protos = torch.nn.functional.normalize(torch.randn(n_cls, dim, device=device, dtype=torch.float32), dim=-1)
        atlas = HierarchicalNonRigidAtlas(dim=dim, device=device)
        atlas.fit_anchors(torch.nn.functional.normalize(torch.randn(512, dim, device=device), dim=-1), seed=42)

        def _time_fn(fn, warmup: int = 4, iters: int = 20) -> float:
            for _ in range(warmup):
                fn()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            return (time.perf_counter() - t0) * 1000.0 / iters

        x_flip = torch.flip(dummy_x, dims=[-1])

        def _frozen_pass():
            ctrl.set_frozen()
            with torch.no_grad():
                _ = extract_image_emb(model, dummy_x)

        def _pure_tta_step():
            ctrl.set_adapted()
            opt.zero_grad(set_to_none=True)
            zt = extract_image_emb(model, dummy_x)
            with torch.no_grad():
                zt_f = extract_image_emb(model, x_flip)
            logits = 25.0 * (zt @ protos.T)
            probs = torch.softmax(logits, dim=-1)
            ent = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1).mean()
            loss = ent + 0.5 * (1.0 - (zt * zt_f).sum(dim=-1)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ctrl.trainable_params, max_norm=1.0)
            opt.step()

        def _post_phit_pass():
            ctrl.set_adapted()
            with torch.no_grad():
                _ = extract_image_emb(model, dummy_x)

        z0_d = torch.nn.functional.normalize(torch.randn(bs, dim, device=device), dim=-1)
        zt_d = torch.nn.functional.normalize(torch.randn(bs, dim, device=device), dim=-1)

        def _atlas_upd():
            atlas.update(z0_d, zt_d)

        t_tta = _time_fn(_pure_tta_step)
        t_phi0 = _time_fn(_frozen_pass)
        t_phit = _time_fn(_post_phit_pass)
        t_mat = _time_fn(_atlas_upd)
        total_ms = t_tta + t_phi0 + t_phit + t_mat
        overhead_ms = t_phi0 + t_phit + t_mat

        out[tag] = {
            "dim": dim,
            "batch_size": bs,
            "pure_tta_step_ms": round(t_tta, 2),
            "frozen_phi0_pass_ms": round(t_phi0, 2),
            "post_update_phit_pass_ms": round(t_phit, 2),
            "atlas_matrix_update_ms": round(t_mat, 2),
            "atlas_total_extra_ms": round(overhead_ms, 2),
            "total_e2e_batch_update_ms": round(total_ms, 2),
        }
        del model, loras, ctrl, opt, atlas
        torch.cuda.empty_cache()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run extended empirical diagnostics (tuning grid, micro-ablations, E2E timing).")
    parser.add_argument("--data_root", type=str, default=str(get_data_root()))
    parser.add_argument("--out", type=str, default=str(get_out_dir() / "extended_diagnostics.json"))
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

    print_stage(1, 3, "Recording DomainNet & CUB-200-C paired trajectories (CLIP-B/16 LoRA)")
    clip_m, clip_p, clip_l = load_local_vl_backbone(
        resolve_model_path("clip_b16"), device=device, dtype=dtype, inject_lora=True, rank=8, alpha=16.0, last_n_layers=6
    )
    ctrl = DualStateAdapterController(clip_m, param_mode="lora", lora_modules=clip_l)

    by_dom, dn_classes = load_domainnet(data_root)
    dn_prompts = [f"a photo or drawing of a {c.replace('_', ' ')}." for c in dn_classes]
    dn_proto = encode_texts(clip_m, clip_p, dn_prompts, device=device, model_type="clip")
    gal_real = [(p, y, "clean", 0) for p, y in by_dom["real"]["train"]]
    stream_dn = [(p, y, "clean", 0) for dom in ("clipart", "painting", "sketch") for p, y in by_dom[dom]["train"]]
    qry_dn = [(p, y, "clean", 0) for dom in ("clipart", "painting", "sketch") for p, y in by_dom[dom]["test"]]
    traj_dn = record_tta_trajectory(
        clip_m, ctrl, gal_real, stream_dn, qry_dn, dn_proto,
        objective="zeroshot_sar", lr=3e-4, batch_size=64, device=device, dtype=dtype,
        no_tqdm=args.no_tqdm, log_interval=args.log_interval, seed=42,
    )

    cub_tr, cub_te, cub_classes = load_cub200(data_root)
    cub_prompts = [f"a photo of a {c}, a type of bird." for c in cub_classes]
    cub_proto = encode_texts(clip_m, clip_p, cub_prompts, device=device, model_type="clip")
    gal_cub = [(p, y, "clean", 0) for p, y in cub_tr]
    corrs = ("gaussian_noise", "gaussian_blur", "contrast", "pixelate")
    chunk = len(cub_te) // len(corrs)
    stream_cub = []
    for ci, c in enumerate(corrs):
        sl = cub_te[ci * chunk : (ci + 1) * chunk if ci < len(corrs) - 1 else len(cub_te)]
        stream_cub.extend([(p, y, c, 3) for p, y in sl])
    traj_cub = record_tta_trajectory(
        clip_m, ctrl, gal_cub, stream_cub, stream_cub, cub_proto,
        objective="zeroshot_sar", lr=5e-5, batch_size=64, device=device, dtype=dtype,
        no_tqdm=args.no_tqdm, log_interval=args.log_interval, seed=42,
    )

    del clip_m, clip_p, clip_l, ctrl
    torch.cuda.empty_cache()

    print_stage(2, 3, "Running online gradient tuning grid & 3 orthogonal micro-ablations")
    tuning = run_competitor_tuning_grid(traj_dn, traj_cub, device=device)
    micro = run_micro_ablations(traj_dn, traj_cub, device=device)

    print_stage(3, 3, "Measuring end-to-end streaming batch update wall-clock breakdown")
    e2e = measure_e2e_update_breakdown(device=device, dtype=dtype)

    report = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "competitor_tuning_sensitivity": tuning,
        "micro_ablations": micro,
        "end_to_end_update_timing": e2e,
        "run_meta": collect_run_metadata(seed=42, repo_root=ROOT),
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved extended diagnostics -> {out_path} ({report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
