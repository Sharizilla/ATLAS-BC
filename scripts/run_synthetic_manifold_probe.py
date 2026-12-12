"""Synthetic Non-Rigid Manifold Diagnostic Probe for Streaming Backward Compatibility.

Includes:
  --dry_run : Controlled synthetic non-rigid manifold suite on S^{d-1} verifying:
    1. Exact eta=0 identity (< 1e-5) for Global, Naive Piecewise, and Hierarchical Atlas
       (both shrinkage_polar and cayley_tangent modes).
    2. Non-rigid folding detection (Anisotropy Index & Oracle - Global residual gap).
    3. Boundary tearing & sparse-chart failure of Naive Piecewise vs smooth
       recovery of Hierarchical Regularized Atlas in both Query-to-Legacy (t->0) and
       Legacy-to-Current (0->t) directions.
    4. Timing telemetry.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.atlas_transport import (
    DriftAdapterMLP,
    GlobalOneHopPolar,
    HierarchicalAtlasTransport,
    HierarchicalNonRigidAtlas,
    NaivePiecewisePolar,
    cayley_retraction,
)
from core.drift_metrics import (
    compute_retrieval_metrics,
    measure_boundary_tearing,
    measure_nonrigid_folding,
)
from core.paths import get_default_transport_config


def _l2(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x.float(), p=2, dim=-1, eps=1e-8)


def _random_so_rotation(dim: int, angle_scale: float, gen: torch.Generator, device: torch.device) -> torch.Tensor:
    raw = torch.randn(dim, dim, generator=gen, device=device, dtype=torch.float32)
    skew = 0.5 * (raw - raw.T)
    skew = skew * (angle_scale / math.sqrt(dim))
    return cayley_retraction(skew)


@torch.no_grad()
def build_synthetic_nonrigid_stream(
    dim: int = 256,
    num_macro_clusters: int = 8,
    classes_per_cluster: int = 16,
    gallery_per_class: int = 12,
    queries_per_class: int = 4,
    global_angle: float = 0.85,
    local_angle: float = 1.15,
    cone_bias: float = 0.35,
    sparse_tail_ratio: float = 0.15,
    seed: int = 2026,
    device: str = "cpu",
) -> Dict[str, torch.Tensor]:
    """Generate a controlled non-rigid anisotropic drift on a multimodal-like cone in S^{d-1}.

    - Classes are organized into `num_macro_clusters` semantic clusters inside a narrow cone.
    - Drift applies a shared global rotation R_global PLUS cluster-specific non-rigid
      local rotations Q_c*, smoothly blended with high locality so nearby clusters experience
      distinct rotations (mimicking real-to-sketch / cross-modal cone distortion).
    - The last two macro clusters are deliberately undersampled in the online adaptation stream
      to stress-test sparse-chart stability (where Naive Piecewise overfits/tears boundaries).
    """
    dev = torch.device(device)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    cone_dir = _l2(torch.randn(1, dim, generator=gen, device=dev))
    macro_centers = _l2(
        cone_bias * cone_dir + torch.randn(num_macro_clusters, dim, generator=gen, device=dev) * 0.65
    )

    r_global_true = _random_so_rotation(dim, global_angle, gen, dev)
    q_local_true = torch.stack(
        [_random_so_rotation(dim, local_angle, gen, dev) for _ in range(num_macro_clusters)],
        dim=0,
    )

    def apply_true_drift(z0: torch.Tensor) -> torch.Tensor:
        # Smooth ground-truth non-rigid field on the sphere
        w_true = F.softmax(18.0 * (z0 @ macro_centers.T), dim=-1)
        rot_loc = torch.einsum("mij,nj->nmi", q_local_true, z0)
        blended = torch.einsum("nm,nmd->nd", w_true, rot_loc)
        return _l2(blended @ r_global_true.T)

    gal_z0, gal_y, gal_c = [], [], []
    qry_z0, qry_y, qry_c = [], [], []
    stream_z0, stream_c = [], []

    class_id = 0
    for m in range(num_macro_clusters):
        for _ in range(classes_per_cluster):
            proto = _l2(macro_centers[m] + 0.38 * torch.randn(dim, generator=gen, device=dev))
            g_samp = _l2(proto.unsqueeze(0) + 0.14 * torch.randn(gallery_per_class, dim, generator=gen, device=dev))
            q_samp = _l2(proto.unsqueeze(0) + 0.14 * torch.randn(queries_per_class, dim, generator=gen, device=dev))

            gal_z0.append(g_samp)
            gal_y.append(torch.full((gallery_per_class,), class_id, device=dev, dtype=torch.long))
            gal_c.append(torch.full((gallery_per_class,), m, device=dev, dtype=torch.long))

            qry_z0.append(q_samp)
            qry_y.append(torch.full((queries_per_class,), class_id, device=dev, dtype=torch.long))
            qry_c.append(torch.full((queries_per_class,), m, device=dev, dtype=torch.long))

            # Stream adaptation pairs: deliberately make tail clusters sparse to test regularization
            n_stream = max(2, int(gallery_per_class * (sparse_tail_ratio if m >= num_macro_clusters - 2 else 1.0)))
            s_samp = _l2(proto.unsqueeze(0) + 0.15 * torch.randn(n_stream, dim, generator=gen, device=dev))
            stream_z0.append(s_samp)
            stream_c.append(torch.full((n_stream,), m, device=dev, dtype=torch.long))
            class_id += 1

    gal_z0_t = torch.cat(gal_z0, dim=0)
    qry_z0_t = torch.cat(qry_z0, dim=0)
    stream_z0_t = torch.cat(stream_z0, dim=0)

    # Shuffle stream to simulate online mini-batches
    perm = torch.randperm(stream_z0_t.shape[0], generator=gen, device=dev)
    stream_z0_t = stream_z0_t[perm]
    stream_c_t = torch.cat(stream_c, dim=0)[perm]

    return {
        "gal_z0": gal_z0_t,
        "gal_zt": apply_true_drift(gal_z0_t),
        "gal_y": torch.cat(gal_y, dim=0),
        "gal_c": torch.cat(gal_c, dim=0),
        "qry_z0": qry_z0_t,
        "qry_zt": apply_true_drift(qry_z0_t),
        "qry_y": torch.cat(qry_y, dim=0),
        "qry_c": torch.cat(qry_c, dim=0),
        "stream_z0": stream_z0_t,
        "stream_zt": apply_true_drift(stream_z0_t),
        "stream_c": stream_c_t,
    }


@torch.no_grad()
def verify_eta_zero_identity(dim: int, z0_sample: torch.Tensor, device: str) -> Dict[str, float]:
    """Verify exact identity (error < 1e-5) when zt == z0 (eta = 0)."""
    errs: Dict[str, float] = {}

    g = GlobalOneHopPolar(dim=dim, device=device)
    g.update(z0_sample[:256], z0_sample[:256])
    errs["global_t20_max_err"] = float((g.map_t_to_0(z0_sample[:128]) - _l2(z0_sample[:128])).abs().max().item())

    npw = NaivePiecewisePolar(dim=dim, num_charts=8, device=device)
    npw.fit_anchors(z0_sample[:512])
    npw.update(z0_sample[:256], z0_sample[:256])
    errs["naive_pw_t20_max_err"] = float((npw.map_t_to_0(z0_sample[:128]) - _l2(z0_sample[:128])).abs().max().item())

    atl = HierarchicalAtlasTransport(dim=dim, num_charts=8, mode="shrinkage_polar", device=device)
    atl.fit_anchors(z0_sample[:512])
    atl.update(z0_sample[:256], z0_sample[:256])
    errs["atlas_shrinkage_polar_t20_max_err"] = float(
        (atl.map_t_to_0(z0_sample[:128]) - _l2(z0_sample[:128])).abs().max().item()
    )
    errs["atlas_shrinkage_polar_02t_max_err"] = float(
        (atl.map_0_to_t(z0_sample[:128]) - _l2(z0_sample[:128])).abs().max().item()
    )

    nr = HierarchicalNonRigidAtlas(dim=dim, num_charts=8, gamma=0.65, kappa_max=3.0, device=device)
    nr.fit_anchors(z0_sample[:512])
    nr.update(z0_sample[:256], z0_sample[:256])
    errs["atlas_fullpolar_02t_max_err"] = float(
        (nr.map_0_to_t(z0_sample[:128]) - _l2(z0_sample[:128])).abs().max().item()
    )
    errs["atlas_fullpolar_t20_max_err"] = float(
        (nr.map_t_to_0(z0_sample[:128]) - _l2(z0_sample[:128])).abs().max().item()
    )
    errs["atlas_fullpolar_adj_max_err"] = float(
        (nr.map_t_to_0_adjoint(z0_sample[:128]) - _l2(z0_sample[:128])).abs().max().item()
    )

    mlp = DriftAdapterMLP(dim=dim, device=device)
    mlp.update(z0_sample[:256], z0_sample[:256])
    errs["drift_adapter_mlp_t20_max_err"] = float(
        (mlp.map_t_to_0(z0_sample[:128]) - _l2(z0_sample[:128])).abs().max().item()
    )
    return errs


def run_dry_run(dim: int, num_charts: int, batch_size: int, device: str) -> Dict[str, object]:
    data = build_synthetic_nonrigid_stream(dim=dim, num_macro_clusters=8, device=device)
    eta0_errs = verify_eta_zero_identity(dim, data["gal_z0"], device)

    # Synthetic non-rigid folding telemetry on stream pairs
    folding = measure_nonrigid_folding(data["stream_z0"], data["stream_zt"], data["stream_c"])

    # Instantiate streaming transport models
    tcfg = get_default_transport_config()
    beta_def = float(tcfg["beta"])
    ns_def = int(tcfg["ns_steps"])
    tau_def = float(tcfg["tau"])
    global_t = GlobalOneHopPolar(dim=dim, beta=beta_def, ns_steps=ns_def, device=device)
    naive_t = NaivePiecewisePolar(dim=dim, num_charts=num_charts, beta=beta_def, ns_steps=ns_def, device=device)
    atlas_polar = HierarchicalAtlasTransport(
        dim=dim, num_charts=num_charts, beta=beta_def, tau=tau_def, lambda_reg=0.25, mode="shrinkage_polar", ns_steps=ns_def, device=device
    )
    atlas_fullpolar = HierarchicalNonRigidAtlas(
        dim=dim,
        num_charts=num_charts,
        beta=beta_def,
        tau=tau_def,
        global_ridge=float(tcfg["global_ridge"]),
        local_ridge=float(tcfg["local_ridge"]),
        gamma=float(tcfg["gamma"]),
        kappa_max=float(tcfg["kappa_max"]),
        ns_steps=ns_def,
        device=device,
    )

    for m in (naive_t, atlas_polar, atlas_fullpolar):
        m.fit_anchors(data["gal_z0"], seed=42)

    # Stream mini-batches once (single-pass online streaming)
    s0, st = data["stream_z0"], data["stream_zt"]
    n_steps = (s0.shape[0] + batch_size - 1) // batch_size
    timings_ms: Dict[str, float] = {}

    for name, model in [
        ("global_m1", global_t),
        ("naive_piecewise", naive_t),
        ("atlas_shrinkage_polar", atlas_polar),
        ("atlas_fullpolar_cond", atlas_fullpolar),
    ]:
        t0 = time.perf_counter()
        for idx in range(0, s0.shape[0], batch_size):
            model.update(s0[idx : idx + batch_size], st[idx : idx + batch_size])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        timings_ms[name] = round(elapsed_ms / max(n_steps, 1), 3)

    # Evaluate Query-to-Legacy (t -> 0): incoming drifted query z_t vs frozen legacy index z_0
    gal_z0, gal_zt, gal_y, gal_c = data["gal_z0"], data["gal_zt"], data["gal_y"], data["gal_c"]
    qry_z0, qry_zt, qry_y, qry_c = data["qry_z0"], data["qry_zt"], data["qry_y"], data["qry_c"]

    results_t20: Dict[str, Dict[str, float]] = {
        "oracle_reindexed_t_vs_t": compute_retrieval_metrics(qry_zt, gal_zt, qry_y, gal_y),
        "oracle_frozen_0_vs_0": compute_retrieval_metrics(qry_z0, gal_z0, qry_y, gal_y),
        "nocomp_zt_vs_z0": compute_retrieval_metrics(qry_zt, gal_z0, qry_y, gal_y),
    }
    tearing: Dict[str, Dict[str, float]] = {}

    for name, model in [
        ("global_m1", global_t),
        ("naive_piecewise", naive_t),
        ("atlas_shrinkage_polar", atlas_polar),
        ("atlas_fullpolar_cond", atlas_fullpolar),
    ]:
        q_mapped = model.map_t_to_0(qry_zt)
        results_t20[name] = compute_retrieval_metrics(q_mapped, gal_z0, qry_y, gal_y)
        tearing[name] = measure_boundary_tearing(qry_z0, q_mapped, qry_c)

    results_t20["atlas_fullpolar_cond_adjoint"] = compute_retrieval_metrics(
        atlas_fullpolar.map_t_to_0_adjoint(qry_zt), gal_z0, qry_y, gal_y
    )

    # Also evaluate Legacy-to-Current (0 -> t): mapped frozen gallery vs current query z_t
    results_02t = {
        "global_m1": compute_retrieval_metrics(qry_zt, global_t.map_0_to_t(gal_z0), qry_y, gal_y),
        "naive_piecewise": compute_retrieval_metrics(qry_zt, naive_t.map_0_to_t(gal_z0), qry_y, gal_y),
        "atlas_shrinkage_polar": compute_retrieval_metrics(qry_zt, atlas_polar.map_0_to_t(gal_z0), qry_y, gal_y),
        "atlas_fullpolar_cond": compute_retrieval_metrics(qry_zt, atlas_fullpolar.map_0_to_t(gal_z0), qry_y, gal_y),
    }

    return {
        "mode": "dry_run_synthetic_nonrigid",
        "device": device,
        "dim": dim,
        "num_charts": num_charts,
        "stream_batches": n_steps,
        "eta_zero_identity_errors": eta0_errs,
        "folding_diagnostics": folding,
        "query_to_legacy_t20": results_t20,
        "legacy_to_current_02t": results_02t,
        "boundary_tearing": tearing,
        "atlas_polar_diagnostics": atlas_polar.diagnostics(),
        "atlas_fullpolar_diagnostics": atlas_fullpolar.diagnostics(),
        "avg_update_ms_per_batch": timings_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic non-rigid manifold drift diagnostic probe.")
    parser.add_argument("--dry_run", action="store_true", help="Run controlled synthetic non-rigid manifold suite.")
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--num_charts", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    if not args.dry_run:
        raise SystemExit(
            "Real dataset probe requires local datasets under $ATLAS_DATA_ROOT. "
            "Run `scripts/data_corruptions.py --verify` first or pass `--dry_run`."
        )

    report = run_dry_run(dim=args.dim, num_charts=args.num_charts, batch_size=args.batch_size, device=device)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
