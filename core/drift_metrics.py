"""Retrieval metrics and non-rigid manifold folding / boundary tearing diagnostics."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from .atlas_transport import newton_schulz_polar


def _l2(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x.float(), p=2, dim=-1, eps=1e-8)


@torch.no_grad()
def compute_retrieval_metrics(
    query_emb: torch.Tensor,
    gallery_emb: torch.Tensor,
    query_labels: torch.Tensor,
    gallery_labels: torch.Tensor,
    ks: Tuple[int, ...] = (1, 5, 10),
    exclude_self: bool = False,
    chunk_size: int = 1024,
) -> Dict[str, float]:
    """Exact cosine retrieval Recall@K and mAP on GPU/CPU without FAISS."""
    q = _l2(query_emb)
    g = _l2(gallery_emb)
    ql = query_labels.to(q.device)
    gl = gallery_labels.to(q.device)
    nq = q.shape[0]
    ng = g.shape[0]
    max_k = min(max(ks), ng)

    recalls = {k: 0.0 for k in ks}
    ap_sum = 0.0
    valid_q = 0

    for start in range(0, nq, chunk_size):
        end = min(start + chunk_size, nq)
        sims = q[start:end] @ g.T  # [B, Ng]
        if exclude_self and nq == ng:
            idx = torch.arange(start, end, device=q.device)
            sims[torch.arange(end - start, device=q.device), idx] = -1e9

        matches = ql[start:end, None] == gl[None, :]  # [B, Ng]
        if exclude_self and nq == ng:
            idx = torch.arange(start, end, device=q.device)
            matches[torch.arange(end - start, device=q.device), idx] = False

        # Exact sorted order for mAP and Recall@K
        order = torch.argsort(sims, dim=-1, descending=True)
        sorted_matches = torch.gather(matches, 1, order)

        for k in ks:
            kk = min(k, max_k)
            hit = sorted_matches[:, :kk].any(dim=-1).float().sum().item()
            recalls[k] += hit

        # Vectorized AP
        pos_counts = sorted_matches.sum(dim=-1)
        cumsum = sorted_matches.cumsum(dim=-1).float()
        ranks = torch.arange(1, ng + 1, device=q.device, dtype=torch.float32).unsqueeze(0)
        precisions = cumsum / ranks
        ap_per_q = (precisions * sorted_matches.float()).sum(dim=-1) / pos_counts.clamp_min(1)
        valid_mask = pos_counts > 0
        ap_sum += ap_per_q[valid_mask].sum().item()
        valid_q += int(valid_mask.sum().item())

    out = {f"R@{k}": 100.0 * recalls[k] / max(nq, 1) for k in ks}
    out["mAP"] = 100.0 * ap_sum / max(valid_q, 1)
    return out


@torch.no_grad()
def measure_nonrigid_folding(
    z0: torch.Tensor,
    zt: torch.Tensor,
    chart_ids: torch.Tensor,
    ns_steps: int = 12,
) -> Dict[str, float]:
    """Quantify Non-Rigid Anisotropy Index on paired embeddings (z0, zt).

    Computes:
      - Optimal global Procrustes R_glob*
      - Optimal per-chart Procrustes R_m*
      - Weighted rotation dispersion sigma_rot = sqrt(sum_m p_m ||R_m* - R_glob*||_F^2 / d)
      - Global alignment mean cosine vs Oracle-Piecewise mean cosine (non-rigid cosine gap)
    """
    u0 = _l2(z0)
    ut = _l2(zt)
    cids = chart_ids.to(u0.device)
    n, d = u0.shape

    r_glob = newton_schulz_polar((ut.T @ u0) / max(n, 1), steps=ns_steps)
    cos_raw = float((u0 * ut).sum(dim=-1).mean().item())
    cos_glob = float(((u0 @ r_glob.T) * ut).sum(dim=-1).mean().item())

    unique_charts = torch.unique(cids)
    weighted_sq_diff = 0.0
    total_w = 0.0
    cos_oracle_sum = 0.0
    valid_charts = 0

    for c in unique_charts:
        mask = cids == c
        cnt = int(mask.sum().item())
        if cnt < 4:
            continue
        valid_charts += 1
        r_m = newton_schulz_polar((ut[mask].T @ u0[mask]) / cnt, steps=ns_steps)
        diff_sq = float((r_m - r_glob).norm("fro").square().item()) / d
        w = cnt / n
        weighted_sq_diff += w * diff_sq
        total_w += w
        cos_oracle_sum += float(((u0[mask] @ r_m.T) * ut[mask]).sum(dim=-1).sum().item())

    sigma_rot = math.sqrt(weighted_sq_diff / max(total_w, 1e-12))
    cos_oracle_pw = cos_oracle_sum / max(n, 1)
    return {
        "valid_charts": float(valid_charts),
        "raw_pair_cos": cos_raw,
        "global_polar_cos": cos_glob,
        "oracle_piecewise_cos": cos_oracle_pw,
        "nonrigid_cos_gap": cos_oracle_pw - cos_glob,
        "anisotropy_sigma_rot": sigma_rot,
    }


@torch.no_grad()
def measure_boundary_tearing(
    z_ref: torch.Tensor,
    z_mapped: torch.Tensor,
    chart_ids: torch.Tensor,
    num_pairs: int = 8192,
    seed: int = 42,
) -> Dict[str, float]:
    """Quantify Boundary Tearing (within-chart vs cross-chart metric distortion).

    Measures mean absolute cosine distortion |<z_mapped[i], z_mapped[j]> - <z_ref[i], z_ref[j]>|
    separately for same-chart pairs and cross-chart pairs, plus pair-wise similarity correlation.
    """
    u_ref = _l2(z_ref)
    u_map = _l2(z_mapped)
    cids = chart_ids.to(u_ref.device)
    n = u_ref.shape[0]

    gen = torch.Generator(device=u_ref.device)
    gen.manual_seed(seed)
    idx_i = torch.randint(0, n, (num_pairs,), generator=gen, device=u_ref.device)
    idx_j = torch.randint(0, n, (num_pairs,), generator=gen, device=u_ref.device)
    non_triv = idx_i != idx_j
    idx_i, idx_j = idx_i[non_triv], idx_j[non_triv]

    sim_ref = (u_ref[idx_i] * u_ref[idx_j]).sum(dim=-1)
    sim_map = (u_map[idx_i] * u_map[idx_j]).sum(dim=-1)
    err = (sim_map - sim_ref).abs()

    same = cids[idx_i] == cids[idx_j]
    cross = ~same

    within_err = float(err[same].mean().item()) if same.any() else 0.0
    cross_err = float(err[cross].mean().item()) if cross.any() else 0.0
    p95_cross = float(torch.quantile(err[cross], 0.95).item()) if cross.any() else 0.0
    align_cos = float((u_ref * u_map).sum(dim=-1).mean().item())

    return {
        "align_pair_cos": align_cos,
        "within_chart_cos_err": within_err,
        "cross_chart_cos_err": cross_err,
        "cross_chart_p95_err": p95_cross,
        "boundary_tearing_ratio": cross_err / max(within_err, 1e-8),
    }
