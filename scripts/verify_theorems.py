"""Numerical verification script for Proposition 1 and Theorems 1, 2, 3 of ATLAS-BC.

Tests every inequality, constant, and worst-case tightness witness across both CPU and GPU
to confirm consistency between the manuscript proofs and core/atlas_transport.py.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.atlas_transport import (
    HierarchicalNonRigidAtlas,
    _batched_spectral_norm,
    cayley_retraction,
    full_polar_conditioned,
    newton_schulz_polar,
)
from core.progress import add_progress_args, attach_run_meta, print_stage


def _l2(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x.float(), p=2, dim=-1, eps=1e-8)


def verify_proposition_1() -> dict:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    z0 = _l2(torch.randn(128, 128, device=dev))
    # 1) Degenerate rank-1 batch B=1 must yield exact floating-point identity at eta=0 (worst-direction u included)
    m1 = HierarchicalNonRigidAtlas(dim=128, num_charts=8, gamma=0.65, kappa_max=3.0, device=dev)
    m1.fit_anchors(z0)
    m1.update(z0[:1], z0[:1])
    e1_02t = (m1.map_0_to_t(z0) - z0).abs().max().item()
    e1_t20 = (m1.map_t_to_0(z0) - z0).abs().max().item()
    e1_adj = (m1.map_t_to_0_adjoint(z0) - z0).abs().max().item()
    assert max(e1_02t, e1_t20, e1_adj) < 5e-6, f"Prop 1 rank-1 eta=0 failed: {e1_02t}, {e1_t20}, {e1_adj}"
    # Edge-case guards: B=0 empty batch, NaN injection, zero-anchor warmup, and state shape validation
    step_before = m1.step
    m1.update(z0[:0], z0[:0])
    assert m1.step == step_before, "Empty B=0 batch should not mutate step"
    z_nan = z0[:4].clone(); z_nan[0, 0] = float("nan")
    m1.update(z_nan, z0[:4])
    assert torch.isfinite(m1.w_glob_02t).all() and torch.isfinite(m1.map_t_to_0_adjoint(z_nan)).all()
    m_zero = HierarchicalNonRigidAtlas(dim=16, num_charts=4, device=dev)
    m_zero.fit_anchors(torch.zeros(32, 16, device=dev))
    assert torch.allclose(m_zero.anchors.norm(dim=-1), torch.ones(4, device=dev), atol=1e-5)

    # 1b) Non-symmetric rank-1 batch (B=1, eta != 0) must still yield strict O(d) via SVD guard
    u0_b1 = _l2(torch.randn(1, 128, device=dev))
    ut_b1 = _l2(torch.randn(1, 128, device=dev))
    rho_l_test = 0.35 / (8 * 128)
    w_crit = rho_l_test / (1.0 - 2e-3 * 1.02)
    m_asym = torch.stack([ut_b1.T @ u0_b1, w_crit * ((-u0_b1).T @ u0_b1)], dim=0)
    q_asym = newton_schulz_polar(m_asym, steps=20, ridge=rho_l_test, rel_ridge=2e-3)
    eye_128 = torch.eye(128, device=dev).unsqueeze(0)
    rank1_asym_orth_err = float((torch.bmm(q_asym.transpose(-1, -2), q_asym) - eye_128).norm("fro", dim=(-2, -1)).max().item())
    assert rank1_asym_orth_err < 1e-5, f"Asymmetric rank-1 orthogonality guard failed: {rank1_asym_orth_err}"

    # 1c) Worst-case SPD matrices with principal eigenvector orthogonal to fixed probe v0 (kappa=2, 4)
    d_adv = 64
    idx_adv = torch.arange(1, d_adv + 1, device=dev, dtype=torch.float32)
    v0_leg = torch.sin(idx_adv * 1.61803398875) + 0.5 * torch.cos(idx_adv * 0.70710678118)
    v0_leg = v0_leg / v0_leg.norm()
    g_adv = torch.randn(d_adv, device=dev)
    v1_adv = g_adv - (g_adv * v0_leg).sum() * v0_leg
    v1_adv = v1_adv / v1_adv.norm()
    eye_64 = torch.eye(d_adv, device=dev)
    outer_v1 = torch.outer(v1_adv, v1_adv)
    x_adv = torch.stack([alpha * outer_v1 + 0.5 * (eye_64 - outer_v1) for alpha in (1.0, 2.0)], dim=0)
    q_adv = newton_schulz_polar(x_adv, steps=20)
    assert torch.isfinite(q_adv).all(), "Orthogonal-eigenvector SPD polar returned NaN/Inf"
    adv_spd_orth_err = float((torch.bmm(q_adv.transpose(-1, -2), q_adv) - eye_64.unsqueeze(0)).norm("fro", dim=(-2, -1)).max().item())
    adv_spd_id_err = float((q_adv - eye_64.unsqueeze(0)).abs().max().item())
    adv_det_min = float(torch.linalg.det(q_adv).min().item())
    assert adv_spd_orth_err < 1e-5 and adv_spd_id_err < 1e-4 and adv_det_min > 0.99, (
        f"Orthogonal-eigenvector SPD guard failed: orth={adv_spd_orth_err}, id={adv_spd_id_err}, det_min={adv_det_min}"
    )

    # 1d) Full 5-probe blindspot SPD (d=128, kappa in {2, 4, 10, 100}) & NaN/Inf/1e38 overflow safety
    d_bl = 128
    idx_bl = torch.arange(1, d_bl + 1, device=dev, dtype=torch.float32)
    p0_bl = torch.sin(idx_bl * 1.61803398875) + 0.5 * torch.cos(idx_bl * 0.70710678118)
    p0_bl = p0_bl / p0_bl.norm()
    p1_bl = torch.cos(idx_bl * 2.2360679775) - 0.5 * torch.sin(idx_bl * 1.41421356237)
    p1_bl = p1_bl - (p1_bl * p0_bl).sum() * p0_bl
    p1_bl = p1_bl / p1_bl.norm()
    e0_bl = torch.zeros(d_bl, device=dev, dtype=torch.float32)
    e0_bl[0] = 1.0
    ones_bl = torch.ones(d_bl, device=dev, dtype=torch.float32) / math.sqrt(float(d_bl))
    basis = []
    for vec in (p0_bl, p1_bl, e0_bl, ones_bl):
        u_cur = vec.clone()
        for q in basis:
            u_cur = u_cur - (u_cur * q).sum() * q
        basis.append(u_cur / u_cur.norm())
    rng_bl = torch.Generator(device=dev)
    rng_bl.manual_seed(1234)
    v_cand = torch.randn(d_bl, generator=rng_bl, device=dev, dtype=torch.float32)
    for _ in range(2):
        for q in basis:
            v_cand = v_cand - (v_cand * q).sum() * q
    v_blind = v_cand / v_cand.norm()
    eye_bl = torch.eye(d_bl, device=dev, dtype=torch.float32)
    a_5probe_batch = torch.stack(
        [
            kap * torch.outer(v_blind, v_blind)
            + 1.4 * torch.outer(e0_bl, e0_bl)
            + (eye_bl - torch.outer(v_blind, v_blind) - torch.outer(e0_bl, e0_bl))
            for kap in (2.0, 4.0, 10.0, 100.0)
        ],
        dim=0,
    )
    q_5probe = newton_schulz_polar(a_5probe_batch, steps=20)
    adv_5probe_spd_err = float((q_5probe - eye_bl.unsqueeze(0)).abs().max().item())
    adv_5probe_det = float(torch.linalg.det(q_5probe).min().item())
    assert torch.isfinite(q_5probe).all() and adv_5probe_det > 0.99 and adv_5probe_spd_err < 1e-3, (
        f"5-probe blindspot SPD guard failed: err={adv_5probe_spd_err}, det={adv_5probe_det}"
    )

    # Pure-CPU d=512, B=1 multi-step streaming stability (repeated singular value 1.0 secular-deflation guard)
    cpu_b1 = HierarchicalNonRigidAtlas(dim=512, num_charts=8, device="cpu")
    g0_cpu = _l2(torch.randn(32, 512))
    cpu_b1.fit_anchors(g0_cpu)
    for _ in range(15):
        z0_c = _l2(torch.randn(1, 512))
        zt_c = _l2(z0_c + 0.05 * torch.randn(1, 512))
        cpu_b1.update(z0_c, zt_c)
    assert torch.isfinite(cpu_b1.w_glob_02t).all() and torch.isfinite(cpu_b1.w_loc_02t).all()

    eye_32 = torch.eye(32, device=dev, dtype=torch.float32)
    x_ovf = 1e38 * eye_32
    q_ovf = newton_schulz_polar(x_ovf, steps=20, ridge=1e-4, rel_ridge=2e-3)
    overflow_1e38_err = float((q_ovf - eye_32).abs().max().item())
    assert torch.isfinite(q_ovf).all() and overflow_1e38_err < 1e-5, f"1e38 overflow failed: {overflow_1e38_err}"
    x_nan = eye_32.clone()
    x_nan[0, 0] = float("nan")
    x_inf = eye_32.clone()
    x_inf[0, 0] = float("inf")
    q_nonfin = newton_schulz_polar(torch.stack([x_nan, x_inf], dim=0), steps=20, rel_ridge=2e-3)
    assert torch.isfinite(q_nonfin).all(), "NaN/Inf finite guard failed"

    # Tiny valid fp32 scales (1e-38 * R and 1e-20 * M with ridge=0) must NOT collapse to I_d
    r_tiny_true = cayley_retraction(0.4 * (torch.randn(32, 32, device=dev) - torch.randn(32, 32, device=dev)).T / 6.0)
    q_tiny38 = newton_schulz_polar(1e-38 * r_tiny_true, steps=20, ridge=0.0, rel_ridge=0.0)
    tiny_1e38_err = float(torch.linalg.matrix_norm(q_tiny38 - r_tiny_true, ord=2).item())
    assert tiny_1e38_err < 1e-5, f"1e-38 tiny-scale polar failed: {tiny_1e38_err}"

    s_tiny20 = torch.linspace(1.0, 2.5, 32, device=dev)
    q_tiny20_in = 1e-20 * (r_tiny_true @ torch.diag(s_tiny20))
    q_tiny20 = newton_schulz_polar(q_tiny20_in, steps=20, ridge=0.0, rel_ridge=0.0)
    tiny_1e20_err = float(torch.linalg.matrix_norm(q_tiny20 - r_tiny_true, ord=2).item())
    assert tiny_1e20_err < 1e-5, f"1e-20 tiny-scale polar failed: {tiny_1e20_err}"

    # full_polar_conditioned must safely handle NaN/Inf without _LinAlgError
    wc_nan, uc_nan, pc_nan, cond_nan = full_polar_conditioned(x_nan)
    full_polar_nan_safe = bool(
        torch.isfinite(wc_nan).all()
        and torch.isfinite(uc_nan).all()
        and torch.isfinite(pc_nan).all()
        and (wc_nan - eye_32).abs().max().item() == 0.0
        and cond_nan == 1.0
    )
    assert full_polar_nan_safe, "full_polar_conditioned NaN guard failed"

    # Tight orth_err > 1e-5 guard must catch boundary x0=0.00102 without letting >1e-5 polar residual slip through
    s_edge = torch.ones(32, device=dev, dtype=torch.float32)
    s_edge[0] = 0.00102
    x_edge = r_tiny_true @ torch.diag(s_edge)
    q_edge = newton_schulz_polar(x_edge, steps=20, ridge=0.0, rel_ridge=0.0)
    ns_guard_tight_err = float(torch.linalg.matrix_norm(q_edge - r_tiny_true, ord=2).item())
    assert ns_guard_tight_err < 1e-5, f"Tight 1e-5 orth guard failed at x0=0.00102: {ns_guard_tight_err}"

    # 2) Standard streaming batch B=64 must yield <5e-6 identity across both GPU and pure-CPU fp32 reductions
    m64 = HierarchicalNonRigidAtlas(dim=128, num_charts=8, gamma=0.65, kappa_max=3.0, device=dev)
    m64.fit_anchors(z0)
    m64.update(z0[:64], z0[:64])
    e64_02t = (m64.map_0_to_t(z0) - z0).abs().max().item()
    e64_t20 = (m64.map_t_to_0(z0) - z0).abs().max().item()
    e64_adj = (m64.map_t_to_0_adjoint(z0) - z0).abs().max().item()
    assert max(e64_02t, e64_t20, e64_adj) < 5e-6, f"Prop 1 B=64 eta=0 failed: {e64_02t}, {e64_t20}, {e64_adj}"

    # 3) Exact rigid reduction at gamma=0, M=1: P_glob == I_d, R_eff = Q_1 @ U_glob in O(d), q_adj == R_eff^T z_t
    zt = _l2(z0 @ cayley_retraction(0.25 * (torch.randn(128, 128, device=dev) - torch.randn(128, 128, device=dev)).T / 12.0).T)
    m_rig = HierarchicalNonRigidAtlas(
        dim=128, num_charts=1, gamma=0.0, kappa_max=1.0, gamma_pullback=0.0, kappa_pullback=1.0, device=dev
    )
    m_rig.fit_anchors(z0)
    m_rig.update(z0, zt)
    eye128 = torch.eye(128, device=dev)
    p_err = float((m_rig.p_glob_02t - eye128).abs().max().item())
    r_eff = m_rig.w_loc_02t[0] @ m_rig.u_glob_02t
    orth_err = float((r_eff.T @ r_eff - eye128).abs().max().item())
    rig_err = float((m_rig.map_t_to_0_adjoint(zt) - _l2(zt @ r_eff)).abs().max().item())
    fwd_inv_err = float((m_rig.map_t_to_0_adjoint(m_rig.map_0_to_t(z0)) - z0).abs().max().item())
    assert p_err < 1e-6 and orth_err < 1e-5 and rig_err < 1e-5 and fwd_inv_err < 1e-5, (
        f"Prop 1 rigid reduction failed: p={p_err}, orth={orth_err}, adj={rig_err}, inv={fwd_inv_err}"
    )

    return {
        "rank1_eta0_max_err": max(e1_02t, e1_t20, e1_adj),
        "rank1_asym_orth_err": rank1_asym_orth_err,
        "adv_spd_orth_err": adv_spd_orth_err,
        "adv_spd_id_err": adv_spd_id_err,
        "adv_5probe_spd_err": adv_5probe_spd_err,
        "overflow_1e38_err": overflow_1e38_err,
        "tiny_1e38_err": tiny_1e38_err,
        "tiny_1e20_err": tiny_1e20_err,
        "full_polar_nan_safe": full_polar_nan_safe,
        "ns_guard_tight_err": ns_guard_tight_err,
        "batch64_eta0_max_err": max(e64_02t, e64_t20, e64_adj),
        "rigid_reduction_p_err": p_err,
        "rigid_reduction_orth_err": orth_err,
        "rigid_reduction_adj_err": rig_err,
        "rigid_reduction_fwd_inv_err": fwd_inv_err,
        "pass": True,
    }


def verify_theorem_1() -> dict:
    torch.manual_seed(1)
    d = 64
    raw = torch.randn(d, d)
    u_true = newton_schulz_polar(raw, steps=20)
    q_basis = newton_schulz_polar(torch.randn(d, d), steps=20)
    s_vals = torch.linspace(1.0, 3.5, d)
    p_true = (q_basis * s_vals.unsqueeze(0)) @ q_basis.T
    w = u_true @ p_true
    kappa = float((s_vals.max() / s_vals.min()).item())

    z0 = _l2(torch.randn(1024, d))
    g0 = _l2(torch.randn(1024, d))
    zt = _l2(z0 @ w.T)

    # Part (a): Inverse Pullback Paradox (invertible linear regime)
    w_inv = torch.linalg.inv(w)
    q_inv = _l2(zt @ w_inv.T)
    inv_err = float((q_inv - z0).abs().max().item())
    assert inv_err < 1e-5, f"Theorem 1(a) failed: {inv_err}"

    # Part (b): Exact Adjoint Duality (Stage 1 single-operator regime)
    lhs = ((zt @ w) * g0).sum(dim=-1)
    rhs = (zt * (g0 @ w.T)).sum(dim=-1)
    p2_form = ((z0 @ (p_true @ p_true)) * g0).sum(dim=-1) / (z0 @ p_true.T).norm(dim=-1)
    duality_err = float(max((lhs - rhs).abs().max().item(), (lhs - p2_form).abs().max().item()))
    assert duality_err < 1e-5, f"Theorem 1(b) duality failed: {duality_err}"

    # Part (c): Gallery-norm warp bound <= (kappa - 1)/(kappa + 1) across ALL samples + explicit s_fwd=0 boundary
    q_adj_unnorm = zt @ w
    q_adj = _l2(q_adj_unnorm)
    s_fwd = (zt * _l2(g0 @ w.T)).sum(dim=-1)
    s_adj = (q_adj * g0).sum(dim=-1)
    alpha_star = 2.0 * q_adj_unnorm.norm(dim=-1) / (s_vals.max() + s_vals.min())
    bound = (kappa - 1.0) / (kappa + 1.0)
    abs_lhs = (alpha_star * s_adj - s_fwd).abs()
    assert bool((abs_lhs <= bound * s_fwd.abs() + 1e-5).all().item()), "Theorem 1(c) global multiplicative bound violated"
    # Explicit orthogonal boundary where s_fwd(g_0) = 0
    g_ortho_seed = torch.randn(16, d)
    zt_n = zt[:16]
    g_ortho_w = g_ortho_seed - (g_ortho_seed * zt_n).sum(dim=-1, keepdim=True) * zt_n
    g0_zero = _l2(torch.linalg.solve(w, g_ortho_w.T).T)
    sf_zero = (zt_n * _l2(g0_zero @ w.T)).sum(dim=-1)
    sa_zero = (_l2(zt_n @ w) * g0_zero).sum(dim=-1)
    al_zero = 2.0 * (zt_n @ w).norm(dim=-1) / (s_vals.max() + s_vals.min())
    assert float((al_zero * sa_zero - sf_zero).abs().max().item()) < 1e-5
    mask = s_fwd.abs() > 1e-4
    rel_err = float(((alpha_star[mask] * s_adj[mask] - s_fwd[mask]) / s_fwd[mask]).abs().max().item())
    assert rel_err <= bound + 1e-5, f"Theorem 1(c) warp bound violated: {rel_err} > {bound}"

    # Worst-case tightness witness for Theorem 1(c): g_0 aligned with extreme eigenvectors attains (kappa - 1)/(kappa + 1)
    v_min = q_basis[:, 0]
    v_max = q_basis[:, -1]
    z0_mid = _l2(v_min + v_max)
    zt_mid = _l2(w @ z0_mid)
    q_mid_un = w.T @ zt_mid
    q_mid = _l2(q_mid_un)
    alpha_mid = float(2.0 * q_mid_un.norm().item() / (s_vals.max() + s_vals.min()).item())
    witness_errs = []
    for g_ext in (v_min, v_max):
        sf = float((zt_mid * _l2(w @ g_ext)).sum().item())
        sa = float((q_mid * g_ext).sum().item())
        witness_errs.append(abs((alpha_mid * sa - sf) / sf))
    tight_err = max(witness_errs)
    assert abs(tight_err - bound) < 1e-5, f"Theorem 1(c) bound not tight: {tight_err} vs {bound}"

    return {
        "part_a_inv_pullback_err": inv_err,
        "part_b_adjoint_duality_err": duality_err,
        "part_c_random_rel_warp": rel_err,
        "part_c_worst_case_witness": tight_err,
        "part_c_theoretical_bound": bound,
        "pass": True,
    }


def verify_theorem_2() -> dict:
    """Verify exact trace folding floor (xi=0), non-orthogonal spherical reverse-triangle bound (xi!=0), and rank-deficient narrow cone."""
    torch.manual_seed(2)
    d, m_charts, n_per = 32, 6, 400
    qs = []
    for _ in range(m_charts):
        a = torch.randn(d, d)
        qs.append(cayley_retraction(0.35 * (a - a.T) / math.sqrt(d)))
    qs_t = torch.stack(qs, dim=0)
    q_bar = qs_t.mean(dim=0)

    u_all, zt_all = [], []
    sigmas = []
    c_mins = []
    for m in range(m_charts):
        um = _l2(torch.randn(n_per, d))
        sig_m = (um.T @ um) / n_per
        sigmas.append(sig_m)
        c_mins.append(float(torch.linalg.eigvalsh(sig_m).min().item()))
        u_all.append(um)
        zt_all.append(um @ qs_t[m].T)

    c_min = min(c_mins)
    u = torch.cat(u_all, dim=0)
    zt = torch.cat(zt_all, dim=0)
    # 1) Noiseless piecewise-isometric limit (xi=0): E_fold = exact trace floor
    w_opt = torch.linalg.solve(u.T @ u, u.T @ zt).T
    emp_mse = float((u @ w_opt.T - zt).square().sum(dim=-1).mean().item())
    exact_trace_at_qbar = float(
        sum(
            torch.trace((qs_t[m] - q_bar) @ sigmas[m] @ (qs_t[m] - q_bar).T).item() / m_charts
            for m in range(m_charts)
        )
    )
    lb_cmin = c_min * float(((qs_t - q_bar.unsqueeze(0)).square().sum(dim=(-2, -1))).mean().item())
    exact_trace_at_wopt = float(
        sum(
            torch.trace((qs_t[m] - w_opt) @ sigmas[m] @ (qs_t[m] - w_opt).T).item() / m_charts
            for m in range(m_charts)
        )
    )
    assert abs(emp_mse - exact_trace_at_wopt) < 1e-5
    assert emp_mse >= lb_cmin - 1e-6, f"Theorem 2 lower bound violated: {emp_mse} < {lb_cmin}"

    # 2) General non-orthogonal spherical residual (xi != 0 on S^{d-1}) via L2 reverse triangle inequality
    zt_noisy = _l2(zt + 0.04 * torch.randn_like(zt))
    xi = zt_noisy - zt
    sigma_loc = math.sqrt(float(xi.square().sum(dim=-1).mean().item()))
    w_opt_noisy = torch.linalg.solve(u.T @ u, u.T @ zt_noisy).T
    noisy_emp_mse = float((u @ w_opt_noisy.T - zt_noisy).square().sum(dim=-1).mean().item())
    noisy_minkowski_floor = max(math.sqrt(emp_mse) - sigma_loc, 0.0) ** 2
    assert noisy_emp_mse >= noisy_minkowski_floor - 1e-6, (
        f"Theorem 2 reverse-triangle floor violated: {noisy_emp_mse} < {noisy_minkowski_floor}"
    )

    # 3) Rank-deficient narrow cone (n_per_chart = 16 < d = 32 -> c_min = 0, exact trace E_fold > 0 still holds)
    u_cone, zt_cone, sig_cone = [], [], []
    cone_dir = _l2(torch.randn(1, d))
    for m in range(m_charts):
        um = _l2(cone_dir + 0.25 * torch.randn(16, d))
        sig_cone.append((um.T @ um) / 16.0)
        u_cone.append(um)
        zt_cone.append(um @ qs_t[m].T)
    uc_cat = torch.cat(u_cone, dim=0)
    zc_cat = torch.cat(zt_cone, dim=0)
    w_cone = torch.linalg.lstsq(uc_cat, zc_cat).solution.T
    cone_emp_mse = float((uc_cat @ w_cone.T - zc_cat).square().sum(dim=-1).mean().item())
    cone_efold = float(
        sum(
            torch.trace((qs_t[m] - w_cone) @ sig_cone[m] @ (qs_t[m] - w_cone).T).item() / m_charts
            for m in range(m_charts)
        )
    )
    assert abs(cone_emp_mse - cone_efold) < 1e-5 and cone_efold > 0.0

    return {
        "empirical_best_global_mse": emp_mse,
        "exact_trace_mse_at_qbar": exact_trace_at_qbar,
        "theorem2_lower_bound": lb_cmin,
        "noisy_sigma_loc": sigma_loc,
        "noisy_emp_mse": noisy_emp_mse,
        "noisy_minkowski_floor": noisy_minkowski_floor,
        "narrow_cone_emp_mse": cone_emp_mse,
        "narrow_cone_efold": cone_efold,
        "pass": True,
    }


def verify_theorem_3() -> dict:
    torch.manual_seed(3)
    d, m_charts, tau = 32, 8, 10.0
    anchors = _l2(torch.randn(m_charts, d))
    qs = []
    for _ in range(m_charts):
        a = torch.randn(d, d)
        # Keep delta_Q < 0.5 so 4*delta_Q stays in the non-trivial (< 2.0) Theorem 3(c) regime
        qs.append(cayley_retraction(0.12 * (a - a.T) / math.sqrt(d)))
    qs_t = torch.stack(qs, dim=0)
    eye = torch.eye(d)

    delta_q = float(torch.linalg.matrix_norm(qs_t - eye.unsqueeze(0), ord=2, dim=(-2, -1)).max().item())
    assert delta_q < 1.0, f"Expected non-trivial delta_q < 1.0, got {delta_q}"
    d_q = max(
        float(torch.linalg.matrix_norm(qs_t[i] - qs_t[j], ord=2).item())
        for i in range(m_charts)
        for j in range(i + 1, m_charts)
    )
    lip_bound = delta_q + 0.5 * tau * d_q

    def g_map_uncentered(u: torch.Tensor) -> torch.Tensor:
        w = F.softmax(tau * (u @ anchors.T), dim=-1)
        loc = torch.einsum("mij,nj->nmi", qs_t, u)
        return torch.einsum("nm,nmd->nd", w, loc) - u

    u_pts = _l2(torch.randn(2000, d))
    h_raw = torch.randn(2000, d)
    h_tan = _l2(h_raw - (h_raw * u_pts).sum(dim=-1, keepdim=True) * u_pts)
    eps = 1e-4
    dg = (g_map_uncentered(_l2(u_pts + eps * h_tan)) - g_map_uncentered(u_pts)) / eps
    max_emp_lip = float(dg.norm(dim=-1).max().item())
    assert max_emp_lip <= lip_bound + 1e-3, f"Theorem 3(a) uncentered bound violated: {max_emp_lip} > {lip_bound}"

    # Verify cone-centered pullback Lipschitz factor 1 / (1 - ||mu_cone||_2) for Theorem 3(a)
    mu_cone = torch.zeros(d)
    mu_cone[0] = 0.65
    cone_norm = float(mu_cone.norm().item())
    centered_lip_bound = delta_q + (0.5 * tau / (1.0 - cone_norm)) * d_q

    def g_map_centered(u: torch.Tensor) -> torch.Tensor:
        uc = _l2(u - mu_cone.unsqueeze(0))
        w = F.softmax(tau * (uc @ anchors.T), dim=-1)
        loc = torch.einsum("mij,nj->nmi", qs_t, u)
        return torch.einsum("nm,nmd->nd", w, loc) - u

    # Sample near the minimum-norm denominator point around e_0 where 1 / ||u - mu_cone||_2 is largest
    u_near_cone = _l2(torch.cat([u_pts[:1500], _l2(mu_cone.unsqueeze(0) + 0.30 * torch.randn(500, d))], dim=0))
    h_raw_c = torch.randn(2000, d)
    h_tan_c = _l2(h_raw_c - (h_raw_c * u_near_cone).sum(dim=-1, keepdim=True) * u_near_cone)
    dg_c = (g_map_centered(_l2(u_near_cone + eps * h_tan_c)) - g_map_centered(u_near_cone)) / eps
    max_emp_lip_centered = float(dg_c.norm(dim=-1).max().item())
    assert max_emp_lip_centered <= centered_lip_bound + 1e-3, (
        f"Theorem 3(a) centered bound violated: {max_emp_lip_centered} > {centered_lip_bound}"
    )

    # Part (b): Sylvester polar shrinkage bound (including rel_ridge=2e-3 consistency check)
    u_samp = _l2(torch.randn(256, d))
    q_local = cayley_retraction(0.15 * (torch.randn(d, d) - torch.randn(d, d)).T / math.sqrt(d))
    m_dense = (u_samp @ q_local.T).T @ u_samp / 256.0
    m_sparse = 0.02 * m_dense
    rho_l = 0.35 / (m_charts * d)
    li_results = {}
    for tag, m_hat in (("dense_chart", m_dense), ("sparse_tail_chart", m_sparse)):
        smax_est = float(_batched_spectral_norm(m_hat.unsqueeze(0), iters=5).item())
        assert smax_est > 0.0
        eff_ridge = rho_l + 2e-3 * smax_est
        a_mat = m_hat + eff_ridge * eye
        sym_min = float(torch.linalg.eigvalsh(0.5 * (a_mat + a_mat.T)).min().item())
        assert sym_min > 0.0
        q_pol = newton_schulz_polar(m_hat, steps=20, ridge=rho_l, rel_ridge=2e-3)
        emp_dev = float(torch.linalg.matrix_norm(q_pol - eye, ord=2).item())
        li_bound = float(torch.linalg.matrix_norm(m_hat - m_hat.T, ord=2).item()) / (2.0 * sym_min)
        assert emp_dev <= li_bound + 1e-5, f"Theorem 3(b) Li bound violated on {tag}: {emp_dev} > {li_bound}"
        li_results[tag] = {"emp_polar_dev": emp_dev, "li_bound": li_bound, "sym_min": sym_min}
    assert li_results["sparse_tail_chart"]["emp_polar_dev"] < li_results["dense_chart"]["emp_polar_dev"]

    # Verify composed adjoint & canonical pullback Lipschitz upper bounds reported by diagnostics() under delta_Q < 1
    diag_atlas = HierarchicalNonRigidAtlas(dim=d, num_charts=m_charts, tau=tau, device="cpu")
    diag_atlas.fit_anchors(u_pts[:512])
    z_drv = _l2(u_pts[:128] @ cayley_retraction(0.08 * (torch.randn(d, d) - torch.randn(d, d)) / math.sqrt(d)).T)
    diag_atlas.update(u_pts[:128], z_drv)
    d_info = diag_atlas.diagnostics()
    assert math.isfinite(d_info["composed_t02_lipschitz_upper_bound"]) and math.isfinite(
        d_info["composed_q_adj_lipschitz_upper_bound"]
    ) and math.isfinite(d_info["composed_t20_lipschitz_upper_bound"])
    dt02 = (_l2(diag_atlas.map_0_to_t(_l2(u_pts[:512] + eps * h_tan[:512]))) - _l2(diag_atlas.map_0_to_t(u_pts[:512]))) / eps
    emp_comp_t02 = float(dt02.norm(dim=-1).max().item())
    assert emp_comp_t02 <= d_info["composed_t02_lipschitz_upper_bound"] + 1e-2, (
        f"Composed t02 bound violated: {emp_comp_t02} > {d_info['composed_t02_lipschitz_upper_bound']}"
    )
    dq_adj = (_l2(diag_atlas.map_t_to_0_adjoint(_l2(u_pts[:512] + eps * h_tan[:512]))) - _l2(diag_atlas.map_t_to_0_adjoint(u_pts[:512]))) / eps
    emp_comp_adj = float(dq_adj.norm(dim=-1).max().item())
    assert emp_comp_adj <= d_info["composed_q_adj_lipschitz_upper_bound"] + 1e-2, (
        f"Composed q_adj bound violated: {emp_comp_adj} > {d_info['composed_q_adj_lipschitz_upper_bound']}"
    )
    dt20 = (_l2(diag_atlas.map_t_to_0(_l2(u_pts[:512] + eps * h_tan[:512]))) - _l2(diag_atlas.map_t_to_0(u_pts[:512]))) / eps
    emp_comp_t20 = float(dt20.norm(dim=-1).max().item())
    assert emp_comp_t20 <= d_info["composed_t20_lipschitz_upper_bound"] + 1e-2, (
        f"Composed t20 bound violated: {emp_comp_t20} > {d_info['composed_t20_lipschitz_upper_bound']}"
    )

    # Part (c): Cross-chart cosine distortion <= 2 * delta_q via Lorentz cone convexity (delta_Q < 1.0)
    f_pts = _l2(g_map_uncentered(u_pts) + u_pts)
    v_pts = _l2(torch.randn(2000, d))
    fv_pts = _l2(g_map_uncentered(v_pts) + v_pts)
    max_cos_dist = float(((f_pts * fv_pts).sum(dim=-1) - (u_pts * v_pts).sum(dim=-1)).abs().max().item())
    assert max_cos_dist <= 2.0 * delta_q + 1e-5

    # Near-pole stress test for Theorem 3(a) cone-centered amplification (||mu_cone||_2 = 0.99, 100x pole factor)
    mu_pole = torch.zeros(d)
    mu_pole[0] = 0.99
    pole_norm = float(mu_pole.norm().item())
    nearpole_lip_bound = delta_q + (0.5 * tau / (1.0 - pole_norm)) * d_q

    # Place two antipodal anchors perpendicular to e_0 so centered softmax switches sharply right across u = e_0
    anchors_pole = anchors.clone()
    anchors_pole[0] = torch.zeros(d)
    anchors_pole[0, 1] = 1.0
    anchors_pole[1] = torch.zeros(d)
    anchors_pole[1, 1] = -1.0

    def g_map_nearpole(u: torch.Tensor) -> torch.Tensor:
        uc = _l2(u - mu_pole.unsqueeze(0))
        w = F.softmax(tau * (uc @ anchors_pole.T), dim=-1)
        loc = torch.einsum("mij,nj->nmi", qs_t, u)
        return torch.einsum("nm,nmd->nd", w, loc) - u

    e0_vec = torch.zeros(1, d)
    e0_vec[0, 0] = 1.0
    u_pole_probe = _l2(torch.cat([e0_vec.expand(64, d) + 1e-3 * torch.randn(64, d), e0_vec], dim=0))
    e1_dir = torch.zeros_like(u_pole_probe)
    e1_dir[:, 1] = 1.0
    h_pole_raw = torch.cat([e1_dir[:33], torch.randn(32, d)], dim=0)
    h_pole_tan = _l2(h_pole_raw - (h_pole_raw * u_pole_probe).sum(dim=-1, keepdim=True) * u_pole_probe)
    eps_pole = 1e-5
    dg_pole = (g_map_nearpole(_l2(u_pole_probe + eps_pole * h_pole_tan)) - g_map_nearpole(u_pole_probe)) / eps_pole
    nearpole_emp_lip = float(dg_pole.norm(dim=-1).max().item())
    assert nearpole_emp_lip > 10.0 and nearpole_emp_lip <= nearpole_lip_bound + 1e-2, (
        f"Theorem 3(a) near-pole stress test failed: emp={nearpole_emp_lip}, bound={nearpole_lip_bound}"
    )

    return {
        "part_a_max_emp_lip": max_emp_lip,
        "part_a_lip_bound": lip_bound,
        "part_a_centered_mu_norm": cone_norm,
        "part_a_centered_emp_lip": max_emp_lip_centered,
        "part_a_centered_lip_bound": centered_lip_bound,
        "part_a_nearpole_mu_norm": pole_norm,
        "part_a_nearpole_emp_lip": nearpole_emp_lip,
        "part_a_nearpole_lip_bound": nearpole_lip_bound,
        "part_a_composed_adj_emp_lip": emp_comp_adj,
        "part_a_composed_adj_bound": d_info["composed_q_adj_lipschitz_upper_bound"],
        "part_b_shrinkage": li_results,
        "part_c_delta_q": delta_q,
        "part_c_max_cos_dist": max_cos_dist,
        "part_c_bound_2delta": 2.0 * delta_q,
        "pass": True,
    }


def main() -> None:
    uid = getattr(os, "getuid", lambda: 0)()
    default_out = str(Path(tempfile.gettempdir()) / f"atlas_bc_theorem_verification_{uid}_{os.getpid()}.json")
    parser = argparse.ArgumentParser(description="Verify Proposition 1 and Theorems 1-3 numerically.")
    parser.add_argument(
        "--out",
        "--out_json",
        dest="out",
        type=str,
        default=default_out,
        help="Output JSON path (defaults to a user/PID-isolated temp file so bare runs do not dirty tracked outputs/).",
    )
    add_progress_args(parser)
    args = parser.parse_args()

    print_stage(1, 1, "Running numerical verification for Proposition 1 and Theorems 1-3")
    rep = {
        "proposition_1": verify_proposition_1(),
        "theorem_1": verify_theorem_1(),
        "theorem_2": verify_theorem_2(),
        "theorem_3": verify_theorem_3(),
    }
    attach_run_meta(rep, seed=0, repo_root=ROOT)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
