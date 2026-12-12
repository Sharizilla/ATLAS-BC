"""Pure-CPU unit tests for core.atlas_transport operators and mathematical invariants."""

from __future__ import annotations

import math
import unittest

import torch

from core.atlas_transport import (
    ChainedPolarAligner,
    DriftAdapterMLP,
    GlobalAffineAligner,
    GlobalOneHopPolar,
    HierarchicalAtlasTransport,
    HierarchicalNonRigidAtlas,
    NaivePiecewisePolar,
    OrthoResidualAdapter,
    QDCGaussianOT,
    _l2_normalize,
    cayley_retraction,
    full_polar_conditioned,
    newton_schulz_polar,
    spherical_kmeans_pp,
)


def _l2(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(x.float(), p=2, dim=-1, eps=1e-8)


class TestPolarAndRetraction(unittest.TestCase):
    def test_newton_schulz_polar_handles_edge_cases(self) -> None:
        d = 16
        eye = torch.eye(d, dtype=torch.float32)

        # Zero, NaN/Inf, overflow 1e38, and -I_d reflection (known NS fixed point without SVD guard)
        zero_res = newton_schulz_polar(torch.zeros(d, d), steps=20)
        self.assertTrue(torch.allclose(zero_res, eye, atol=1e-5))

        nan_mat = eye.clone()
        nan_mat[0, 0] = float("nan")
        nan_res = newton_schulz_polar(nan_mat, steps=20)
        self.assertTrue(torch.allclose(nan_res, eye, atol=1e-5))

        huge_res = newton_schulz_polar(eye * 1e38, steps=20)
        self.assertTrue(torch.allclose(huge_res, eye, atol=1e-5))

        neg_res = newton_schulz_polar(-eye, steps=20)
        self.assertLess((neg_res + eye).abs().max().item(), 1e-4)

    def test_newton_schulz_batched_orthogonality(self) -> None:
        torch.manual_seed(0)
        d = 16
        mats = torch.randn(4, d, d)
        q = newton_schulz_polar(mats, steps=20, ridge=1e-3, rel_ridge=2e-3)
        self.assertEqual(q.shape, (4, d, d))
        eye = torch.eye(d).unsqueeze(0).expand(4, d, d)
        orth_err = (torch.bmm(q.transpose(-1, -2), q) - eye).norm("fro", dim=(-2, -1)).max().item()
        self.assertLess(orth_err, 1e-4)

    def test_full_polar_conditioned_bounds_and_rigid_reduction(self) -> None:
        torch.manual_seed(1)
        d = 16
        eye = torch.eye(d)
        # Exact identity short-circuit
        w, u, p, cond = full_polar_conditioned(eye, gamma=0.65, kappa_max=3.0)
        self.assertEqual(cond, 1.0)
        self.assertTrue(torch.equal(w, eye))
        self.assertTrue(torch.equal(u, eye))
        self.assertTrue(torch.equal(p, eye))

        # Severe stretch clamped to kappa_max
        u_orth = cayley_retraction(0.2 * (torch.randn(d, d) - torch.randn(d, d)))
        u_orth = 0.5 * (u_orth - u_orth.T)
        u_orth = cayley_retraction(u_orth)
        s = torch.linspace(0.05, 20.0, d)
        w_raw = u_orth @ torch.diag(s)
        w_c, u_c, p_c, cond_c = full_polar_conditioned(w_raw, gamma=0.65, kappa_max=3.0)
        self.assertLessEqual(cond_c, 3.0 + 1e-4)
        self.assertAlmostEqual(float(torch.linalg.cond(p_c).item()), cond_c, delta=1e-3)
        self.assertLess((u_c.T @ u_c - eye).norm().item(), 1e-4)
        self.assertTrue(torch.allclose(w_c, u_c @ p_c, atol=1e-4))

        # gamma = 0 reduces to rigid orthogonal U_pol
        w_rig, u_rig, p_rig, cond_rig = full_polar_conditioned(w_raw, gamma=0.0, kappa_max=3.0)
        self.assertEqual(cond_rig, 1.0)
        self.assertTrue(torch.equal(p_rig, eye))
        self.assertTrue(torch.equal(w_rig, u_rig))

    def test_l2_normalize_extreme_scales_and_kmeans_nan_safety(self) -> None:
        # Extreme finite magnitudes (FP32 1e38..1e-42 and FP64 1e300..1e-300) must normalize to unit norm 1.0
        for exp in (-42, -38, -20, 0, 20, 38):
            v = torch.tensor([[10.0**exp, -2.0 * (10.0**exp), 0.0, 0.0]], dtype=torch.float32)
            vn = _l2_normalize(v)
            self.assertTrue(torch.isfinite(vn).all())
            self.assertAlmostEqual(float(vn.norm().item()), 1.0, delta=1e-6)
        for exp64 in (-300, 300):
            v64 = torch.tensor([[3.0 * (10.0**exp64), -4.0 * (10.0**exp64), 0.0, 0.0]], dtype=torch.float64)
            vn64 = _l2_normalize(v64)
            self.assertEqual(vn64.dtype, torch.float32)
            self.assertTrue(torch.isfinite(vn64).all())
            self.assertAlmostEqual(float(vn64.norm().item()), 1.0, delta=1e-6)
            r64 = newton_schulz_polar(torch.eye(8, dtype=torch.float64) * (10.0**exp64), steps=20)
            self.assertLess((r64 - torch.eye(8)).abs().max().item(), 1e-5)

        # True-zero and NaN/Inf rows must remain exact zero without poisoning sibling rows
        mixed = torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, float("nan"), 0.0], [float("inf"), 1.0, 0.0], [3.0, 4.0, 0.0]],
            dtype=torch.float32,
        )
        mn = _l2_normalize(mixed)
        self.assertTrue(torch.isfinite(mn).all())
        self.assertEqual(float(mn[:3].abs().max().item()), 0.0)
        self.assertAlmostEqual(float(mn[3].norm().item()), 1.0, delta=1e-6)

        # spherical_kmeans_pp must never crash on partial or total NaN/Inf warmup batches
        torch.manual_seed(11)
        z_dirty = torch.randn(32, 16)
        z_dirty[0, 0] = float("nan")
        z_dirty[3, 5] = float("inf")
        z_dirty[7] = 0.0
        anchors, cone_mean = spherical_kmeans_pp(z_dirty, num_charts=8, center_cone=True, seed=42)
        self.assertEqual(anchors.shape, (8, 16))
        self.assertTrue(torch.isfinite(anchors).all() and torch.isfinite(cone_mean).all())
        self.assertLess((anchors.norm(dim=-1) - 1.0).abs().max().item(), 1e-5)

        z_all_nan = torch.full((16, 8), float("nan"))
        anchors_nan, cone_nan = spherical_kmeans_pp(z_all_nan, num_charts=4, center_cone=True, seed=42)
        self.assertEqual(anchors_nan.shape, (4, 8))
        self.assertTrue(torch.isfinite(anchors_nan).all())
        self.assertLess((anchors_nan.norm(dim=-1) - 1.0).abs().max().item(), 1e-5)
        self.assertEqual(float(cone_nan.abs().max().item()), 0.0)


class TestHierarchicalNonRigidAtlas(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.dim = 16
        self.z0 = _l2(torch.randn(128, self.dim) + 0.5)

    def test_zero_drift_identity_and_edge_inputs(self) -> None:
        atlas = HierarchicalNonRigidAtlas(dim=self.dim, num_charts=4, device="cpu")
        atlas.fit_anchors(self.z0, seed=42)

        # Empty batch & all-NaN batch should be ignored gracefully
        atlas.update(self.z0[:0], self.z0[:0])
        self.assertEqual(atlas.step, 0)
        nan_batch = torch.full((4, self.dim), float("nan"))
        atlas.update(nan_batch, nan_batch)
        self.assertEqual(atlas.step, 0)

        # Exact eta=0 single-sample (B=1) and batched (B=64) updates preserve identity
        atlas.update(self.z0[:1], self.z0[:1])
        atlas.update(self.z0[:64], self.z0[:64])
        q_probe = self.z0[:16]
        self.assertLess((atlas.map_0_to_t(q_probe) - q_probe).abs().max().item(), 1e-6)
        self.assertLess((atlas.map_t_to_0(q_probe) - q_probe).abs().max().item(), 1e-6)
        self.assertLess((atlas.map_t_to_0_adjoint(q_probe) - q_probe).abs().max().item(), 1e-6)

        # Empty query tensor returns empty (0, dim)
        empty_q = torch.empty((0, self.dim), dtype=torch.float32)
        self.assertEqual(atlas.map_0_to_t(empty_q).shape, (0, self.dim))
        self.assertEqual(atlas.map_t_to_0(empty_q).shape, (0, self.dim))
        self.assertEqual(atlas.map_t_to_0_adjoint(empty_q).shape, (0, self.dim))

        # Mixed valid/NaN query sanitization does not produce NaNs
        dirty_q = q_probe.clone()
        dirty_q[0, 0] = float("nan")
        dirty_q[1, 1] = float("inf")
        self.assertTrue(torch.isfinite(atlas.map_t_to_0_adjoint(dirty_q)).all())

    def test_tight_diagnostics_lipschitz_and_roundtrip(self) -> None:
        atlas = HierarchicalNonRigidAtlas(dim=self.dim, num_charts=4, tau=6.0, device="cpu")
        atlas.fit_anchors(self.z0, seed=42)

        # Small smooth non-isometric + rotation drift so delta_Q < 1
        a = torch.randn(self.dim, self.dim) * 0.08
        r = cayley_retraction(0.5 * (a - a.T))
        stretch = torch.linspace(0.8, 1.25, self.dim)
        zt = _l2((self.z0 * stretch.unsqueeze(0)) @ r.T)
        atlas.update(self.z0, zt)

        diag = atlas.diagnostics()
        self.assertIsNotNone(diag["composed_t02_lipschitz_upper_bound"])
        self.assertIsNotNone(diag["composed_q_adj_lipschitz_upper_bound"])
        self.assertIsNotNone(diag["composed_t20_lipschitz_upper_bound"])

        # Empirical tangent perturbation verification for all 3 composed maps
        u = self.z0[:64]
        h = torch.randn_like(u)
        h = _l2(h - (h * u).sum(dim=-1, keepdim=True) * u)
        eps = 1e-4
        u_eps = _l2(u + eps * h)
        for fn, key in [
            (atlas.map_0_to_t, "composed_t02_lipschitz_upper_bound"),
            (atlas.map_t_to_0_adjoint, "composed_q_adj_lipschitz_upper_bound"),
            (atlas.map_t_to_0, "composed_t20_lipschitz_upper_bound"),
        ]:
            emp_lip = float(((fn(u_eps) - fn(u)) / eps).norm(dim=-1).max().item())
            self.assertLessEqual(emp_lip, diag[key] + 1e-2)

        # Round-trip serialization and state_dict validation
        cfg = atlas.config_dict()
        state = atlas.tensor_state_dict()
        expected_out = atlas.map_t_to_0_adjoint(u)
        c_t0_snap = state["c_t0"].clone()
        atlas.update(self.z0[:8], -self.z0[:8])
        self.assertTrue(torch.equal(state["c_t0"], c_t0_snap))
        restored = HierarchicalNonRigidAtlas.from_config_and_state(cfg, state, device="cpu")
        self.assertLess((expected_out - restored.map_t_to_0_adjoint(u)).abs().max().item(), 1e-7)

        bad_missing = dict(state)
        bad_missing.pop("anchors")
        with self.assertRaises(KeyError):
            atlas.load_tensor_state_dict(bad_missing)

        bad_extra = dict(state)
        bad_extra["extra_key"] = torch.zeros(1)
        with self.assertRaises(KeyError):
            atlas.load_tensor_state_dict(bad_extra)

        bad_shape = dict(state)
        bad_shape["cone_mean"] = torch.zeros(self.dim + 1)
        with self.assertRaises(ValueError):
            atlas.load_tensor_state_dict(bad_shape)

        # Force delta_Q >= 1 (including exact mathematical delta_Q = 1.0) -> diagnostics returns None (never Inf)
        theta_pi3 = torch.pi / 3.0
        rot_pi3 = torch.eye(self.dim)
        rot_pi3[0, 0] = rot_pi3[1, 1] = float(torch.cos(torch.tensor(theta_pi3)).item())
        rot_pi3[0, 1] = -float(torch.sin(torch.tensor(theta_pi3)).item())
        rot_pi3[1, 0] = float(torch.sin(torch.tensor(theta_pi3)).item())
        atlas.w_loc_02t[0] = rot_pi3
        atlas.w_loc_t20[0] = rot_pi3
        diag_boundary = atlas.diagnostics()
        self.assertIsNone(diag_boundary["composed_t02_lipschitz_upper_bound"])
        self.assertIsNone(diag_boundary["composed_q_adj_lipschitz_upper_bound"])
        self.assertIsNone(diag_boundary["composed_t20_lipschitz_upper_bound"])

        atlas.w_loc_02t[0] = -torch.eye(self.dim)
        atlas.w_loc_t20[0] = -torch.eye(self.dim)
        diag_inf = atlas.diagnostics()
        self.assertIsNone(diag_inf["composed_t02_lipschitz_upper_bound"])
        self.assertIsNone(diag_inf["composed_q_adj_lipschitz_upper_bound"])
        self.assertIsNone(diag_inf["composed_t20_lipschitz_upper_bound"])

        bad_cone = dict(state)
        bad_cone["cone_mean"] = torch.zeros(self.dim)
        bad_cone["cone_mean"][0] = 1.0
        with self.assertRaises(ValueError):
            atlas.load_tensor_state_dict(bad_cone)

        bad_nan = dict(state)
        bad_nan["c_t0"] = state["c_t0"].clone()
        bad_nan["c_t0"][0, 0] = float("nan")
        with self.assertRaises(ValueError):
            atlas.load_tensor_state_dict(bad_nan)

        # Reject zero global operator, non-orthogonal chart/global factor, non-SPD stretch, and invalid meta scalars
        bad_zero = dict(state)
        bad_zero["w_glob_02t"] = torch.zeros_like(state["w_glob_02t"])
        with self.assertRaises(ValueError):
            atlas.load_tensor_state_dict(bad_zero)

        bad_orth = dict(state)
        bad_orth["u_glob_02t"] = state["u_glob_02t"] * 2.0
        with self.assertRaises(ValueError):
            atlas.load_tensor_state_dict(bad_orth)

        bad_loc = dict(state)
        bad_loc["w_loc_02t"] = state["w_loc_02t"].clone()
        bad_loc["w_loc_02t"][0] = bad_loc["w_loc_02t"][0] * 1.5
        with self.assertRaises(ValueError):
            atlas.load_tensor_state_dict(bad_loc)

        bad_spd = dict(state)
        bad_spd["p_glob_02t"] = -torch.eye(self.dim)
        with self.assertRaises(ValueError):
            atlas.load_tensor_state_dict(bad_spd)

        with self.assertRaises(ValueError):
            atlas.load_tensor_state_dict(state, meta={"_cond_02t": float("nan")})
        with self.assertRaises(ValueError):
            atlas.load_tensor_state_dict(state, meta={"_cond_t20": 0.5})
        with self.assertRaises(ValueError):
            atlas.load_tensor_state_dict(state, meta={"step": -1})

        # local_lipschitz_upper_bound == 1 + local_displacement_lipschitz_upper_bound,
        # and local_affine=True disables orthogonal-only composed spherical Lipschitz bounds
        self.assertAlmostEqual(
            diag["local_lipschitz_upper_bound"],
            1.0 + diag["local_displacement_lipschitz_upper_bound"],
            places=6,
        )
        atlas_aff = HierarchicalNonRigidAtlas(dim=self.dim, num_charts=4, local_ridge=0.0, local_affine=True, device="cpu")
        atlas_aff.fit_anchors(self.z0, seed=42)
        atlas_aff.update(self.z0[:1], self.z0[:1])
        self.assertLess((atlas_aff.map_0_to_t(u) - u).abs().max().item(), 1e-6)
        atlas_aff.update(self.z0[:1], zt[:1])
        diag_aff = atlas_aff.diagnostics()
        self.assertIsNone(diag_aff["composed_t02_lipschitz_upper_bound"])
        self.assertIsNone(diag_aff["composed_q_adj_lipschitz_upper_bound"])
        self.assertIsNone(diag_aff["composed_t20_lipschitz_upper_bound"])

    def test_high_dim_small_vector_drift_does_not_false_short_circuit(self) -> None:
        # At d=512, a 5e-5 vector drift (500x above 1e-7) dilutes covariance entries to <1e-7,
        # so zero-drift short-circuit must check sample vector L2 norm rather than matrix L_inf.
        torch.manual_seed(99)
        d512 = 512
        z0_hd = _l2_normalize(torch.randn(64, d512))
        omega = torch.zeros(d512, d512)
        omega[0, 1] = 5e-5
        omega[1, 0] = -5e-5
        r_small = cayley_retraction(omega)
        zt_hd = _l2_normalize(z0_hd @ r_small.T)
        # Ensure at least one vector moved by ~5e-5 (> 1e-7)
        z0_hd[0] = 0.0
        z0_hd[0, 0] = 1.0
        zt_hd[0] = z0_hd[0] @ r_small.T

        atlas_hd = HierarchicalNonRigidAtlas(dim=d512, num_charts=4, device="cpu")
        atlas_hd.fit_anchors(z0_hd, seed=42)
        atlas_hd.update(z0_hd, zt_hd)
        self.assertFalse(atlas_hd._all_zero_drift)
        self.assertGreater((atlas_hd.w_glob_02t - torch.eye(d512)).abs().max().item(), 1e-7)

    def test_cpu_d512_b1_streaming_and_dirty_query_contracts(self) -> None:
        # Pure-CPU d=512 rank-1 collapse & B=1 15-step streaming updates must never trigger LAPACK sgesdd crash
        torch.manual_seed(0)
        d512 = 512
        atlas = HierarchicalNonRigidAtlas(dim=d512, num_charts=8, device="cpu")
        g0 = _l2_normalize(torch.randn(32, d512))
        atlas.fit_anchors(g0, seed=42)

        v_rank1 = g0[:1].expand(64, d512).clone()
        w_rank1 = g0[1:2].expand(64, d512).clone()
        atlas.update(v_rank1, w_rank1)
        self.assertTrue(torch.isfinite(atlas.w_glob_02t).all())

        atlas_b1 = HierarchicalNonRigidAtlas(dim=d512, num_charts=8, device="cpu")
        atlas_b1.fit_anchors(g0, seed=42)
        for _ in range(15):
            z0_s = _l2_normalize(torch.randn(1, d512))
            zt_s = _l2_normalize(z0_s + 0.05 * torch.randn(1, d512))
            atlas_b1.update(z0_s, zt_s)
        self.assertEqual(atlas_b1.step, 15)
        self.assertTrue(torch.isfinite(atlas_b1.map_t_to_0_adjoint(g0[:4])).all())

        # All-zero batch must be ignored without incrementing step or diluting EMA moments
        c_snap = atlas_b1.c_t0.clone()
        atlas_b1.update(torch.zeros(8, d512), torch.zeros(8, d512))
        self.assertEqual(atlas_b1.step, 15)
        self.assertTrue(torch.equal(atlas_b1.c_t0, c_snap))

        # Partially non-finite query row must be masked to an exact zero row rather than a fabricated direction
        q_partial = g0[:2].clone()
        q_partial[0, 3] = float("nan")
        out_partial = atlas_b1.map_t_to_0_adjoint(q_partial)
        self.assertEqual(float(out_partial[0].abs().max().item()), 0.0)
        self.assertAlmostEqual(float(out_partial[1].norm().item()), 1.0, delta=1e-5)

    def test_baseline_transports_smoke(self) -> None:
        d = self.dim
        z0 = self.z0
        a = torch.randn(d, d) * 0.1
        r = cayley_retraction(0.5 * (a - a.T))
        zt = _l2(z0 @ r.T)
        empty = z0[:0]

        for obj in [
            GlobalOneHopPolar(d, device="cpu"),
            GlobalAffineAligner(d, device="cpu"),
            DriftAdapterMLP(d, hidden_dim=32, device="cpu"),
            QDCGaussianOT(d, device="cpu"),
            OrthoResidualAdapter(d, device="cpu"),
        ]:
            obj.update(empty, empty)
            obj.update(z0[:32], zt[:32])
            step_after = getattr(obj, "step", None)
            obj.update(empty, empty)
            if step_after is not None:
                self.assertEqual(obj.step, step_after)
            self.assertEqual(obj.map_t_to_0(zt[:8]).shape, (8, d))
            self.assertEqual(obj.map_0_to_t(z0[:8]).shape, (8, d))

        chained = ChainedPolarAligner(d, device="cpu")
        chained.update_step(empty, empty)
        self.assertEqual(chained.step, 0)
        chained.update_step(z0[:32], zt[:32])
        self.assertEqual(chained.step, 1)
        self.assertEqual(chained.map_t_to_0(zt[:8]).shape, (8, d))
        self.assertEqual(chained.map_0_to_t(z0[:8]).shape, (8, d))

        for atlas_cls in (NaivePiecewisePolar, HierarchicalAtlasTransport):
            inst = atlas_cls(d, num_charts=4, device="cpu")
            inst.fit_anchors(z0, seed=42)
            inst.update(empty, empty)
            self.assertEqual(inst.step, 0)
            inst.update(z0[:32], zt[:32])
            self.assertEqual(inst.step, 1)
            self.assertEqual(inst.map_t_to_0(empty).shape, (0, d))
            self.assertEqual(inst.map_0_to_t(empty).shape, (0, d))
            self.assertEqual(inst.map_t_to_0(zt[:8]).shape, (8, d))
            self.assertEqual(inst.map_0_to_t(z0[:8]).shape, (8, d))

    def test_extreme_dense_polar_and_hyperparameter_domain_guards(self) -> None:
        # Dense 2e38 Hadamard_16 has finite entries (< 3.4e38) but singular values 8e38 (> FP32_MAX);
        # full_polar_conditioned must homogeneously pre-scale rather than overflowing SVD to inf/inf=NaN.
        h2 = torch.tensor([[1.0, 1.0], [1.0, -1.0]])
        h16 = torch.kron(torch.kron(h2, h2), torch.kron(h2, h2))
        w_huge = (2.0e38 * h16).to(torch.float32)
        self.assertTrue(torch.isfinite(w_huge).all())
        w_c, u_c, p_c, cond_c = full_polar_conditioned(w_huge, gamma=0.65, kappa_max=3.0)
        self.assertTrue(torch.isfinite(w_c).all() and torch.isfinite(u_c).all() and torch.isfinite(p_c).all())
        self.assertLess((u_c.T @ u_c - torch.eye(16)).norm("fro").item(), 1e-5)
        self.assertAlmostEqual(cond_c, 1.0, delta=1e-4)

        # Subnormal 1e-44 anisotropic matrix must preserve conditioning rather than collapsing at eps=1e-8
        w_sub = torch.diag(torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)) * 1e-44
        _, _, _, cond_sub = full_polar_conditioned(w_sub, gamma=1.0, kappa_max=10.0)
        self.assertAlmostEqual(cond_sub, 4.0, delta=0.15)

        # Out-of-domain or invalid-type hyperparameters must raise explicit ValueError at entry
        for bad_kw in (
            {"tau": -12.0},
            {"beta": 1.0},
            {"beta": -0.1},
            {"beta": False},
            {"gamma": 1000.0},
            {"gamma": -0.5},
            {"kappa_max": 0.5},
            {"kappa_max": True},
            {"global_ridge": 0.0},
            {"global_ridge": 1e-50},
            {"local_ridge": -0.1},
            {"num_charts": 0},
            {"num_charts": True},
            {"num_charts": 2.9},
            {"num_charts": float("inf")},
            {"ns_steps": True},
        ):
            with self.assertRaises(ValueError, msg=f"Failed to reject {bad_kw}"):
                HierarchicalNonRigidAtlas(dim=8, **bad_kw)

    def test_state_dict_polar_factorization_spectral_cap_and_antipodal_fusion(self) -> None:
        atlas = HierarchicalNonRigidAtlas(dim=4, num_charts=2, kappa_max=3.0, kappa_pullback=6.0, device="cpu")
        z0 = _l2_normalize(torch.randn(16, 4))
        atlas.fit_anchors(z0, seed=7)
        base_sd = atlas.tensor_state_dict()

        # Reject inconsistent polar factorization (w_glob_02t != u_glob_02t @ p_glob_02t) or huge 3e38 operator
        bad_prod = dict(base_sd)
        bad_prod["w_glob_02t"] = torch.eye(4) * 2.0
        with self.assertRaises(ValueError):
            atlas.load_tensor_state_dict(bad_prod)

        bad_huge = dict(base_sd)
        bad_huge["w_glob_02t"] = torch.eye(4) * 3.0e38
        bad_huge["p_glob_02t"] = torch.eye(4) * 3.0e38
        with self.assertRaises(ValueError):
            atlas.load_tensor_state_dict(bad_huge)

        # Reject spectral cap bypass (kappa = 10 > kappa_max = 3) even when meta forges _cond_02t = 1.0
        bad_cap = dict(base_sd)
        p_over = torch.diag(torch.tensor([10.0, 1.0, 1.0, 1.0]))
        bad_cap["p_glob_02t"] = p_over
        bad_cap["w_glob_02t"] = base_sd["u_glob_02t"] @ p_over
        with self.assertRaises(ValueError):
            atlas.load_tensor_state_dict(bad_cap, meta={"_cond_02t": 1.0})

        # Near-antipodal delta_Q = 2 chart cancellation (blended norm ~ 1e-12 < 1e-8) must still project to unit norm
        antipodal_sd = dict(base_sd)
        antipodal_sd["cone_mean"] = torch.zeros(4)
        antipodal_sd["anchors"] = torch.tensor([[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]])
        antipodal_sd["w_loc_02t"] = torch.stack([torch.eye(4), torch.diag(torch.tensor([-1.0, -1.0, 1.0, 1.0]))], dim=0)
        atlas.load_tensor_state_dict(antipodal_sd, meta={"step": 1, "_all_zero_drift": False})
        q_near = _l2_normalize(torch.tensor([[0.0, 1.0, 1e-12, 0.0]]))
        mapped = atlas.map_0_to_t(q_near)
        self.assertAlmostEqual(float(mapped.norm().item()), 1.0, delta=1e-5)

        # Exact antipodal zero-sum cancellation (delta_Q = 2 >= sqrt(2)) safely outputs exact zero vector without NaN
        q_exact = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
        mapped_zero = atlas.map_0_to_t(q_exact)
        self.assertTrue(torch.isfinite(mapped_zero).all())
        self.assertEqual(float(mapped_zero.norm().item()), 0.0)

    def test_cuda_subnormal_polar_gram_psd_and_helper_contracts(self) -> None:
        # Both CPU and CUDA (when available) must preserve subnormal 1e-44 anisotropy and 1e12 gamma=2 finiteness
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            w_sub = torch.diag(torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32, device=dev)) * 1e-44
            w_c, u_c, p_c, cond_sub = full_polar_conditioned(w_sub, gamma=1.0, kappa_max=10.0)
            self.assertTrue(torch.isfinite(w_c).all() and torch.isfinite(u_c).all() and torch.isfinite(p_c).all())
            self.assertAlmostEqual(cond_sub, 4.0, delta=0.15)

            w_1e12 = torch.full((32, 32), 1e12, dtype=torch.float32, device=dev)
            w_m, _, _, cond_m = full_polar_conditioned(w_1e12, gamma=2.0, kappa_max=1e5)
            self.assertTrue(torch.isfinite(w_m).all() and math.isfinite(cond_m))

        # Tightened 5e-4 deserialization tolerance rejects 1e-3 tampering and negative-definite Gram injection
        atlas = HierarchicalNonRigidAtlas(dim=4, num_charts=2, kappa_max=3.0, kappa_pullback=6.0, device="cpu")
        atlas.fit_anchors(_l2_normalize(torch.randn(16, 4)), seed=11)
        sd = atlas.tensor_state_dict()

        bad_1e3 = dict(sd)
        bad_1e3["w_glob_02t"] = sd["w_glob_02t"] + 1.5e-3 * torch.eye(4)
        with self.assertRaises(ValueError):
            atlas.load_tensor_state_dict(bad_1e3)

        bad_gram = dict(sd)
        bad_gram["g_00"] = -5.0 * torch.eye(4)
        with self.assertRaises(ValueError):
            atlas.load_tensor_state_dict(bad_gram)

        # Standalone helper functions and map_* chunk_size must also reject booleans / invalid domains
        m4 = torch.eye(4)
        with self.assertRaises(ValueError):
            full_polar_conditioned(m4, gamma=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            full_polar_conditioned(m4, kappa_max=1e12)
        with self.assertRaises(ValueError):
            newton_schulz_polar(m4, steps=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            newton_schulz_polar(m4, ridge=float("nan"))
        with self.assertRaises(ValueError):
            spherical_kmeans_pp(torch.randn(8, 4), num_charts=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            atlas.map_0_to_t(torch.randn(4, 4), chunk_size=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            atlas.map_t_to_0_adjoint(torch.randn(4, 4), chunk_size=0)


if __name__ == "__main__":
    unittest.main()
