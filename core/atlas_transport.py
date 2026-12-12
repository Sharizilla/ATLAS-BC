"""Streaming representation drift alignment and adjoint transport operators on the unit hypersphere.

Implements:
- HierarchicalNonRigidAtlas: Main ATLAS-BC operator combining a spectrally conditioned
  full-polar global anchor with a Bayesian-regularized smooth local polar atlas, supporting
  forward (0->t), canonical pullback (t->0), and metric-preserving adjoint transport.
- HierarchicalAtlasTransport & NaivePiecewisePolar: Rigid smooth/hard-routed atlas ablations.
- GlobalOneHopPolar & GlobalAffineAligner: Single-operator global rigid/affine baselines.
- DriftAdapterMLP, ChainedPolarAligner, QDCGaussianOT, OrthoResidualAdapter: Online
  streaming compatibility competitors.

All linear-algebraic statistics and polar iterations run strictly in fp32.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, Literal, Optional, Tuple

import scipy.linalg
import torch
import torch.nn.functional as F

from .paths import get_default_transport_config

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=FutureWarning, message=".*torch\\.jit\\.script.*")

    @torch.jit.script
    def _l2_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """Scale-safe fused unit L2 normalization along the last dimension.

        Masks any row containing non-finite values to zero and pre-scales extreme
        magnitudes (amax > 1e15 or 0 < amax < 1e-4) in the input floating precision
        before casting to FP32, so finite vectors across FP32 subnormals/maxima and
        FP64 [1e-300, 1e300] normalize cleanly to unit norm without overflow or
        multiple eager CUDA kernel launches, while preserving standard unit vectors.
        """
        x_work = x if x.is_floating_point() else x.float()
        finite = torch.isfinite(x_work).all(dim=-1, keepdim=True)
        xc = torch.where(finite, x_work, torch.zeros_like(x_work))
        amax = xc.abs().amax(dim=-1, keepdim=True)
        extreme = (amax > 1e15) | ((amax > 0.0) & (amax < 1e-4))
        safe_scale = torch.where(extreme, amax, torch.ones_like(amax))
        xf = (xc / safe_scale).float()
        return F.normalize(xf, p=2.0, dim=-1, eps=eps)

    @torch.jit.script
    def _fused_pullback_chunk(
        u_chunk: torch.Tensor,
        w_glob_t20: torch.Tensor,
        w_loc_t20: torch.Tensor,
        anchors: torch.Tensor,
        cone_mean: torch.Tensor,
        tau: float,
        center_cone: bool,
    ) -> torch.Tensor:
        u_canon = _l2_normalize(u_chunk @ w_glob_t20.T)
        uc = _l2_normalize(u_canon - cone_mean.unsqueeze(0)) if center_cone else u_canon
        w = F.softmax(tau * (uc @ anchors.T), dim=-1)
        loc = torch.matmul(u_canon.unsqueeze(0), w_loc_t20.transpose(-1, -2))
        blended = (w.T.unsqueeze(-1) * loc).sum(dim=0)
        return _l2_normalize(blended)

    @torch.jit.script
    def _fused_forward_chunk(
        u_chunk: torch.Tensor,
        w_glob_02t: torch.Tensor,
        w_loc_02t: torch.Tensor,
        anchors: torch.Tensor,
        cone_mean: torch.Tensor,
        tau: float,
        center_cone: bool,
    ) -> torch.Tensor:
        uc = _l2_normalize(u_chunk - cone_mean.unsqueeze(0)) if center_cone else u_chunk
        w = F.softmax(tau * (uc @ anchors.T), dim=-1)
        u_cur = _l2_normalize(u_chunk @ w_glob_02t.T)
        loc = torch.matmul(u_cur.unsqueeze(0), w_loc_02t.transpose(-1, -2))
        blended = (w.T.unsqueeze(-1) * loc).sum(dim=0)
        return _l2_normalize(blended)

    @torch.jit.script
    def _fused_adjoint_chunk(
        u_chunk: torch.Tensor,
        w_glob_t20: torch.Tensor,
        w_glob_02t: torch.Tensor,
        w_loc_02t: torch.Tensor,
        anchors: torch.Tensor,
        cone_mean: torch.Tensor,
        tau: float,
        center_cone: bool,
    ) -> torch.Tensor:
        u_canon = _l2_normalize(u_chunk @ w_glob_t20.T)
        uc = _l2_normalize(u_canon - cone_mean.unsqueeze(0)) if center_cone else u_canon
        w = F.softmax(tau * (uc @ anchors.T), dim=-1)
        loc_adj = torch.matmul(u_chunk.unsqueeze(0), w_loc_02t)
        blended = (w.T.unsqueeze(-1) * loc_adj).sum(dim=0)
        return _l2_normalize(blended @ w_glob_02t)


def _safe_svd_fp32(mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP32 SVD with automatic FP64 / QR (`gesvd`) fallback for repeated or extreme singular values.

    CPU LAPACK divide-and-conquer `sgesdd` can fail secular deflation (and print C-level
    oneMKL `SLASCL` diagnostics) on d>=256 rank-1 updates with repeated singular values 1.0,
    or return non-finite outputs near FP32 overflow; running FP64 directly on high-dim CPU
    tensors and escalating GPU failures through FP64 / QR `gesvd` ensures clean convergence.
    """
    mf = mat.float()
    try:
        if not mf.is_cuda and mf.shape[-1] >= 256:
            u64, s64, vh64 = torch.linalg.svd(mf.double(), full_matrices=False)
            if not (torch.isfinite(u64).all() and torch.isfinite(s64).all() and torch.isfinite(vh64).all()):
                raise RuntimeError("Non-finite CPU FP64 SVD output; escalating to QR gesvd.")
            return u64.float(), s64.float(), vh64.float()
        u32, s32, vh32 = torch.linalg.svd(mf, full_matrices=False)
        if not (torch.isfinite(u32).all() and torch.isfinite(s32).all() and torch.isfinite(vh32).all()):
            raise RuntimeError("Non-finite FP32 SVD output; escalating to FP64 SVD.")
        return u32, s32, vh32
    except RuntimeError:
        try:
            u64, s64, vh64 = torch.linalg.svd(mf.double(), full_matrices=False)
            if torch.isfinite(u64).all() and torch.isfinite(s64).all() and torch.isfinite(vh64).all():
                return u64.float(), s64.float(), vh64.float()
        except RuntimeError:
            pass
        if mf.is_cuda:
            try:
                u64, s64, vh64 = torch.linalg.svd(mf.double(), driver="gesvd", full_matrices=False)
                if torch.isfinite(u64).all() and torch.isfinite(s64).all() and torch.isfinite(vh64).all():
                    return u64.float(), s64.float(), vh64.float()
            except Exception:
                pass
        was_2d = mf.ndim == 2
        m_batch = mf.unsqueeze(0) if was_2d else mf
        d = m_batch.shape[-1]
        u_list, s_list, vh_list = [], [], []
        for idx in range(m_batch.shape[0]):
            arr = m_batch[idx].detach().cpu().double().numpy()
            try:
                u_np, s_np, vh_np = scipy.linalg.svd(arr, full_matrices=False, lapack_driver="gesvd")
                u_t = torch.from_numpy(u_np).to(device=mf.device, dtype=torch.float32)
                s_t = torch.from_numpy(s_np).to(device=mf.device, dtype=torch.float32)
                vh_t = torch.from_numpy(vh_np).to(device=mf.device, dtype=torch.float32)
                if not (torch.isfinite(u_t).all() and torch.isfinite(s_t).all() and torch.isfinite(vh_t).all()):
                    raise RuntimeError("Non-finite gesvd output")
                u_list.append(u_t)
                s_list.append(s_t)
                vh_list.append(vh_t)
            except Exception:
                eye = torch.eye(d, device=mf.device, dtype=torch.float32)
                u_list.append(eye)
                s_list.append(torch.ones(d, device=mf.device, dtype=torch.float32))
                vh_list.append(eye)
        u_out = torch.stack(u_list, dim=0)
        s_out = torch.stack(s_list, dim=0)
        vh_out = torch.stack(vh_list, dim=0)
        if was_2d:
            return u_out.squeeze(0), s_out.squeeze(0), vh_out.squeeze(0)
        return u_out, s_out, vh_out


def _filter_valid_unit_pairs(
    z0: torch.Tensor,
    zt: torch.Tensor,
    device: torch.device,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Filter empty, non-finite, or zero-norm pairs before streaming moment updates."""
    if z0.shape[0] == 0 or zt.shape[0] == 0 or z0.shape[0] != zt.shape[0]:
        return None
    z0_d = z0.to(device=device)
    zt_d = zt.to(device=device)
    valid = (
        torch.isfinite(z0_d).all(dim=-1)
        & torch.isfinite(zt_d).all(dim=-1)
        & (z0_d.abs().amax(dim=-1) > 0.0)
        & (zt_d.abs().amax(dim=-1) > 0.0)
    )
    if not bool(valid.any().item()):
        return None
    if not bool(valid.all().item()):
        z0_d = z0_d[valid]
        zt_d = zt_d[valid]
    return _l2_normalize(z0_d), _l2_normalize(zt_d)


def _batched_spectral_norm(x: torch.Tensor, iters: int = 5, eps: float = 1e-8) -> torch.Tensor:
    """Heuristic batched spectral-norm initializer via scale-safe fused 5-probe power iteration.

    Pre-scales each matrix by its entrywise max-abs so norm("fro") and bmm never
    overflow near FP32 limits, runs 5 deterministic probes simultaneously in [b, d, 5],
    lower-bounds by exact row/col/Frobenius norms, and applies a 1.02 safety margin
    (paired with a post-iteration Cholesky + Frobenius orthogonality SVD fallback in
    `newton_schulz_polar` so rare orthogonal-subspace probe blindspots remain exact).
    """
    b, d, _ = x.shape
    raw_max = x.abs().amax(dim=(-2, -1))
    safe_max = torch.where(raw_max > 0.0, raw_max, torch.ones_like(raw_max))
    xs = x / safe_max[:, None, None]

    idx = torch.arange(1, d + 1, device=x.device, dtype=torch.float32)

    p0 = torch.sin(idx * 1.61803398875) + 0.5 * torch.cos(idx * 0.70710678118)
    p0 = p0 / p0.norm().clamp_min(eps)

    p1_raw = torch.cos(idx * 2.2360679775) - 0.5 * torch.sin(idx * 1.41421356237)
    p1_raw = p1_raw - (p1_raw * p0).sum() * p0
    p1 = p1_raw / p1_raw.norm().clamp_min(eps)

    p0_b = p0.view(1, d).expand(b, d)
    p1_b = p1.view(1, d).expand(b, d)

    row_norms = xs.norm(dim=-1)  # [b, d]
    col_norms = xs.norm(dim=-2)  # [b, d]
    row_idx = row_norms.argmax(dim=-1).view(b, 1, 1).expand(b, 1, d)
    col_idx = col_norms.argmax(dim=-1).view(b, 1, 1).expand(b, d, 1)
    p2_b = torch.gather(xs, 1, row_idx).squeeze(1)
    p2_b = p2_b / p2_b.norm(dim=-1, keepdim=True).clamp_min(eps)
    p3_b = torch.gather(xs, 2, col_idx).squeeze(-1)
    p3_b = p3_b / p3_b.norm(dim=-1, keepdim=True).clamp_min(eps)

    p4_b = torch.sin(row_norms * 19.1 + idx.view(1, d) * 3.14159265) + torch.cos(col_norms * 13.7)
    p4_b = p4_b / p4_b.norm(dim=-1, keepdim=True).clamp_min(eps)

    v = torch.stack([p0_b, p1_b, p2_b, p3_b, p4_b], dim=-1)  # [b, d, 5]
    xst = xs.transpose(-1, -2)
    for _ in range(iters):
        u = torch.bmm(xs, v)
        u = u / u.norm(dim=1, keepdim=True).clamp_min(eps)
        v = torch.bmm(xst, u)
        v = v / v.norm(dim=1, keepdim=True).clamp_min(eps)

    sv_probes = torch.bmm(xs, v).norm(dim=1).amax(dim=-1)  # [b]
    lb_row = row_norms.amax(dim=-1)
    lb_col = col_norms.amax(dim=-1)
    lb_fro = xs.norm("fro", dim=(-2, -1)) / math.sqrt(float(d))
    sv_xs = torch.maximum(sv_probes, torch.maximum(torch.maximum(lb_row, lb_col), lb_fro))
    return torch.where(raw_max > 0.0, sv_xs * 1.02 * raw_max, torch.zeros_like(raw_max))


def _check_int(name: str, val: Any, low: int = 1) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < low:
        raise ValueError(f"{name} must be an integer >= {low}, got {val!r}")
    return val


def _check_float(
    name: str,
    val: Any,
    low: Optional[float] = None,
    high: Optional[float] = None,
    strict_low: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a real number, got {val!r}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if low is not None and (fv <= low if strict_low else fv < low):
        op = ">" if strict_low else ">="
        raise ValueError(f"{name} must be {op} {low}, got {fv}")
    if high is not None and fv > high:
        raise ValueError(f"{name} must be <= {high}, got {fv}")
    return fv


def newton_schulz_polar(
    mat: torch.Tensor,
    steps: int = 20,
    ridge: float = 0.0,
    rel_ridge: float = 0.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute orthogonal polar factor Polar(M + (ridge + rel_ridge * ||M||_2) * I).

    Supports both 2D [d, d] and batched 3D [M, d, d] tensors in fp32.
    Uses scale-normalized relative/absolute ridges (immune to FP32 overflow up to 1e38)
    and masks non-finite slices before running orthogonality + Cholesky PSD verification
    with exact batched-SVD fallback.
    """
    steps = _check_int("steps", steps, 1)
    ridge_val = _check_float("ridge", ridge, low=0.0)
    rel_ridge = _check_float("rel_ridge", rel_ridge, low=0.0)
    eps = _check_float("eps", eps, low=0.0, strict_low=True)
    was_2d = mat.ndim == 2
    x_in = mat.unsqueeze(0) if was_2d else mat
    b, d, d2 = x_in.shape
    if d != d2:
        raise ValueError(f"newton_schulz_polar requires square matrices, got {tuple(x_in.shape)}")
    if x_in.dtype == torch.float64:
        fin64 = torch.isfinite(x_in).all(dim=(-2, -1))
        eye64 = torch.eye(d, device=x_in.device, dtype=torch.float64).unsqueeze(0)
        xc64 = torch.where(fin64[:, None, None], x_in, eye64.expand_as(x_in))
        amax64 = xc64.abs().amax(dim=(-2, -1))
        ext64 = (amax64 > 1e30) | ((amax64 > 0.0) & (amax64 < 1e-30) & (ridge_val <= 0.0))
        sc64 = torch.where(ext64, amax64.clamp_min(1e-300), torch.ones_like(amax64))
        x_scaled = (xc64 / sc64[:, None, None]).float()
        nan32 = torch.full_like(x_scaled, float("nan"))
        x = torch.where(fin64[:, None, None], x_scaled, nan32)
    else:
        x = x_in.float()

    eye = torch.eye(d, device=x.device, dtype=torch.float32).unsqueeze(0)
    finite_in = torch.isfinite(x).all(dim=(-2, -1))
    x_clean = torch.where(finite_in[:, None, None], x, eye.expand_as(x))

    # Scale-normalize before adding ridge/rel_ridge using the true matrix magnitude
    # so both extreme large inputs (e.g. 1e38*I) and valid tiny inputs (e.g. 1e-38*R)
    # remain properly scaled without false zero collapse or FP32 overflow.
    raw_amax = x_clean.abs().amax(dim=(-2, -1))
    true_zero = (~finite_in) | ((raw_amax == 0.0) & (ridge_val <= 0.0))
    scale_raw = torch.maximum(raw_amax, torch.full_like(raw_amax, max(ridge_val, 0.0)))
    scale = torch.where(scale_raw > 0.0, scale_raw, torch.ones_like(scale_raw))
    xs = x_clean / scale[:, None, None]
    if rel_ridge > 0.0:
        base_spec_s = _batched_spectral_norm(xs, iters=5, eps=eps)
        xs = xs + (rel_ridge * base_spec_s)[:, None, None] * eye
    if ridge_val > 0.0:
        xs = xs + (ridge_val / scale)[:, None, None] * eye

    norms = _batched_spectral_norm(xs, iters=6, eps=eps)
    safe_norms = torch.where(norms > 0.0, norms, torch.ones_like(norms))
    y = xs / safe_norms[:, None, None]

    zero_mask = true_zero | (~torch.isfinite(norms)) | (norms <= 0.0)
    if zero_mask.any():
        y = torch.where(zero_mask[:, None, None], eye.expand_as(y), y)

    for _ in range(steps):
        yty = torch.bmm(y.transpose(-1, -2), y)
        y = 0.5 * torch.bmm(y, 3.0 * eye - yty)

    # Joint orthogonality and positive-semidefiniteness guard: triggers SVD fallback on
    # non-convergence or indefinite Y^T X_s caused by sign-flip reflections.
    orth_err = (torch.bmm(y.transpose(-1, -2), y) - eye).norm("fro", dim=(-2, -1))
    s_prod = torch.bmm(y.transpose(-1, -2), xs)
    s_sym = 0.5 * (s_prod + s_prod.transpose(-1, -2))
    _, chol_info = torch.linalg.cholesky_ex(s_sym + 1e-4 * eye)
    bad = (~zero_mask) & ((~torch.isfinite(orth_err)) | (orth_err > 1e-5) | (chol_info != 0))
    if bad.any():
        u_s, _, vh_s = _safe_svd_fp32(xs[bad])
        y_svd = torch.bmm(u_s, vh_s)
        eye_b = eye.expand_as(y_svd)
        for _ in range(2):
            y_svd = 0.5 * torch.bmm(y_svd, 3.0 * eye_b - torch.bmm(y_svd.transpose(-1, -2), y_svd))
        y = y.clone()
        y[bad] = y_svd

    if (~finite_in).any():
        y = torch.where(finite_in[:, None, None], y, eye.expand_as(y))

    return y.squeeze(0) if was_2d else y


def cayley_retraction(omega: torch.Tensor) -> torch.Tensor:
    """Map skew-symmetric generator(s) Omega (Omega^T = -Omega) strictly into SO(d).

    Q = (I + 0.5 Omega)(I - 0.5 Omega)^{-1}, supporting [d, d] or [M, d, d].
    """
    was_2d = omega.ndim == 2
    w = omega.float().unsqueeze(0) if was_2d else omega.float()
    w = 0.5 * (w - w.transpose(-1, -2))
    d = w.shape[-1]
    eye = torch.eye(d, device=w.device, dtype=torch.float32).unsqueeze(0)
    lhs = eye - 0.5 * w
    rhs = eye + 0.5 * w
    q = torch.linalg.solve(lhs, rhs)
    return q.squeeze(0) if was_2d else q


def spherical_kmeans_pp(
    z0: torch.Tensor,
    num_charts: int,
    iters: int = 25,
    center_cone: bool = True,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Initialize M unit chart anchors in frozen space phi_0.

    When `center_cone=True`, centers embeddings around the empirical mean direction
    before k-means++ assignment so narrow multimodal cones (CLIP/SigLIP2) split
    evenly across semantic sub-directions rather than collapsing into 1 chart.
    Returns (anchors [M, d], cone_mean [d]).
    """
    num_charts = _check_int("num_charts", num_charts, 1)
    iters = _check_int("iters", iters, 0)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    zf = z0.float()
    n_raw, d = zf.shape
    if num_charts > n_raw:
        raise ValueError(f"num_charts={num_charts} invalid for n={n_raw}")

    gen = torch.Generator(device=zf.device)
    gen.manual_seed(seed)

    valid_rows = torch.isfinite(zf).all(dim=-1) & (zf.abs().amax(dim=-1) > 0.0)
    if not valid_rows.any():
        anchors = _l2_normalize(torch.randn(num_charts, d, generator=gen, device=zf.device, dtype=torch.float32))
        cone_mean = torch.zeros(d, device=zf.device, dtype=torch.float32)
        return anchors, cone_mean
    if not valid_rows.all():
        zf = zf[valid_rows]

    x = _l2_normalize(zf)
    n = x.shape[0]

    cone_mean = x.mean(dim=0) if center_cone else torch.zeros(d, device=x.device, dtype=torch.float32)
    if center_cone:
        cn = cone_mean.norm()
        if cn > 0.99:
            cone_mean = cone_mean * (0.99 / cn)
    xc = _l2_normalize(x - cone_mean.unsqueeze(0)) if center_cone else x

    # k-means++ seeding on centered unit sphere
    first_idx = int(torch.randint(0, n, (1,), generator=gen, device=x.device).item())
    centers = [xc[first_idx]]
    min_dist = (1.0 - (xc @ centers[0]).clamp(-1.0, 1.0)).clamp_min(0.0)

    for _ in range(1, num_charts):
        probs = torch.nan_to_num(min_dist.square(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        total = float(probs.sum().item())
        if (not math.isfinite(total)) or total <= 1e-12:
            idx = int(torch.randint(0, n, (1,), generator=gen, device=x.device).item())
        else:
            idx = int(torch.multinomial(probs / total, 1, generator=gen).item())
        c_new = xc[idx]
        centers.append(c_new)
        dist_new = (1.0 - (xc @ c_new).clamp(-1.0, 1.0)).clamp_min(0.0)
        min_dist = torch.minimum(min_dist, dist_new)

    anchors = torch.stack(centers, dim=0)

    for _ in range(iters):
        sims = xc @ anchors.T
        assign = sims.argmax(dim=-1)
        new_anchors = anchors.clone()
        for m in range(num_charts):
            mask = assign == m
            if mask.any():
                c_vec = xc[mask].mean(dim=0, keepdim=True)
                if float(c_vec.norm().item()) > 1e-12:
                    new_anchors[m] = _l2_normalize(c_vec).squeeze(0)
        shift = (new_anchors - anchors).norm(dim=-1).max().item()
        anchors = new_anchors
        if shift < 1e-5:
            break

    # Ensure every anchor strictly satisfies the unit-sphere invariant (even on all-zero warmup inputs)
    a_norms = anchors.norm(dim=-1)
    bad_anchors = (~torch.isfinite(a_norms)) | (a_norms < 1e-6)
    if bad_anchors.any():
        rand_unit = _l2_normalize(torch.randn(num_charts, d, generator=gen, device=x.device, dtype=torch.float32))
        anchors = torch.where(bad_anchors[:, None], rand_unit, anchors)
    anchors = _l2_normalize(anchors)

    return anchors, cone_mean


class GlobalOneHopPolar:
    """M=1 global rigid one-hop polar alignment baseline."""

    def __init__(
        self,
        dim: int,
        beta: Optional[float] = None,
        ns_steps: Optional[int] = None,
        rel_ridge: Optional[float] = None,
        device: str = "cpu",
    ):
        cfg = get_default_transport_config()
        self.dim = dim
        self.beta = float(cfg["beta"] if beta is None else beta)
        self.ns_steps = int(cfg["ns_steps"] if ns_steps is None else ns_steps)
        self.rel_ridge = float(cfg["rel_ridge"] if rel_ridge is None else rel_ridge)
        self.device = torch.device(device)
        self.step = 0
        self.c_ema = torch.zeros(dim, dim, device=self.device, dtype=torch.float32)
        self.r_glob = torch.eye(dim, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def update(self, z0: torch.Tensor, zt: torch.Tensor) -> None:
        pairs = _filter_valid_unit_pairs(z0, zt, self.device)
        if pairs is None:
            return
        u0, ut = pairs
        b = u0.shape[0]
        cov = (ut.T @ u0) / b
        self.step += 1
        self.c_ema.mul_(self.beta).add_(cov, alpha=1.0 - self.beta)
        c_hat = self.c_ema / (1.0 - self.beta**self.step)
        # Relative spectral ridge guarantees strict SPD & exact <1e-6 identity at eta=0 for any batch rank
        self.r_glob = newton_schulz_polar(c_hat, steps=self.ns_steps, rel_ridge=self.rel_ridge)

    @torch.no_grad()
    def map_0_to_t(self, z0: torch.Tensor) -> torch.Tensor:
        u0 = _l2_normalize(z0.to(self.device))
        return _l2_normalize(u0 @ self.r_glob.T)

    @torch.no_grad()
    def map_t_to_0(self, zt: torch.Tensor) -> torch.Tensor:
        ut = _l2_normalize(zt.to(self.device))
        return _l2_normalize(ut @ self.r_glob)

    @torch.no_grad()
    def orthogonality_error(self) -> float:
        eye = torch.eye(self.dim, device=self.device, dtype=torch.float32)
        return float((self.r_glob.T @ self.r_glob - eye).norm("fro").item())


class GlobalAffineAligner:
    """Global ridge-regularized linear/affine aligner diagnostic baseline.

    Distinguishes whether residual drift beyond GlobalOneHopPolar is due to
    global non-orthogonal stretch (fixed here) vs genuine local nonlinear
    manifold folding (which requires multi-chart atlas transport).
    """

    def __init__(self, dim: int, beta: Optional[float] = None, ridge: float = 1e-2, device: str = "cpu"):
        cfg = get_default_transport_config()
        self.dim = dim
        self.beta = float(cfg["beta"] if beta is None else beta)
        self.ridge = ridge
        self.device = torch.device(device)
        self.step = 0
        self.c_t0 = torch.zeros(dim, dim, device=self.device, dtype=torch.float32)
        self.g_00 = torch.zeros(dim, dim, device=self.device, dtype=torch.float32)
        self.g_tt = torch.zeros(dim, dim, device=self.device, dtype=torch.float32)
        self.w_02t = torch.eye(dim, device=self.device, dtype=torch.float32)
        self.w_t20 = torch.eye(dim, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def update(self, z0: torch.Tensor, zt: torch.Tensor) -> None:
        pairs = _filter_valid_unit_pairs(z0, zt, self.device)
        if pairs is None:
            return
        u0, ut = pairs
        b = u0.shape[0]
        self.step += 1
        self.c_t0.mul_(self.beta).add_((ut.T @ u0) / b, alpha=1.0 - self.beta)
        self.g_00.mul_(self.beta).add_((u0.T @ u0) / b, alpha=1.0 - self.beta)
        self.g_tt.mul_(self.beta).add_((ut.T @ ut) / b, alpha=1.0 - self.beta)

        bc = 1.0 - self.beta**self.step
        c_hat = self.c_t0 / bc
        g0_hat = self.g_00 / bc
        gt_hat = self.g_tt / bc
        eye = torch.eye(self.dim, device=self.device, dtype=torch.float32)
        reg = max(self.ridge / self.dim, 1e-8)

        # Residual form: I + ((G + reg I)^{-1} (C - G))^T returns exact I_d at eta=0 (when C == G)
        self.w_02t = eye + torch.linalg.solve(g0_hat + reg * eye, c_hat.T - g0_hat).T
        self.w_t20 = eye + torch.linalg.solve(gt_hat + reg * eye, c_hat - gt_hat).T

    @torch.no_grad()
    def map_0_to_t(self, z0: torch.Tensor) -> torch.Tensor:
        u0 = _l2_normalize(z0.to(self.device))
        return _l2_normalize(u0 @ self.w_02t.T)

    @torch.no_grad()
    def map_t_to_0(self, zt: torch.Tensor) -> torch.Tensor:
        ut = _l2_normalize(zt.to(self.device))
        return _l2_normalize(ut @ self.w_t20.T)

    @torch.no_grad()
    def map_t_to_0_adjoint(self, zt: torch.Tensor) -> torch.Tensor:
        """Metric-preserving adjoint query transport: q_adj = W_{0->t}^T z_t.

        Satisfies <q_adj, g_0> == <z_t, W_{0->t} g_0> on the unmodified frozen ANN index G_0,
        preserving the adapted non-isometric metric of phi_t without re-indexing G_0.
        """
        ut = _l2_normalize(zt.to(self.device))
        return _l2_normalize(ut @ self.w_02t)


class NaivePiecewisePolar:
    """Unregularized hard-routed piecewise orthogonal Procrustes ablation baseline."""

    def __init__(
        self,
        dim: int,
        num_charts: Optional[int] = None,
        beta: Optional[float] = None,
        ns_steps: Optional[int] = None,
        center_cone: Optional[bool] = None,
        device: str = "cpu",
    ):
        cfg = get_default_transport_config()
        self.dim = dim
        self.num_charts = int(cfg["num_charts"] if num_charts is None else num_charts)
        self.beta = float(cfg["beta"] if beta is None else beta)
        self.ns_steps = int(cfg["ns_steps"] if ns_steps is None else ns_steps)
        self.center_cone = bool(cfg["center_cone"] if center_cone is None else center_cone)
        self.device = torch.device(device)
        self.step = 0
        self._all_zero_drift = True
        self.anchors: Optional[torch.Tensor] = None
        self.cone_mean = torch.zeros(dim, device=self.device, dtype=torch.float32)
        self.c_ema = torch.zeros(self.num_charts, dim, dim, device=self.device, dtype=torch.float32)
        self.n_ema = torch.zeros(self.num_charts, device=self.device, dtype=torch.float32)
        self.r_charts = (
            torch.eye(dim, device=self.device, dtype=torch.float32)
            .unsqueeze(0)
            .repeat(self.num_charts, 1, 1)
        )
        self.r_glob = torch.eye(dim, device=self.device, dtype=torch.float32)
        self.c_glob_ema = torch.zeros(dim, dim, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def fit_anchors(self, z0_warmup: torch.Tensor, seed: int = 42) -> None:
        anchors, cone_mean = spherical_kmeans_pp(
            z0_warmup.to(self.device),
            num_charts=self.num_charts,
            center_cone=self.center_cone,
            seed=seed,
        )
        self.anchors = anchors
        self.cone_mean = cone_mean

    def _chart_ids(self, u: torch.Tensor) -> torch.Tensor:
        if self.anchors is None:
            raise RuntimeError("Call fit_anchors() before update/map.")
        uc = _l2_normalize(u - self.cone_mean.unsqueeze(0)) if self.center_cone else _l2_normalize(u)
        return (uc @ self.anchors.T).argmax(dim=-1)

    @torch.no_grad()
    def update(self, z0: torch.Tensor, zt: torch.Tensor) -> None:
        pairs = _filter_valid_unit_pairs(z0, zt, self.device)
        if pairs is None:
            return
        u0, ut = pairs
        b = u0.shape[0]
        self.step += 1

        # Global rotation used only to route incoming zt back to frozen anchors
        cov_g = (ut.T @ u0) / b
        self.c_glob_ema.mul_(self.beta).add_(cov_g, alpha=1.0 - self.beta)
        self.r_glob = newton_schulz_polar(
            self.c_glob_ema / (1.0 - self.beta**self.step),
            steps=self.ns_steps,
            ridge=1e-4 / self.dim,
        )

        ids = self._chart_ids(u0)
        eye = torch.eye(self.dim, device=self.device, dtype=torch.float32)
        for m in range(self.num_charts):
            mask = ids == m
            cnt = int(mask.sum().item())
            if cnt > 0:
                cov_m = (ut[mask].T @ u0[mask]) / b
                self.c_ema[m].mul_(self.beta).add_(cov_m, alpha=1.0 - self.beta)
                self.n_ema[m] = self.beta * self.n_ema[m] + (1.0 - self.beta) * (cnt / b)
            else:
                self.c_ema[m].mul_(self.beta)
                self.n_ema[m] = self.beta * self.n_ema[m]

        bias_corr = 1.0 - self.beta**self.step
        c_hat = self.c_ema / bias_corr
        r_new = newton_schulz_polar(c_hat, steps=self.ns_steps, ridge=1e-6 / (self.num_charts * self.dim))
        # Keep identity on completely empty charts
        empty = (self.n_ema / bias_corr) < 1e-8
        if empty.any():
            r_new = torch.where(empty[:, None, None], eye.unsqueeze(0).expand_as(r_new), r_new)
        self.r_charts = r_new

    @torch.no_grad()
    def map_0_to_t(self, z0: torch.Tensor) -> torch.Tensor:
        if z0.shape[0] == 0:
            return torch.empty((0, self.dim), device=self.device, dtype=torch.float32)
        u0 = _l2_normalize(z0.to(self.device))
        ids = self._chart_ids(u0)
        # Hard per-chart routing in O(1) extra VRAM (loop over M charts instead of [N, d, d])
        out = torch.empty_like(u0)
        for m in range(self.num_charts):
            mask = ids == m
            if mask.any():
                out[mask] = u0[mask] @ self.r_charts[m].T
        return _l2_normalize(out)

    @torch.no_grad()
    def map_t_to_0(self, zt: torch.Tensor) -> torch.Tensor:
        if zt.shape[0] == 0:
            return torch.empty((0, self.dim), device=self.device, dtype=torch.float32)
        ut = _l2_normalize(zt.to(self.device))
        u_canon = _l2_normalize(ut @ self.r_glob)
        ids = self._chart_ids(u_canon)
        out = torch.empty_like(ut)
        for m in range(self.num_charts):
            mask = ids == m
            if mask.any():
                out[mask] = ut[mask] @ self.r_charts[m]
        return _l2_normalize(out)


class HierarchicalAtlasTransport:
    """Hierarchical Regularized Atlas Polar Transport on S^{d-1}.

    R_m(t) = R_glob(t) @ Q_m(t), where Q_m(t) is estimated in the globally
    de-rotated residual frame with shrinkage toward I_d:
      - mode="shrinkage_polar": Q_m = Polar(M_hat_m + lambda_reg * I_d)
      - mode="cayley_tangent":  Q_m = Cayley(clip_spec((M_hat_m - M_hat_m^T) / (2*(n_hat_m + lambda_reg)), theta_max))
    Blended across frozen-space anchors via smooth von Mises-Fisher weights w_m(u).
    """

    def __init__(
        self,
        dim: int,
        num_charts: Optional[int] = None,
        beta: Optional[float] = None,
        tau: Optional[float] = None,
        lambda_reg: float = 0.25,
        mode: Literal["shrinkage_polar", "cayley_tangent"] = "shrinkage_polar",
        ns_steps: Optional[int] = None,
        theta_max: float = 0.65,
        center_cone: Optional[bool] = None,
        rel_ridge: Optional[float] = None,
        device: str = "cpu",
    ):
        cfg = get_default_transport_config()
        self.dim = dim
        self.num_charts = int(cfg["num_charts"] if num_charts is None else num_charts)
        self.beta = float(cfg["beta"] if beta is None else beta)
        self.tau = float(cfg["tau"] if tau is None else tau)
        self.lambda_reg = lambda_reg
        self.mode = mode
        self.ns_steps = int(cfg["ns_steps"] if ns_steps is None else ns_steps)
        self.theta_max = theta_max
        self.center_cone = bool(cfg["center_cone"] if center_cone is None else center_cone)
        self.rel_ridge = float(cfg["rel_ridge"] if rel_ridge is None else rel_ridge)
        self.device = torch.device(device)

        self.step = 0
        self._all_zero_drift = True
        self.anchors: Optional[torch.Tensor] = None
        self.cone_mean = torch.zeros(dim, device=self.device, dtype=torch.float32)
        self.c_glob_ema = torch.zeros(dim, dim, device=self.device, dtype=torch.float32)
        self.m_res_ema = torch.zeros(self.num_charts, dim, dim, device=self.device, dtype=torch.float32)
        self.n_ema = torch.zeros(self.num_charts, device=self.device, dtype=torch.float32)

        self.r_glob = torch.eye(dim, device=self.device, dtype=torch.float32)
        self.q_local = (
            torch.eye(dim, device=self.device, dtype=torch.float32)
            .unsqueeze(0)
            .repeat(self.num_charts, 1, 1)
        )

    @torch.no_grad()
    def fit_anchors(self, z0_warmup: torch.Tensor, seed: int = 42) -> None:
        anchors, cone_mean = spherical_kmeans_pp(
            z0_warmup.to(self.device),
            num_charts=self.num_charts,
            center_cone=self.center_cone,
            seed=seed,
        )
        self.anchors = anchors
        self.cone_mean = cone_mean

    def _vmf_weights(self, u: torch.Tensor) -> torch.Tensor:
        if self.anchors is None:
            raise RuntimeError("Call fit_anchors() before update/map.")
        uc = _l2_normalize(u - self.cone_mean.unsqueeze(0)) if self.center_cone else _l2_normalize(u)
        logits = self.tau * (uc @ self.anchors.T)
        return F.softmax(logits, dim=-1)  # [N, M]

    @torch.no_grad()
    def update(self, z0: torch.Tensor, zt: torch.Tensor) -> None:
        pairs = _filter_valid_unit_pairs(z0, zt, self.device)
        if pairs is None:
            return
        u0, ut = pairs
        b = u0.shape[0]
        self.step += 1
        bias_corr = 1.0 - self.beta**self.step

        # 1. Global rigid anchor R_glob(t) with relative spectral ridge for exact rank-deficient SPD convergence
        cov_g = (ut.T @ u0) / b
        self.c_glob_ema.mul_(self.beta).add_(cov_g, alpha=1.0 - self.beta)
        self.r_glob = newton_schulz_polar(
            self.c_glob_ema / bias_corr,
            steps=max(self.ns_steps, 18),
            rel_ridge=self.rel_ridge,
        )

        # 2. Globally de-rotated residual pairs: z_tilde_t = R_glob^T z_t
        ut_derot = _l2_normalize(ut @ self.r_glob)

        # 3. Soft-weighted per-chart residual cross-covariance in frozen frame phi_0
        w = self._vmf_weights(u0)  # [B, M]
        m_batch = torch.einsum("bm,bi,bj->mij", w, ut_derot, u0) / b
        n_batch = w.mean(dim=0)  # [M]

        self.m_res_ema.mul_(self.beta).add_(m_batch, alpha=1.0 - self.beta)
        self.n_ema.mul_(self.beta).add_(n_batch, alpha=1.0 - self.beta)

        m_hat = self.m_res_ema / bias_corr
        n_hat = self.n_ema / bias_corr
        # Dimensionless Bayesian prior: tr(prior * I_d) = lambda_reg / M, matching average chart mass 1 / M
        prior_scale = self.lambda_reg / (self.num_charts * self.dim)

        if self.mode == "shrinkage_polar":
            # Exact MAP local orthogonal Procrustes shrunk toward I_d
            self.q_local = newton_schulz_polar(
                m_hat, steps=max(self.ns_steps, 18), ridge=prior_scale, rel_ridge=self.rel_ridge
            )
        elif self.mode == "cayley_tangent":
            # Dimension-invariant skew-symmetric Lie-algebra generator with exact spectral cap
            skew = 0.5 * (m_hat - m_hat.transpose(-1, -2))
            denom = (n_hat + self.lambda_reg / self.num_charts).clamp_min(1e-6)[:, None, None]
            omega = (self.dim * skew) / denom
            spec_bound = torch.linalg.matrix_norm(omega, ord=2)
            scale = torch.clamp(self.theta_max / spec_bound.clamp_min(1e-8), max=1.0)
            omega = omega * scale[:, None, None]
            self.q_local = cayley_retraction(omega)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    @torch.no_grad()
    def map_0_to_t(self, z0: torch.Tensor, chunk_size: int = 2048) -> torch.Tensor:
        if z0.shape[0] == 0:
            return torch.empty((0, self.dim), device=self.device, dtype=torch.float32)
        u0 = _l2_normalize(z0.to(self.device))
        outs = []
        for start in range(0, u0.shape[0], chunk_size):
            u_chunk = u0[start : start + chunk_size]
            w = self._vmf_weights(u_chunk)  # [B, M]
            # per-chart rotated vectors: [B, M, d]
            rot_local = torch.einsum("mij,bj->bmi", self.q_local, u_chunk)
            blended = torch.einsum("bm,bmd->bd", w, rot_local)
            out = blended @ self.r_glob.T
            outs.append(_l2_normalize(out))
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def map_t_to_0(self, zt: torch.Tensor, chunk_size: int = 2048) -> torch.Tensor:
        if zt.shape[0] == 0:
            return torch.empty((0, self.dim), device=self.device, dtype=torch.float32)
        ut = _l2_normalize(zt.to(self.device))
        outs = []
        for start in range(0, ut.shape[0], chunk_size):
            u_chunk = ut[start : start + chunk_size]
            # Step 1: globally de-rotate into canonical coordinate frame
            u_derot = _l2_normalize(u_chunk @ self.r_glob)
            # Step 2: smooth vMF routing in canonical frame
            w = self._vmf_weights(u_derot)  # [B, M]
            # Step 3: inverse local rotations Q_m^T u_derot
            rot_inv = torch.einsum("mji,bj->bmi", self.q_local, u_derot)
            blended = torch.einsum("bm,bmd->bd", w, rot_inv)
            outs.append(_l2_normalize(blended))
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def diagnostics(self) -> Dict[str, float]:
        eye = torch.eye(self.dim, device=self.device, dtype=torch.float32)
        orth_glob = float((self.r_glob.T @ self.r_glob - eye).norm("fro").item())
        qtq = torch.bmm(self.q_local.transpose(-1, -2), self.q_local)
        orth_loc = float((qtq - eye.unsqueeze(0)).norm("fro", dim=(-2, -1)).max().item())

        # Spectral deviations ||Q_m - I||_2 and pairwise max ||Q_m - Q_m'||_2 for Theorem 3(a) Lipschitz bound
        dev_spec = torch.linalg.matrix_norm(self.q_local - eye.unsqueeze(0), ord=2, dim=(-2, -1))
        max_dev = float(dev_spec.max().item())
        mean_dev_fro = float(
            (self.q_local - eye.unsqueeze(0)).norm("fro", dim=(-2, -1)).mean().item()
            / math.sqrt(self.dim)
        )
        max_pair = 0.0
        for i in range(self.num_charts):
            for j in range(i + 1, self.num_charts):
                val = float(torch.linalg.matrix_norm(self.q_local[i] - self.q_local[j], ord=2).item())
                if val > max_pair:
                    max_pair = val
        cone_norm = float(self.cone_mean.norm().item()) if self.center_cone else 0.0
        cone_factor = 1.0 / max(1.0 - cone_norm, 1e-6) if self.center_cone else 1.0
        lip_disp = max_dev + (0.5 * self.tau) * max_pair * cone_factor
        lip_bound = 1.0 + lip_disp
        return {
            "orth_err_glob": orth_glob,
            "orth_err_local_max": orth_loc,
            "max_local_dev_spec": max_dev,
            "mean_local_dev_rms": mean_dev_fro,
            "max_pairwise_chart_diff_spec": max_pair,
            "cone_mean_norm": cone_norm,
            "local_displacement_lipschitz_upper_bound": lip_disp,
            "lipschitz_upper_bound": lip_bound,
        }


class DriftAdapterMLP:
    """Online Residual MLP + Diagonal Scaling inverse pullback baseline (EMNLP'25 Drift-Adapter style).

    Maps drifted embeddings z_t -> z_0 via z_0_hat = L2(diag(s) * z_t + MLP(z_t))
    updated online with paired (z_0, z_t) batches. Zero-initialized last layer ensures
    exact eta=0 identity at initialization.
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int = 256,
        lr: float = 3e-3,
        steps_per_batch: int = 3,
        device: str = "cpu",
    ):
        self.dim = dim
        self.steps_per_batch = steps_per_batch
        self.device = torch.device(device)
        self.diag_scale = torch.nn.Parameter(torch.ones(dim, device=self.device, dtype=torch.float32))
        self.fc1 = torch.nn.Linear(dim, hidden_dim, device=self.device, dtype=torch.float32)
        self.fc2 = torch.nn.Linear(hidden_dim, dim, device=self.device, dtype=torch.float32)
        torch.nn.init.zeros_(self.fc2.weight)
        torch.nn.init.zeros_(self.fc2.bias)
        self.opt = torch.optim.AdamW(
            [self.diag_scale, *self.fc1.parameters(), *self.fc2.parameters()],
            lr=lr,
            weight_decay=1e-3,
        )

    def _forward_t20(self, ut: torch.Tensor) -> torch.Tensor:
        res = self.fc2(F.gelu(self.fc1(ut)))
        return _l2_normalize(ut * self.diag_scale.unsqueeze(0) + res)

    def update(self, z0: torch.Tensor, zt: torch.Tensor) -> None:
        with torch.no_grad():
            pairs = _filter_valid_unit_pairs(z0.detach(), zt.detach(), self.device)
        if pairs is None:
            return
        u0, ut = pairs
        if (u0 - ut).abs().max().item() < 1e-7:
            return
        for _ in range(self.steps_per_batch):
            self.opt.zero_grad(set_to_none=True)
            pred = self._forward_t20(ut)
            loss = (1.0 - (pred * u0).sum(dim=-1)).mean()
            loss.backward()
            self.opt.step()

    @torch.no_grad()
    def map_t_to_0(self, zt: torch.Tensor) -> torch.Tensor:
        ut = _l2_normalize(zt.to(self.device))
        return self._forward_t20(ut)

    @torch.no_grad()
    def map_0_to_t(self, z0: torch.Tensor) -> torch.Tensor:
        # Inverse-only baseline: identity fallback in 0->t direction
        return _l2_normalize(z0.to(self.device))


def full_polar_conditioned(
    w_raw: torch.Tensor,
    gamma: float = 0.65,
    kappa_max: float = 3.0,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Explicit Full Polar Decomposition W = U P with spectral conditioning.

    Given W_raw = U_svd diag(s) V_svd^T:
      - Orthogonal factor: U_pol = U_svd V_svd^T in O(d)
      - Conditioned SPD stretch: P_cond = V_svd diag(clip(s^gamma, s_med/sqrt(k), s_med*sqrt(k))) V_svd^T
      - Reconstructed map: W_cond = U_pol @ P_cond
    Special cases:
      - gamma = 0.0 (or kappa_max = 1.0): reduces strictly to rigid orthogonal U_pol in O(d).
      - W_raw == I_d (eta = 0): returns exact (I_d, I_d, I_d, 1.0).
    """
    gamma = _check_float("gamma", gamma, low=0.0, high=2.0)
    kappa_max = _check_float("kappa_max", kappa_max, low=1.0, high=1e6)
    eps = _check_float("eps", eps, low=0.0, strict_low=True)

    eye = torch.eye(w_raw.shape[-1], device=w_raw.device, dtype=torch.float32)
    if not torch.isfinite(w_raw).all():
        return eye, eye, eye, 1.0
    amax_t = w_raw.abs().amax()
    raw_amax = float(amax_t.item())
    if raw_amax == 0.0:
        return eye, eye, eye, 1.0
    if 0.5 <= raw_amax <= 2.0 and float(torch.linalg.matrix_norm(w_raw.float() - eye, ord="fro").item()) < 1e-7:
        return eye, eye, eye, 1.0

    # Tensor-by-tensor pre-scaling avoids FP32 SVD overflow at large magnitudes
    # and subnormal reciprocal overflow on CUDA.
    w_work = (w_raw / amax_t).float() if (raw_amax > 1e6 or raw_amax < 1e-4) else w_raw.float()
    u_svd, s, vh_svd = _safe_svd_fp32(w_work)
    u_pol = u_svd @ vh_svd
    # Two cheap Newton-Schulz polish steps guarantee <1e-5 orthogonality on GPU fp32
    for _ in range(2):
        u_pol = 0.5 * u_pol @ (3.0 * eye - u_pol.T @ u_pol)

    if gamma <= 0.0 or kappa_max <= 1.0 + 1e-6:
        return u_pol, u_pol, eye, 1.0

    s_pow = s.clamp_min(eps).pow(gamma)
    s_ref = torch.median(s_pow).clamp_min(eps)
    half_span = math.sqrt(kappa_max)
    s_clamped = s_pow.clamp(min=float(s_ref / half_span), max=float(s_ref * half_span))
    # Normalize median stretch to 1.0 so radial scale stays well-centered on S^{d-1}
    s_norm = s_clamped / torch.median(s_clamped).clamp_min(eps)
    p_cond = (vh_svd.T * s_norm.unsqueeze(0)) @ vh_svd
    w_cond = u_pol @ p_cond
    cond_val = float((s_norm.max() / s_norm.min().clamp_min(1e-30)).item())
    return w_cond, u_pol, p_cond, cond_val


class HierarchicalNonRigidAtlas:
    """Spectrally Conditioned Full-Polar Adjoint Atlas Transport on S^{d-1}.

    Decomposes streaming representation drift into two coupled stages:
      1. Global Spectrally Conditioned Full Polar Anchor:
           W_glob = U_glob @ P_glob^{(gamma, kappa_max)}
         where U_glob in O(d) captures global rotation and P_glob in SPD(d) captures
         non-isometric cone expansion / spectral stretching with bounded
         condition number <= kappa_max (reducing to rigid O(d) at gamma=0).
      2. Hierarchical Regularized Smooth Local Polar Atlas ({Q_m in O(d)}):
         Estimated in the globally de-stretched canonical frame with dimensionless
         Bayesian shrinkage lambda_local / (M * d) toward I_d via batched 20-step
         Newton-Schulz, blended via smooth vMF partition of unity w_m(u).

    Supports three deployment operators:
      - `map_0_to_t`: Legacy-to-current forward projection into adapted embedding space phi_t.
      - `map_t_to_0_adjoint`: Metric-preserving Adjoint Query Transport (q_adj = W_{0->t}^T z_t)
        evaluating phi_t's non-isometric metric directly on unmodified frozen ANN index G_0.
      - `map_t_to_0`: Canonical pullback for cross-modal frozen text bank T_0 & multi-version
        streaming gallery unification.

    Guarantees exact identity (error < 1e-6) when phi_t == phi_0 (eta = 0).
    Note: `local_affine=True` is an unconstrained local linear diagnostic ablation switch
    (default `False`); only the default orthogonal local polar atlas (`local_affine=False`)
    enjoys Stage-2 spectral conditioning and Theorem 3 spherical regularity guarantees.
    """

    def __init__(
        self,
        dim: int,
        num_charts: Optional[int] = None,
        beta: Optional[float] = None,
        tau: Optional[float] = None,
        global_ridge: Optional[float] = None,
        local_ridge: Optional[float] = None,
        rel_ridge: Optional[float] = None,
        gamma: Optional[float] = None,
        kappa_max: Optional[float] = None,
        gamma_pullback: Optional[float] = None,
        kappa_pullback: Optional[float] = None,
        local_affine: bool = False,
        center_cone: Optional[bool] = None,
        ns_steps: Optional[int] = None,
        device: str = "cpu",
    ):
        cfg = get_default_transport_config()

        def _req_int(name: str, val: Any, low: int = 1) -> int:
            if isinstance(val, bool) or not isinstance(val, int) or val < low:
                raise ValueError(f"{name} must be an integer >= {low}, got {val!r}")
            return val

        def _req_float(name: str, val: Any) -> float:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"{name} must be a real number, got {val!r}")
            fv = float(val)
            if not math.isfinite(fv):
                raise ValueError(f"{name} must be finite, got {val!r}")
            return fv

        self.dim = _req_int("dim", dim, 1)
        self.num_charts = _req_int("num_charts", cfg["num_charts"] if num_charts is None else num_charts, 1)
        self.beta = _req_float("beta", cfg["beta"] if beta is None else beta)
        self.tau = _req_float("tau", cfg["tau"] if tau is None else tau)
        self.global_ridge = _req_float("global_ridge", cfg["global_ridge"] if global_ridge is None else global_ridge)
        self.local_ridge = _req_float("local_ridge", cfg["local_ridge"] if local_ridge is None else local_ridge)
        self.rel_ridge = _req_float("rel_ridge", cfg["rel_ridge"] if rel_ridge is None else rel_ridge)
        self.gamma = _req_float("gamma", cfg["gamma"] if gamma is None else gamma)
        self.kappa_max = _req_float("kappa_max", cfg["kappa_max"] if kappa_max is None else kappa_max)
        self.gamma_pullback = _req_float("gamma_pullback", cfg["gamma_pullback"] if gamma_pullback is None else gamma_pullback)
        self.kappa_pullback = _req_float("kappa_pullback", cfg["kappa_pullback"] if kappa_pullback is None else kappa_pullback)
        self.local_affine = bool(local_affine)
        self.center_cone = bool(cfg["center_cone"] if center_cone is None else center_cone)
        self.ns_steps = _req_int("ns_steps", cfg["ns_steps"] if ns_steps is None else ns_steps, 1)

        if not (0.0 <= self.beta < 1.0):
            raise ValueError(f"beta must lie in [0.0, 1.0), got {self.beta}")
        if self.tau < 0.0:
            raise ValueError(f"tau must be >= 0.0, got {self.tau}")
        if self.global_ridge < 1e-8:
            raise ValueError(f"global_ridge must be >= 1e-8 (to prevent FP32 singular underflow), got {self.global_ridge}")
        if self.local_ridge < 0.0:
            raise ValueError(f"local_ridge must be >= 0.0, got {self.local_ridge}")
        if self.rel_ridge < 0.0:
            raise ValueError(f"rel_ridge must be >= 0.0, got {self.rel_ridge}")
        if not (0.0 <= self.gamma <= 2.0):
            raise ValueError(f"gamma must lie in [0.0, 2.0], got {self.gamma}")
        if not (0.0 <= self.gamma_pullback <= 2.0):
            raise ValueError(f"gamma_pullback must lie in [0.0, 2.0], got {self.gamma_pullback}")
        if not (1.0 <= self.kappa_max <= 1e6):
            raise ValueError(f"kappa_max must lie in [1.0, 1e6], got {self.kappa_max}")
        if not (1.0 <= self.kappa_pullback <= 1e6):
            raise ValueError(f"kappa_pullback must lie in [1.0, 1e6], got {self.kappa_pullback}")
        self.device = torch.device(device)

        self.step = 0
        self._all_zero_drift = True
        self.anchors: Optional[torch.Tensor] = None
        self.cone_mean = torch.zeros(dim, device=self.device, dtype=torch.float32)

        # Stage 1: Global non-isometric EMA Gram & cross-covariance statistics
        self.c_t0 = torch.zeros(dim, dim, device=self.device, dtype=torch.float32)
        self.g_00 = torch.zeros(dim, dim, device=self.device, dtype=torch.float32)
        self.g_tt = torch.zeros(dim, dim, device=self.device, dtype=torch.float32)
        eye = torch.eye(dim, device=self.device, dtype=torch.float32)
        self.w_glob_02t = eye.clone()
        self.w_glob_t20 = eye.clone()
        self.u_glob_02t = eye.clone()
        self.p_glob_02t = eye.clone()
        self._cond_02t = 1.0
        self._cond_t20 = 1.0

        # Stage 2: Per-chart residual statistics in the globally de-stretched canonical frame
        self.m_res_t20 = torch.zeros(self.num_charts, dim, dim, device=self.device, dtype=torch.float32)
        self.g_res_t20 = torch.zeros(self.num_charts, dim, dim, device=self.device, dtype=torch.float32)
        self.m_res_02t = torch.zeros(self.num_charts, dim, dim, device=self.device, dtype=torch.float32)
        self.g_res_02t = torch.zeros(self.num_charts, dim, dim, device=self.device, dtype=torch.float32)

        eye_m = eye.unsqueeze(0).repeat(self.num_charts, 1, 1)
        self.w_loc_t20 = eye_m.clone()
        self.w_loc_02t = eye_m.clone()

    @torch.no_grad()
    def fit_anchors(self, z0_warmup: torch.Tensor, seed: int = 42) -> None:
        anchors, cone_mean = spherical_kmeans_pp(
            z0_warmup.to(self.device),
            num_charts=self.num_charts,
            center_cone=self.center_cone,
            seed=seed,
        )
        self.anchors = anchors
        self.cone_mean = cone_mean

    def _vmf_weights(self, u: torch.Tensor) -> torch.Tensor:
        if self.anchors is None:
            raise RuntimeError("Call fit_anchors() before update/map.")
        uc = _l2_normalize(u - self.cone_mean.unsqueeze(0)) if self.center_cone else _l2_normalize(u)
        return F.softmax(self.tau * (uc @ self.anchors.T), dim=-1)

    @torch.no_grad()
    def update(self, z0: torch.Tensor, zt: torch.Tensor) -> None:
        pairs = _filter_valid_unit_pairs(z0, zt, self.device)
        if pairs is None:
            return
        u0, ut = pairs
        b = u0.shape[0]
        self.step += 1
        bc = 1.0 - self.beta**self.step
        eye = torch.eye(self.dim, device=self.device, dtype=torch.float32)

        # Stage 1: Global ridge-regularized linear estimate + explicit Full Polar spectral conditioning
        self.c_t0.mul_(self.beta).add_((ut.T @ u0) / b, alpha=1.0 - self.beta)
        self.g_00.mul_(self.beta).add_((u0.T @ u0) / b, alpha=1.0 - self.beta)
        self.g_tt.mul_(self.beta).add_((ut.T @ ut) / b, alpha=1.0 - self.beta)

        c_hat = self.c_t0 / bc
        g0_hat = self.g_00 / bc
        gt_hat = self.g_tt / bc
        reg_g = max(self.global_ridge / self.dim, 1e-8)

        # Exact static identity short-circuit when all observed unit pairs satisfy max_i ||u_t - u_0||_2 < 1e-7
        batch_max_l2 = float((ut - u0).norm(dim=-1).max().item())
        self._all_zero_drift = self._all_zero_drift and (batch_max_l2 < 1e-7)
        is_zero_drift = self._all_zero_drift
        if is_zero_drift:
            self.w_glob_02t = eye.clone()
            self.w_glob_t20 = eye.clone()
            self.u_glob_02t = eye.clone()
            self.p_glob_02t = eye.clone()
            self._cond_02t = 1.0
            self._cond_t20 = 1.0
        else:
            # Residual solve yields exact w_raw == I_d when z_t == z_0 (eta = 0)
            w_raw_02t = eye + torch.linalg.solve(g0_hat + reg_g * eye, c_hat.T - g0_hat).T
            w_raw_t20 = eye + torch.linalg.solve(gt_hat + reg_g * eye, c_hat - gt_hat).T

            self.w_glob_02t, self.u_glob_02t, self.p_glob_02t, self._cond_02t = full_polar_conditioned(
                w_raw_02t, gamma=self.gamma, kappa_max=self.kappa_max
            )
            self.w_glob_t20, _, _, self._cond_t20 = full_polar_conditioned(
                w_raw_t20, gamma=self.gamma_pullback, kappa_max=self.kappa_pullback
            )

        # Globally de-stretched residual vectors
        u_t_canon = _l2_normalize(ut @ self.w_glob_t20.T)
        u_0_cur = _l2_normalize(u0 @ self.w_glob_02t.T)

        # Stage 2: Smooth vMF chart weights in frozen canonical frame phi_0
        w = self._vmf_weights(u0)  # [B, M]

        # Residual statistics for canonical pullback t->0: map u_t_canon -> u0
        m_t20_b = torch.einsum("bm,bi,bj->mij", w, u0, u_t_canon) / b
        self.m_res_t20.mul_(self.beta).add_(m_t20_b, alpha=1.0 - self.beta)

        # Residual statistics for forward/adjoint 0->t: map u_0_cur -> ut
        m_02t_b = torch.einsum("bm,bi,bj->mij", w, ut, u_0_cur) / b
        self.m_res_02t.mul_(self.beta).add_(m_02t_b, alpha=1.0 - self.beta)

        eye_m = eye.unsqueeze(0)
        reg_l = self.local_ridge / (self.num_charts * self.dim)

        if is_zero_drift:
            self.w_loc_t20 = eye_m.repeat(self.num_charts, 1, 1).clone()
            self.w_loc_02t = eye_m.repeat(self.num_charts, 1, 1).clone()
        elif self.local_affine:
            g_t20_b = torch.einsum("bm,bi,bj->mij", w, u_t_canon, u_t_canon) / b
            self.g_res_t20.mul_(self.beta).add_(g_t20_b, alpha=1.0 - self.beta)
            g_02t_b = torch.einsum("bm,bi,bj->mij", w, u_0_cur, u_0_cur) / b
            self.g_res_02t.mul_(self.beta).add_(g_02t_b, alpha=1.0 - self.beta)
            reg_aff = max(reg_l, 1e-6)
            g_t20_hat = self.g_res_t20 / bc
            g_02t_hat = self.g_res_02t / bc
            self.w_loc_t20 = eye_m + torch.linalg.solve(
                g_t20_hat + reg_aff * eye_m,
                (self.m_res_t20 / bc).transpose(-1, -2) - g_t20_hat,
            ).transpose(-1, -2)
            self.w_loc_02t = eye_m + torch.linalg.solve(
                g_02t_hat + reg_aff * eye_m,
                (self.m_res_02t / bc).transpose(-1, -2) - g_02t_hat,
            ).transpose(-1, -2)
        else:
            # Local orthogonal polar residual on top of global conditioned Full Polar anchor
            self.w_loc_t20 = newton_schulz_polar(
                self.m_res_t20 / bc, steps=self.ns_steps, ridge=reg_l, rel_ridge=self.rel_ridge
            )
            self.w_loc_02t = newton_schulz_polar(
                self.m_res_02t / bc, steps=self.ns_steps, ridge=reg_l, rel_ridge=self.rel_ridge
            )

    @staticmethod
    def _sanitize_queries(z: torch.Tensor, device: torch.device) -> torch.Tensor:
        return _l2_normalize(z.to(device=device))

    @torch.no_grad()
    def map_t_to_0(self, zt: torch.Tensor, chunk_size: int = 2048) -> torch.Tensor:
        """Conditioned Canonical Pullback T_{t->0}(z_t) onto S^{d-1}.

        Note: non-finite query rows or pathological delta_Q >= sqrt(2) exact antipodal
        zero-sum cancellations safely output an exact zero vector rather than NaN.
        """
        chunk_size = _check_int("chunk_size", chunk_size, 1)
        if self.anchors is None:
            raise RuntimeError("Call fit_anchors() before update/map.")
        if zt.shape[0] == 0:
            return torch.empty((0, self.dim), device=self.device, dtype=torch.float32)
        ut = self._sanitize_queries(zt, self.device)
        if ut.shape[0] <= chunk_size:
            return _fused_pullback_chunk(
                ut, self.w_glob_t20, self.w_loc_t20, self.anchors, self.cone_mean, self.tau, self.center_cone
            )
        outs = [
            _fused_pullback_chunk(
                ut[start : start + chunk_size],
                self.w_glob_t20,
                self.w_loc_t20,
                self.anchors,
                self.cone_mean,
                self.tau,
                self.center_cone,
            )
            for start in range(0, ut.shape[0], chunk_size)
        ]
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def map_0_to_t(self, z0: torch.Tensor, chunk_size: int = 2048) -> torch.Tensor:
        """Forward Legacy-to-Current Transport T_{0->t}(g_0) onto S^{d-1}.

        Note: non-finite rows or pathological delta_Q >= sqrt(2) exact antipodal
        zero-sum cancellations safely output an exact zero vector rather than NaN.
        """
        chunk_size = _check_int("chunk_size", chunk_size, 1)
        if self.anchors is None:
            raise RuntimeError("Call fit_anchors() before update/map.")
        if z0.shape[0] == 0:
            return torch.empty((0, self.dim), device=self.device, dtype=torch.float32)
        u0 = self._sanitize_queries(z0, self.device)
        if u0.shape[0] <= chunk_size:
            return _fused_forward_chunk(
                u0, self.w_glob_02t, self.w_loc_02t, self.anchors, self.cone_mean, self.tau, self.center_cone
            )
        outs = [
            _fused_forward_chunk(
                u0[start : start + chunk_size],
                self.w_glob_02t,
                self.w_loc_02t,
                self.anchors,
                self.cone_mean,
                self.tau,
                self.center_cone,
            )
            for start in range(0, u0.shape[0], chunk_size)
        ]
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def map_t_to_0_adjoint(self, zt: torch.Tensor, chunk_size: int = 2048) -> torch.Tensor:
        """Metric-preserving local atlas adjoint query transport against unmodified frozen G_0.

        Satisfies <q_adj, g_0> ~ <z_t, T_{0->t}(g_0)> (with exact Stage-1 M=1 gallery-norm
        score warp bounded by (kappa_max - 1) / (kappa_max + 1) <= (kappa_max - 1) / 2):
          q_adj(z_t) = W_glob_{0->t}^T ( sum_m w_m(z_canon) W_loc_m_{0->t}^T z_t ).
        Non-finite query rows or pathological delta_Q >= sqrt(2) exact antipodal
        zero-sum cancellations safely output an exact zero vector rather than NaN.
        """
        chunk_size = _check_int("chunk_size", chunk_size, 1)
        if self.anchors is None:
            raise RuntimeError("Call fit_anchors() before update/map.")
        if zt.shape[0] == 0:
            return torch.empty((0, self.dim), device=self.device, dtype=torch.float32)
        ut = self._sanitize_queries(zt, self.device)
        if ut.shape[0] <= chunk_size:
            return _fused_adjoint_chunk(
                ut,
                self.w_glob_t20,
                self.w_glob_02t,
                self.w_loc_02t,
                self.anchors,
                self.cone_mean,
                self.tau,
                self.center_cone,
            )
        outs = [
            _fused_adjoint_chunk(
                ut[start : start + chunk_size],
                self.w_glob_t20,
                self.w_glob_02t,
                self.w_loc_02t,
                self.anchors,
                self.cone_mean,
                self.tau,
                self.center_cone,
            )
            for start in range(0, ut.shape[0], chunk_size)
        ]
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def diagnostics(self) -> Dict[str, float]:
        eye = torch.eye(self.dim, device=self.device, dtype=torch.float32)
        dev_loc = float(
            (self.w_loc_02t - eye.unsqueeze(0)).norm("fro", dim=(-2, -1)).mean().item()
            / math.sqrt(self.dim)
        )
        max_pair = 0.0
        max_pair_t20 = 0.0
        for i in range(self.num_charts):
            for j in range(i + 1, self.num_charts):
                val = float(torch.linalg.matrix_norm(self.w_loc_02t[i] - self.w_loc_02t[j], ord=2).item())
                if val > max_pair:
                    max_pair = val
                val_t20 = float(torch.linalg.matrix_norm(self.w_loc_t20[i] - self.w_loc_t20[j], ord=2).item())
                if val_t20 > max_pair_t20:
                    max_pair_t20 = val_t20
        dev_spec = float(
            torch.linalg.matrix_norm(self.w_loc_02t - eye.unsqueeze(0), ord=2, dim=(-2, -1)).max().item()
        )
        dev_spec_t20 = float(
            torch.linalg.matrix_norm(self.w_loc_t20 - eye.unsqueeze(0), ord=2, dim=(-2, -1)).max().item()
        )
        cone_norm = float(self.cone_mean.norm().item()) if self.center_cone else 0.0
        cone_factor = 1.0 / max(1.0 - cone_norm, 1e-6) if self.center_cone else 1.0
        uncentered_lip = dev_spec + (0.5 * self.tau) * max_pair
        local_disp_lip = dev_spec + (0.5 * self.tau) * max_pair * cone_factor
        local_map_lip = 1.0 + local_disp_lip
        orth_local_valid = not self.local_affine
        # Evaluates Theorem 3(a) composed spherical Lipschitz bounds using the live measured
        # condition numbers (_cond_02t <= kappa_max, _cond_t20 <= kappa_pullback), returning
        # None when delta_Q >= 1 - 1e-6 (avoiding FP32 boundary rounding at exact delta_Q = 1).
        comp_t02_lip = (
            (self._cond_02t + (0.5 * self.tau) * max_pair * cone_factor) / (1.0 - dev_spec)
            if (orth_local_valid and dev_spec < 1.0 - 1e-6)
            else None
        )
        comp_q_adj_lip = (
            (self._cond_02t / (1.0 - dev_spec))
            * (1.0 + (0.5 * self.tau) * self._cond_t20 * max_pair * cone_factor)
            if (orth_local_valid and dev_spec < 1.0 - 1e-6)
            else None
        )
        comp_t20_lip = (
            (self._cond_t20 / (1.0 - dev_spec_t20))
            * (1.0 + (0.5 * self.tau) * max_pair_t20 * cone_factor)
            if (orth_local_valid and dev_spec_t20 < 1.0 - 1e-6)
            else None
        )
        return {
            "global_cond_02t": self._cond_02t,
            "global_cond_t20": self._cond_t20,
            "gamma": self.gamma,
            "kappa_max": self.kappa_max,
            "mean_local_dev_rms": dev_loc,
            "max_local_dev_spec": dev_spec,
            "max_local_dev_spec_t20": dev_spec_t20,
            "max_pairwise_chart_diff_spec": max_pair,
            "max_pairwise_chart_diff_spec_t20": max_pair_t20,
            "cone_mean_norm": cone_norm,
            "local_displacement_lipschitz_upper_bound": local_disp_lip,
            "local_lipschitz_uncentered_bound": uncentered_lip,
            "local_lipschitz_upper_bound": local_map_lip,
            "composed_t02_lipschitz_upper_bound": comp_t02_lip,
            "composed_q_adj_lipschitz_upper_bound": comp_q_adj_lip,
            "composed_t20_lipschitz_upper_bound": comp_t20_lip,
        }

    def config_dict(self) -> Dict[str, Any]:
        return {
            "dim": int(self.dim),
            "num_charts": int(self.num_charts),
            "beta": float(self.beta),
            "tau": float(self.tau),
            "global_ridge": float(self.global_ridge),
            "local_ridge": float(self.local_ridge),
            "rel_ridge": float(self.rel_ridge),
            "gamma": float(self.gamma),
            "kappa_max": float(self.kappa_max),
            "gamma_pullback": float(self.gamma_pullback),
            "kappa_pullback": float(self.kappa_pullback),
            "local_affine": bool(self.local_affine),
            "center_cone": bool(self.center_cone),
            "ns_steps": int(self.ns_steps),
            "step": int(self.step),
            "_cond_02t": float(self._cond_02t),
            "_cond_t20": float(self._cond_t20),
        }

    @torch.no_grad()
    def tensor_state_dict(self) -> Dict[str, torch.Tensor]:
        if self.anchors is None:
            raise RuntimeError("Cannot export tensor_state_dict before fit_anchors() is called.")
        names = (
            "anchors",
            "cone_mean",
            "c_t0",
            "g_00",
            "g_tt",
            "w_glob_02t",
            "w_glob_t20",
            "u_glob_02t",
            "p_glob_02t",
            "m_res_t20",
            "g_res_t20",
            "m_res_02t",
            "g_res_02t",
            "w_loc_t20",
            "w_loc_02t",
        )
        return {k: getattr(self, k).detach().to(device="cpu", dtype=torch.float32).contiguous().clone() for k in names}

    @torch.no_grad()
    def load_tensor_state_dict(
        self,
        state: Dict[str, torch.Tensor],
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        required = (
            "anchors",
            "cone_mean",
            "c_t0",
            "g_00",
            "g_tt",
            "w_glob_02t",
            "w_glob_t20",
            "u_glob_02t",
            "p_glob_02t",
            "m_res_t20",
            "g_res_t20",
            "m_res_02t",
            "g_res_02t",
            "w_loc_t20",
            "w_loc_02t",
        )
        missing = [k for k in required if k not in state]
        if missing:
            raise KeyError(f"Missing ATLAS-BC tensor state keys: {missing}")
        extra = [k for k in state if k not in required]
        if extra:
            raise KeyError(f"Unexpected ATLAS-BC tensor state keys: {extra}")
        expected_shapes = {
            "anchors": (self.num_charts, self.dim),
            "cone_mean": (self.dim,),
            "c_t0": (self.dim, self.dim),
            "g_00": (self.dim, self.dim),
            "g_tt": (self.dim, self.dim),
            "w_glob_02t": (self.dim, self.dim),
            "w_glob_t20": (self.dim, self.dim),
            "u_glob_02t": (self.dim, self.dim),
            "p_glob_02t": (self.dim, self.dim),
            "m_res_t20": (self.num_charts, self.dim, self.dim),
            "g_res_t20": (self.num_charts, self.dim, self.dim),
            "m_res_02t": (self.num_charts, self.dim, self.dim),
            "g_res_02t": (self.num_charts, self.dim, self.dim),
            "w_loc_t20": (self.num_charts, self.dim, self.dim),
            "w_loc_02t": (self.num_charts, self.dim, self.dim),
        }
        for k in required:
            t_val = state[k]
            if tuple(t_val.shape) != expected_shapes[k]:
                raise ValueError(
                    f"Shape mismatch for state tensor '{k}': got {tuple(t_val.shape)}, expected {expected_shapes[k]}"
                )
            if not torch.isfinite(t_val).all():
                raise ValueError(f"Non-finite values in state tensor '{k}'")
        if self.center_cone:
            c_norm = float(state["cone_mean"].float().norm().item())
            if c_norm >= 1.0 - 1e-6:
                raise ValueError(f"Invalid cone_mean norm {c_norm} >= 1.0 - 1e-6 (violates open unit-ball invariant)")
        a_norms = state["anchors"].float().norm(dim=-1)
        if float((a_norms - 1.0).abs().max().item()) > 1e-3:
            raise ValueError("Invalid anchors in state_dict: rows must lie on the unit sphere S^{d-1}")

        # Validate operator non-degeneracy, polar factorization consistency, spectral caps, and orthogonal / SPD invariants
        eye_chk = torch.eye(self.dim, device=state["u_glob_02t"].device, dtype=torch.float32)
        w0_f = state["w_glob_02t"].float()
        wt_f = state["w_glob_t20"].float()
        for gk, wf in (("w_glob_02t", w0_f), ("w_glob_t20", wt_f)):
            w_fro = float(torch.linalg.matrix_norm(wf, ord="fro").item())
            if not math.isfinite(w_fro) or w_fro <= 1e-6 or w_fro > 1e6 * math.sqrt(float(self.dim)):
                raise ValueError(f"Degenerate or out-of-range global operator '{gk}' (fro={w_fro:.3e}) in state_dict")
        u_glob_f = state["u_glob_02t"].float()
        u_orth_err = float(torch.linalg.matrix_norm(u_glob_f.T @ u_glob_f - eye_chk, ord="fro").item())
        if u_orth_err > 5e-4:
            raise ValueError(f"Invalid u_glob_02t orthogonality residual {u_orth_err:.3e} > 5e-4")
        p_glob_f = state["p_glob_02t"].float()
        p_fro = max(float(torch.linalg.matrix_norm(p_glob_f, ord="fro").item()), 1.0)
        p_sym_err = float(torch.linalg.matrix_norm(p_glob_f - p_glob_f.T, ord="fro").item())
        _, p_chol_info = torch.linalg.cholesky_ex(0.5 * (p_glob_f + p_glob_f.T))
        if p_sym_err > 5e-4 * p_fro or int(p_chol_info.item()) != 0:
            raise ValueError("Invalid p_glob_02t in state_dict: must be symmetric positive-definite")
        polar_recon_err = float(torch.linalg.matrix_norm(w0_f - (u_glob_f @ p_glob_f), ord="fro").item())
        if polar_recon_err > 5e-4 * p_fro:
            raise ValueError(
                f"Inconsistent polar factorization w_glob_02t != u_glob_02t @ p_glob_02t (rel_err={polar_recon_err / p_fro:.3e})"
            )
        for gram_key in ("g_00", "g_tt"):
            gf = state[gram_key].float()
            g_fro = max(float(torch.linalg.matrix_norm(gf, ord="fro").item()), 1.0)
            g_sym_err = float(torch.linalg.matrix_norm(gf - gf.T, ord="fro").item())
            _, g_chol_info = torch.linalg.cholesky_ex(0.5 * (gf + gf.T) + 1e-5 * eye_chk)
            if g_sym_err > 5e-4 * g_fro or int(g_chol_info.item()) != 0:
                raise ValueError(f"Invalid EMA Gram matrix '{gram_key}' in state_dict: must be symmetric positive-semidefinite")
        _, s_w0, _ = _safe_svd_fp32(w0_f)
        _, s_wt, _ = _safe_svd_fp32(wt_f)
        if float(s_w0.min().item()) <= 1e-6 or float(s_wt.min().item()) <= 1e-6:
            raise ValueError("Singular or near-singular global operator in state_dict")
        true_c02t = max(float((s_w0.max() / s_w0.min().clamp_min(1e-12)).item()), 1.0)
        true_ct20 = max(float((s_wt.max() / s_wt.min().clamp_min(1e-12)).item()), 1.0)
        if true_c02t > self.kappa_max * (1.0 + 1e-3):
            raise ValueError(f"Loaded w_glob_02t condition number {true_c02t:.4f} exceeds kappa_max={self.kappa_max}")
        if true_ct20 > self.kappa_pullback * (1.0 + 1e-3):
            raise ValueError(f"Loaded w_glob_t20 condition number {true_ct20:.4f} exceeds kappa_pullback={self.kappa_pullback}")
        if not self.local_affine:
            for lk in ("w_loc_02t", "w_loc_t20"):
                ql = state[lk].float()
                qtq = torch.bmm(ql.transpose(-1, -2), ql)
                loc_orth = float((qtq - eye_chk.unsqueeze(0)).norm("fro", dim=(-2, -1)).max().item())
                if loc_orth > 5e-4:
                    raise ValueError(f"Invalid orthogonal chart tensor '{lk}' residual {loc_orth:.3e} > 5e-4")

        parsed_step: Optional[int] = None
        if meta is not None:
            if "step" in meta:
                raw_step = meta["step"]
                if isinstance(raw_step, bool) or not math.isfinite(float(raw_step)) or int(raw_step) < 0:
                    raise ValueError(f"Invalid meta['step']: {raw_step!r}")
                parsed_step = int(raw_step)
            if "_cond_02t" in meta:
                c02 = float(meta["_cond_02t"])
                if not math.isfinite(c02) or c02 < 1.0 - 1e-4 or abs(c02 - true_c02t) > max(2e-2 * true_c02t, 1e-2):
                    raise ValueError(
                        f"Invalid or inconsistent meta['_cond_02t']={meta['_cond_02t']!r} vs tensor cond {true_c02t:.4f}"
                    )
            if "_cond_t20" in meta:
                ct2 = float(meta["_cond_t20"])
                if not math.isfinite(ct2) or ct2 < 1.0 - 1e-4 or abs(ct2 - true_ct20) > max(2e-2 * true_ct20, 1e-2):
                    raise ValueError(
                        f"Invalid or inconsistent meta['_cond_t20']={meta['_cond_t20']!r} vs tensor cond {true_ct20:.4f}"
                    )

        for k in required:
            setattr(self, k, state[k].detach().to(device=self.device, dtype=torch.float32).clone())
        if parsed_step is not None:
            self.step = parsed_step
        self._cond_02t = true_c02t
        self._cond_t20 = true_ct20
        eye = torch.eye(self.dim, device=self.device, dtype=torch.float32)
        if meta is not None and "_all_zero_drift" in meta:
            self._all_zero_drift = bool(meta["_all_zero_drift"])
        else:
            self._all_zero_drift = (self.step == 0) or (
                float((self.w_glob_02t - eye).abs().max().item()) == 0.0
                and float((self.w_loc_02t - eye.unsqueeze(0)).abs().max().item()) == 0.0
                and float((self.c_t0 - self.g_00).abs().max().item()) == 0.0
            )

    @classmethod
    def from_config_and_state(
        cls,
        cfg: Dict[str, Any],
        state: Dict[str, torch.Tensor],
        device: str = "cpu",
    ) -> "HierarchicalNonRigidAtlas":
        obj = cls(
            dim=int(cfg["dim"]),
            num_charts=int(cfg["num_charts"]),
            beta=float(cfg["beta"]),
            tau=float(cfg["tau"]),
            global_ridge=float(cfg["global_ridge"]),
            local_ridge=float(cfg["local_ridge"]),
            rel_ridge=cfg.get("rel_ridge", None),
            gamma=float(cfg["gamma"]),
            kappa_max=float(cfg["kappa_max"]),
            gamma_pullback=float(cfg["gamma_pullback"]),
            kappa_pullback=float(cfg["kappa_pullback"]),
            local_affine=bool(cfg.get("local_affine", False)),
            center_cone=bool(cfg.get("center_cone", True)),
            ns_steps=cfg.get("ns_steps", None),
            device=device,
        )
        obj.load_tensor_state_dict(state, meta=cfg)
        return obj


class ChainedPolarAligner:
    """Step-by-step chained orthogonal aligner R_{0->t} = DeltaR_t @ R_{0->t-1}.

    Directly falsifies multi-hop chaining vs one-hop paired transport (Proposition 1(3)):
    at each streaming update t, estimates incremental transition DeltaR_t = Polar(Z_t^T Z_{t-1} + reg I)
    from consecutive adapter states (phi_{t-1}, phi_t) and multiplies onto R_chain.
    """

    def __init__(
        self,
        dim: int,
        step_ridge: float = 0.01,
        ns_steps: int = 20,
        device: str = "cpu",
    ):
        self.dim = dim
        self.step_ridge = step_ridge
        self.ns_steps = ns_steps
        self.device = torch.device(device)
        self.step = 0
        self.r_chain = torch.eye(dim, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def update_step(self, z_prev: torch.Tensor, z_cur: torch.Tensor) -> None:
        pairs = _filter_valid_unit_pairs(z_prev, z_cur, self.device)
        if pairs is None:
            return
        up, uc = pairs
        b = up.shape[0]
        self.step += 1
        if (up - uc).abs().max().item() < 1e-7:
            return
        cov_step = (uc.T @ up) / b
        delta_r = newton_schulz_polar(
            cov_step, steps=self.ns_steps, ridge=self.step_ridge / self.dim, rel_ridge=2e-3
        )
        self.r_chain = delta_r @ self.r_chain

    @torch.no_grad()
    def map_0_to_t(self, z0: torch.Tensor) -> torch.Tensor:
        return _l2_normalize(_l2_normalize(z0.to(self.device)) @ self.r_chain.T)

    @torch.no_grad()
    def map_t_to_0(self, zt: torch.Tensor) -> torch.Tensor:
        return _l2_normalize(_l2_normalize(zt.to(self.device)) @ self.r_chain)


def _spd_sqrt_invsqrt(mat: torch.Tensor, eps: float = 1e-6) -> Tuple[torch.Tensor, torch.Tensor]:
    sym = 0.5 * (mat + mat.T)
    evals, evecs = torch.linalg.eigh(sym)
    evals = evals.clamp_min(eps)
    s_half = evals.sqrt()
    s_invhalf = 1.0 / s_half
    m_half = (evecs * s_half.unsqueeze(0)) @ evecs.T
    m_invhalf = (evecs * s_invhalf.unsqueeze(0)) @ evecs.T
    return m_half, m_invhalf


class QDCGaussianOT:
    """Query-Dependent Calibration / Regularized Gaussian Optimal Transport baseline (CoLLAs'25 style).

    Aligns running adapted distribution N(mu_t, Sigma_t) back to legacy distribution N(mu_0, Sigma_0)
    using closed-form Bures-Wasserstein Monge map (unpaired second-order moment matching):
      A_t20 = Sigma_t^{-1/2} (Sigma_t^{1/2} Sigma_0 Sigma_t^{1/2})^{1/2} Sigma_t^{-1/2},
      T_t20(z_t) = L2(mu_0 + A_t20 (z_t - mu_t)).
    Guarantees exact eta=0 identity when (mu_t, Sigma_t) == (mu_0, Sigma_0).
    """

    def __init__(
        self,
        dim: int,
        beta: float = 0.95,
        reg: float = 0.05,
        device: str = "cpu",
    ):
        self.dim = dim
        self.beta = beta
        self.reg = reg
        self.device = torch.device(device)
        self.step = 0
        self.mu0_ema = torch.zeros(dim, device=self.device, dtype=torch.float32)
        self.mut_ema = torch.zeros(dim, device=self.device, dtype=torch.float32)
        self.m2_0_ema = torch.zeros(dim, dim, device=self.device, dtype=torch.float32)
        self.m2_t_ema = torch.zeros(dim, dim, device=self.device, dtype=torch.float32)
        eye = torch.eye(dim, device=self.device, dtype=torch.float32)
        self.a_t20 = eye.clone()
        self.a_02t = eye.clone()
        self.mu0 = torch.zeros(dim, device=self.device, dtype=torch.float32)
        self.mut = torch.zeros(dim, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def update(self, z0: torch.Tensor, zt: torch.Tensor) -> None:
        pairs = _filter_valid_unit_pairs(z0, zt, self.device)
        if pairs is None:
            return
        u0, ut = pairs
        b = u0.shape[0]
        self.step += 1
        bc = 1.0 - self.beta**self.step

        self.mu0_ema.mul_(self.beta).add_(u0.mean(dim=0), alpha=1.0 - self.beta)
        self.mut_ema.mul_(self.beta).add_(ut.mean(dim=0), alpha=1.0 - self.beta)
        self.m2_0_ema.mul_(self.beta).add_((u0.T @ u0) / b, alpha=1.0 - self.beta)
        self.m2_t_ema.mul_(self.beta).add_((ut.T @ ut) / b, alpha=1.0 - self.beta)

        self.mu0 = self.mu0_ema / bc
        self.mut = self.mut_ema / bc
        eye = torch.eye(self.dim, device=self.device, dtype=torch.float32)
        if float((self.mu0 - self.mut).abs().max().item()) < 1e-7 and float(
            (self.m2_0_ema - self.m2_t_ema).abs().max().item()
        ) < 1e-7:
            self.a_t20 = eye.clone()
            self.a_02t = eye.clone()
            return

        r_val = self.reg / self.dim
        sig0 = (self.m2_0_ema / bc) - torch.outer(self.mu0, self.mu0) + r_val * eye
        sigt = (self.m2_t_ema / bc) - torch.outer(self.mut, self.mut) + r_val * eye
        sig0 = 0.5 * (sig0 + sig0.T)
        sigt = 0.5 * (sigt + sigt.T)

        s0_h, s0_ih = _spd_sqrt_invsqrt(sig0)
        st_h, st_ih = _spd_sqrt_invsqrt(sigt)

        mid_t20, _ = _spd_sqrt_invsqrt(st_h @ sig0 @ st_h)
        self.a_t20 = st_ih @ mid_t20 @ st_ih

        mid_02t, _ = _spd_sqrt_invsqrt(s0_h @ sigt @ s0_h)
        self.a_02t = s0_ih @ mid_02t @ s0_ih

    @torch.no_grad()
    def map_t_to_0(self, zt: torch.Tensor) -> torch.Tensor:
        ut = _l2_normalize(zt.to(self.device))
        return _l2_normalize(self.mu0.unsqueeze(0) + (ut - self.mut.unsqueeze(0)) @ self.a_t20.T)

    @torch.no_grad()
    def map_0_to_t(self, z0: torch.Tensor) -> torch.Tensor:
        u0 = _l2_normalize(z0.to(self.device))
        return _l2_normalize(self.mut.unsqueeze(0) + (u0 - self.mu0.unsqueeze(0)) @ self.a_02t.T)


class OrthoResidualAdapter:
    """Online Cayley-Parameterized Orthogonal Layer baseline (ECCV'24 Ortho-BCT style).

    Maintains a learnable skew-symmetric generator Omega initialized at 0 so that
    Q = Cayley(Omega - Omega^T) in SO(d) starts identically at I_d and is updated online
    by gradient descent on paired (z_0, z_t) batches.
    """

    def __init__(
        self,
        dim: int,
        lr: float = 5e-3,
        steps_per_batch: int = 3,
        device: str = "cpu",
    ):
        self.dim = dim
        self.steps_per_batch = steps_per_batch
        self.device = torch.device(device)
        self.omega = torch.nn.Parameter(torch.zeros(dim, dim, device=self.device, dtype=torch.float32))
        self.opt = torch.optim.AdamW([self.omega], lr=lr, weight_decay=1e-4)
        self._q_cached = torch.eye(dim, device=self.device, dtype=torch.float32)

    def _current_q(self) -> torch.Tensor:
        return cayley_retraction(self.omega - self.omega.T)

    def update(self, z0: torch.Tensor, zt: torch.Tensor) -> None:
        with torch.no_grad():
            pairs = _filter_valid_unit_pairs(z0.detach(), zt.detach(), self.device)
        if pairs is None:
            return
        u0, ut = pairs
        if (u0 - ut).abs().max().item() < 1e-7:
            return
        for _ in range(self.steps_per_batch):
            self.opt.zero_grad(set_to_none=True)
            q = self._current_q()
            pred = ut @ q  # Q^T z_t
            loss = (1.0 - (pred * u0).sum(dim=-1)).mean()
            loss.backward()
            self.opt.step()
        with torch.no_grad():
            self._q_cached = self._current_q().detach()

    @torch.no_grad()
    def map_t_to_0(self, zt: torch.Tensor) -> torch.Tensor:
        return _l2_normalize(_l2_normalize(zt.to(self.device)) @ self._q_cached)

    @torch.no_grad()
    def map_0_to_t(self, z0: torch.Tensor) -> torch.Tensor:
        return _l2_normalize(_l2_normalize(z0.to(self.device)) @ self._q_cached.T)
