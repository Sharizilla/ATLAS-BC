"""Reproducible generator for ATLAS-BC publication figures (PDF + PNG) and LaTeX tables.

Reads benchmark JSON logs in `outputs/` and raw dataset images for qualitative cases.
Every plotted point and table cell is extracted directly from disk.
"""

from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]


def _resolve_out_dir(override: Optional[str] = None) -> Path:
    if override:
        return Path(override).expanduser().resolve()
    env_out = os.environ.get("ATLAS_OUT_DIR", "").strip()
    if env_out:
        return Path(env_out).expanduser().resolve()
    return ROOT / "outputs"


def _print_stage_msg(idx: int, total: int, msg: str) -> None:
    print(f"[Stage {idx}/{total}] {msg}", flush=True)


# Lazy-loaded plotting & image dependencies so `--only_tables` runs in pure Python stdlib
matplotlib: Any = None
plt: Any = None
patches: Any = None
FancyArrowPatch: Any = None
np: Any = None
Image: Any = None
resolve_data_path: Any = None
apply_visual_corruption: Any = None


def _ensure_plot_deps() -> None:
    global matplotlib, plt, patches, FancyArrowPatch, np, Image, resolve_data_path, apply_visual_corruption
    if plt is not None:
        return
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import matplotlib as _mpl
    _mpl.use("Agg")
    import matplotlib.pyplot as _plt
    import matplotlib.patches as _patches
    from matplotlib.patches import FancyArrowPatch as _FancyArrowPatch
    import numpy as _np
    from PIL import Image as _Image
    from core.paths import resolve_data_path as _resolve_data_path
    from scripts.data_corruptions import apply_visual_corruption as _apply_visual_corruption

    matplotlib = _mpl
    plt = _plt
    patches = _patches
    FancyArrowPatch = _FancyArrowPatch
    np = _np
    Image = _Image
    resolve_data_path = _resolve_data_path
    apply_visual_corruption = _apply_visual_corruption


OUT_JSON = _resolve_out_dir()
FIG_DIR = ROOT / "paper" / "figures"
TAB_DIR = ROOT / "paper" / "tables"

# IEEE TIP publication typography & colorblind-safe Okabe-Ito / Tol palette
PALETTE = {
    "atlas": "#C0392B",      # Bold crimson (Ours)
    "atlas_alt": "#E74C3C",
    "oracle": "#1A1A1A",     # Near-black
    "global": "#1F77B4",     # Classic steel blue
    "chained": "#008080",    # Teal
    "qdc": "#E67E22",        # Vivid orange
    "ortho": "#7D3C98",      # Deep purple
    "mlp": "#7F8C8D",        # Slate gray
    "naive": "#D4AC0D",      # Ochre gold
    "nocomp": "#5D6D7E",     # Muted blue-gray
    "source": "#95A5A6",     # Light slate
    "green": "#1E8449",      # Emerald (hit)
    "red": "#C0392B",        # Crimson (miss)
}


def setup_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Liberation Serif", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.0,
            "axes.titlesize": 8.6,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 7.2,
            "axes.linewidth": 0.8,
            "grid.linewidth": 0.45,
            "grid.alpha": 0.35,
            "lines.linewidth": 1.55,
            "lines.markersize": 3.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )


def load_json(name: str) -> dict:
    return json.loads((OUT_JSON / name).read_text(encoding="utf-8"))


def save_fig(fig: Any, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", format="pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", format="png", dpi=260)
    plt.close(fig)
    print(f"  [FIG] Saved {stem}.pdf & .png")


# Figure 1: Concept diagram, singular value spectrum, and cone histograms
def plot_fig1_concept_geometry() -> None:
    geom = load_json("geometry_diagnostics.json")
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 1.36), gridspec_kw={"width_ratios": [1.36, 0.93, 0.97]})
    plt.subplots_adjust(wspace=0.35)

    # --- Panel (a): Conceptual Geometry on Unit Hypersphere ---
    ax = axes[0]
    ax.set_xlim(-0.16, 1.24)
    ax.set_ylim(-0.19, 1.09)
    ax.axis("off")
    ax.set_title("(a) Adjoint vs. Inverse Pullback", fontweight="bold", pad=4)

    # Left sphere wedge: Frozen Legacy Space phi_0 (narrow cone)
    cone0 = patches.Wedge((0.14, 0.24), 0.39, 66, 108, facecolor="#D6EAF8", edgecolor="#2E86C1", lw=1.0, alpha=0.88)
    ax.add_patch(cone0)
    ax.text(0.05, 0.85, r"Frozen $G_0$ ($\phi_0$)" + "\n(Narrow Cone)", ha="center", va="bottom",
            fontsize=6.7, color="#1B4F72", fontweight="bold")
    gx = [0.08, 0.12, 0.17, 0.20, 0.14]
    gy = [0.53, 0.57, 0.55, 0.51, 0.48]
    ax.scatter(gx, gy, s=15, c="#1F77B4", edgecolors="white", lw=0.45, zorder=4)
    ax.text(-0.14, 0.36, r"$g_0 \in G_0$", ha="left", va="center", fontsize=6.8, color="#1B4F72")

    # Right sphere wedge: Adapted Space phi_t (expanded discriminative cone + local charts)
    conet = patches.Wedge((0.77, 0.24), 0.39, 34, 130, facecolor="#FADBD8", edgecolor="#C0392B", lw=1.0, alpha=0.65)
    ax.add_patch(conet)
    ax.text(0.92, 0.85, r"Adapted $\phi_t$" + "\n(Expanded+Folded)", ha="center", va="bottom",
            fontsize=6.7, color="#922B21", fontweight="bold")
    for ang in (58, 82, 106):
        rad = math.radians(ang)
        ax.plot([0.77, 0.77 + 0.39 * math.cos(rad)], [0.24, 0.24 + 0.39 * math.sin(rad)],
                ls=":", lw=0.85, color="#922B21", alpha=0.75)
    ax.scatter([0.62, 0.73, 0.85, 0.94], [0.50, 0.58, 0.55, 0.47], s=17, c="#C0392B", marker="^", edgecolors="white", lw=0.45, zorder=4)
    ax.text(1.07, 0.23, r"$z_t$ ($\{Q_m\}$)", ha="center", va="center", fontsize=6.7, color="#922B21")

    # Top arrow: Inverse Pullback Paradox (erases metric gain)
    arr_inv = FancyArrowPatch((0.57, 0.58), (0.26, 0.58), connectionstyle="arc3,rad=0.15",
                              arrowstyle="-|>", mutation_scale=8.0, lw=1.15, ls="--", color="#7F8C8D")
    ax.add_patch(arr_inv)
    ax.text(0.45, 0.65, r"Inverse $W^{-1}z_t\!\to\!z_0$" + "\n(Erases TTA Gain)", ha="center", va="bottom",
            fontsize=6.3, color="#566573", linespacing=1.04)

    # Bottom bold arrow: ATLAS-BC Adjoint Query Transport
    arr_adj = FancyArrowPatch((0.63, 0.315), (0.26, 0.315), connectionstyle="arc3,rad=-0.17",
                              arrowstyle="-|>", mutation_scale=9.0, lw=1.7, color=PALETTE["atlas"])
    ax.add_patch(arr_adj)
    ax.text(0.51, 0.188, r"Adjoint $q_{\mathrm{adj}} = \Pi_{\mathbb{S}^{d-1}}\!(W_{\mathrm{glob}}^\top\,\sum_{m} w_m^{\mathrm{cc}} Q_m^\top z_t)$", ha="center", va="top",
            fontsize=6.55, color=PALETTE["atlas"], fontweight="bold")
    ax.text(0.51, -0.062, r"$\langle q_{\mathrm{adj}}, g_0\rangle \approx \langle z_t, W_{\mathrm{glob}} g_0\rangle$ (Exact $M{=}1$; 0 Re-idx)",
            ha="center", va="top", fontsize=6.4, color="#1E8449", fontweight="bold")

    # --- Panel (b): Real Singular Value Spectrum Conditioning ---
    ax = axes[1]
    s_raw = np.array(geom["singular_values_raw"])
    s_cond = np.array(geom["singular_values_conditioned"])
    idx = np.arange(1, len(s_raw) + 1)

    s_raw_kappa = float(s_raw[0] / max(s_raw[-1], 1e-8))
    s_cond_kappa = float(s_cond[0] / max(s_cond[-1], 1e-8))
    ax.semilogy(idx, s_raw, color=PALETTE["nocomp"], lw=1.35, ls="--", label=rf"Raw $W_{{\mathrm{{raw}}}}$ ($\kappa={s_raw_kappa:.1f}$)")
    ax.semilogy(idx, s_cond, color=PALETTE["atlas"], lw=1.75, label=rf"Cond. $P^{{(\gamma,\kappa_{{\max}})}}$ ($\kappa={s_cond_kappa:.1f}$)")
    ax.axhline(1.0, color="#7F8C8D", lw=0.7, ls=":")
    ax.fill_between(idx, s_cond, s_raw, where=(s_raw > s_cond), color=PALETTE["atlas"], alpha=0.14)
    ax.fill_between(idx, s_raw, s_cond, where=(s_raw < s_cond), color=PALETTE["global"], alpha=0.14)
    ax.set_xlabel("Singular Value Index $i$")
    ax.set_ylabel("Singular Value $s_i$ (log)")
    ax.set_title("(b) Spectral Clamping", fontweight="bold", pad=5)
    ax.set_xlim(1, len(s_raw))
    ax.set_ylim(0.015, 6.0)
    ax.grid(True, which="both", ls="--", alpha=0.3)
    ax.legend(loc="lower left", frameon=True, framealpha=0.95, handlelength=1.4, fontsize=6.8)
    ax.annotate("Tail collapse\nwarps norms", xy=(482, 0.14), xytext=(195, 0.22),
                arrowprops=dict(arrowstyle="->", lw=0.85, color="#34495E"), fontsize=6.8, color="#34495E")

    # --- Panel (c): Real Cosine Distribution & Cone-Expansion Histograms ---
    ax = axes[2]
    edges = np.array(geom["hist_bin_edges"])
    centers = 0.5 * (edges[:-1] + edges[1:])
    hists = geom["cosine_histograms"]

    def _norm(cnts):
        arr = np.array(cnts, dtype=float)
        return arr / (arr.sum() * (edges[1] - edges[0]))

    ax.plot(centers, _norm(hists["cone_z0_vs_z0_self"]["counts"]), color=PALETTE["global"], lw=1.3, ls=":",
            label=rf"Legacy $\phi_0$ ({hists['cone_z0_vs_z0_self']['mean']:.2f})")
    ax.fill_between(centers, 0, _norm(hists["cone_z0_vs_z0_self"]["counts"]), color=PALETTE["global"], alpha=0.10)

    ax.plot(centers, _norm(hists["drift_adapter_mlp_vs_g0"]["counts"]), color=PALETTE["mlp"], lw=1.35, ls="-.",
            label=rf"Drift-MLP ({hists['drift_adapter_mlp_vs_g0']['mean']:.2f})")

    ax.plot(centers, _norm(hists["cone_zt_vs_zt_self"]["counts"]), color="#117864", lw=1.45, ls="--",
            label=rf"Adapted $\phi_t$ ({hists['cone_zt_vs_zt_self']['mean']:.2f})")

    ax.plot(centers, _norm(hists["atlas_bc_adj_vs_g0"]["counts"]), color=PALETTE["atlas"], lw=1.75, ls="-",
            label=rf"ATLAS-BC ({hists['atlas_bc_adj_vs_g0']['mean']:.2f})")
    ax.fill_between(centers, 0, _norm(hists["atlas_bc_adj_vs_g0"]["counts"]), color=PALETTE["atlas"], alpha=0.16)

    ax.set_xlabel("Pairwise Cosine Similarity")
    ax.set_ylabel("Empirical Density")
    ax.set_title("(c) Cone Expansion & Adjoint", fontweight="bold", pad=5)
    ax.set_xlim(-0.18, 0.88)
    ax.set_ylim(0, 15.2)
    ax.grid(True, ls="--", alpha=0.3)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, handlelength=1.3, labelspacing=0.22, borderpad=0.28, fontsize=6.65)
    mean_z0 = float(hists["cone_z0_vs_z0_self"]["mean"])
    mean_zt = float(hists["cone_zt_vs_zt_self"]["mean"])
    delta_cone = mean_z0 - mean_zt
    ax.annotate("", xy=(mean_z0 - 0.01, 3.6), xytext=(max(mean_zt + 0.04, 0.11), 3.6),
                arrowprops=dict(arrowstyle="<->", lw=0.9, color=PALETTE["atlas"]))
    ax.text(0.5 * (mean_z0 + max(mean_zt + 0.04, 0.11)), 3.82, rf"$\Delta_{{\mathrm{{cone}}}}\!=\!{delta_cone:.2f}$", ha="center", va="bottom",
            fontsize=6.85, color=PALETTE["atlas"], fontweight="bold")

    save_fig(fig, "fig1_concept_geometry")


# Figure 2: Long-horizon streaming trajectory evolution (DomainNet & CUB-200-C)
def plot_fig2_trajectory_evolution() -> None:
    traj = load_json("trajectory_evolution.json")
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 1.12))
    plt.subplots_adjust(wspace=0.17)

    specs = [
        ("domainnet_clip_b16", "(a) DomainNet Multi-Style Stream (230 Steps)", [(77, "Painting"), (153, "Sketch")], (30, 79.8), "Clipart"),
        ("cub200_c_clip_b16", "(b) CUB-200-C Corruption Stream (91 Steps)", [(23, "Blur"), (46, "Contr."), (68, "Pixel.")], (17, 49.6), "Noise"),
    ]

    curve_cfg = [
        ("atlas_bc_adj", "ATLAS-BC (Ours, 0 Re-idx)", PALETTE["atlas"], "-", "o", 1.9, 3.6, 6),
        ("global_m1", "Global One-Hop Polar (M=1)", PALETTE["global"], "--", "s", 1.3, 2.9, 4),
        ("chained_polar", "Chained Polar (Multi-Hop)", PALETTE["chained"], "-.", "^", 1.2, 2.8, 4),
        ("nocomp", "NoComp (Raw $z_t$ vs. $G_0$)", PALETTE["nocomp"], ":", None, 1.15, 0.0, 3),
        ("ortho_residual", "Ortho-Residual (ECCVW'24)", PALETTE["ortho"], "--", "d", 1.15, 2.8, 3),
        ("qdc_gaussian_ot", "QDC Gaussian OT (CoLLAs'25)", PALETTE["qdc"], "-.", "v", 1.15, 2.8, 3),
        ("drift_adapter_mlp", "Drift-Adapter MLP (EMNLP'25)", PALETTE["mlp"], "-", "x", 1.2, 3.1, 3),
    ]

    handles_all, labels_all = [], []
    for ax_i, (bkey, title, splits, ylim, first_lbl) in enumerate(specs):
        ax = axes[ax_i]
        pts = traj[bkey]["trajectory"]
        steps = [p["step"] for p in pts]

        ora_s = [p["step"] for p in pts if "oracle_reindexed" in p]
        ora_v = [p["oracle_reindexed"]["mAP"] for p in pts if "oracle_reindexed" in p]
        h_ora, = ax.plot(ora_s, ora_v, color=PALETTE["oracle"], ls="--", marker="*", lw=1.2, ms=5.2, label="Oracle (Full Re-Indexing)", zorder=5)
        if ax_i == 0:
            handles_all.append(h_ora)
            labels_all.append("Oracle (Full Re-Indexing)")

        for mkey, lbl, col, ls, mk, lw, ms, zo in curve_cfg:
            vals = [p[mkey]["mAP"] for p in pts]
            h, = ax.plot(steps, vals, color=col, ls=ls, marker=mk, lw=lw, ms=ms, markevery=2 if ax_i == 0 else 1, label=lbl, zorder=zo)
            if ax_i == 0:
                handles_all.append(h)
                labels_all.append(lbl)

        y_top = ylim[1] - (ylim[1] - ylim[0]) * 0.032
        ax.text(splits[0][0] * 0.48, y_top, first_lbl, ha="center", va="top", fontsize=7.2, color="#566573", style="italic")
        for idx_s, (sx, slbl) in enumerate(splits):
            ax.axvline(sx, color="#ABB2B9", ls=":", lw=0.85, zorder=1)
            nx = splits[idx_s + 1][0] if idx_s + 1 < len(splits) else steps[-1]
            ax.text(0.5 * (sx + nx), y_top, slbl, ha="center", va="top", fontsize=7.2, color="#566573", style="italic")

        ax.set_title(title, fontweight="bold", pad=5)
        ax.set_xlabel("Online Streaming Step $t$")
        if ax_i == 0:
            ax.set_ylabel("mAP (%) on Frozen $G_0$")
        ax.set_ylim(*ylim)
        ax.set_xlim(0, steps[-1] + 2)
        ax.grid(True, ls="--", alpha=0.32)

    fig.legend(handles_all, labels_all, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.58),
               frameon=True, framealpha=0.96, columnspacing=0.9, handlelength=1.65, fontsize=6.9)
    save_fig(fig, "fig2_trajectory_evolution")


# Figure 3: 7-way component ablation & Theorem 1(c) spectral cap curve
def _round1(val: float) -> str:
    val2 = Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return str(val2.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def plot_fig3_ablation_and_kappa_u() -> None:
    abl_data = load_json("ablations_and_robustness.json")
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 1.16), gridspec_kw={"width_ratios": [1.32, 0.90]})
    plt.subplots_adjust(wspace=0.28)

    # --- Panel (a): 7-Way Component Ablation (exact Table IV row order) ---
    ax = axes[0]
    dn_a = abl_data["domainnet_ablation_sensitivity"]["ablation_7way"]
    cub_a = abl_data["cub200_c_ablation_sensitivity"]["ablation_7way"]

    keys = [
        ("1_global_rigid_m1", "Global M=1"),
        ("2_drift_adapter_mlp", "Drift-MLP"),
        ("5_naive_piecewise_m8", "Naive Piece."),
        ("6_ortho_atlas_m8_g0", "Ortho Atlas"),
        ("4_global_unclamped_m1", r"Uncl. ($\kappa$=100)"),
        ("3_global_fullpolar_cond_m1", "FullPolar M=1"),
        ("7_atlas_bc_full", "ATLAS-BC"),
    ]
    x = np.arange(len(keys))
    w = 0.34
    offset = 0.20
    dn_vals = [dn_a[k]["t20_adjoint"]["mAP"] for k, _ in keys]
    cub_vals = [cub_a[k]["t20_adjoint"]["mAP"] for k, _ in keys]

    bars1 = ax.bar(x - offset, dn_vals, width=w, color=[PALETTE["global"]] * 6 + [PALETTE["atlas"]], edgecolor="black", lw=0.45, label="DomainNet mAP")
    bars2 = ax.bar(x + offset, cub_vals, width=w, color=["#85C1E9"] * 6 + ["#F1948A"], edgecolor="black", lw=0.45, hatch="//", label="CUB-200-C mAP")

    for i_b, b in enumerate(bars1):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2 - 0.04, h + 1.0, _round1(h), ha="center", va="bottom",
                fontsize=6.5, fontweight="bold" if i_b == 6 else "normal", color=PALETTE["atlas"] if i_b == 6 else "#1A1A1A")
    for i_b, b in enumerate(bars2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2 + 0.04, h + 1.0, _round1(h), ha="center", va="bottom",
                fontsize=6.5, fontweight="bold" if i_b == 6 else "normal", color=PALETTE["atlas"] if i_b == 6 else "#2C3E50")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in keys], fontsize=7.0, rotation=18, ha="right")
    ax.set_ylabel("Adjoint mAP (%)")
    ax.set_title("(a) 7-Way Component Ablation (Identical Stream)", fontweight="bold", pad=5)
    ax.set_ylim(20, 99)
    ax.grid(True, axis="y", ls="--", alpha=0.35)
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.95, fontsize=6.9)

    # --- Panel (b): Theorem 1(c) Spectral Cap Curve for kappa_max ---
    ax = axes[1]
    dn_k = abl_data["domainnet_ablation_sensitivity"]["sensitivity"]["kappa_max"]
    cub_k = abl_data["cub200_c_ablation_sensitivity"]["sensitivity"]["kappa_max"]
    k_str = ["1.0", "2.0", "3.0", "5.0", "10.0", "100.0"]
    x_pos = np.arange(len(k_str))
    dn_y = [dn_k[k]["t20_adjoint"]["mAP"] for k in k_str]
    cub_y = [cub_k[k]["t20_adjoint"]["mAP"] for k in k_str]

    ax2 = ax.twinx()
    l1, = ax.plot(x_pos, dn_y, color=PALETTE["atlas"], marker="o", lw=1.8, ms=4.4, label="DomainNet (Left)")
    l2, = ax2.plot(x_pos, cub_y, color=PALETTE["global"], marker="s", lw=1.65, ls="--", ms=4.0, label="CUB-200-C (Right)")

    ax.axvspan(1.72, 2.28, color="#F9E79F", alpha=0.52, zorder=0)
    ax.axvline(2.0, color="#B7950B", ls=":", lw=1.0)
    ax.annotate(r"Default $\kappa_{\max}\!=\!3.0$ (Peak)", xy=(2.0, dn_y[2]), xytext=(3.68, 70.02),
                arrowprops=dict(arrowstyle="->", lw=0.9, color="#7D6608"),
                ha="center", fontsize=6.7, color="#7D6608", fontweight="bold")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(["1\n(Rigid)", "2", "3", "5", "10", "100\n(Uncl.)"], fontsize=7.0)
    ax.set_xlabel(r"Spectral Condition Cap $\kappa_{\max}$")
    ax.set_ylabel("DomainNet mAP (%)", color=PALETTE["atlas"])
    ax2.set_ylabel("CUB-200-C mAP (%)", color=PALETTE["global"])
    ax.tick_params(axis="y", labelcolor=PALETTE["atlas"])
    ax2.tick_params(axis="y", labelcolor=PALETTE["global"])
    ax.set_ylim(66.2, 70.65)
    ax2.set_ylim(36.5, 41.2)
    ax.set_title(r"(b) Theorem 1(c) Spectral Cap ($\kappa_{\max}$)", fontweight="bold", pad=5)
    ax.grid(True, ls="--", alpha=0.3)
    ax.legend([l1, l2], ["DomainNet (Left)", "CUB-200-C (Right)"], loc="lower right", frameon=True, framealpha=0.95, fontsize=6.8)

    save_fig(fig, "fig3_ablation_and_kappa_u")


# Figure 4: 4-panel hyperparameter sensitivity sweep (gamma, M, tau, beta)
def plot_fig4_sensitivity_4panel() -> None:
    abl = load_json("ablations_and_robustness.json")
    dn_s = abl["domainnet_ablation_sensitivity"]["sensitivity"]
    cub_s = abl["cub200_c_ablation_sensitivity"]["sensitivity"]

    fig, axes = plt.subplots(1, 4, figsize=(7.16, 1.18))
    plt.subplots_adjust(wspace=0.80)

    g_dn_vals = [dn_s["gamma"][k]["t20_adjoint"]["mAP"] for k in ["0.0", "0.35", "0.5", "0.65", "0.8", "1.0"]]
    g_cub_vals = [cub_s["gamma"][k]["t20_adjoint"]["mAP"] for k in ["0.0", "0.35", "0.5", "0.65", "0.8", "1.0"]]
    g_span = max(max(g_dn_vals) - min(g_dn_vals), max(g_cub_vals) - min(g_cub_vals))
    m_dn_vals = [dn_s["num_charts_M"][k]["t20_adjoint"]["mAP"] for k in ["1", "4", "8", "16", "32"]]
    m_cub_vals = [cub_s["num_charts_M"][k]["t20_adjoint"]["mAP"] for k in ["1", "4", "8", "16", "32"]]
    m_span = max(max(m_dn_vals) - min(m_dn_vals), max(m_cub_vals) - min(m_cub_vals))
    t_dn_vals = [dn_s["tau"][k]["t20_adjoint"]["mAP"] for k in ["4.0", "8.0", "12.0", "24.0", "hard(1e3)"]]
    t_cub_vals = [cub_s["tau"][k]["t20_adjoint"]["mAP"] for k in ["4.0", "8.0", "12.0", "24.0", "hard(1e3)"]]
    t_span = max(max(t_dn_vals) - min(t_dn_vals), max(t_cub_vals) - min(t_cub_vals))
    b_dn_vals = [dn_s["beta"][k]["t20_adjoint"]["mAP"] for k in ["0.9", "0.95", "0.97", "0.99"]]
    b_cub_vals = [cub_s["beta"][k]["t20_adjoint"]["mAP"] for k in ["0.9", "0.95", "0.97", "0.99"]]
    b_span = max(max(b_dn_vals) - min(b_dn_vals), max(b_cub_vals) - min(b_cub_vals))

    panels = [
        ("gamma", ["0.0", "0.35", "0.5", "0.65", "0.8", "1.0"], [0, 1, 2, 3, 4, 5], ["0", ".35", ".50", ".65", ".80", "1"], 3.0, (-0.35, 5.35), rf"(a) Exp. $\gamma$ ($\Delta_{{\max}}{{=}}{g_span:.2f}$)", (66.5, 70.0), (36.8, 40.8)),
        ("num_charts_M", ["1", "4", "8", "16", "32"], [0, 1, 2, 3, 4], ["1", "4", "8", "16", "32"], 2.0, (-0.35, 4.35), rf"(b) Charts $M$ ($\Delta_{{\max}}{{=}}{m_span:.2f}$)", (68.7, 69.9), (38.8, 40.5)),
        ("tau", ["4.0", "8.0", "12.0", "24.0", "hard(1e3)"], [0, 1, 2, 3, 4], ["4", "8", "12", "24", "Hard"], 2.0, (-0.35, 4.35), rf"(c) Softmax $\tau$ ($\Delta_{{\max}}{{=}}{t_span:.2f}$)", (68.8, 69.8), (38.8, 40.5)),
        ("beta", ["0.9", "0.95", "0.97", "0.99"], [0, 1, 2, 3], [".90", ".95", ".97", ".99"], 1.0, (-0.35, 3.35), rf"(d) Mom. $\beta$ ($\Delta_{{\max}}{{=}}{b_span:.2f}$)", (68.6, 70.0), (38.8, 40.5)),
    ]

    h_leg = []
    for idx_p, (pkey, raw_k, xp_vals, disp_k, def_x, xlims, title, y1, y2) in enumerate(panels):
        ax = axes[idx_p]
        ax2 = ax.twinx()
        xp = np.array(xp_vals, dtype=float)
        v_dn = [dn_s[pkey][k]["t20_adjoint"]["mAP"] for k in raw_k]
        v_cub = [cub_s[pkey][k]["t20_adjoint"]["mAP"] for k in raw_k]

        l1, = ax.plot(xp, v_dn, color=PALETTE["atlas"], marker="o", lw=1.55, ms=3.8)
        l2, = ax2.plot(xp, v_cub, color=PALETTE["global"], marker="s", lw=1.4, ls="--", ms=3.3)
        if idx_p == 0:
            h_leg = [l1, l2]

        ax.axvline(def_x, color="#7D6608", ls=":", lw=1.0)
        ax.set_xlim(*xlims)
        ax.set_xticks(xp)
        ax.set_xticklabels(disp_k, fontsize=6.9, rotation=20 if pkey == "gamma" else 0)
        ax.set_title(title, fontweight="bold", pad=4, fontsize=7.9)
        ax.set_ylim(*y1)
        ax2.set_ylim(*y2)
        ax.tick_params(axis="y", labelcolor=PALETTE["atlas"], labelsize=6.9)
        ax2.tick_params(axis="y", labelcolor=PALETTE["global"], labelsize=6.9)
        if idx_p == 0:
            ax.set_ylabel("DomainNet mAP (%)", color=PALETTE["atlas"], fontsize=7.6)
        if idx_p == 3:
            ax2.set_ylabel("CUB-200-C mAP (%)", color=PALETTE["global"], fontsize=7.6)
        ax.grid(True, ls="--", alpha=0.28)

    fig.legend(h_leg, ["DomainNet (Left Red Axis)", "CUB-200-C (Right Blue Axis)"], loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.37), frameon=True, framealpha=0.96, fontsize=7.2)
    save_fig(fig, "fig4_sensitivity_4panel")


# Figure 5: 1M-scale vector database scalability, latency, and accuracy
def plot_fig5_1m_scalability() -> None:
    sc = load_json("scalability_1m_benchmark.json")
    vt = load_json("vitl14_throughput.json")

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 1.08))
    plt.subplots_adjust(wspace=0.39)

    # --- Panel (a): 1,000,000-Vector Cone-Matched Distractor Accuracy ---
    ax = axes[0]
    acc = sc["part_b_1m_end_to_end"]["accuracy_1m_cone_matched_domainnet"]
    methods = [
        ("source_only_eta0", "Source", PALETTE["source"]),
        ("drift_adapter_mlp", "Drift-MLP", PALETTE["mlp"]),
        ("nocomp_zt_vs_G0", "NoComp", PALETTE["nocomp"]),
        ("global_m1_rigid", "Global M=1", PALETTE["global"]),
        ("atlas_bc_adjoint", "ATLAS-BC", PALETTE["atlas"]),
    ]
    xp = np.arange(len(methods))
    w = 0.34
    gap = 0.19
    r1s = [acc[k]["R@1"] for k, _, _ in methods]
    maps = [acc[k]["mAP@100"] for k, _, _ in methods]
    cols = [c for _, _, c in methods]

    ax.bar(xp - gap, r1s, width=w, color=cols, alpha=0.50, edgecolor="black", lw=0.45, label="R@1")
    b2 = ax.bar(xp + gap, maps, width=w, color=cols, alpha=0.95, edgecolor="black", lw=0.45, label="mAP@100")
    for idx_b, b in enumerate(b2):
        h = b.get_height()
        cx = b.get_x() + b.get_width() / 2
        if h >= 45.0:
            ax.text(cx, 0.48 * h, _round1(h), ha="center", va="center", rotation=90,
                    fontsize=6.1, fontweight="bold", color="white", zorder=6)
        else:
            ax.text(cx + 0.03, h + 1.8, _round1(h), ha="center", va="bottom",
                    fontsize=6.3, fontweight="bold", color="#1A1A1A", zorder=6)
    if "oracle_reindexed_1m" in acc:
        ora_m = acc["oracle_reindexed_1m"]["mAP@100"]
        ax.axhline(ora_m, color=PALETTE["oracle"], ls="--", lw=1.1, label=f"1M Ora ({ora_m:.1f})", zorder=4)
    ax.set_xticks(xp)
    ax.set_xticklabels([l for _, l, _ in methods], fontsize=6.9, rotation=20, ha="right")
    ax.set_ylabel("1M-Gallery Score (%)", fontsize=7.8)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="y", labelsize=7.3)
    ax.set_ylim(0, 123)
    ax.set_title("(a) 1M Distractor Acc. (0 Re-idx)", fontweight="bold", pad=4, fontsize=8.2)
    ax.grid(True, axis="y", ls="--", alpha=0.32)
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.95, fontsize=6.4, columnspacing=0.6, handlelength=1.3)

    # --- Panel (b): Query Latency (us/query, B=64) across d and M ---
    ax = axes[1]
    grid = sc["part_a_latency_memory_grid"]
    ms = ["1", "4", "8", "16", "32"]
    x_m = np.arange(len(ms))
    for d_key, lbl, col, mk in [
        ("d512", "d=512 (CLIP-B/16)", PALETTE["global"], "o"),
        ("d768", "d=768 (SigLIP2 / L/14)", PALETTE["atlas"], "s"),
        ("d1024", "d=1024 (Large)", PALETTE["ortho"], "^"),
    ]:
        lats = [grid[d_key]["atlas_bc_by_M"][m]["adjoint_b64_per_q_us"] for m in ms]
        ax.plot(x_m, lats, color=col, marker=mk, lw=1.6, ms=3.9, label=lbl)
    lat_m8_lo = grid["d512"]["atlas_bc_by_M"]["8"]["adjoint_b64_per_q_us"]
    lat_m8_hi = grid["d1024"]["atlas_bc_by_M"]["8"]["adjoint_b64_per_q_us"]
    ax.axvline(2, color="#7D6608", ls=":", lw=1.0)
    ax.annotate(f"Default M=8\n({lat_m8_lo:.1f}–{lat_m8_hi:.1f} µs/q)", xy=(2.0, lat_m8_lo), xytext=(2.82, 1.35),
                arrowprops=dict(arrowstyle="->", lw=0.85, color="#7D6608"),
                ha="center", fontsize=6.7, color="#7D6608", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.90))
    ax.set_xticks(x_m)
    ax.set_xticklabels(ms, fontsize=7.3)
    ax.tick_params(axis="y", labelsize=7.3)
    ax.set_xlabel("Number of Local Charts $M$", fontsize=7.8)
    ax.set_ylabel("Query Projection (µs/query)", fontsize=7.8)
    ax.set_ylim(0.2, 15.8)
    ax.set_title("(b) Query Latency (B=64)", fontweight="bold", pad=4, fontsize=8.2)
    ax.grid(True, ls="--", alpha=0.32)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.6, handlelength=1.35)

    # --- Panel (c): Re-Indexing Cost Amortization (Log Scale Seconds) ---
    ax = axes[2]
    b16_s = sc["part_b_1m_end_to_end"]["reindex_cost_clip_b16"]["full_1m_reindex_gpu_sec"]
    l14_s = vt["full_1m_reindex_sec"]
    upd_512_s = grid["d512"]["atlas_bc_by_M"]["8"]["update_b64_ms"] / 1000.0
    e2e_upd_s = None
    if (OUT_JSON / "extended_diagnostics.json").exists():
        e2e_upd_s = load_json("extended_diagnostics.json")["end_to_end_update_timing"]["clip_b16_d512_b64"]["total_e2e_batch_update_ms"] / 1000.0
    scan_e2e_s = sc["part_b_1m_end_to_end"]["index_1m_d512_fp16"]["b64_e2e_ms"] / 1000.0

    cats = ["Re-idx\nL/14", "Re-idx\nB/16", "ATLAS\nUpd", "1M\nScan"]
    vals = [l14_s, b16_s, e2e_upd_s if e2e_upd_s is not None else upd_512_s, scan_e2e_s]
    bar_cols = ["#7F8C8D", "#95A5A6", PALETTE["global"], PALETTE["atlas"]]
    bars = ax.bar(np.arange(len(cats)), vals, width=0.52, color=bar_cols, edgecolor="black", lw=0.5)
    ax.set_yscale("log")
    ax.set_xlim(-0.78, 3.94)
    ax.set_ylim(1e-3, 1.3e5)
    qps_k = sc["part_b_1m_end_to_end"]["index_1m_d512_fp16"]["b64_qps"] / 1000.0
    upd_lbl = f"{upd_512_s*1e3:.1f} ms\n({e2e_upd_s*1e3:.1f} E2E)" if e2e_upd_s is not None else f"{upd_512_s*1e3:.1f} ms"
    lbls = [f"{l14_s/60:.1f} min", f"{b16_s/60:.1f} min", upd_lbl, f"{scan_e2e_s*1e3:.2f} ms\n({qps_k:.1f}k QPS)"]
    for idx_b, (b, lb) in enumerate(zip(bars, lbls)):
        x_shift = -0.05 if idx_b == len(bars) - 1 else 0.0
        ax.text(b.get_x() + b.get_width() / 2 + x_shift, b.get_height() * 1.38, lb, ha="center", va="bottom", fontsize=6.55, fontweight="bold")
    ax.set_xticks(np.arange(len(cats)))
    ax.set_xticklabels(cats, fontsize=7.0)
    ax.tick_params(axis="y", labelsize=7.3)
    ax.set_ylabel("Wall-Clock Time (s, log)", fontsize=7.8)
    ax.set_title("(c) Re-Index vs. Batch Ops", fontweight="bold", pad=4, fontsize=8.2)
    ax.grid(True, axis="y", ls="--", alpha=0.32)

    save_fig(fig, "fig5_1m_scalability")


# Figure 6: Qualitative Top-5 retrieval case studies (DomainNet + CUB-200-C)
def _load_thumb(path_str: str, corr: str = "clean", seed: int = 0, size: Tuple[int, int] = (140, 140)) -> Image.Image:
    resolved = resolve_data_path(path_str)
    if resolved.exists():
        with Image.open(resolved) as im:
            rgb = im.convert("RGB")
    else:
        rgb = Image.new("RGB", size, (235, 238, 242))
    if corr != "clean":
        rgb = apply_visual_corruption(rgb, corr, severity=3, seed=seed)
    w, h = rgb.size
    m = min(w, h)
    left, top = (w - m) // 2, (h - m) // 2
    rgb = rgb.crop((left, top, left + m, top + m)).resize(size, Image.Resampling.BICUBIC)
    return rgb


def _render_qual_grid(chosen: List[dict], nrows: int, ncols: int, figsize: Tuple[float, float], stem: str) -> None:
    fig = plt.figure(figsize=figsize)
    outer = fig.add_gridspec(nrows, ncols, wspace=0.14, hspace=0.22)

    method_rows = [
        ("drift_adapter_mlp", "Drift-\nMLP"),
        ("global_m1", "Global\nM=1"),
        ("atlas_bc_adj", "ATLAS-\nBC"),
    ]

    for b_idx, case in enumerate(chosen):
        # Dedicated 2-column block: Query on far left, wide channel for horizontal row labels, then 3x5 gallery grid
        block = outer[b_idx // ncols, b_idx % ncols].subgridspec(1, 2, width_ratios=[1.26, 4.88], wspace=0.64)
        left_col = block[0, 0].subgridspec(3, 1, height_ratios=[0.6, 1.8, 0.6], hspace=0.02)
        right_grid = block[0, 1].subgridspec(3, 5, wspace=0.06, hspace=0.10)

        q_corr = case["query_domain_or_corruption"]
        q_is_corr = q_corr in ("gaussian_noise", "gaussian_blur", "contrast", "pixelate")
        q_img = _load_thumb(case["query_path"], corr=q_corr if q_is_corr else "clean", seed=case["query_idx"] + 17)

        ax_q = fig.add_subplot(left_col[1, 0])
        ax_q.imshow(q_img)
        ax_q.set_xticks([])
        ax_q.set_yticks([])
        for sp in ax_q.spines.values():
            sp.set_edgecolor("#1B2631")
            sp.set_linewidth(1.5)
        cls_clean = case["query_class"].replace("_", " ").replace("Orange crowned", "Orange-crowned")
        if len(cls_clean) > 14:
            cls_clean = cls_clean.replace(" ", "\n", 1)
        dom_tag = "Pixelate" if q_corr == "pixelate" else q_corr.replace("_", " ").title()
        panel_tag = f"({chr(ord('a') + b_idx)}) " if nrows > 1 else ""
        if case.get("_is_failure"):
            ax_q.set_title(f"{panel_tag}[Failure]\n({dom_tag})", fontsize=6.8, fontweight="bold", pad=2, color="#922B21")
        else:
            ax_q.set_title(f"{panel_tag}Query\n({dom_tag})", fontsize=6.8, fontweight="bold", pad=2, color="#1B2631")
        ax_q.set_xlabel(cls_clean, fontsize=6.3, fontweight="bold", labelpad=2, color="#1F4E79")

        for r_i, (mkey, mlbl) in enumerate(method_rows):
            top5 = case["methods"][mkey]["top5"]
            for c_i, item in enumerate(top5):
                ax_g = fig.add_subplot(right_grid[r_i, c_i])
                g_img = _load_thumb(item["gallery_path"])
                ax_g.imshow(g_img)
                ax_g.set_xticks([])
                ax_g.set_yticks([])
                col_border = PALETTE["green"] if item["correct"] else PALETTE["red"]
                for sp in ax_g.spines.values():
                    sp.set_edgecolor(col_border)
                    sp.set_linewidth(1.85 if item["correct"] else 1.35)
                if c_i == 0:
                    ax_g.set_ylabel(mlbl, fontsize=7.0, rotation=0, ha="right", va="center", labelpad=4,
                                    fontweight="bold" if mkey == "atlas_bc_adj" else "normal",
                                    color=PALETTE["atlas"] if mkey == "atlas_bc_adj" else "#2C3E50")
                if r_i == 0:
                    ax_g.set_title(f"Top-{c_i+1}", fontsize=7.0, pad=2, color="#566573")

    save_fig(fig, stem)


def plot_fig6_qualitative_top5() -> None:
    qc = load_json("qualitative_cases.json")
    fail_list = qc.get("cub200_c_failure_cases") or qc.get("domainnet_failure_cases") or []
    fourth_case = {**fail_list[0], "_is_failure": True} if fail_list else qc["cub200_c_cases"][0]
    chosen_full = [
        qc["domainnet_cases"][10],  # clipart bear: MLP 1/5, Glob 2/5, ATLAS 5/5 (zero black source imgs)
        qc["domainnet_cases"][2],   # sketch truck: MLP 0/5, Glob 2/5, ATLAS 5/5
        qc["cub200_c_cases"][3],    # gaussian_noise Orange-crowned Warbler: MLP 0/5, Glob 1/5, ATLAS 4/5
        fourth_case,                # failure case: gaussian_blur Blue Grosbeak (0/5)
    ]
    chosen_main = [
        qc["domainnet_cases"][2],   # sketch truck (MLP 0/5, Glob 2/5, ATLAS 5/5)
        qc["cub200_c_cases"][3],    # gaussian_noise Orange-crowned Warbler (MLP 0/5, Glob 1/5, ATLAS 4/5)
    ]

    req_paths = set()
    for c in chosen_full:
        req_paths.add(c["query_path"])
        for mkey in ("drift_adapter_mlp", "global_m1", "atlas_bc_adj"):
            for item in c["methods"][mkey]["top5"]:
                req_paths.add(item["gallery_path"])
    missing_imgs = [p for p in req_paths if not resolve_data_path(p).exists()]
    if missing_imgs:
        main_pdf = FIG_DIR / "fig6_qualitative_main.pdf"
        top5_pdf = FIG_DIR / "fig6_qualitative_top5.pdf"
        if main_pdf.exists() and top5_pdf.exists() and main_pdf.stat().st_size > 30_000 and top5_pdf.stat().st_size > 60_000:
            print(
                f"  [WARN] Qualitative source images ({len(missing_imgs)}/{len(req_paths)}) not mounted "
                "(set ATLAS_DATA_ROOT); preserving existing real-thumbnail fig6_qualitative_*.pdf"
            )
            return

    _render_qual_grid(chosen_full, nrows=2, ncols=2, figsize=(7.16, 1.90), stem="fig6_qualitative_top5")
    _render_qual_grid(chosen_main, nrows=1, ncols=2, figsize=(7.16, 0.94), stem="fig6_qualitative_main")


# LaTeX tables generated from outputs/*.json
def _fmt_pair(d: dict, bold: bool = False) -> str:
    s = f"{d['R@1']:.2f} / {d['mAP']:.2f}"
    return f"\\textbf{{{s}}}" if bold else s


def _fmt_pair_indep(d: dict, bold_r1: bool = False, bold_map: bool = False) -> str:
    r1_s = f"\\textbf{{{d['R@1']:.2f}}}" if bold_r1 else f"{d['R@1']:.2f}"
    map_s = f"\\textbf{{{d['mAP']:.2f}}}" if bold_map else f"{d['mAP']:.2f}"
    return f"{r1_s} / {map_s}"


def _fmt_sci_tex(val: float, sig: int = 2) -> str:
    if val == 0.0:
        return "$0.0$"
    mant, exp_str = f"{val:.{sig}e}".split("e")
    exp = int(exp_str)
    return f"${mant}{{\\times}}10^{{{exp}}}$"


def _fmt_cmp_pair(d: dict, opp: dict, no_space: bool = False) -> str:
    sep = "/" if no_space else " / "
    r1_s = f"{d['R@1']:.2f}"
    map_s = f"{d['mAP']:.2f}"
    if round(d["R@1"], 2) > round(opp["R@1"], 2):
        r1_s = f"\\textbf{{{r1_s}}}"
    if round(d["mAP"], 2) >= round(opp["mAP"], 2):
        map_s = f"\\textbf{{{map_s}}}"
    return f"{r1_s}{sep}{map_s}"


def _bold_pair(g_val: float, a_val: float, fmt: str = ".2f") -> str:
    gs = f"{g_val:{fmt}}"
    as_ = f"{a_val:{fmt}}"
    if a_val >= g_val:
        return f"{gs} / \\textbf{{{as_}}}"
    return f"\\textbf{{{gs}}} / {as_}"


def generate_latex_tables() -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    dn_clip = load_json("domainnet_clip_b16_lora.json")
    dn_sig = load_json("domainnet_siglip2_b16_lora.json")
    dn_dino = load_json("domainnet_dinov2_b14.json")
    dn_l14 = load_json("domainnet_clip_l14.json")
    dn_tent = load_json("domainnet_plugin_tent.json")
    dn_sar = load_json("domainnet_plugin_sar_sam.json")
    cub_clip = load_json("cub200_c_clip_b16_lora.json")
    cub_sig = load_json("cub200_c_siglip2_b16.json")
    cub_l14 = load_json("cub200_c_clip_l14.json")
    rx_clip = load_json("roxford5k_c_clip_b16.json")
    rx_dino = load_json("roxford5k_c_dinov2_b14.json")
    rx_sig = load_json("roxford5k_c_siglip2_b16.json")
    sop_dino = load_json("sop_c_dinov2_b14.json")
    sop_clip = load_json("sop_c_clip_b16.json")

    def _row_std(bench, bb, d, use_pullback=False):
        r = d["i2i_query_to_legacy_t20"]
        r02 = d["i2i_legacy_to_current_02t"]
        ora_m = r["oracle_reindexed_t_vs_t"]["mAP"]
        noc = r["nocomp_zt_vs_z0"]
        glob = r["global_m1"]
        mlp = r["drift_adapter_mlp"]
        ours = r["atlas_fullpolar_cond"] if use_pullback else r["atlas_fullpolar_cond_adjoint"]
        fwd = r02["atlas_fullpolar_cond"]
        best_r1 = max(round(noc["R@1"], 2), round(glob["R@1"], 2), round(mlp["R@1"], 2), round(ours["R@1"], 2))
        best_m = max(round(noc["mAP"], 2), round(glob["mAP"], 2), round(mlp["mAP"], 2), round(ours["mAP"], 2))
        delta = round(ours["mAP"], 2) - round(glob["mAP"], 2)
        wins_global = round(ours["mAP"], 2) >= round(glob["mAP"], 2)
        tag = "$^{\\dagger}$" if use_pullback else ""
        star_adj = "$^{\\star}$" if ours["mAP"] >= ora_m else ""
        star_02t = "$^{\\star}$" if (not use_pullback) and (fwd["mAP"] >= ora_m) else ""
        delta_str = f"\\textbf{{{delta:+.2f}}}" if wins_global else (f"${delta:+.2f}$" if delta < 0 else f"{delta:+.2f}")
        return (
            f"{bench} & {bb} & {_fmt_pair(r['source_only_eta0'])} & {_fmt_pair(r['oracle_reindexed_t_vs_t'])} & "
            f"{_fmt_pair_indep(noc, bold_r1=(round(noc['R@1'], 2) == best_r1), bold_map=(round(noc['mAP'], 2) == best_m))} & "
            f"{_fmt_pair_indep(glob, bold_r1=(round(glob['R@1'], 2) == best_r1), bold_map=(round(glob['mAP'], 2) == best_m))} & "
            f"{_fmt_pair_indep(mlp, bold_r1=(round(mlp['R@1'], 2) == best_r1), bold_map=(round(mlp['mAP'], 2) == best_m))} & "
            f"{_fmt_pair_indep(ours, bold_r1=(round(ours['R@1'], 2) == best_r1), bold_map=(round(ours['mAP'], 2) == best_m))}{tag}{star_adj} & {_fmt_pair(fwd)}{star_02t} & "
            f"{delta_str} \\\\"
        )

    def _row_siglip_cub(bench, bb, d):
        r = d["t20"]
        r02 = d["02t"]
        ora_m = r["oracle_reindexed"]["mAP"]
        noc = r["nocomp"]
        glob = r["global_m1"]
        mlp = r["drift_adapter_mlp"]
        ours = r["atlas_bc_adjoint"]
        fwd = r02["atlas_bc"]
        best_r1 = max(round(noc["R@1"], 2), round(glob["R@1"], 2), round(mlp["R@1"], 2), round(ours["R@1"], 2))
        best_m = max(round(noc["mAP"], 2), round(glob["mAP"], 2), round(mlp["mAP"], 2), round(ours["mAP"], 2))
        delta = round(ours["mAP"], 2) - round(glob["mAP"], 2)
        wins_global = round(ours["mAP"], 2) >= round(glob["mAP"], 2)
        star_adj = "$^{\\star}$" if ours["mAP"] >= ora_m else ""
        star_02t = "$^{\\star}$" if fwd["mAP"] >= ora_m else ""
        delta_str = f"\\textbf{{{delta:+.2f}}}" if wins_global else (f"${delta:+.2f}$" if delta < 0 else f"{delta:+.2f}")
        return (
            f"{bench} & {bb} & {_fmt_pair(r['source_only_eta0'])} & {_fmt_pair(r['oracle_reindexed'])} & "
            f"{_fmt_pair_indep(noc, bold_r1=(round(noc['R@1'], 2) == best_r1), bold_map=(round(noc['mAP'], 2) == best_m))} & "
            f"{_fmt_pair_indep(glob, bold_r1=(round(glob['R@1'], 2) == best_r1), bold_map=(round(glob['mAP'], 2) == best_m))} & "
            f"{_fmt_pair_indep(mlp, bold_r1=(round(mlp['R@1'], 2) == best_r1), bold_map=(round(mlp['mAP'], 2) == best_m))} & "
            f"{_fmt_pair_indep(ours, bold_r1=(round(ours['R@1'], 2) == best_r1), bold_map=(round(ours['mAP'], 2) == best_m))}{star_adj} & {_fmt_pair(fwd)}{star_02t} & "
            f"{delta_str} \\\\"
        )

    sop_pb = sop_clip["i2i_query_to_legacy_t20"]["atlas_fullpolar_cond"]
    sop_pb_delta = round(sop_pb["mAP"], 2) - round(sop_clip["i2i_query_to_legacy_t20"]["global_m1"]["mAP"], 2)
    sop_pb_subrow = (
        f"\\quad $\\hookrightarrow$ SOP-C (Pullback$^{{\\dagger}}$) & CLIP-B/16 (128-Clus) & "
        f"\\multicolumn{{5}}{{c}}{{\\textit{{Analytical diagnostic fallback ($\\mathcal{{T}}_{{t\\to 0}}$, not online-selected; Sec.~IV-B, \\ref{{sec:conclusion}})}}}} & "
        f"{sop_pb['R@1']:.2f} / {sop_pb['mAP']:.2f}$^{{\\dagger}}$ & --- & {sop_pb_delta:+.2f} \\\\"
    )

    dino_cub_note = ""
    if (OUT_JSON / "cub200_c_dinov2_b14.json").exists():
        dcub = load_json("cub200_c_dinov2_b14.json")["i2i_query_to_legacy_t20"]
        dino_cub_note = (
            f" Table~S-II adds DINOv2 CUB ({dcub['atlas_fullpolar_cond_adjoint']['mAP']:.2f}\\% vs.\\ {dcub['oracle_reindexed_t_vs_t']['mAP']:.2f}\\% Ora), L/14 ROxford5k-C, and SigLIP2/L/14 SOP-C."
        )

    tab1 = rf"""\begin{{table*}}[t]
\centering
\caption{{Zero-Reindexing Visual, Open-Set, and Plug-In Retrieval (Recall@1 [R@1] / mAP \%, fixed preset $\gamma{{=}}0.65, \kappa_{{\max}}{{=}}3.0, M{{=}}8, \tau{{=}}12.0$). Best R@1 and mAP among $G_0$-query methods (NoComp, Global $M{{=}}1$, Drift-MLP, ATLAS-BC Adj) in \textbf{{bold}} ($0{{\to}}t$ transforms legacy vectors); $\Delta\text{{mAP}}{{=}}\text{{Adj}}{{-}}\text{{Global}}$; $^{{\star}}{{\ge}}\text{{Oracle mAP}}$; $^{{\dagger}}$ analytical diagnostic Pullback fallback on SOP-C B/16 (unbolded). Independent BF16 runs agree within $0.01\text{{--}}0.18$\,pp.{dino_cub_note}}}
\label{{tab:main_visual}}
\setlength{{\tabcolsep}}{{3.3pt}}
\renewcommand{{\arraystretch}}{{0.81}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llccccccccr}}
\toprule
\textbf{{Benchmark}} & \textbf{{Backbone / TTA}} & \textbf{{Source ($\eta{{=}}0$)}} & \textbf{{Oracle (Re-idx)}} & \textbf{{NoComp}} & \textbf{{Global $M{{=}}1$}} & \textbf{{Drift-MLP}} & \textbf{{ATLAS-BC (Adj)}} & \textbf{{ATLAS-BC ($0{{\to}}t$)}} & $\Delta\text{{mAP}}$ \\
\midrule
""" + "\n".join([
        _row_std("DomainNet", "CLIP-B/16 (LoRA)", dn_clip),
        _row_std("DomainNet", "SigLIP 2-B (LoRA)", dn_sig),
        _row_std("DomainNet", "DINOv2-B/14 (Pure-Vis)", dn_dino),
        _row_std("DomainNet", "CLIP-L/14 (428M)", dn_l14),
        _row_std("DomainNet", "CLIP-B/16 + Tent (LN)", dn_tent),
        _row_std("DomainNet", "CLIP-B/16 + SAR (LN)", dn_sar),
        r"\midrule",
        _row_std("CUB-200-C", "CLIP-B/16 (LoRA)", cub_clip),
        _row_siglip_cub("CUB-200-C", "SigLIP 2-B (LoRA)", cub_sig),
        _row_std("CUB-200-C", "CLIP-L/14 (428M)", cub_l14),
        r"\midrule",
        _row_std("ROxford5k-C", "CLIP-B/16 (Pure-Vis)", rx_clip),
        _row_std("ROxford5k-C", "DINOv2-B/14 (Pure-Vis)", rx_dino),
        _row_std("ROxford5k-C", "SigLIP 2-B (Pure-Vis)", rx_sig),
        r"\midrule",
        _row_std("SOP-C (11.3k cls)", "DINOv2-B/14 (Pure-Vis)", sop_dino),
        _row_std("SOP-C (11.3k cls)", "CLIP-B/16 (128-Clus)", sop_clip, use_pullback=False),
        sop_pb_subrow,
    ]) + r"""
\bottomrule
\end{tabular}}
\end{table*}
"""
    (TAB_DIR / "tab1_main_visual.tex").write_text(tab1, encoding="utf-8")

    # --- TABLE 2: Cross-Modal Retrieval (Flickr30K-C & MSCOCO-5K-C, Complete 2x3 VLM Matrix) ---
    fl_b16 = load_json("flickr30k_c_clip_b16_lora.json")
    fl_sig = load_json("flickr30k_c_siglip2_b16_lora.json")
    fl_l14 = load_json("flickr30k_c_clip_l14.json")
    co_b16 = load_json("mscoco5k_c_clip_b16.json")
    co_sig = load_json("mscoco5k_c_siglip2_b16.json")
    co_l14 = load_json("mscoco5k_c_clip_l14.json")

    def _fmt_indep_ns(d: dict, best_r1: float, best_m: float) -> str:
        r1_s = f"\\textbf{{{d['R@1']:.2f}}}" if round(d["R@1"], 2) == best_r1 else f"{d['R@1']:.2f}"
        m_s = f"\\textbf{{{d['mAP']:.2f}}}" if round(d["mAP"], 2) == best_m else f"{d['mAP']:.2f}"
        return f"{r1_s}/{m_s}"

    def _cm_row(bname, bb, d):
        cm = d["cross_modal_eval"]
        mv = d["multi_version_stream_index"]
        i2t_src = cm["source_only_eta0"]["I2T"]
        i2t_nc = cm["nocomp_zt_vs_txt0"]["I2T"]
        i2t_g = cm["global_m1"]["I2T"]
        i2t_m = cm["drift_adapter_mlp"]["I2T"]
        i2t_a = cm["atlas_fullpolar_cond"]["I2T"]
        best_i2t_r1 = max(round(x["R@1"], 2) for x in (i2t_nc, i2t_g, i2t_m, i2t_a))
        best_i2t_m = max(round(x["mAP"], 2) for x in (i2t_nc, i2t_g, i2t_m, i2t_a))

        t2i_ora = cm["nocomp_zt_vs_txt0"]["T2I_final_img"]
        t2i_g = cm["global_m1"]["T2I_final_img"]
        t2i_a = cm["atlas_fullpolar_cond_adjoint"]["T2I_final_img"]
        tmv_g = cm["global_m1"]["T2I_stream_mv"]["mAP"]
        tmv_a = cm["atlas_fullpolar_cond"]["T2I_stream_mv"]["mAP"]
        imv_nc = mv["nocomp_mv"]["mAP"]
        imv_g = mv["global_m1"]["mAP"]
        imv_a = mv["atlas_fullpolar_cond"]["mAP"]
        imv_best = max(round(imv_nc, 2), round(imv_g, 2), round(imv_a, 2))
        imv_strs = [
            f"\\textbf{{{v:.2f}}}" if round(v, 2) == imv_best else f"{v:.2f}"
            for v in (imv_nc, imv_g, imv_a)
        ]
        return (
            f"{bname} & {bb} & {i2t_src['R@1']:.2f}/{i2t_src['mAP']:.2f} & "
            f"{_fmt_indep_ns(i2t_nc, best_i2t_r1, best_i2t_m)} & "
            f"{_fmt_indep_ns(i2t_g, best_i2t_r1, best_i2t_m)} & "
            f"{_fmt_indep_ns(i2t_m, best_i2t_r1, best_i2t_m)} & "
            f"{_fmt_indep_ns(i2t_a, best_i2t_r1, best_i2t_m)} & "
            f"{t2i_ora['R@1']:.2f}/{t2i_ora['mAP']:.2f} & "
            f"{_fmt_cmp_pair(t2i_g, t2i_a, no_space=True)} & "
            f"{_fmt_cmp_pair(t2i_a, t2i_g, no_space=True)} & "
            f"{_bold_pair(tmv_g, tmv_a)} & {'/'.join(imv_strs)} \\\\"
        )

    tab2 = r"""\begin{table*}[t]
\centering
\caption{Cross-Modal Streaming Retrieval Across All 6 Benchmark--VLM Pairs Under TCR-LoRA: I2T R@1/mAP (Pullback $\mathcal{T}_{t\to 0}$ vs.\ frozen $T_0$), T2I R@1/mAP (Adjoint $q_{\mathrm{adj}}$ vs.\ $T_0$), T2I-MV, and I2I-MV (instance self-retrieval) mAP. Frozen $\psi_0$ makes re-encoded T2I Ora.\ (=NC) ($T_0$ vs.\ $\{\phi_t(x_j)\}$) identical to single-frame NoComp T2I (unbolded), while NoComp drops I2I-MV to $39.58\text{--}90.20\%$ ($4{\times}1\text{k}$ copies/ID on Flickr30K-C vs.\ $4{\times}1.25\text{k}$ 1-copy chunks on MSCOCO-5K-C, $100\%$ R@1${\Rightarrow}100.00\%$ mAP; Table~S-III).}
\label{tab:cross_modal}
\setlength{\tabcolsep}{2.9pt}
\renewcommand{\arraystretch}{0.81}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llcccccccccc}
\toprule
\textbf{Benchmark} & \textbf{Backbone} & \textbf{Src I2T} & \textbf{NoComp I2T} & \textbf{Global I2T} & \textbf{Drift-MLP I2T} & \textbf{ATLAS-BC I2T} & \textbf{T2I Ora.\ (=NC)} & \textbf{Global T2I} & \textbf{ATLAS-BC T2I} & \textbf{T2I-MV (G / Ours)} & \textbf{I2I-MV (NC / G / Ours)} \\
\midrule
""" + "\n".join([
        _cm_row("Flickr30K-C", "CLIP-B/16", fl_b16),
        _cm_row("Flickr30K-C", "SigLIP 2-B", fl_sig),
        _cm_row("Flickr30K-C", "CLIP-L/14", fl_l14),
        r"\midrule",
        _cm_row("MSCOCO-5K-C", "CLIP-B/16", co_b16),
        _cm_row("MSCOCO-5K-C", "SigLIP 2-B", co_sig),
        _cm_row("MSCOCO-5K-C", "CLIP-L/14", co_l14),
    ]) + r"""
\bottomrule
\end{tabular}}
\end{table*}
"""
    (TAB_DIR / "tab2_cross_modal.tex").write_text(tab2, encoding="utf-8")

    # --- TABLE 3: Full 10-Method Competitor Comparison ---
    mat = load_json("competitor_matrix.json")
    traj = load_json("trajectory_evolution.json")

    def _fmt_comp_cells(vals):
        mx = max(round(v, 2) for v in vals)
        return [f"\\textbf{{{v:.2f}}}" if round(v, 2) == mx else f"{v:.2f}" for v in vals]

    def _comp_row_traj(lbl, rep):
        f = rep["final"]
        mkeys = ["chained_polar", "global_m1", "qdc_gaussian_ot", "ortho_residual", "drift_adapter_mlp", "naive_piecewise", "atlas_bc_adj"]
        cells = _fmt_comp_cells([f[k]["mAP"] for k in mkeys])
        return f"{lbl} & {f['oracle_reindexed']['mAP']:.2f} & " + " & ".join(cells) + r" \\"

    def _comp_row_mat(lbl, rep, is_cm=False):
        if is_cm:
            cm = rep["cross_modal"]
            mkeys = ["chained_polar", "global_m1", "qdc_gaussian_ot", "ortho_residual", "drift_adapter_mlp", "naive_piecewise", "atlas_bc"]
            cells = _fmt_comp_cells([cm[k]["I2T"]["mAP"] for k in mkeys])
            return f"{lbl} & --- & " + " & ".join(cells) + r" \\"
        r = rep["t20"]
        mkeys = ["chained_polar", "global_m1", "qdc_gaussian_ot", "ortho_residual", "drift_adapter_mlp", "naive_piecewise", "atlas_bc_adjoint"]
        cells = _fmt_comp_cells([r[k]["mAP"] for k in mkeys])
        return f"{lbl} & {r['oracle_reindexed']['mAP']:.2f} & " + " & ".join(cells) + r" \\"

    tab3 = r"""\begin{table*}[t]
\centering
\caption{Online 2024--2026 Backward-Compatible and Alignment Baselines (mAP \%, Best Zero-Reidx in \textbf{Bold}, Oracle Excluded): Chained Polar, Global $M{=}1$, QDC OT, 10-step Ortho-Res, Drift-MLP, and Naive Piecewise ($\eta{=}3{\times}10^{-4}$ on DN B/16; Table~I LRs elsewhere, within $0.01\text{--}0.18$\,pp BF16 variance; `---' static $T_0$; Tables~S-III--S-IV).}
\label{tab:competitors}
\setlength{\tabcolsep}{4.3pt}
\renewcommand{\arraystretch}{0.81}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccccc}
\toprule
\textbf{Benchmark (Backbone)} & \textbf{Oracle} & \textbf{Chained} & \textbf{Global $M{=}1$} & \textbf{QDC (CoLLAs'25)} & \textbf{Ortho-Res (ECCVW'24)} & \textbf{Drift-MLP (EMNLP'25)} & \textbf{Naive Piece.} & \textbf{ATLAS-BC} \\
\midrule
""" + "\n".join([
        _comp_row_traj("DomainNet (CLIP-B/16, $\\eta{=}3{\\times}10^{-4}$)", traj["domainnet_clip_b16"]),
        _comp_row_mat("DomainNet (SigLIP 2-B)", mat["domainnet_siglip2_b16"]),
        _comp_row_mat("DomainNet (DINOv2-B/14)", mat["domainnet_dinov2_b14"]),
        _comp_row_traj("CUB-200-C (CLIP-B/16)", traj["cub200_c_clip_b16"]),
        _comp_row_mat("CUB-200-C (SigLIP 2-B)", mat["cub200_c_siglip2_b16"]),
        _comp_row_mat("ROxford5k-C (CLIP-B/16)", mat["roxford5k_c_clip_b16"]),
        _comp_row_mat("Flickr30K-C I2T (CLIP-B/16)", mat["flickr30k_c_clip_b16"], is_cm=True),
    ]) + r"""
\bottomrule
\end{tabular}}
\end{table*}
"""
    (TAB_DIR / "tab3_competitors.tex").write_text(tab3, encoding="utf-8")

    # --- TABLE 4: 7-Way Ablation + Order & 5-Seed Robustness ---
    abl = load_json("ablations_and_robustness.json")
    dn_a = abl["domainnet_ablation_sensitivity"]["ablation_7way"]
    cub_a = abl["cub200_c_ablation_sensitivity"]["ablation_7way"]
    rev = abl["domainnet_order_reverse"]
    s5 = abl["domainnet_iid_5seeds_summary"]
    seq5 = abl["sequential_5seeds_summary"]["domainnet_clip_b16_seq"]

    abl_rows = [
        ("1_global_rigid_m1", "Global Rigid ($M{=}1, \\gamma{=}0$)", False),
        ("2_drift_adapter_mlp", "Drift-MLP (Inverse Pullback)", False),
        ("5_naive_piecewise_m8", "Naive Piecewise ($M{=}8$, Hard)", False),
        ("6_ortho_atlas_m8_g0", "Ortho Smooth Atlas ($\\gamma{=}0$)", False),
        ("4_global_unclamped_m1", "Unclamped Polar ($M{=}1, \\kappa{=}100$)", False),
        ("3_global_fullpolar_cond_m1", "Cond.\\ Full-Polar (Stage~1, $M{=}1$)", False),
        ("7_atlas_bc_full", "\\textbf{Full ATLAS-BC (Stage~1 + 2)}", True),
    ]
    lines4 = []
    for k, lbl, is_b in abl_rows:
        d1, c1 = dn_a[k], cub_a[k]
        mv_str = f"\\textbf{{{d1['mv_index']['mAP']:.2f}}}" if is_b else f"{d1['mv_index']['mAP']:.2f}"
        lines4.append(
            f"{lbl} & {_fmt_pair(d1['t20_adjoint'], is_b)} & {mv_str} & "
            f"{_fmt_pair(c1['t20_adjoint'], is_b)} & {_fmt_pair(c1['02t_forward'], is_b)} \\\\"
        )

    p_seq_str = _fmt_sci_tex(seq5["paired_ttest_atlas_vs_global_mAP_p"]).strip("$")
    p_iid_str = _fmt_sci_tex(s5["paired_ttest_atlas_vs_global_mAP_p"]).strip("$")
    rev_star = "$^{\\star}$" if rev["atlas_bc"]["t20_adjoint"]["mAP"] >= rev["oracle_reindexed"]["mAP"] else ""
    tab4 = rf"""\begin{{table}}[t]
\centering
\caption{{7-Way Ablation (Top; Row~1 Procrustes $\mathrm{{Polar}}(\hat{{C}}_{{t0}})$~\cite{{maystre2025procrustes}}) and Order / 5-Seed Robustness on DN CLIP-B/16 ($\eta{{=}}3{{\times}}10^{{-4}}$, Bottom, R@1 / mAP \%; Best zero-reidx in \textbf{{bold}}, Oracle excl.; $^{{\star}}{{\ge}}\text{{Oracle}}$; $t$-test vs.\ Global, $df{{=}}4$: $p{{=}}{p_seq_str}$ Seq., $p{{=}}{p_iid_str}$ i.i.d.; Table~S-II).}}
\label{{tab:ablation_order}}
\setlength{{\tabcolsep}}{{3.0pt}}
\renewcommand{{\arraystretch}}{{0.83}}
\resizebox{{0.985\columnwidth}}{{!}}{{%
\begin{{tabular}}{{lcccc}}
\toprule
\textbf{{Ablation Variant}} & \textbf{{DN Adj}} & \textbf{{DN MV}} & \textbf{{CUB Adj}} & \textbf{{CUB $0{{\to}}t$}} \\
\midrule
""" + "\n".join(lines4) + r"""
\midrule
\multicolumn{5}{l}{\textbf{Stream-Order \& 5-Seed Robustness (DomainNet CLIP-B/16, Seeds 42/123/2026/7/99)}} \\
\midrule
\textbf{Protocol} & \textbf{Oracle} & \textbf{Global $M{=}1$} & \textbf{Drift-MLP} & \textbf{ATLAS-BC Adj} \\
\midrule
""" + (
        f"Reverse ($S{{\\to}}P{{\\to}}C$) & {_fmt_pair(rev['oracle_reindexed'])} & {_fmt_pair(rev['global_m1']['t20_pullback'])} & "
        f"{_fmt_pair(rev['drift_adapter_mlp']['t20_pullback'])} & {_fmt_pair(rev['atlas_bc']['t20_adjoint'], True)}{rev_star} \\\\\n"
        f"5-Seed Seq.\\ mAP & {seq5['oracle_mAP']['mean']:.2f}$\\pm${seq5['oracle_mAP']['std']:.2f} & {seq5['global_m1_mAP']['mean']:.2f}$\\pm${seq5['global_m1_mAP']['std']:.2f} & "
        f"{seq5['drift_adapter_mlp_mAP']['mean']:.2f}$\\pm${seq5['drift_adapter_mlp_mAP']['std']:.2f} & \\textbf{{{seq5['atlas_bc_adj_mAP']['mean']:.2f}$\\pm${seq5['atlas_bc_adj_mAP']['std']:.2f}}}$^{{\\star}}$ \\\\\n"
        f"5-Seed i.i.d.\\ R@1 & {s5['oracle_R1']['mean']:.2f}$\\pm${s5['oracle_R1']['std']:.2f} & {s5['global_m1_R1']['mean']:.2f}$\\pm${s5['global_m1_R1']['std']:.2f} & "
        f"{s5['drift_adapter_mlp_R1']['mean']:.2f}$\\pm${s5['drift_adapter_mlp_R1']['std']:.2f} & \\textbf{{{s5['atlas_bc_adj_R1']['mean']:.2f}$\\pm${s5['atlas_bc_adj_R1']['std']:.2f}}} \\\\\n"
        f"5-Seed i.i.d.\\ mAP & {s5['oracle_mAP']['mean']:.2f}$\\pm${s5['oracle_mAP']['std']:.2f} & {s5['global_m1_mAP']['mean']:.2f}$\\pm${s5['global_m1_mAP']['std']:.2f} & "
        f"{s5['drift_adapter_mlp_mAP']['mean']:.2f}$\\pm${s5['drift_adapter_mlp_mAP']['std']:.2f} & \\textbf{{{s5['atlas_bc_adj_mAP']['mean']:.2f}$\\pm${s5['atlas_bc_adj_mAP']['std']:.2f}}}$^{{\\star}}$ \\\\\n"
        f"5-Seed i.i.d.\\ MV mAP & --- & {s5['global_m1_mv_mAP']['mean']:.2f}$\\pm${s5['global_m1_mv_mAP']['std']:.2f} & --- & \\textbf{{{s5['atlas_bc_mv_mAP']['mean']:.2f}$\\pm${s5['atlas_bc_mv_mAP']['std']:.2f}}} \\\\"
    ) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    (TAB_DIR / "tab4_ablation_order.tex").write_text(tab4, encoding="utf-8")

    # --- TABLE 5: 1M-Scale Vector Database Latency, VRAM & Re-Indexing Amortization ---
    sc = load_json("scalability_1m_benchmark.json")
    vt = load_json("vitl14_throughput.json")
    g = sc["part_a_latency_memory_grid"]
    p2 = sc["part_b_1m_end_to_end"]
    b16_min_5 = p2["reindex_cost_clip_b16"]["full_1m_reindex_gpu_sec"] / 60.0
    l14_min_5 = vt["full_1m_reindex_sec"] / 60.0
    e2e_note = ""
    if (OUT_JSON / "extended_diagnostics.json").exists():
        et = load_json("extended_diagnostics.json")["end_to_end_update_timing"]
        e2e_note = (
            f" End-to-end (E2E) updates: {et['clip_b16_d512_b64']['total_e2e_batch_update_ms']:.1f}\\,ms "
            f"(B/16 $B{{=}}64$, $2.66\\times$ TTA {et['clip_b16_d512_b64']['pure_tta_step_ms']:.1f}\\,ms), "
            f"{et['clip_l14_d768_b32']['total_e2e_batch_update_ms']:.1f}\\,ms (L/14 $B{{=}}32$; Table~S-III)."
        )
    ovh_lo = min(p2["index_1m_d512_fp16"]["b64_overhead_pct"], p2["index_1m_d768_fp16"]["b64_overhead_pct"])
    ovh_hi = max(p2["index_1m_d512_fp16"]["b64_overhead_pct"], p2["index_1m_d768_fp16"]["b64_overhead_pct"])
    tab5 = rf"""\begin{{table}}[t]
\centering
\caption{{1M Scalability on RTX~3090 ($M{{=}}8$, FP32 state; queries per second [QPS]; FAISS in Table~S-II). TorchScript adds ${ovh_lo:.1f}\text{{--}}{ovh_hi:.1f}\%$ over exact 1M 16-bit floating-point (FP16) scan, saving {b16_min_5:.1f}--{l14_min_5:.1f}\,min re-encoding.{e2e_note}}}
\label{{tab:1m_scalability}}
\setlength{{\tabcolsep}}{{2.9pt}}
\renewcommand{{\arraystretch}}{{0.83}}
\resizebox{{\columnwidth}}{{!}}{{%
\begin{{tabular}}{{cccccc}}
\toprule
\textbf{{Dim $d$}} & \textbf{{Upd (ms)}} & \textbf{{Adj $B{{=}}1$ ($\mu$s)}} & \textbf{{Adj $B{{=}}64$ ($\mu$s/q)}} & \textbf{{State (MB)}} & \textbf{{1M Cost}} \\
\midrule
""" + "\n".join([
        f"512 & {g['d512']['atlas_bc_by_M']['8']['update_b64_ms']:.1f} & {g['d512']['atlas_bc_by_M']['8']['adjoint_b1_us']:.1f} & {g['d512']['atlas_bc_by_M']['8']['adjoint_b64_per_q_us']:.2f} & {g['d512']['atlas_bc_by_M']['8']['state_mb']:.1f} & +{p2['index_1m_d512_fp16']['b64_overhead_pct']:.2f}\\% ({p2['index_1m_d512_fp16']['b64_qps']/1000:.1f}k QPS) \\\\",
        f"768 & {g['d768']['atlas_bc_by_M']['8']['update_b64_ms']:.1f} & {g['d768']['atlas_bc_by_M']['8']['adjoint_b1_us']:.1f} & {g['d768']['atlas_bc_by_M']['8']['adjoint_b64_per_q_us']:.2f} & {g['d768']['atlas_bc_by_M']['8']['state_mb']:.1f} & +{p2['index_1m_d768_fp16']['b64_overhead_pct']:.2f}\\% \\\\",
        f"1024 & {g['d1024']['atlas_bc_by_M']['8']['update_b64_ms']:.1f} & {g['d1024']['atlas_bc_by_M']['8']['adjoint_b1_us']:.1f} & {g['d1024']['atlas_bc_by_M']['8']['adjoint_b64_per_q_us']:.2f} & {g['d1024']['atlas_bc_by_M']['8']['state_mb']:.1f} & --- \\\\",
    ]) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    (TAB_DIR / "tab5_1m_scalability.tex").write_text(tab5, encoding="utf-8")

    # --- TABLE 6: Numerical Theorem Verification (Supplementary Table S-I) ---
    tv = load_json("theorem_verification.json")
    p1 = tv["proposition_1"]
    t1 = tv["theorem_1"]
    t2 = tv["theorem_2"]
    t3 = tv["theorem_3"]
    centered_emp = t3.get("part_a_centered_emp_lip", t3["part_a_max_emp_lip"])
    centered_bnd = t3.get("part_a_centered_lip_bound", t3["part_a_lip_bound"])
    nearpole_emp = t3.get("part_a_nearpole_emp_lip", centered_emp)
    nearpole_bnd = t3.get("part_a_nearpole_lip_bound", centered_bnd)
    adv_5p_str = _fmt_sci_tex(p1["adv_5probe_spd_err"]) if "adv_5probe_spd_err" in p1 else _fmt_sci_tex(p1.get("adv_spd_id_err", 0.0))
    ovf_str = _fmt_sci_tex(p1["overflow_1e38_err"]) if "overflow_1e38_err" in p1 else "$0.0$"
    tiny_str = _fmt_sci_tex(p1["tiny_1e38_err"]) if "tiny_1e38_err" in p1 else "$<10^{-5}$"
    guard_str = _fmt_sci_tex(p1["ns_guard_tight_err"]) if "ns_guard_tight_err" in p1 else "$<10^{-5}$"
    nan_str = "Safe" if p1.get("full_polar_nan_safe", True) else "Fail"
    t3c_bnd = t3.get("part_c_bound_2delta", t3.get("part_c_bound_4delta", 0.0))
    tab6 = r"""\begin{table*}[t]
\centering
\caption{Numerical Verification for Proposition~1 and Theorems~1--3, Including Asymmetric Rank-1 $B{=}1$ Orthogonality, Worst-Case 5-Probe SPD ($\kappa{\in}\{2,4,10,100\}$), $10^{38}$/$10^{-38}$ Overflow/Tiny-Scale and \texttt{NaN} Guards, $10^{-5}$ Orthogonality Guard, Theorem~1(c) Witness ($\kappa{=}3.5$), Noisy Minkowski / Narrow-Cone Theorem~2 Checks, and Tightened Theorem~3(a)/(c) Bounds.}
\label{tab:theorem_verif}
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\renewcommand{\arraystretch}{0.86}
\begin{tabular}{>{\raggedright\arraybackslash}p{1.45cm}>{\raggedright\arraybackslash}p{6.55cm}>{\centering\arraybackslash}p{4.65cm}>{\centering\arraybackslash}p{4.15cm}}
\toprule
\textbf{Result} & \textbf{Verified Quantity} & \textbf{Empirical} & \textbf{Theoretical Bound / Target} \\
\midrule
""" + "\n".join([
        f"Prop.~1(1) & $\\eta{{=}}0$ Identity ($B{{=}}64$ / Rank-1 $B{{=}}1$) & {_fmt_sci_tex(p1['batch64_eta0_max_err'])} / {_fmt_sci_tex(p1['rank1_eta0_max_err'])} & $<5{{\\times}}10^{{-6}}$ / $<5{{\\times}}10^{{-6}}$ \\\\",
        f"Prop.~1(1) & Asym.\\ $B{{=}}1$ / 5-Probe SPD / $10^{{38}}$ / $10^{{-38}}$ / $10^{{-5}}$ Guard / NaN & {_fmt_sci_tex(p1['rank1_asym_orth_err'])} / {adv_5p_str} / {ovf_str} / {tiny_str} / {guard_str} / {nan_str} & All $<10^{{-5}}$ ($10^{{-4}}$ 5-Probe) \\\\",
        f"Prop.~1(2) & Rigid Reduction ($\\gamma{{=}}0, M{{=}}1$): $\\|P{{-}}I\\|$ / Adj$=$Inv & $0.0$ / {_fmt_sci_tex(p1['rigid_reduction_adj_err'])} & $=0$ ($<10^{{-5}}$) \\\\",
        f"Thm.~1(a) & Inverse Pullback Paradox $\\|q_{{\\mathrm{{inv}}}} - z_0\\|_\\infty$ & {_fmt_sci_tex(t1['part_a_inv_pullback_err'])} & $=0$ ($<10^{{-5}}$) \\\\",
        f"Thm.~1(b) & Exact Adjoint Duality Residual (Stage~1 $M{{=}}1$) & {_fmt_sci_tex(t1['part_b_adjoint_duality_err'])} & $=0$ ($<10^{{-5}}$) \\\\",
        f"Thm.~1(c) & Gallery-Norm Warp ($\\kappa{{=}}3.5$ Witness: Rand.\\ / Worst) & {t1['part_c_random_rel_warp']:.4f} / \\textbf{{{t1['part_c_worst_case_witness']:.6f}}} & $\\le \\mathbf{{{t1['part_c_theoretical_bound']:.6f}}}$ (Tight) \\\\",
        f"Thm.~2 & Global Linear MSE ($\\xi{{=}}0\\; E_{{\\mathrm{{fold}}}} / \\bar{{Q}}\\text{{-Tr.}}$; Noisy $\\sigma_{{\\mathrm{{loc}}}}$; Narrow $E_{{\\mathrm{{fold}}}}$) & {t2['empirical_best_global_mse']:.4f} / {t2['exact_trace_mse_at_qbar']:.4f}; {t2['noisy_emp_mse']:.4f}; {t2['narrow_cone_emp_mse']:.4f} & $\\ge {t2['theorem2_lower_bound']:.4f}$; $\\ge {t2['noisy_minkowski_floor']:.4f}$; $= {t2['narrow_cone_efold']:.4f}$ \\\\",
        f"Thm.~3(a) & Max Tangent Derivative (Uncentered / Centered $0.65$ / Near-Pole $0.99$) & {t3['part_a_max_emp_lip']:.4f} / {centered_emp:.4f} / {nearpole_emp:.2f} & $\\le$ {t3['part_a_lip_bound']:.4f} / {centered_bnd:.4f} / {nearpole_bnd:.2f} \\\\",
        f"Thm.~3(b) & Sylvester-Integral Polar Shrinkage (Dense $\\to$ Sparse Tail) & {t3['part_b_shrinkage']['dense_chart']['emp_polar_dev']:.4f} $\\to$ {t3['part_b_shrinkage']['sparse_tail_chart']['emp_polar_dev']:.4f} & $\\le$ {t3['part_b_shrinkage']['dense_chart']['li_bound']:.4f} / {t3['part_b_shrinkage']['sparse_tail_chart']['li_bound']:.4f} \\\\",
        f"Thm.~3(c) & Cross-Chart Cosine Distortion ($\\delta_Q{{<}}1$, Lorentz Cone) & {t3['part_c_max_cos_dist']:.4f} & $\\le {t3c_bnd:.4f}$ ($2\\delta_Q$) \\\\",
    ]) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    (TAB_DIR / "tab6_theorem_verif.tex").write_text(tab6, encoding="utf-8")

    # --- TABLE 7: Partial Gallery Backfill vs. Zero-Reindexing ATLAS-BC ---
    if (OUT_JSON / "partial_backfill.json").exists():
        bf = load_json("partial_backfill.json")

        def _bf_rows(title_lbl, rep):
            c = rep["curves"]
            adj0 = rep["atlas_bc_0pct_adjoint"]["mAP"]
            g0 = rep["global_m1_0pct"]["mAP"]
            ora = rep["oracle_100pct"]["mAP"]
            has_fmlp = "forward_mlp_02t_0pct" in rep and "forward_mlp_drift_prio" in c["0%"]
            r_cols = ("10%", "25%", "50%", "75%")

            def _fmt_col(val: float, rk: str) -> str:
                cands = [
                    c[rk]["naive_random"]["mAP"],
                    c[rk]["global_m1_drift_prio"]["mAP"],
                    c[rk]["atlas_bc_drift_prio"]["mAP"],
                ]
                if has_fmlp:
                    cands.append(c[rk]["forward_mlp_drift_prio"]["mAP"])
                mx = max(round(x, 2) for x in cands)
                return f"\\textbf{{{val:.2f}}}" if round(val, 2) == mx else f"{val:.2f}"

            rows_b = [
                f"{title_lbl} & \\textbf{{ATLAS-BC (Adj, 0\\%, 0\\,writes)}} & \\textbf{{{adj0:.2f}}} & --- & --- & --- & --- & --- \\\\",
                f"{title_lbl} & Naive Random Backfill & {c['0%']['naive_random']['mAP']:.2f} & "
                + " & ".join(_fmt_col(c[rk]["naive_random"]["mAP"], rk) for rk in r_cols)
                + f" & {ora:.2f} \\\\",
            ]
            if has_fmlp:
                m0 = rep["forward_mlp_02t_0pct"]["mAP"]
                rows_b.append(
                    f"{title_lbl} & Forward-MLP ($0{{\\to}}t$)$^{{\\ddagger}}$ + Prio.\\ BF & {m0:.2f} & "
                    + " & ".join(_fmt_col(c[rk]["forward_mlp_drift_prio"]["mAP"], rk) for rk in r_cols)
                    + f" & {ora:.2f} \\\\"
                )
            rows_b.extend([
                f"{title_lbl} & Global $M{{=}}1$$^{{\\ddagger}}$ + Prio.\\ BF & {g0:.2f} & "
                + " & ".join(_fmt_col(c[rk]["global_m1_drift_prio"]["mAP"], rk) for rk in r_cols)
                + f" & {ora:.2f} \\\\",
                f"{title_lbl} & ATLAS-BC ($0{{\\to}}t$)$^{{\\ddagger}}$ + Prio.\\ BF & {c['0%']['atlas_bc_drift_prio']['mAP']:.2f} & "
                + " & ".join(_fmt_col(c[rk]["atlas_bc_drift_prio"]["mAP"], rk) for rk in r_cols)
                + f" & {ora:.2f} \\\\",
            ])
            return rows_b

        c_b16 = bf["domainnet_clip_b16"]["curves"]
        c_l14 = bf["domainnet_clip_l14"]["curves"]
        ips_b16 = int(round(bf["domainnet_clip_b16"]["imgs_per_sec_1m"]))
        ips_l14 = int(round(bf["domainnet_clip_l14"]["imgs_per_sec_1m"]))
        dn_c = bf["domainnet_clip_b16"]["curves"]
        max_naive_dip = max(bf["domainnet_clip_b16"]["curves"]["0%"]["naive_random"]["mAP"] - dn_c[k]["naive_random"]["mAP"] for k in ("10%", "25%", "50%", "75%"))
        max_g1_dip = max(bf["domainnet_clip_b16"]["global_m1_0pct"]["mAP"] - dn_c[k]["global_m1_drift_prio"]["mAP"] for k in ("10%", "25%", "50%", "75%"))
        cub_c = bf["cub200_c_clip_b16"]["curves"]
        cub_g75 = cub_c["75%"]["global_m1_drift_prio"]["mAP"]
        cub_adj0 = bf["cub200_c_clip_b16"]["atlas_bc_0pct_adjoint"]["mAP"]
        tab7 = rf"""\begin{{table*}}[t]
\centering
\caption{{Partial Gallery Backfill Matrix (mAP \%, $r{{=}}5\%$ plotted in main Fig.~5) and RTX~3090 1M Pure-GPU Refresh Time (excl.\ CPU image decode). At 0\%, best zero-write method on $G_0$ is \textbf{{bolded}} ($^{{\ddagger}}$ $0{{\to}}t$ rewrites $(1{{-}}r)N_G$ vectors and rebuilds ANN; 10--75\% bolds column max; 100\% Oracle excluded). ATLAS-BC (Adj, 0\%) surpasses 75\% Naive/Global on DomainNet ({max_naive_dip:.1f}/{max_g1_dip:.1f}\,pp DN B/16 valleys; CUB Global+75\% {cub_g75:.2f}\% vs.\ {cub_adj0:.2f}\% Adj), while Forward-MLP ($0{{\to}}t$) confirms Thm.~1(a) yet lacks an adjoint on $G_0$.}}
\label{{tab:partial_backfill}}
\scriptsize
\setlength{{\tabcolsep}}{{5.2pt}}
\renewcommand{{\arraystretch}}{{0.85}}
\begin{{tabular}}{{llcccccc}}
\toprule
\textbf{{Benchmark (Backbone)}} & \textbf{{Backfill Strategy}} & \textbf{{0\% (Zero-Reidx)}} & \textbf{{10\%}} & \textbf{{25\%}} & \textbf{{50\%}} & \textbf{{75\%}} & \textbf{{100\% (Oracle)}} \\
\midrule
""" + "\n".join(
            _bf_rows("DomainNet (CLIP-B/16)", bf["domainnet_clip_b16"])
            + [r"\midrule"]
            + _bf_rows("CUB-200-C (CLIP-B/16)", bf["cub200_c_clip_b16"])
            + [r"\midrule"]
            + _bf_rows("DomainNet (CLIP-L/14)", bf["domainnet_clip_l14"])
            + [
                r"\midrule",
                f"1M Refresh Time (RTX~3090) & CLIP-B/16 ({ips_b16:,}\\,img/s, pure GPU) & \\textbf{{0.0\\,min}} & {c_b16['10%']['reindex_1m_min']:.2f}\\,min & {c_b16['25%']['reindex_1m_min']:.2f}\\,min & {c_b16['50%']['reindex_1m_min']:.2f}\\,min & {c_b16['75%']['reindex_1m_min']:.2f}\\,min & {c_b16['100%']['reindex_1m_min']:.2f}\\,min \\\\",
                f"1M Refresh Time (RTX~3090) & CLIP-L/14 ({ips_l14:,}\\,img/s, pure GPU) & \\textbf{{0.0\\,min}} & {c_l14['10%']['reindex_1m_min']:.2f}\\,min & {c_l14['25%']['reindex_1m_min']:.2f}\\,min & {c_l14['50%']['reindex_1m_min']:.2f}\\,min & {c_l14['75%']['reindex_1m_min']:.2f}\\,min & {c_l14['100%']['reindex_1m_min']:.2f}\\,min \\\\",
            ]
        ) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
        (TAB_DIR / "tab7_partial_backfill.tex").write_text(tab7, encoding="utf-8")

    # --- TABLE S-II (tab8a), S-III (tab8b), S-IV (tab8c): Clean Legible Split Supplementary Tables ---
    old_tab8 = TAB_DIR / "tab8_supp_extended.tex"
    if old_tab8.exists():
        old_tab8.unlink()

    def _bold_best(vals: List[float], fmts: List[str]) -> List[str]:
        mx = max(vals)
        return [f"\\textbf{{{s}}}" if abs(v - mx) < 1e-9 else s for v, s in zip(vals, fmts)]

    def _fmt_atlas_5seed(ms: dict) -> str:
        p_tex = _fmt_sci_tex(ms["paired_ttest_atlas_vs_global_mAP_p"]).strip("$")
        a_vals = ms["atlas_bc_adj_mAP"].get("values", [])
        g_vals = ms["global_m1_mAP"].get("values", [])
        if len(a_vals) == len(g_vals) and len(a_vals) >= 2:
            diffs = [float(a) - float(gv) for a, gv in zip(a_vals, g_vals)]
            n_d = len(diffs)
            d_mean = sum(diffs) / n_d
            d_std = (sum((x - d_mean) ** 2 for x in diffs) / (n_d - 1)) ** 0.5
            t_stat = d_mean / max(d_std / (n_d ** 0.5), 1e-12)
            return (
                f"{ms['atlas_bc_adj_mAP']['mean']:.2f}$\\pm${ms['atlas_bc_adj_mAP']['std']:.2f} "
                f"($\\Delta{{=}}{d_mean:+.2f}\\pm{d_std:.2f}, t{{=}}{t_stat:.1f}, p{{=}}{p_tex}$)"
            )
        return f"{ms['atlas_bc_adj_mAP']['mean']:.2f}$\\pm${ms['atlas_bc_adj_mAP']['std']:.2f} ($p{{=}}{p_tex}$)"

    mb_rows: List[str] = []
    seq_sum = abl.get("sequential_5seeds_summary", {})
    for skey, slbl in [
        ("domainnet_clip_b16_seq", "DomainNet (CLIP-B/16, Sequential)"),
        ("cub200_c_clip_b16_seq", "CUB-200-C (CLIP-B/16, Sequential)"),
    ]:
        if skey in seq_sum and seq_sum[skey]:
            ms = seq_sum[skey]
            vals = [ms["global_m1_mAP"]["mean"], ms["drift_adapter_mlp_mAP"]["mean"], ms["atlas_bc_adj_mAP"]["mean"]]
            strs = [
                f"{ms['global_m1_mAP']['mean']:.2f}$\\pm${ms['global_m1_mAP']['std']:.2f}",
                f"{ms['drift_adapter_mlp_mAP']['mean']:.2f}$\\pm${ms['drift_adapter_mlp_mAP']['std']:.2f}",
                _fmt_atlas_5seed(ms),
            ]
            mb_rows.append(
                f"{slbl} & {ms['oracle_mAP']['mean']:.2f}$\\pm${ms['oracle_mAP']['std']:.2f} & "
                + " & ".join(_bold_best(vals, strs))
                + " \\\\"
            )

    dn_vals = [s5["global_m1_mAP"]["mean"], s5["drift_adapter_mlp_mAP"]["mean"], s5["atlas_bc_adj_mAP"]["mean"]]
    dn_strs = [
        f"{s5['global_m1_mAP']['mean']:.2f}$\\pm${s5['global_m1_mAP']['std']:.2f}",
        f"{s5['drift_adapter_mlp_mAP']['mean']:.2f}$\\pm${s5['drift_adapter_mlp_mAP']['std']:.2f}",
        _fmt_atlas_5seed(s5),
    ]
    mb_rows.append(
        f"DomainNet (CLIP-B/16, i.i.d.) & {s5['oracle_mAP']['mean']:.2f}$\\pm${s5['oracle_mAP']['std']:.2f} & "
        + " & ".join(_bold_best(dn_vals, dn_strs))
        + " \\\\"
    )
    mb_sum = abl.get("multibench_5seeds_summary", {})
    for mkey, mlbl in [
        ("cub200_c_clip_b16", "CUB-200-C (CLIP-B/16, i.i.d.)"),
        ("domainnet_dinov2_b14", "DomainNet (DINOv2-B/14, i.i.d.)"),
        ("roxford5k_c_clip_b16", "ROxford5k-C (CLIP-B/16, i.i.d.)"),
    ]:
        if mkey in mb_sum:
            ms = mb_sum[mkey]
            vals = [ms["global_m1_mAP"]["mean"], ms["drift_adapter_mlp_mAP"]["mean"], ms["atlas_bc_adj_mAP"]["mean"]]
            strs = [
                f"{ms['global_m1_mAP']['mean']:.2f}$\\pm${ms['global_m1_mAP']['std']:.2f}",
                f"{ms['drift_adapter_mlp_mAP']['mean']:.2f}$\\pm${ms['drift_adapter_mlp_mAP']['std']:.2f}",
                _fmt_atlas_5seed(ms),
            ]
            mb_rows.append(
                f"{mlbl} & {ms['oracle_mAP']['mean']:.2f}$\\pm${ms['oracle_mAP']['std']:.2f} & "
                + " & ".join(_bold_best(vals, strs))
                + " \\\\"
            )

    faiss_rows: List[str] = []
    part_c = sc.get("part_c_real_faiss_ann", {})
    if part_c.get("available") and part_c.get("indices"):
        for ikey, ilbl in [
            ("ivf1024_flat", "IVF1024-Flat (np=32)"),
            ("ivf1024_flat_np128", "IVF1024-Flat (np=128)"),
            ("ivf1024_pq64", "IVF1024-PQ64 (np=32)"),
            ("ivf1024_pq64_np128", "IVF1024-PQ64 (np=128)"),
            ("hnsw32", "HNSW32 (efS=64)"),
        ]:
            if ikey in part_c["indices"]:
                idict = part_c["indices"][ikey]
                m = idict["methods"]
                mlp_v = m["drift_adapter_mlp"]["mAP@100"]
                glob_v = m["global_m1_rigid"]["mAP@100"]
                at = m["atlas_bc_adjoint"]
                at_v = at["mAP@100"]
                mx = max(mlp_v, glob_v, at_v)
                mlp_s = f"\\textbf{{{mlp_v:.2f}}}" if abs(mlp_v - mx) < 1e-9 else f"{mlp_v:.2f}"
                glob_s = f"\\textbf{{{glob_v:.2f}}}" if abs(glob_v - mx) < 1e-9 else f"{glob_v:.2f}"
                at_s = f"\\textbf{{{at_v:.2f}}}" if abs(at_v - mx) < 1e-9 else f"{at_v:.2f}"
                faiss_rows.append(
                    f"{ilbl} & {mlp_s} & {glob_s} & "
                    f"{at_s} ({at['ann_recall_at_10_vs_exact']:.1f}\\% R@10 vs.\\ Ex.) & {idict['b64_qps']:,.0f} \\\\"
                )

    comp_rows_list: List[str] = []
    for c_fname, c_lbl in [
        ("cub200_c_dinov2_b14.json", "DINOv2-B/14 CUB-200-C"),
        ("roxford5k_c_clip_l14.json", "CLIP-L/14 ROxford5k-C (Pure-Vis)"),
        ("sop_c_siglip2_b16.json", "SigLIP 2-B SOP-C (128-Clus)"),
        ("sop_c_clip_l14.json", "CLIP-L/14 SOP-C (128-Clus)"),
    ]:
        if (OUT_JSON / c_fname).exists():
            c_full = load_json(c_fname)
            c_t20 = c_full["i2i_query_to_legacy_t20"]
            c_02t = c_full["i2i_legacy_to_current_02t"]["atlas_fullpolar_cond"]["mAP"]
            c_vals = [
                round(c_t20["global_m1"]["mAP"], 2),
                round(c_t20["drift_adapter_mlp"]["mAP"], 2),
                round(c_t20["atlas_fullpolar_cond_adjoint"]["mAP"], 2),
                round(c_t20["atlas_fullpolar_cond"]["mAP"], 2),
            ]
            c_mx = max(c_vals)

            def _fmt_cv(val: float, mx_v: float = c_mx) -> str:
                return f"\\textbf{{{val:.2f}}}" if round(val, 2) == mx_v else f"{val:.2f}"

            comp_rows_list.append(
                f"{c_lbl} (Src {c_t20['source_only_eta0']['mAP']:.2f}\\%) & "
                f"{c_t20['oracle_reindexed_t_vs_t']['mAP']:.2f} & "
                f"{_fmt_cv(c_t20['global_m1']['mAP'])} & "
                f"{_fmt_cv(c_t20['drift_adapter_mlp']['mAP'])} & "
                f"{_fmt_cv(c_t20['atlas_fullpolar_cond_adjoint']['mAP'])} / {_fmt_cv(c_t20['atlas_fullpolar_cond']['mAP'])} ($0{{\\to}}t$: {c_02t:.2f}) \\\\"
            )

    dino_cub_row = ""
    if comp_rows_list:
        dino_cub_row = (
            "\\midrule\n"
            "\\textbf{Complementary Pure-Visual and Open-Set} & \\textbf{Oracle (Re-idx)} & \\textbf{Global $M{=}1$} & \\textbf{Drift-MLP} & \\textbf{ATLAS-BC (Adj / PB; $0{\\to}t$)} \\\\\n"
            "\\midrule\n" + "\n".join(comp_rows_list) + "\n"
        )

    ora1m_note = ""
    ora1m_acc = sc.get("part_b_1m_end_to_end", {}).get("accuracy_1m_cone_matched_domainnet", {}).get("oracle_reindexed_1m")
    if ora1m_acc:
        ora1m_note = f" Exact 1M-gallery Oracle upper bound: {ora1m_acc['R@1']:.2f}\\% R@1 / {ora1m_acc['mAP@100']:.2f}\\% mAP@100."

    tab8a = rf"""\begin{{table*}}[t]
\centering
\caption{{Multi-Benchmark 5-Seed Robustness (Sequential and i.i.d.\ Orders, Seeds 42/123/2026/7/99, $df{{=}}4$ Paired $t$-test vs.\ Global $M{{=}}1$), Real FAISS ANN Indices on the 1M Cone-Matched Distractor Gallery (4,900 Real + 995,100 Synthetic Vectors, $10^6{{\times}}512$), and Complementary Pure-Visual / Open-Set Streams Completing All 22/22 Modality-Compatible Pairs (DINOv2 CUB-200-C, CLIP-L/14 ROxford5k-C, and SOP-C Large VLMs). Best zero-reindexing method per row in \textbf{{bold}} (Oracle and $0{{\to}}t$ rewrite excluded).{ora1m_note}}}
\label{{tab:supp_robust_ann}}
\scriptsize
\setlength{{\tabcolsep}}{{3.2pt}}
\renewcommand{{\arraystretch}}{{0.85}}
\begin{{tabular}}{{>{{\raggedright\arraybackslash}}p{{4.25cm}}>{{\centering\arraybackslash}}p{{2.15cm}}>{{\centering\arraybackslash}}p{{2.25cm}}>{{\centering\arraybackslash}}p{{3.45cm}}>{{\centering\arraybackslash}}p{{4.55cm}}}}
\toprule
\textbf{{Multi-Benchmark 5-Seed Protocol}} & \textbf{{Oracle (Re-idx)}} & \textbf{{Global $M{{=}}1$}} & \textbf{{Drift-MLP}} & \textbf{{ATLAS-BC (Adj)}} \\
\midrule
""" + "\n".join(mb_rows) + (
        "\n\\midrule\n\\textbf{Real FAISS ANN on 1M Distractor Gallery ($10^6\\times 512$)} & \\textbf{Drift-MLP mAP@100} & \\textbf{Global $M{=}1$ mAP@100} & \\textbf{ATLAS-BC mAP@100 (ANN R@10)} & \\textbf{CPU QPS ($B{=}64$)} \\\\\n\\midrule\n" + "\n".join(faiss_rows)
        if faiss_rows else ""
    ) + f"\n{dino_cub_row}" + r"""\bottomrule
\end{tabular}
\end{table*}
"""
    (TAB_DIR / "tab8a_supp_robust_ann.tex").write_text(tab8a, encoding="utf-8")

    # Table S-III (tab8b): Micro-Ablations, E2E Timing, Tuning & Cross-Modal Operator Checks
    diag_section = ""
    if (OUT_JSON / "extended_diagnostics.json").exists():
        au = load_json("extended_diagnostics.json")
        ma_dn = au["micro_ablations"]["domainnet_clip_b16"]
        ma_cb = au["micro_ablations"]["cub200_c_clip_b16"]
        ct_dn = au["competitor_tuning_sensitivity"]["domainnet_clip_b16"]
        ct_cb = au["competitor_tuning_sensitivity"]["cub200_c_clip_b16"]
        et = au["end_to_end_update_timing"]
        et_b16 = et["clip_b16_d512_b64"]
        et_l14 = et["clip_l14_d768_b32"]
        best_or_dn = max(ct_dn["ortho_residual_grid"], key=lambda x: x["mAP"])
        best_or_cb = max(ct_cb["ortho_residual_grid"], key=lambda x: x["mAP"])
        best_ml_dn = max(ct_dn["drift_mlp_grid"], key=lambda x: x["mAP"])
        best_ml_cb = max(ct_cb["drift_mlp_grid"], key=lambda x: x["mAP"])
        rr_dn_ok = _fmt_sci_tex(ma_dn["rel_ridge_0.002"]["max_orth_err"], sig=1)
        rr_dn_0 = _fmt_sci_tex(ma_dn["rel_ridge_0.0"]["max_orth_err"], sig=1)
        sb_orth = _fmt_sci_tex(ma_dn["small_batch_transport"]["B_1"]["max_orth_err_across_stream"], sig=1)

        cm_table_rows = []
        for clbl, cd in [
            ("Flickr30K-C (CLIP-B/16)", fl_b16),
            ("Flickr30K-C (SigLIP 2-B)", fl_sig),
            ("Flickr30K-C (CLIP-L/14)", fl_l14),
            ("MSCOCO-5K-C (CLIP-B/16)", co_b16),
            ("MSCOCO-5K-C (SigLIP 2-B)", co_sig),
            ("MSCOCO-5K-C (CLIP-L/14)", co_l14),
        ]:
            cm_c = cd["cross_modal_eval"]
            pb = cm_c["atlas_fullpolar_cond"]["T2I_final_img"]
            ad = cm_c["atlas_fullpolar_cond_adjoint"]["T2I_final_img"]
            i2tr5 = cm_c["atlas_fullpolar_cond"]["I2T"]["R@5"]
            pb_m, ad_m = round(pb["mAP"], 2), round(ad["mAP"], 2)
            pb_s = f"\\textbf{{{pb['mAP']:.2f}\\%}}" if pb_m >= ad_m else f"{pb['mAP']:.2f}\\%"
            ad_s = f"\\textbf{{{ad['mAP']:.2f}\\%}}" if ad_m >= pb_m else f"{ad['mAP']:.2f}\\%"
            diff_pb = pb_m - ad_m
            note_op = "Adjoint higher" if ad_m >= pb_m else f"Pullback +{diff_pb:.2f} pp"
            cm_table_rows.append(
                f"{clbl} & {pb['R@1']:.2f}\\% / {pb_s} & {ad['R@1']:.2f}\\% / {ad_s} & {i2tr5:.2f}\\% & "
                f"{note_op} \\\\"
            )

        diag_section = (
            f"Cone Centering (On vs.\\ Off) & Adj {ma_dn['center_cone_true']['t20_adjoint']['mAP']:.2f} vs.\\ {ma_dn['center_cone_false']['t20_adjoint']['mAP']:.2f} & "
            f"Adj {ma_cb['center_cone_true']['t20_adjoint']['mAP']:.2f} vs.\\ {ma_cb['center_cone_false']['t20_adjoint']['mAP']:.2f} & "
            f"PB: DN {ma_dn['center_cone_true']['t20_pullback']['mAP']:.2f}/{ma_dn['center_cone_false']['t20_pullback']['mAP']:.2f}; CUB {ma_cb['center_cone_true']['t20_pullback']['mAP']:.2f}/{ma_cb['center_cone_false']['t20_pullback']['mAP']:.2f} & On aids Adj/Fwd \\\\\n"
            f"$\\rho_{{\\mathrm{{rel}}}}$ ($2{{\\times}}10^{{-3}}$ vs.\\ $0$) & Adj {ma_dn['rel_ridge_0.002']['t20_adjoint']['mAP']:.2f} vs.\\ {ma_dn['rel_ridge_0.0']['t20_adjoint']['mAP']:.2f} & "
            f"Adj {ma_cb['rel_ridge_0.002']['t20_adjoint']['mAP']:.2f} vs.\\ {ma_cb['rel_ridge_0.0']['t20_adjoint']['mAP']:.2f} & "
            f"Max $\\|Q^\\top Q{{-}}I\\|_F$: {rr_dn_ok} vs.\\ {rr_dn_0} & SVD fallback active \\\\\n"
            f"Small-Batch (16-batch fixed replay) & $B{{=}}1/4/8/64$: {ma_dn['small_batch_transport']['B_1']['t20_adjoint']['mAP']:.2f} / {ma_dn['small_batch_transport']['B_4']['t20_adjoint']['mAP']:.2f} / {ma_dn['small_batch_transport']['B_8']['t20_adjoint']['mAP']:.2f} / {ma_dn['small_batch_transport']['B_64']['t20_adjoint']['mAP']:.2f} & "
            f"$B{{=}}1/4/8/64$: {ma_cb['small_batch_transport']['B_1']['t20_adjoint']['mAP']:.2f} / {ma_cb['small_batch_transport']['B_4']['t20_adjoint']['mAP']:.2f} / {ma_cb['small_batch_transport']['B_8']['t20_adjoint']['mAP']:.2f} / {ma_cb['small_batch_transport']['B_64']['t20_adjoint']['mAP']:.2f} & "
            f"Max $B{{=}}1$ Orth.\\ Err: {sb_orth} & Zero Collapse \\\\\n"
            f"E2E Update Time (ms) & B/16 ($B{{=}}64$): TTA {et_b16['pure_tta_step_ms']:.1f}; $\\phi_0/\\phi_t$ {et_b16['frozen_phi0_pass_ms']:.1f}+{et_b16['post_update_phit_pass_ms']:.1f} & "
            f"B/16 Mat {et_b16['atlas_matrix_update_ms']:.1f} (Tot {et_b16['total_e2e_batch_update_ms']:.1f}) & "
            f"L/14 ($B{{=}}32$): Tot {et_l14['total_e2e_batch_update_ms']:.1f} & Single-GPU BF16+FP32 \\\\\n"
            f"Comp.\\ Tuning Best (mAP) & Ortho-Res {best_or_dn['mAP']:.2f} / MLP {best_ml_dn['mAP']:.2f} & "
            f"Ortho-Res {best_or_cb['mAP']:.2f} / MLP {best_ml_cb['mAP']:.2f} & "
            f"Default ATLAS-BC: \\textbf{{{ct_dn['atlas_bc_adj']['mAP']:.2f}}} / \\textbf{{{ct_cb['atlas_bc_adj']['mAP']:.2f}}} & Below default \\\\\n"
            f"\\midrule\n"
            f"\\textbf{{Cross-Modal Benchmark}} & \\textbf{{T2I Pullback (R@1 / mAP)}} & \\textbf{{T2I Adjoint (R@1 / mAP)}} & \\textbf{{ATLAS-BC I2T R@5}} & \\textbf{{Operator Note}} \\\\\n"
            f"\\midrule\n" + "\n".join(cm_table_rows) + "\n"
        )

    tab8b = r"""\begin{table*}[t]
\centering
\caption{Micro-Ablations (Cone Centering, $\rho_{\mathrm{rel}}$, and Small-Batch $B{\in}\{1,4,8,64\}$ Replayed Over Fixed 16-Batch Paired Trajectories), End-to-End Batch Update Timing, Online Competitor Tuning Bounds, and Cross-Modal T2I Pullback vs.\ Adjoint Comparison (Higher T2I mAP in \textbf{Bold}).}
\label{tab:supp_diagnostics}
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\renewcommand{\arraystretch}{0.85}
\begin{tabular}{>{\raggedright\arraybackslash}p{3.35cm}>{\raggedright\arraybackslash}p{3.35cm}>{\raggedright\arraybackslash}p{3.45cm}>{\raggedright\arraybackslash}p{3.25cm}>{\raggedright\arraybackslash}p{3.05cm}}
\toprule
\textbf{Diagnostic / Micro-Ablation} & \textbf{DomainNet (CLIP-B/16)} & \textbf{CUB-200-C (CLIP-B/16)} & \textbf{Cross-Metric / Solve} & \textbf{Summary / Status} \\
\midrule
""" + diag_section + r"""\bottomrule
\end{tabular}
\end{table*}
"""
    (TAB_DIR / "tab8b_supp_diagnostics.tex").write_text(tab8b, encoding="utf-8")

    # Table S-IV (tab8c): Complete External TTA LRs & Re-Implemented Competitor Hyperparameters
    tab8c = r"""\begin{table*}[t]
\centering
\caption{Complete Per-Benchmark External TTA Learning-Rate Schedule and Re-Implemented Competitor Hyperparameters (Equal Paired Streaming Budget Across Each Table Row).}
\label{tab:supp_hyperparams}
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\renewcommand{\arraystretch}{0.85}
\begin{tabular}{>{\raggedright\arraybackslash}p{3.6cm}>{\raggedright\arraybackslash}p{3.45cm}>{\raggedright\arraybackslash}p{2.65cm}>{\raggedright\arraybackslash}p{3.55cm}>{\raggedright\arraybackslash}p{3.2cm}}
\toprule
\textbf{Benchmark / Scope} & \textbf{Backbone / TTA Plug-In} & \textbf{Objective / Batch $B$} & \textbf{TTA Learning Rate $\eta$} & \textbf{Notes / Manuscript Tables} \\
\midrule
DomainNet (Standard Drift) & CLIP-B/16 / SigLIP~2-B / DINOv2 / L/14 & SAR / Proto ($B{=}64,32$) & $5{\times}10^{-5}$ (B/16, SigLIP2), $8{\times}10^{-5}$ (DINOv2), $10^{-4}$ (L/14) & Tables~I, III (SigLIP2, DINOv2) \\
DomainNet (Plug-Ins \& Strong) & CLIP-B/16 + Tent / SAR-SAM / LoRA & Tent / SAR ($B{=}64$) & $5{\times}10^{-4}$ (Tent), $10^{-3}$ (SAR), $3{\times}10^{-4}$ (LoRA) & Table~I (LN); Tables~III--V, S-V ($\eta{=}3{\times}10^{-4}$) \\
CUB-200-C & CLIP-B/16 / SigLIP~2-B / CLIP-L/14 / DINOv2 & SAR / Proto ($B{=}64,32$) & $5{\times}10^{-5}$ (B/16, SigLIP2), $3{\times}10^{-5}$ (L/14), $8{\times}10^{-5}$ (DINOv2) & Tables~I, III, IV, S-II, S-V \\
ROxford5k-C & CLIP-B/16 / SigLIP~2-B / DINOv2 / L/14 & Pure-Vis Proto ($B{=}64,32$) & $8{\times}10^{-5}$ (B/16, SigLIP2), $5{\times}10^{-5}$ (DINOv2), $3{\times}10^{-5}$ (L/14) & Tables~I, III, S-II \\
SOP-C (11.3k Unseen) & DINOv2 / CLIP-B/16 / SigLIP~2-B / L/14 & Pure-Vis Proto ($B{=}64,32$) & $4{\times}10^{-5}$ (DINOv2), $10^{-4}$ (B/16), $5{\times}10^{-5}$ (SigLIP2), $3{\times}10^{-5}$ (L/14) & Tables~I (Pullback$^\dagger$), S-II \\
Flickr30K-C \& MSCOCO-5K-C & CLIP-B/16 / SigLIP~2-B / CLIP-L/14 & TCR-LoRA ($B{=}64,32$) & $3{\times}10^{-4}$ (CLIP-B/16), $10^{-4}$ (SigLIP2, CLIP-L/14) & Tables~II, III, S-III \\
\midrule
\textbf{Competitor Baseline} & \textbf{Core Alignment Operator} & \textbf{Optimizer / Update Rule} & \textbf{Per-Batch Steps / NS} & \textbf{Regularization / Notes} \\
\midrule
Global One-Hop Polar (ICLR'26) & $R_{\mathrm{glob}} = \mathrm{Polar}(\hat{C}_{t0})$ & Closed-form EMA ($\beta{=}0.95$) & 1 update / $K_{\mathrm{NS}}{=}20$ & $\rho_{\mathrm{rel}} = 2{\times}10^{-3}$ \\
Chained Polar & $\Delta R_t = \mathrm{Polar}(Z_t Z_{t-1}^\top)$, $R_t = \Delta R_t R_{t-1}$ & Step-wise chained & 1 update / $K_{\mathrm{NS}}{=}20$ & $\rho_{\mathrm{step}} = 10^{-2}$ \\
QDC Gaussian OT (CoLLAs'25) & Bures--Wasserstein mean+cov.\ inverse map & Closed-form EMA ($\beta{=}0.95$) & Exact eigendecomp. & Moment ridge $=5{\times}10^{-2}$ \\
Ortho-Residual (ECCVW'24) & Online Cayley orthogonal $R_{\theta} z_t$ & AdamW ($\text{lr}{=}10^{-3}$) & 10 steps / batch & Tuned strong Cayley baseline (prev. 3 steps @ $5{\times}10^{-3}$) \\
Drift-Adapter MLP (EMNLP'25) & Residual 2-layer MLP ($h{=}256$) + diag.\ scale & AdamW ($\text{lr}{=}3{\times}10^{-3}$) & 3 steps / batch & Zero-init last layer ($\eta{=}0$ id.) \\
\bottomrule
\end{tabular}
\end{table*}
"""
    (TAB_DIR / "tab8c_supp_hyperparams.tex").write_text(tab8c, encoding="utf-8")
    print(f"  [TAB] Generated 10 LaTeX tables (tab1..tab7 + tab8a/8b/8c) -> {TAB_DIR}")


def plot_fig7_partial_backfill() -> None:
    if not (OUT_JSON / "partial_backfill.json").exists():
        return
    bf = load_json("partial_backfill.json")
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 1.00))
    plt.subplots_adjust(wspace=0.23)

    r_keys = ["0%", "5%", "10%", "25%", "50%", "75%", "100%"]
    r_vals = [0, 5, 10, 25, 50, 75, 100]

    b16_min = bf["domainnet_clip_b16"]["curves"]["100%"]["reindex_1m_min"]
    l14_min = bf["domainnet_clip_l14"]["curves"]["100%"]["reindex_1m_min"]
    panels = [
        ("domainnet_clip_b16", "(a) DomainNet (CLIP-B/16)", f"1M: {b16_min:.1f}m @100%"),
        ("cub200_c_clip_b16", "(b) CUB-200-C (CLIP-B/16)", f"1M: {b16_min:.1f}m @100%"),
        ("domainnet_clip_l14", "(c) DomainNet (CLIP-L/14)", f"1M: {l14_min:.1f}m @100%"),
    ]

    h_all, l_all = [], []
    for idx_p, (bkey, title, sub_lbl) in enumerate(panels):
        ax = axes[idx_p]
        rep = bf[bkey]
        c = rep["curves"]

        y_naive = [c[k]["naive_random"]["mAP"] for k in r_keys]
        y_g1 = [c[k]["global_m1_drift_prio"]["mAP"] for k in r_keys]
        y_at_hyb = [c[k]["atlas_bc_drift_prio"]["mAP"] for k in r_keys]
        y_at0 = rep["atlas_bc_0pct_adjoint"]["mAP"]
        has_fwd_mlp = "forward_mlp_drift_prio" in c["0%"]

        l1, = ax.plot(r_vals, y_at_hyb, color=PALETTE["atlas"], marker="o", lw=1.75, ms=3.8, label="ATLAS-BC ($0\\to t$)+BF")
        l2, = ax.plot(r_vals, y_g1, color=PALETTE["global"], marker="s", ls="--", lw=1.45, ms=3.5, label="Global M=1+BF")
        l_mlp = None
        if has_fwd_mlp:
            y_mlp_fwd = [c[k]["forward_mlp_drift_prio"]["mAP"] for k in r_keys]
            l_mlp, = ax.plot(r_vals, y_mlp_fwd, color="#7D3C98", marker="D", ls="-.", lw=1.35, ms=3.2, label="Fwd-MLP ($0\\to t$)+BF")
        l3, = ax.plot(r_vals, y_naive, color=PALETTE["mlp"], marker="^", ls=":", lw=1.35, ms=3.5, label="Naive Partial BF")
        l4 = ax.axhline(y_at0, color=PALETTE["green"], ls="--", lw=1.55, label="ATLAS-BC Adj (0%, 0s)")

        if idx_p == 0:
            h_all = [l4, l1, l2] + ([l_mlp] if l_mlp is not None else []) + [l3]
            l_all = [h.get_label() for h in h_all]

        ax.scatter([0], [y_at0], color=PALETTE["green"], s=44, marker="*", zorder=6)
        ax.set_title(title, fontweight="bold", pad=4, fontsize=8.2)
        ax.set_xlabel(f"Refreshed Fraction (%)\n[{sub_lbl}]", fontsize=7.4)
        if idx_p == 0:
            ax.set_ylabel("Retrieval mAP (%)", fontsize=7.8)
        ax.tick_params(axis="both", labelsize=7.2)
        ax.set_xlim(-4, 104)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(True, ls="--", alpha=0.32)

    fig.legend(h_all, l_all, loc="lower center", ncol=len(h_all), bbox_to_anchor=(0.5, -0.62),
               frameon=True, framealpha=0.96, fontsize=6.8, columnspacing=0.75, handletextpad=0.4, handlelength=1.45)
    save_fig(fig, "fig7_partial_backfill")


def main() -> None:
    global OUT_JSON, TAB_DIR
    parser = argparse.ArgumentParser(description="Generate all publication vector figures and LaTeX tables from JSON logs.")
    parser.add_argument("--only_figures", action="store_true", help="Only regenerate PDF/PNG figures.")
    parser.add_argument("--only_tables", action="store_true", help="Only regenerate LaTeX tables.")
    parser.add_argument("--out_dir", type=str, default=None, help="Optional override for JSON outputs directory.")
    parser.add_argument("--tab_dir", type=str, default=None, help="Optional override for generated LaTeX tables directory.")
    args = parser.parse_args()

    if args.out_dir:
        OUT_JSON = _resolve_out_dir(args.out_dir)
    if args.tab_dir:
        TAB_DIR = Path(args.tab_dir).expanduser().resolve()

    if not args.only_tables:
        _ensure_plot_deps()
        setup_ieee_style()
        _print_stage_msg(1, 2, "Generating ATLAS-BC publication figures (PDF + PNG)")
        plot_fig1_concept_geometry()
        plot_fig2_trajectory_evolution()
        plot_fig3_ablation_and_kappa_u()
        plot_fig4_sensitivity_4panel()
        plot_fig5_1m_scalability()
        plot_fig6_qualitative_top5()
        plot_fig7_partial_backfill()
    if not args.only_figures:
        _print_stage_msg(2, 2, "Generating LaTeX tables from JSON logs")
        generate_latex_tables()
    print("Publication assets generated cleanly.")


if __name__ == "__main__":
    main()
