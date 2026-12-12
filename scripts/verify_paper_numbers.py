r"""Automated end-to-end verification of ATLAS-BC experimental logs, LaTeX tables, READMEs, and links.

Verifies:
  1. All JSON logs in `outputs/` contain zero NaN/Inf values.
  2. Every cell in `paper/tables/tab1..tab8` (when present) matches its exact source JSON.
  3. Every row in `README.md` (Headline Benchmark Table & Released Checkpoints Table)
     and `checkpoints/README.md` (when present) matches `outputs/*.json` and `MANIFEST.json`.
  4. GitHub MathJax compatibility (no `\operatorname` in `docs/THEOREMS_AND_PROOFS.md`) and
     sanitization (zero local user paths or credentials).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]


def _resolve_out_dir(override: Optional[str] = None) -> Path:
    """Locate `outputs/` using pure stdlib without importing `core` (or `torch`/`scipy`)."""
    if override:
        return Path(override).expanduser().resolve()
    env_out = os.environ.get("ATLAS_OUT_DIR", "").strip()
    if env_out:
        return Path(env_out).expanduser().resolve()
    return ROOT / "outputs"


OUT = _resolve_out_dir()
PAPER_TAB = ROOT / "paper" / "tables"


def load_json(name: str) -> dict:
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def scan_nan_inf() -> Tuple[int, List[str]]:
    json_files = sorted(OUT.glob("*.json"))
    errs: List[str] = []

    def _walk(obj: object, fname: str, path: str) -> None:
        if isinstance(obj, float):
            if math.isnan(obj) or math.isinf(obj):
                errs.append(f"{fname}:{path}={obj}")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _walk(v, fname, f"{path}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                _walk(v, fname, f"{path}[{i}]")

    for jf in json_files:
        _walk(json.loads(jf.read_text(encoding="utf-8")), jf.name, "")
    return len(json_files), errs


def _strip_tex(cell: str) -> str:
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", cell)
    s = re.sub(r"\$\^\{[^}]*\}\$", "", s)
    s = s.replace("$", "")
    s = re.sub(r"\\\s+", " ", s)
    return s.strip()


def _parse_tex_rows(tex_path: Path) -> List[List[str]]:
    rows: List[List[str]] = []
    skip_cmds = (
        "\\begin", "\\end", "\\caption", "\\label", "\\setlength",
        "\\renewcommand", "\\resizebox", "\\toprule", "\\midrule",
        "\\bottomrule", "\\multicolumn", "\\centering",
        "\\textbf{Benchmark", "\\textbf{Ablation", "\\textbf{Protocol",
        "\\textbf{Dim", "\\textbf{Result", "\\textbf{Multi-",
        "\\textbf{Real FAISS", "\\textbf{Method", "Visual TTA", "Open-Set",
        "\\textbf{Diagnostic", "\\textbf{Cross-Modal", "\\textbf{Complementary", "\\textbf{Negative-Transfer", "\\textbf{Stress Test",
    )
    for line in tex_path.read_text(encoding="utf-8").splitlines():
        st = line.strip()
        if not st or "&" not in st or st.startswith(skip_cmds):
            continue
        row = [_strip_tex(c) for c in re.split(r"(?<!\\)&", st.rstrip("\\ "))]
        rows.append(row)
    return rows


def _extract_nums(s: str) -> List[float]:
    return [float(x) for x in re.findall(r"[-+]?\d+\.\d+|\d+", s)]


def _extract_sci_nums(s: str) -> List[float]:
    """Parse floats including LaTeX scientific notation like 4.46{\\times}10^{-7}."""
    cleaned = re.sub(
        r"([-+]?\d+(?:\.\d+)?)\{\\times\}10\^\{([-+]?\d+)\}",
        lambda m: f"{float(m.group(1)) * (10.0 ** int(m.group(2))):.12e}",
        s,
    )
    cleaned = cleaned.replace(",", "")
    return [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", cleaned)]


def verify_latex_tables(skipped: Optional[List[str]] = None) -> List[str]:
    if not PAPER_TAB.exists():
        if skipped is not None:
            skipped.append("latex_tables (paper/tables missing)")
        return []
    errs: List[str] = []

    def _chk_pair(label: str, cell: str, expected: dict, tol: float = 0.015) -> None:
        nums = _extract_nums(cell)
        if len(nums) < 2:
            errs.append(f"{label}: expected R@1/mAP pair, got {cell!r}")
            return
        if abs(nums[0] - expected["R@1"]) > tol or abs(nums[1] - expected["mAP"]) > tol:
            errs.append(
                f"{label}: table={nums[:2]} vs json=({expected['R@1']:.2f}, {expected['mAP']:.2f})"
            )

    def _chk_val(label: str, got: float, exp: float, tol: float = 0.02) -> None:
        if abs(got - exp) > tol:
            errs.append(f"{label}: table={got} vs json={exp}")

    # Table 1 (14 standard rows + 1 SOP-C Pullback sub-row = 15 rows)
    tab1_sources = [
        ("DN CLIP-B/16", "domainnet_clip_b16_lora.json", "std", False),
        ("DN SigLIP2-B", "domainnet_siglip2_b16_lora.json", "std", False),
        ("DN DINOv2-B/14", "domainnet_dinov2_b14.json", "std", False),
        ("DN CLIP-L/14", "domainnet_clip_l14.json", "std", False),
        ("DN Tent", "domainnet_plugin_tent.json", "std", False),
        ("DN SAR", "domainnet_plugin_sar_sam.json", "std", False),
        ("CUB CLIP-B/16", "cub200_c_clip_b16_lora.json", "std", False),
        ("CUB SigLIP2-B", "cub200_c_siglip2_b16.json", "siglip_cub", False),
        ("CUB CLIP-L/14", "cub200_c_clip_l14.json", "std", False),
        ("ROx CLIP-B/16", "roxford5k_c_clip_b16.json", "std", False),
        ("ROx DINOv2-B/14", "roxford5k_c_dinov2_b14.json", "std", False),
        ("ROx SigLIP2-B", "roxford5k_c_siglip2_b16.json", "std", False),
        ("SOP DINOv2-B/14", "sop_c_dinov2_b14.json", "std", False),
        ("SOP CLIP-B/16 (Adj)", "sop_c_clip_b16.json", "std", False),
    ]
    t1_rows = _parse_tex_rows(PAPER_TAB / "tab1_main_visual.tex")
    if len(t1_rows) != len(tab1_sources) + 1:
        errs.append(f"tab1 row count {len(t1_rows)} != {len(tab1_sources) + 1}")
    else:
        for row, (lbl, jf, mode, pb) in zip(t1_rows[:-1], tab1_sources):
            d = load_json(jf)
            if mode == "std":
                r, r02 = d["i2i_query_to_legacy_t20"], d["i2i_legacy_to_current_02t"]
                ours = r["atlas_fullpolar_cond"] if pb else r["atlas_fullpolar_cond_adjoint"]
                _chk_pair(f"tab1 {lbl} Src", row[2], r["source_only_eta0"])
                _chk_pair(f"tab1 {lbl} Ora", row[3], r["oracle_reindexed_t_vs_t"])
                _chk_pair(f"tab1 {lbl} NoComp", row[4], r["nocomp_zt_vs_z0"])
                _chk_pair(f"tab1 {lbl} Global", row[5], r["global_m1"])
                _chk_pair(f"tab1 {lbl} MLP", row[6], r["drift_adapter_mlp"])
                _chk_pair(f"tab1 {lbl} Adj", row[7], ours)
                _chk_pair(f"tab1 {lbl} 02t", row[8], r02["atlas_fullpolar_cond"])
                _chk_val(f"tab1 {lbl} dMAP", float(row[9]), round(ours["mAP"], 2) - round(r["global_m1"]["mAP"], 2))
            else:
                r, r02 = d["t20"], d["02t"]
                _chk_pair(f"tab1 {lbl} Src", row[2], r["source_only_eta0"])
                _chk_pair(f"tab1 {lbl} Ora", row[3], r["oracle_reindexed"])
                _chk_pair(f"tab1 {lbl} NoComp", row[4], r["nocomp"])
                _chk_pair(f"tab1 {lbl} Global", row[5], r["global_m1"])
                _chk_pair(f"tab1 {lbl} MLP", row[6], r["drift_adapter_mlp"])
                _chk_pair(f"tab1 {lbl} Adj", row[7], r["atlas_bc_adjoint"])
                _chk_pair(f"tab1 {lbl} 02t", row[8], r02["atlas_bc"])
                _chk_val(f"tab1 {lbl} dMAP", float(row[9]), round(r["atlas_bc_adjoint"]["mAP"], 2) - round(r["global_m1"]["mAP"], 2))
        sop_r = load_json("sop_c_clip_b16.json")["i2i_query_to_legacy_t20"]
        sub_row = t1_rows[-1]
        _chk_pair("tab1 SOP-C Pullback sub-row", sub_row[3], sop_r["atlas_fullpolar_cond"])
        _chk_val("tab1 SOP-C Pullback dMAP", float(sub_row[5]), round(sop_r["atlas_fullpolar_cond"]["mAP"], 2) - round(sop_r["global_m1"]["mAP"], 2))

    # Table 2 (6 cross-modal rows, zero max(): strict I2T=Pullback, T2I=Adjoint, plus NoComp I2T & T2I Ora)
    t2_sources = [
        ("Flickr CLIP-B/16", "flickr30k_c_clip_b16_lora.json"),
        ("Flickr SigLIP2-B", "flickr30k_c_siglip2_b16_lora.json"),
        ("Flickr CLIP-L/14", "flickr30k_c_clip_l14.json"),
        ("COCO CLIP-B/16", "mscoco5k_c_clip_b16.json"),
        ("COCO SigLIP2-B", "mscoco5k_c_siglip2_b16.json"),
        ("COCO CLIP-L/14", "mscoco5k_c_clip_l14.json"),
    ]
    t2_rows = _parse_tex_rows(PAPER_TAB / "tab2_cross_modal.tex")
    if len(t2_rows) != len(t2_sources):
        errs.append(f"tab2 row count {len(t2_rows)} != {len(t2_sources)}")
    else:
        for row, (lbl, jf) in zip(t2_rows, t2_sources):
            d = load_json(jf)
            cm, mv = d["cross_modal_eval"], d["multi_version_stream_index"]
            _chk_pair(f"tab2 {lbl} Src I2T", row[2], cm["source_only_eta0"]["I2T"])
            _chk_pair(f"tab2 {lbl} NoComp I2T", row[3], cm["nocomp_zt_vs_txt0"]["I2T"])
            _chk_pair(f"tab2 {lbl} Global I2T", row[4], cm["global_m1"]["I2T"])
            _chk_pair(f"tab2 {lbl} MLP I2T", row[5], cm["drift_adapter_mlp"]["I2T"])
            _chk_pair(f"tab2 {lbl} Ours I2T", row[6], cm["atlas_fullpolar_cond"]["I2T"])
            _chk_pair(f"tab2 {lbl} Ora T2I", row[7], cm["nocomp_zt_vs_txt0"]["T2I_final_img"])
            _chk_pair(f"tab2 {lbl} Global T2I", row[8], cm["global_m1"]["T2I_final_img"])
            _chk_pair(f"tab2 {lbl} Ours T2I (Adj)", row[9], cm["atlas_fullpolar_cond_adjoint"]["T2I_final_img"])
            tmv_nums = _extract_nums(row[10])
            _chk_val(f"tab2 {lbl} T2I_MV G", tmv_nums[0], cm["global_m1"]["T2I_stream_mv"]["mAP"])
            _chk_val(f"tab2 {lbl} T2I_MV Ours", tmv_nums[1], cm["atlas_fullpolar_cond"]["T2I_stream_mv"]["mAP"])
            imv_nums = _extract_nums(row[11])
            _chk_val(f"tab2 {lbl} I2I_MV NC", imv_nums[0], mv["nocomp_mv"]["mAP"])
            _chk_val(f"tab2 {lbl} I2I_MV G", imv_nums[1], mv["global_m1"]["mAP"])
            _chk_val(f"tab2 {lbl} I2I_MV Ours", imv_nums[2], mv["atlas_fullpolar_cond"]["mAP"])

    # Table 3 (7 competitor rows)
    mat = load_json("competitor_matrix.json")
    traj = load_json("trajectory_evolution.json")
    t3_rows = _parse_tex_rows(PAPER_TAB / "tab3_competitors.tex")
    if len(t3_rows) != 7:
        errs.append(f"tab3 row count {len(t3_rows)} != 7")
    else:
        for row, key in zip(t3_rows[:6], [
            ("traj", "domainnet_clip_b16"),
            ("mat", "domainnet_siglip2_b16"),
            ("mat", "domainnet_dinov2_b14"),
            ("traj", "cub200_c_clip_b16"),
            ("mat", "cub200_c_siglip2_b16"),
            ("mat", "roxford5k_c_clip_b16"),
        ]):
            src, k = key
            rep = traj[k]["final"] if src == "traj" else mat[k]["t20"]
            adj_key = "atlas_bc_adj" if src == "traj" else "atlas_bc_adjoint"
            for ci, mk in enumerate(["oracle_reindexed", "chained_polar", "global_m1", "qdc_gaussian_ot", "ortho_residual", "drift_adapter_mlp", "naive_piecewise", adj_key], start=1):
                _chk_val(f"tab3 {k} col{ci}", float(row[ci]), rep[mk]["mAP"])
        cm = mat["flickr30k_c_clip_b16"]["cross_modal"]
        for ci, mk in enumerate(
            ["chained_polar", "global_m1", "qdc_gaussian_ot", "ortho_residual", "drift_adapter_mlp", "naive_piecewise", "atlas_bc"],
            start=2,
        ):
            _chk_val(f"tab3 flickr {mk}", float(t3_rows[6][ci]), cm[mk]["I2T"]["mAP"])

    # Cross-table Oracle consistency check (Table I vs Table III for SigLIP2-B and DINOv2-B/14)
    sig_t1_ora = load_json("domainnet_siglip2_b16_lora.json")["i2i_query_to_legacy_t20"]["oracle_reindexed_t_vs_t"]["mAP"]
    sig_t3_ora = mat["domainnet_siglip2_b16"]["t20"]["oracle_reindexed"]["mAP"]
    if abs(sig_t1_ora - sig_t3_ora) > 0.15:
        errs.append(f"Table I vs Table III DomainNet SigLIP2 Oracle mismatch: {sig_t1_ora:.2f} vs {sig_t3_ora:.2f}")
    dino_t1_ora = load_json("domainnet_dinov2_b14.json")["i2i_query_to_legacy_t20"]["oracle_reindexed_t_vs_t"]["mAP"]
    dino_t3_ora = mat["domainnet_dinov2_b14"]["t20"]["oracle_reindexed"]["mAP"]
    if abs(dino_t1_ora - dino_t3_ora) > 0.15:
        errs.append(f"Table I vs Table III DomainNet DINOv2 Oracle mismatch: {dino_t1_ora:.2f} vs {dino_t3_ora:.2f}")

    # Table 4 (Ablation + Reverse Order + 3-Seed)
    abl = load_json("ablations_and_robustness.json")
    dn_a = abl["domainnet_ablation_sensitivity"]["ablation_7way"]
    cub_a = abl["cub200_c_ablation_sensitivity"]["ablation_7way"]
    t4_rows = _parse_tex_rows(PAPER_TAB / "tab4_ablation_order.tex")
    abl_keys = [
        "1_global_rigid_m1",
        "2_drift_adapter_mlp",
        "5_naive_piecewise_m8",
        "6_ortho_atlas_m8_g0",
        "4_global_unclamped_m1",
        "3_global_fullpolar_cond_m1",
        "7_atlas_bc_full",
    ]
    for row, ak in zip(t4_rows[:7], abl_keys):
        _chk_pair(f"tab4 {ak} dn_adj", row[1], dn_a[ak]["t20_adjoint"])
        _chk_val(f"tab4 {ak} dn_mv", float(row[2]), dn_a[ak]["mv_index"]["mAP"])
        _chk_pair(f"tab4 {ak} cub_adj", row[3], cub_a[ak]["t20_adjoint"])
        _chk_pair(f"tab4 {ak} cub_02t", row[4], cub_a[ak]["02t_forward"])
    rev = abl["domainnet_order_reverse"]
    rev_row = next((r for r in t4_rows if r[0].startswith("Reverse")), None)
    if rev_row is None:
        errs.append("tab4 missing Reverse row")
    else:
        _chk_pair("tab4 reverse oracle", rev_row[1], rev["oracle_reindexed"])
        _chk_pair("tab4 reverse global", rev_row[2], rev["global_m1"]["t20_pullback"])
        _chk_pair("tab4 reverse mlp", rev_row[3], rev["drift_adapter_mlp"]["t20_pullback"])
        _chk_pair("tab4 reverse atlas", rev_row[4], rev["atlas_bc"]["t20_adjoint"])

    dn_seq_s = abl.get("sequential_5seeds_summary", {}).get("domainnet_clip_b16_seq", {})
    dn_iid_s = abl.get("domainnet_iid_5seeds_summary", {})
    if dn_seq_s:
        seq_row = next((r for r in t4_rows if r[0].startswith("5-Seed Seq.")), None)
        if seq_row is None:
            errs.append("tab4 missing 5-Seed Seq. mAP row")
        else:
            for ci, mk in [(1, "oracle_mAP"), (2, "global_m1_mAP"), (3, "drift_adapter_mlp_mAP"), (4, "atlas_bc_adj_mAP")]:
                nums = _extract_nums(seq_row[ci])
                _chk_val(f"tab4 seq5 {mk} mean", nums[0], dn_seq_s[mk]["mean"])
                _chk_val(f"tab4 seq5 {mk} std", nums[1], dn_seq_s[mk]["std"])
    for lbl_row, sk_row, src_dict in [
        ("5-Seed i.i.d. R@1", "R@1", dn_iid_s),
        ("5-Seed i.i.d. mAP", "mAP", dn_iid_s),
    ]:
        rr = next((r for r in t4_rows if r[0].startswith(lbl_row)), None)
        if rr is None:
            errs.append(f"tab4 missing {lbl_row} row")
        elif src_dict:
            sfx = "_R1" if sk_row == "R@1" else "_mAP"
            for ci, pfx in [(1, "oracle"), (2, "global_m1"), (3, "drift_adapter_mlp"), (4, "atlas_bc_adj")]:
                nums = _extract_nums(rr[ci])
                _chk_val(f"tab4 iid5 {lbl_row} {pfx} mean", nums[0], src_dict[f"{pfx}{sfx}"]["mean"])
                _chk_val(f"tab4 iid5 {lbl_row} {pfx} std", nums[1], src_dict[f"{pfx}{sfx}"]["std"])
    mv_row = next((r for r in t4_rows if r[0].startswith("5-Seed i.i.d. MV")), None)
    if mv_row is not None and dn_iid_s:
        for ci, mk in [(2, "global_m1_mv_mAP"), (4, "atlas_bc_mv_mAP")]:
            nums = _extract_nums(mv_row[ci])
            _chk_val(f"tab4 iid5 mv {mk} mean", nums[0], dn_iid_s[mk]["mean"])
            _chk_val(f"tab4 iid5 mv {mk} std", nums[1], dn_iid_s[mk]["std"])

    # Table 5 (1M Scalability)
    sc = load_json("scalability_1m_benchmark.json")
    g = sc["part_a_latency_memory_grid"]
    t5_rows = _parse_tex_rows(PAPER_TAB / "tab5_1m_scalability.tex")
    for row, dk in zip(t5_rows, ["d512", "d768", "d1024"]):
        e = g[dk]["atlas_bc_by_M"]["8"]
        _chk_val(f"tab5 {dk} upd", float(row[1]), e["update_b64_ms"], tol=0.1)
        _chk_val(f"tab5 {dk} adj_b1", float(row[2]), e["adjoint_b1_us"], tol=0.1)
        _chk_val(f"tab5 {dk} adj_b64", float(row[3]), e["adjoint_b64_per_q_us"], tol=0.02)
        _chk_val(f"tab5 {dk} state_mb", float(row[4]), e["state_mb"], tol=0.1)
        if dk in ("d512", "d768"):
            idx_k = f"index_1m_{dk}_fp16"
            _chk_val(
                f"tab5 {dk} b64_overhead_pct",
                _extract_nums(row[5])[0],
                sc["part_b_1m_end_to_end"][idx_k]["b64_overhead_pct"],
                tol=0.1,
            )

    # Table 6 (Numerical Theorem Verification - full 10 rows)
    tv = load_json("theorem_verification.json")
    t6_rows = _parse_tex_rows(PAPER_TAB / "tab6_theorem_verif.tex")
    if len(t6_rows) != 10:
        errs.append(f"tab6 row count {len(t6_rows)} != 10")
    else:
        p1, t1, t2, t3 = tv["proposition_1"], tv["theorem_1"], tv["theorem_2"], tv["theorem_3"]
        r0 = _extract_sci_nums(t6_rows[0][2])
        _chk_val("tab6 prop1 b64_eta0", r0[0], p1["batch64_eta0_max_err"], tol=1e-7)
        _chk_val("tab6 prop1 rank1_eta0", r0[1], p1["rank1_eta0_max_err"], tol=1e-7)
        r1 = _extract_sci_nums(t6_rows[1][2])
        for idx_v, key_v in enumerate(["rank1_asym_orth_err", "adv_5probe_spd_err", "overflow_1e38_err", "tiny_1e38_err", "ns_guard_tight_err"]):
            _chk_val(f"tab6 prop1 {key_v}", r1[idx_v], p1[key_v], tol=1e-7)
        r2 = _extract_sci_nums(t6_rows[2][2])
        _chk_val("tab6 prop1 rigid_p", r2[0], p1["rigid_reduction_p_err"], tol=1e-7)
        _chk_val("tab6 prop1 rigid_adj", r2[1], p1["rigid_reduction_adj_err"], tol=1e-7)
        _chk_val("tab6 thm1a", _extract_sci_nums(t6_rows[3][2])[0], t1["part_a_inv_pullback_err"], tol=1e-7)
        _chk_val("tab6 thm1b", _extract_sci_nums(t6_rows[4][2])[0], t1["part_b_adjoint_duality_err"], tol=1e-7)
        thm1c_nums = _extract_nums(t6_rows[5][2])
        _chk_val("tab6 thm1c rand", thm1c_nums[0], t1["part_c_random_rel_warp"], tol=2e-4)
        _chk_val("tab6 thm1c witness", thm1c_nums[1], t1["part_c_worst_case_witness"], tol=1e-5)
        thm2_nums = _extract_nums(t6_rows[6][2])
        _chk_val("tab6 thm2 emp", thm2_nums[0], t2["empirical_best_global_mse"], tol=2e-4)
        _chk_val("tab6 thm2 qbar_tr", thm2_nums[1], t2["exact_trace_mse_at_qbar"], tol=2e-4)
        _chk_val("tab6 thm2 noisy", thm2_nums[2], t2["noisy_emp_mse"], tol=2e-4)
        _chk_val("tab6 thm2 narrow", thm2_nums[3], t2["narrow_cone_emp_mse"], tol=2e-4)
        t3a_nums = _extract_nums(t6_rows[7][2])
        t3a_bnds = _extract_nums(t6_rows[7][3])
        _chk_val("tab6 thm3a uncentered", t3a_nums[0], t3["part_a_max_emp_lip"], tol=2e-4)
        _chk_val("tab6 thm3a centered", t3a_nums[1], t3["part_a_centered_emp_lip"], tol=2e-4)
        _chk_val("tab6 thm3a bound", t3a_bnds[0], t3["part_a_lip_bound"], tol=2e-4)
        _chk_val("tab6 thm3a cbound", t3a_bnds[1], t3["part_a_centered_lip_bound"], tol=2e-4)
        if "part_a_nearpole_emp_lip" in t3 and len(t3a_nums) >= 3 and len(t3a_bnds) >= 3:
            _chk_val("tab6 thm3a nearpole", t3a_nums[2], t3["part_a_nearpole_emp_lip"], tol=0.02)
            _chk_val("tab6 thm3a npbound", t3a_bnds[2], t3["part_a_nearpole_lip_bound"], tol=0.02)
        t3b_nums = _extract_nums(t6_rows[8][2])
        t3b_bnds = _extract_nums(t6_rows[8][3])
        _chk_val("tab6 thm3b dense", t3b_nums[0], t3["part_b_shrinkage"]["dense_chart"]["emp_polar_dev"], tol=2e-4)
        _chk_val("tab6 thm3b sparse", t3b_nums[1], t3["part_b_shrinkage"]["sparse_tail_chart"]["emp_polar_dev"], tol=2e-4)
        _chk_val("tab6 thm3b dense_li", t3b_bnds[0], t3["part_b_shrinkage"]["dense_chart"]["li_bound"], tol=2e-4)
        _chk_val("tab6 thm3b sparse_li", t3b_bnds[1], t3["part_b_shrinkage"]["sparse_tail_chart"]["li_bound"], tol=2e-4)
        _chk_val("tab6 thm3c emp", _extract_nums(t6_rows[9][2])[0], t3["part_c_max_cos_dist"], tol=2e-4)
        t3c_exp = t3["part_c_bound_2delta"] if "part_c_bound_2delta" in t3 else t3["part_c_bound_4delta"]
        _chk_val("tab6 thm3c bound", _extract_nums(t6_rows[9][3])[0], t3c_exp, tol=2e-4)

    # Table 7 (Partial Backfill - all ratios + Forward-MLP 0->t + unified 1M refresh times)
    bf = load_json("partial_backfill.json")
    t7_rows = _parse_tex_rows(PAPER_TAB / "tab7_partial_backfill.tex")
    ratios_cols = [(2, "0%"), (3, "10%"), (4, "25%"), (5, "50%"), (6, "75%")]
    has_fmlp = "forward_mlp_02t_0pct" in bf["domainnet_clip_b16"]
    rows_per_block = 5 if has_fmlp else 4
    for idx_b, bkey in enumerate(["domainnet_clip_b16", "cub200_c_clip_b16", "domainnet_clip_l14"]):
        rep = bf[bkey]
        base = idx_b * rows_per_block
        _chk_val(f"tab7 {bkey} adj0", float(t7_rows[base][2]), rep["atlas_bc_0pct_adjoint"]["mAP"])
        if has_fmlp:
            _chk_val(f"tab7 {bkey} fmlp0", float(t7_rows[base + 2][2]), rep["forward_mlp_02t_0pct"]["mAP"])
            _chk_val(f"tab7 {bkey} global0", float(t7_rows[base + 3][2]), rep["global_m1_0pct"]["mAP"])
        else:
            _chk_val(f"tab7 {bkey} global0", float(t7_rows[base + 2][2]), rep["global_m1_0pct"]["mAP"])
        for ci, rk in ratios_cols:
            _chk_val(f"tab7 {bkey} naive {rk}", float(t7_rows[base + 1][ci]), rep["curves"][rk]["naive_random"]["mAP"])
            if has_fmlp:
                if ci > 2:
                    _chk_val(f"tab7 {bkey} fmlp_prio {rk}", float(t7_rows[base + 2][ci]), rep["curves"][rk]["forward_mlp_drift_prio"]["mAP"])
                    _chk_val(f"tab7 {bkey} glob_prio {rk}", float(t7_rows[base + 3][ci]), rep["curves"][rk]["global_m1_drift_prio"]["mAP"])
                _chk_val(f"tab7 {bkey} hyb {rk}", float(t7_rows[base + 4][ci]), rep["curves"][rk]["atlas_bc_drift_prio"]["mAP"])
            else:
                if ci > 2:
                    _chk_val(f"tab7 {bkey} glob_prio {rk}", float(t7_rows[base + 2][ci]), rep["curves"][rk]["global_m1_drift_prio"]["mAP"])
                _chk_val(f"tab7 {bkey} hyb {rk}", float(t7_rows[base + 3][ci]), rep["curves"][rk]["atlas_bc_drift_prio"]["mAP"])
        ora_exp = rep["oracle_100pct"]["mAP"]
        for off in range(1, rows_per_block):
            _chk_val(f"tab7 {bkey} oracle row+{off}", float(t7_rows[base + off][7]), ora_exp)
    time_base = 3 * rows_per_block
    if len(t7_rows) >= time_base + 2:
        b16_min_exp = bf["domainnet_clip_b16"]["curves"]["100%"]["reindex_1m_min"]
        l14_min_exp = bf["domainnet_clip_l14"]["curves"]["100%"]["reindex_1m_min"]
        _chk_val("tab7 time b16 100%", _extract_nums(t7_rows[time_base][7])[0], b16_min_exp, tol=0.05)
        _chk_val("tab7 time l14 100%", _extract_nums(t7_rows[time_base + 1][7])[0], l14_min_exp, tol=0.05)

    # Table 8a & 8b (Supplementary Tables S-II & S-III, when generated)
    t8a_path = PAPER_TAB / "tab8a_supp_robust_ann.tex"
    if t8a_path.exists():
        t8a_rows = _parse_tex_rows(t8a_path)
        seq_sum = abl.get("sequential_5seeds_summary", {})
        for skey, slbl in [
            ("domainnet_clip_b16_seq", "DomainNet (CLIP-B/16, Sequential)"),
            ("cub200_c_clip_b16_seq", "CUB-200-C (CLIP-B/16, Sequential)"),
        ]:
            if skey in seq_sum and seq_sum[skey]:
                if len(seq_sum[skey]["atlas_bc_adj_mAP"].get("values", [])) != 5:
                    errs.append(f"ablations {skey} expected 5 seeds, got {len(seq_sum[skey]['atlas_bc_adj_mAP'].get('values', []))}")
                row_s = next((r for r in t8a_rows if r[0].startswith(slbl)), None)
                if row_s is None:
                    errs.append(f"tab8a missing sequential 5-seed row {slbl}")
                else:
                    nums = _extract_sci_nums(row_s[4])
                    _chk_val(f"tab8a {slbl} atlas mean", nums[0], seq_sum[skey]["atlas_bc_adj_mAP"]["mean"], tol=0.02)
                    _chk_val(f"tab8a {slbl} atlas std", nums[1], seq_sum[skey]["atlas_bc_adj_mAP"]["std"], tol=0.02)
                    _chk_val(f"tab8a {slbl} atlas p", nums[-1], seq_sum[skey]["paired_ttest_atlas_vs_global_mAP_p"], tol=1e-4)
                    for ci, mk in [(1, "oracle_mAP"), (2, "global_m1_mAP"), (3, "drift_adapter_mlp_mAP")]:
                        mn = _extract_nums(row_s[ci])
                        _chk_val(f"tab8a {slbl} {mk} mean", mn[0], seq_sum[skey][mk]["mean"], tol=0.02)
                        _chk_val(f"tab8a {slbl} {mk} std", mn[1], seq_sum[skey][mk]["std"], tol=0.02)
        if len(abl.get("domainnet_iid_5seeds_summary", {}).get("atlas_bc_adj_mAP", {}).get("values", [])) != 5:
            errs.append("ablations domainnet_iid_5seeds_summary expected 5 seeds")
        mb_sum = abl.get("multibench_5seeds_summary", {})
        for mkey, mlbl in [
            ("cub200_c_clip_b16", "CUB-200-C (CLIP-B/16, i.i.d.)"),
            ("domainnet_dinov2_b14", "DomainNet (DINOv2-B/14, i.i.d.)"),
            ("roxford5k_c_clip_b16", "ROxford5k-C (CLIP-B/16, i.i.d.)"),
        ]:
            if mkey in mb_sum:
                if len(mb_sum[mkey]["atlas_bc_adj_mAP"].get("values", [])) != 5:
                    errs.append(f"ablations multibench {mkey} expected 5 seeds")
                row_m = next((r for r in t8a_rows if r[0].startswith(mlbl)), None)
                if row_m is None:
                    errs.append(f"tab8a missing 5-seed row {mlbl}")
                else:
                    nums = _extract_sci_nums(row_m[4])
                    _chk_val(f"tab8a {mlbl} atlas mean", nums[0], mb_sum[mkey]["atlas_bc_adj_mAP"]["mean"], tol=0.02)
                    _chk_val(f"tab8a {mlbl} atlas std", nums[1], mb_sum[mkey]["atlas_bc_adj_mAP"]["std"], tol=0.02)
                    _chk_val(f"tab8a {mlbl} atlas p", nums[-1], mb_sum[mkey]["paired_ttest_atlas_vs_global_mAP_p"], tol=1e-4)
                    for ci, mk in [(1, "oracle_mAP"), (2, "global_m1_mAP"), (3, "drift_adapter_mlp_mAP")]:
                        mn = _extract_nums(row_m[ci])
                        _chk_val(f"tab8a {mlbl} {mk} mean", mn[0], mb_sum[mkey][mk]["mean"], tol=0.02)
                        _chk_val(f"tab8a {mlbl} {mk} std", mn[1], mb_sum[mkey][mk]["std"], tol=0.02)
        part_c = sc.get("part_c_real_faiss_ann", {})
        if part_c.get("available") and part_c.get("indices"):
            for ikey, prefix in [
                ("ivf1024_flat", "IVF1024-Flat (np=32)"),
                ("ivf1024_flat_np128", "IVF1024-Flat (np=128)"),
                ("ivf1024_pq64", "IVF1024-PQ64 (np=32)"),
                ("ivf1024_pq64_np128", "IVF1024-PQ64 (np=128)"),
                ("hnsw32", "HNSW32 (efS=64)"),
            ]:
                if ikey in part_c["indices"]:
                    row_f = next((r for r in t8a_rows if r[0].startswith(prefix)), None)
                    if row_f is None:
                        errs.append(f"tab8a missing FAISS row {prefix}")
                    else:
                        idx_d = part_c["indices"][ikey]
                        _chk_val(f"tab8a {prefix} drift mAP@100", _extract_nums(row_f[1])[0], idx_d["methods"]["drift_adapter_mlp"]["mAP@100"], tol=0.02)
                        _chk_val(f"tab8a {prefix} glob mAP@100", _extract_nums(row_f[2])[0], idx_d["methods"]["global_m1_rigid"]["mAP@100"], tol=0.02)
                        nums = _extract_nums(row_f[3])
                        _chk_val(f"tab8a {prefix} atlas mAP@100", nums[0], idx_d["methods"]["atlas_bc_adjoint"]["mAP@100"], tol=0.02)
                        _chk_val(f"tab8a {prefix} R@10", nums[1], idx_d["methods"]["atlas_bc_adjoint"]["ann_recall_at_10_vs_exact"], tol=0.15)
                        _chk_val(f"tab8a {prefix} QPS", _extract_nums(row_f[4].replace(",", ""))[0], idx_d["b64_qps"], tol=2.0)
        for comp_jf, comp_tag in [
            ("cub200_c_dinov2_b14.json", "DINOv2-B/14 CUB-200-C"),
            ("roxford5k_c_clip_l14.json", "CLIP-L/14 ROxford5k-C"),
            ("sop_c_siglip2_b16.json", "SigLIP 2-B SOP-C"),
            ("sop_c_clip_l14.json", "CLIP-L/14 SOP-C"),
        ]:
            if not (OUT / comp_jf).exists():
                continue
            c_rep = load_json(comp_jf)["i2i_query_to_legacy_t20"]
            row_cd = next((r for r in t8a_rows if comp_tag in r[0]), None)
            if row_cd is None:
                errs.append(f"tab8a missing {comp_tag} row")
            else:
                joined_cd = " ".join(row_cd)
                for mk_cd in ["source_only_eta0", "oracle_reindexed_t_vs_t", "global_m1", "drift_adapter_mlp", "atlas_fullpolar_cond_adjoint", "atlas_fullpolar_cond"]:
                    tok_cd = f"{c_rep[mk_cd]['mAP']:.2f}"
                    if tok_cd not in joined_cd:
                        errs.append(f"tab8a {comp_tag} missing {mk_cd} mAP {tok_cd}")

    t8b_path = PAPER_TAB / "tab8b_supp_diagnostics.tex"
    if t8b_path.exists():
        t8b_rows = _parse_tex_rows(t8b_path)
        diag_path = OUT / "extended_diagnostics.json"
        if not diag_path.exists():
            errs.append("Missing outputs/extended_diagnostics.json")
        else:
            ed_full = load_json("extended_diagnostics.json")
            ed = ed_full["end_to_end_update_timing"]
            row_e2e = next((r for r in t8b_rows if r[0].startswith("E2E Update Time")), None)
            if row_e2e is None:
                errs.append("tab8b missing E2E Update Time row")
            else:
                b16_ms = ed["clip_b16_d512_b64"]["total_e2e_batch_update_ms"]
                l14_ms = ed["clip_l14_d768_b32"]["total_e2e_batch_update_ms"]
                joined = " ".join(row_e2e)
                if f"Tot {b16_ms:.1f}" not in joined or f"Tot {l14_ms:.1f}" not in joined:
                    errs.append(f"tab8b E2E timing mismatch vs extended_diagnostics.json: {joined}")
                tab5_txt = (PAPER_TAB / "tab5_1m_scalability.tex").read_text(encoding="utf-8")
                if f"{b16_ms:.1f}\\,ms" not in tab5_txt or f"{l14_ms:.1f}\\,ms" not in tab5_txt:
                    errs.append("tab5 caption E2E ms mismatch vs extended_diagnostics.json")
            cc = ed_full.get("micro_ablations", {})
            if cc:
                row_cc = next((r for r in t8b_rows if r[0].startswith("Cone Centering")), None)
                if row_cc is not None:
                    j_cc = " ".join(row_cc)
                    for dk_cc in ["domainnet_clip_b16", "cub200_c_clip_b16"]:
                        tok_on = f"{cc[dk_cc]['center_cone_true']['t20_adjoint']['mAP']:.2f}"
                        if tok_on not in j_cc:
                            errs.append(f"tab8b Cone Centering missing {dk_cc} {tok_on}")
            for cm_lbl, cm_jf in t2_sources:
                cm_full = load_json(cm_jf)["cross_modal_eval"]
                row_cm = next((r for r in t8b_rows if r[0].startswith(cm_lbl.replace("Flickr ", "Flickr30K-C ").replace("COCO ", "MSCOCO-5K-C "))), None)
                if row_cm is None:
                    # Try matching normalized prefix
                    b_name = "Flickr30K-C" if "Flickr" in cm_lbl else "MSCOCO-5K-C"
                    m_name = cm_lbl.split()[-1].replace("SigLIP2-B", "SigLIP 2-B")
                    row_cm = next((r for r in t8b_rows if b_name in r[0] and m_name in r[0]), None)
                if row_cm is None:
                    errs.append(f"tab8b missing Cross-Modal row for {cm_lbl}")
                else:
                    pb_nums = _extract_nums(row_cm[1])
                    adj_nums = _extract_nums(row_cm[2])
                    r5_nums = _extract_nums(row_cm[3])
                    _chk_val(f"tab8b {cm_lbl} T2I PB mAP", pb_nums[1], cm_full["atlas_fullpolar_cond"]["T2I_final_img"]["mAP"])
                    _chk_val(f"tab8b {cm_lbl} T2I Adj mAP", adj_nums[1], cm_full["atlas_fullpolar_cond_adjoint"]["T2I_final_img"]["mAP"])
                    _chk_val(f"tab8b {cm_lbl} I2T R@5", r5_nums[0], cm_full["atlas_fullpolar_cond"]["I2T"]["R@5"])
        t8c_rows = _parse_tex_rows(PAPER_TAB / "tab8c_supp_hyperparams.tex")
        if len(t8c_rows) != 12:
            errs.append(f"tab8c row count {len(t8c_rows)} != 12")
        t8c_txt = (PAPER_TAB / "tab8c_supp_hyperparams.tex").read_text(encoding="utf-8")
        if r"\raggedright\arraybackslash" not in t8c_txt:
            errs.append("tab8c missing \\raggedright\\arraybackslash wrapping guard")
    else:
        if skipped is not None:
            skipped.append("supp_tables (tab8a/tab8b missing)")
    return errs


def verify_readme_and_model_card(
    skipped: Optional[List[str]] = None,
    manifest_override: Optional[Path] = None,
) -> List[str]:
    errs: List[str] = []
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    # 1) Verify Headline Benchmark Table rows in README.md against outputs/*.json
    headline_map = {
        "DomainNet (`C→P→S`) | CLIP ViT-B/16": "domainnet_clip_b16_lora.json",
        "DomainNet (`C→P→S`) | SigLIP 2 Base": "domainnet_siglip2_b16_lora.json",
        "DomainNet (`C→P→S`) | DINOv2 ViT-B/14": "domainnet_dinov2_b14.json",
        "DomainNet (`C→P→S`) | CLIP ViT-L/14": "domainnet_clip_l14.json",
        "DomainNet (Tent)": "domainnet_plugin_tent.json",
        "DomainNet (SAR-SAM)": "domainnet_plugin_sar_sam.json",
        "CUB-200-C": "cub200_c_clip_l14.json",
        "ROxford5k-C": "roxford5k_c_clip_b16.json",
        "SOP-C": "sop_c_dinov2_b14.json",
    }
    in_headline = False
    checked_headline = 0
    for line in readme.splitlines():
        if line.startswith("## Headline Benchmark Results"):
            in_headline = True
            continue
        if in_headline and line.startswith("---"):
            break
        if in_headline and line.startswith("| **"):
            cols = [c.strip() for c in line.strip("| ").split("|")]
            if len(cols) < 8:
                continue
            key_sig = f"{cols[0].replace('**', '')} | {cols[1]}"
            matched_jf = None
            for pat_k, jf in headline_map.items():
                if cols[0].replace("**", "") == pat_k or key_sig.startswith(pat_k):
                    matched_jf = jf
                    break
            if matched_jf:
                checked_headline += 1
                r = load_json(matched_jf)["i2i_query_to_legacy_t20"]
                for ci, jk in [(2, "source_only_eta0"), (3, "oracle_reindexed_t_vs_t"), (4, "global_m1"), (5, "drift_adapter_mlp"), (6, "atlas_fullpolar_cond_adjoint")]:
                    nums = _extract_nums(cols[ci].replace("**", ""))
                    if abs(nums[0] - r[jk]["R@1"]) > 0.02 or abs(nums[1] - r[jk]["mAP"]) > 0.02:
                        errs.append(f"README headline {matched_jf} col{ci}: {nums[:2]} vs {(r[jk]['R@1'], r[jk]['mAP'])}")
                delta_num = _extract_nums(cols[7].replace("**", ""))[0]
                exp_delta = r["atlas_fullpolar_cond_adjoint"]["mAP"] - r["global_m1"]["mAP"]
                if abs(delta_num - exp_delta) > 0.02:
                    errs.append(f"README headline {matched_jf} delta: {delta_num} vs {exp_delta:.2f}")
            elif "1M Distractor DB" in cols[0]:
                checked_headline += 1
                acc1m = load_json("scalability_1m_benchmark.json")["part_b_1m_end_to_end"]["accuracy_1m_cone_matched_domainnet"]
                for ci, mk in [(3, "oracle_reindexed_1m"), (4, "global_m1_rigid"), (5, "drift_adapter_mlp"), (6, "atlas_bc_adjoint")]:
                    nums = _extract_nums(cols[ci].replace("**", ""))
                    if len(nums) < 2 or abs(nums[0] - acc1m[mk]["R@1"]) > 0.02 or abs(nums[1] - acc1m[mk]["mAP@100"]) > 0.02:
                        errs.append(f"README headline 1M {mk} mismatch: {nums}")
    if checked_headline != 10:
        errs.append(f"README headline checked {checked_headline} rows, expected 10")

    # 2) Verify MANIFEST.json vs README Released Checkpoints & MODEL_CARD.md (and HF card README.md when present)
    if manifest_override is not None:
        manifest_path = manifest_override
    elif (ROOT / "checkpoints" / "MANIFEST.json").exists():
        manifest_path = ROOT / "checkpoints" / "MANIFEST.json"
    else:
        manifest_path = ROOT / "configs" / "hf_manifest_v1.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        model_card = (ROOT / "MODEL_CARD.md").read_text(encoding="utf-8")
        md_targets: List[Tuple[str, str]] = [("README.md", readme), ("MODEL_CARD.md", model_card)]
        hf_card_path = manifest_path.parent / "README.md"
        if hf_card_path.exists() and hf_card_path.resolve() != (ROOT / "README.md").resolve():
            md_targets.append((str(hf_card_path.name), hf_card_path.read_text(encoding="utf-8")))
        for entry in manifest["checkpoints"]:
            cname = entry["checkpoint_name"]
            m = entry["metrics"]
            for md_name, md_txt in md_targets:
                if cname not in md_txt:
                    errs.append(f"{md_name} missing checkpoint {cname}")
            if "cross_modal" in m:
                i2t = m["cross_modal"]["atlas_bc_pullback_i2t"]
                expect_token = f"{i2t['R@1']:.2f}/{i2t['mAP']:.2f}"
            else:
                adj = m["atlas_bc_adjoint"]
                expect_token = f"{adj['R@1']:.2f}/{adj['mAP']:.2f}"
            for md_name, md_txt in md_targets:
                line = next((ln for ln in md_txt.splitlines() if f"`{cname}`" in ln), "")
                compact_line = line.replace(" / ", "/")
                if expect_token not in compact_line:
                    errs.append(f"{md_name} metric mismatch for {cname}: expected {expect_token} in {line!r}")

        abl = load_json("ablations_and_robustness.json")
        sc = load_json("scalability_1m_benchmark.json")
        dn_iid = abl["domainnet_iid_5seeds_summary"]["atlas_bc_adj_mAP"]["mean"]
        hnsw_qps = int(round(sc["part_c_real_faiss_ann"]["indices"]["hnsw32"]["b64_qps"]))
        dn_token = f"{dn_iid:.2f}"
        qps_token = f"{hnsw_qps:,}"
        for md_name, md_txt in md_targets:
            if dn_token not in md_txt:
                errs.append(f"{md_name} missing DomainNet i.i.d. 5-seed mean {dn_token}")
            if qps_token not in md_txt:
                errs.append(f"{md_name} missing FAISS HNSW32 QPS {qps_token}")
    else:
        if manifest_override is not None:
            errs.append(f"Explicit --manifest file not found: {manifest_path}")
        elif skipped is not None:
            skipped.append(f"checkpoints_manifest ({manifest_path} missing; pass --manifest /path/to/MANIFEST.json)")
    return errs


def verify_docs_and_sanitization() -> List[str]:
    errs: List[str] = []
    proofs = (ROOT / "docs" / "THEOREMS_AND_PROOFS.md").read_text(encoding="utf-8")
    if "\\operatorname" in proofs:
        errs.append("docs/THEOREMS_AND_PROOFS.md contains \\operatorname (incompatible with GitHub MathJax)")

    # Ensure unit-test count mentioned in README.md & docs/REPRODUCE.md stays synchronized with tests/test_*.py
    test_count = sum(
        len(re.findall(r"^\s+def test_[A-Za-z0-9_]+\s*\(", tf.read_text(encoding="utf-8"), flags=re.MULTILINE))
        for tf in sorted((ROOT / "tests").glob("test_*.py"))
    )
    readme_txt = (ROOT / "README.md").read_text(encoding="utf-8")
    repro_txt = (ROOT / "docs" / "REPRODUCE.md").read_text(encoding="utf-8")
    if f"({test_count} tests:" not in readme_txt:
        errs.append(f"README.md unit test count out of sync with tests/ (expected '({test_count} tests:')")
    if f"{test_count}-test" not in repro_txt:
        errs.append(f"docs/REPRODUCE.md unit test count out of sync with tests/ (expected '{test_count}-test')")

    # When local manuscript LaTeX sources exist, ensure qualitative PDFs contain real thumbnails rather than gray placeholders
    if (ROOT / "paper" / "main.tex").exists():
        for fn, min_bytes in (("fig6_qualitative_main.pdf", 30_000), ("fig6_qualitative_top5.pdf", 60_000)):
            fp = ROOT / "paper" / "figures" / fn
            if not fp.exists() or fp.stat().st_size < min_bytes:
                sz = fp.stat().st_size if fp.exists() else 0
                errs.append(
                    f"paper/figures/{fn} is missing or appears to use gray placeholder thumbnails ({sz} B < {min_bytes} B; set ATLAS_DATA_ROOT)"
                )

    home_prefix = "/" + "home/" + "[A-Za-z0-9_.-]+/"
    win_users = "C:\\\\" + "Users" + "\\\\"
    tok_ghp = "ghp" + "_" + "[A-Za-z0-9]+"
    tok_pat = "github" + "_pat_" + "[A-Za-z0-9_]+"
    tok_hf = "hf" + "_" + "[A-Za-z0-9]{15,}"
    leak_pat = re.compile(f"{home_prefix}|{win_users}|{tok_ghp}|{tok_pat}|{tok_hf}")
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(ROOT))
        if any(rel.startswith(x) for x in [".git/", "paper/", "checkpoints/", "__pycache__/"]):
            continue
        if p.suffix in {".png", ".pdf", ".pyc", ".safetensors", ".jpg"}:
            continue
        for idx, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            if leak_pat.search(line):
                errs.append(f"Sanitization leak in {rel}:{idx}: {line.strip()[:80]}")
    return errs


def main() -> int:
    global OUT, PAPER_TAB
    parser = argparse.ArgumentParser(
        description="Verify JSON logs, LaTeX tables, README/model card metrics, and repository sanitization."
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help="Optional override for JSON outputs directory (defaults to ATLAS_OUT_DIR or repo outputs/).",
    )
    parser.add_argument(
        "--tables_dir",
        type=str,
        default=None,
        help="Optional override for LaTeX tables directory (defaults to repo paper/tables/).",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Optional path to checkpoints MANIFEST.json (e.g., downloaded from Hugging Face Hub for --strict checks).",
    )
    parser.add_argument("--quiet", action="store_true", help="Only print summary counts without per-issue details.")
    parser.add_argument("--strict", action="store_true", help="Fail if any optional check (e.g. MANIFEST or supp tables) is skipped.")
    args = parser.parse_args()

    OUT = _resolve_out_dir(args.out_dir)
    if args.tables_dir:
        PAPER_TAB = Path(args.tables_dir).expanduser().resolve()
    manifest_override = Path(args.manifest).expanduser().resolve() if args.manifest else None

    skipped: List[str] = []
    n_json, nan_errs = scan_nan_inf()
    if args.strict and not args.tables_dir and not PAPER_TAB.exists():
        with tempfile.TemporaryDirectory(prefix="atlas_verify_tabs_") as tmp_tabs:
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "generate_paper_assets.py"),
                    "--only_tables",
                    "--out_dir",
                    str(OUT),
                    "--tab_dir",
                    tmp_tabs,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            prev_tab = PAPER_TAB
            try:
                PAPER_TAB = Path(tmp_tabs)
                tab_errs = verify_latex_tables(skipped)
            finally:
                PAPER_TAB = prev_tab
    else:
        tab_errs = verify_latex_tables(skipped)
    md_errs = verify_readme_and_model_card(skipped, manifest_override=manifest_override)
    doc_errs = verify_docs_and_sanitization()
    strict_errs = [f"Skipped check under --strict: {s}" for s in skipped] if args.strict else []
    all_errs = nan_errs + tab_errs + md_errs + doc_errs + strict_errs

    report = {
        "outputs_json_scanned": n_json,
        "nan_inf_errors": len(nan_errs),
        "latex_table_errors": len(tab_errs),
        "readme_and_card_errors": len(md_errs),
        "docs_and_sanitization_errors": len(doc_errs),
        "skipped_checks": skipped,
        "total_issues": len(all_errs),
        "details": [] if args.quiet else all_errs,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if not all_errs else 1


if __name__ == "__main__":
    raise SystemExit(main())
