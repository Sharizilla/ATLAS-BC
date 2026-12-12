#!/usr/bin/env bash
# End-to-End Open-Source Reproduction Script for ATLAS-BC
# Usage:
#   ./reproduce_all.sh theorems     # Verify Proposition 1 & Theorems 1-3 (<3s)
#   ./reproduce_all.sh assets       # Regenerate all 8 vector figures + 10 LaTeX tables from outputs/*.json (~6s)
#   ./reproduce_all.sh paper        # Build 10-page IEEE TIP main PDF + 6-page Supplementary PDF (~8s)
#   ./reproduce_all.sh fast         # theorems + assets + paper (~18s)
#   ./reproduce_all.sh checkpoints  # Export & round-trip verify all 14 checkpoints (~30m on RTX 3090)
#   ./reproduce_all.sh full         # Full single-GPU reproduction (experiments -> figures/tables -> PDFs)

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
MODE="${1:-assets}"
DATA_ARGS=()
if [[ -n "${ATLAS_DATA_ROOT:-}" ]]; then
  DATA_ARGS=(--data_root "$ATLAS_DATA_ROOT")
fi

export HF_HUB_DISABLE_PROGRESS_BARS="${HF_HUB_DISABLE_PROGRESS_BARS:-1}"

cd "$ROOT_DIR"

run_theorems() {
  echo "[Stage 1/5] Verifying Proposition 1 and Theorems 1-3..."
  "$PYTHON" scripts/verify_theorems.py --out outputs/theorem_verification.json
}

run_theorems_fast() {
  echo "[Stage 1/5] Verifying Proposition 1 and Theorems 1-3 (isolated fast output)..."
  local tmp_thm
  tmp_thm="$(mktemp)"
  trap 'rm -f "${tmp_thm:-}"' RETURN
  "$PYTHON" scripts/verify_theorems.py --out "$tmp_thm"
}

run_experiments() {
  echo "[Stage 2/5] Running streaming retrieval & TTA plug-in benchmarks (DomainNet, CUB-200-C, Flickr30K-C, DINOv2, Tent/SAR)..."
  "$PYTHON" scripts/run_streaming_benchmarks.py --benchmarks flickr30k_c \
    "${DATA_ARGS[@]}" --model_dir clip_b16 --param_mode lora --lr 3e-4
  "$PYTHON" scripts/run_streaming_benchmarks.py --benchmarks flickr30k_c \
    "${DATA_ARGS[@]}" --model_dir siglip2_b16 --param_mode lora --lr 1e-4
  "$PYTHON" scripts/run_streaming_benchmarks.py --benchmarks cub200_c domainnet_stream \
    "${DATA_ARGS[@]}" --model_dir clip_b16 --param_mode lora --lr 5e-5
  "$PYTHON" scripts/run_streaming_benchmarks.py --benchmarks domainnet_stream \
    "${DATA_ARGS[@]}" --model_dir siglip2_b16 --param_mode lora --lr 5e-5
  "$PYTHON" scripts/run_visual_and_plugin_benchmarks.py "${DATA_ARGS[@]}"

  echo "[Stage 3/5] Running extended benchmarks, ablations/5-seed, 1M ANN scalability, partial backfill, and trajectories..."
  "$PYTHON" scripts/run_extended_benchmarks.py "${DATA_ARGS[@]}" --blocks mscoco roxford sop vitl14 --overwrite
  "$PYTHON" scripts/run_ablations_and_robustness.py "${DATA_ARGS[@]}" --include_multiseed
  "$PYTHON" scripts/run_1m_scalability.py "${DATA_ARGS[@]}"
  "$PYTHON" scripts/run_partial_backfill.py "${DATA_ARGS[@]}"
  "$PYTHON" scripts/run_competitor_and_trajectory.py "${DATA_ARGS[@]}"
  "$PYTHON" scripts/run_extended_diagnostics.py "${DATA_ARGS[@]}"
}

run_assets() {
  echo "[Stage 4/5] Regenerating all 8 publication vector figures & 10 LaTeX tables..."
  "$PYTHON" scripts/generate_paper_assets.py
}

run_paper() {
  echo "[Stage 5/5] Compiling IEEE TIP 10-page main paper & 6-page supplementary PDFs..."
  if [ -f paper/Makefile ] && [ -f paper/main.tex ]; then
    PYTHON="$PYTHON" make -C paper all
  else
    echo "[INFO] Local manuscript LaTeX sources not bundled; skipping PDF build."
  fi
}

run_checkpoints() {
  echo "[Checkpoints] Exporting & round-trip verifying all 14 checkpoints..."
  "$PYTHON" scripts/export_hf_checkpoints.py "${DATA_ARGS[@]}"
}

case "$MODE" in
  theorems)
    run_theorems
    ;;
  assets)
    run_assets
    ;;
  paper)
    run_paper
    ;;
  fast)
    echo "[INFO] Fast mode recomputes theorem proofs live and validates figures/tables from bundled outputs/*.json; run './reproduce_all.sh full' to recompute all GPU experiments from scratch."
    run_theorems_fast
    run_assets
    run_paper
    ;;
  checkpoints)
    run_checkpoints
    ;;
  full)
    run_theorems
    run_experiments
    run_assets
    run_paper
    ;;
  *)
    echo "Usage: $0 {theorems|assets|paper|fast|checkpoints|full}"
    exit 1
    ;;
esac
