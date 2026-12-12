# Adjoint Transport via Locally Regularized Atlas for Streaming Backward-Compatible Image Retrieval (`ATLAS-BC`)

[![CI](https://github.com/Sharizilla/ATLAS-BC/actions/workflows/ci.yml/badge.svg)](https://github.com/Sharizilla/ATLAS-BC/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C.svg)](https://pytorch.org/)
[![Hugging Face Weights](https://img.shields.io/badge/Hugging%20Face-Sanicee%2FATLAS--BC-FFD21E.svg)](https://huggingface.co/Sanicee/ATLAS-BC)
[![Preprint DOI](https://img.shields.io/badge/Preprint-10.5281%2Fzenodo.25123134-007ec6.svg)](https://doi.org/10.5281/zenodo.25123134)
[![Code Archive DOI](https://img.shields.io/badge/Code%20v1.0.0-10.5281%2Fzenodo.25118030-007ec6.svg)](https://doi.org/10.5281/zenodo.25118030)
[![Target Venue](https://img.shields.io/badge/Manuscript-IEEE%20TIP-00629B.svg)](docs/THEOREMS_AND_PROOFS.md)

PyTorch implementation, mathematical proofs, benchmark logs, and pre-adapted Hugging Face checkpoints for **`ATLAS-BC`** (*Adjoint Transport via Locally Regularized Atlas for Streaming Backward-Compatible Image Retrieval*), a single-hop, backpropagation-free representation transport operator for streaming test-time adaptation (TTA) across frozen visual, open-set instance, and cross-modal vector databases.

<p align="center">
  <img src="assets/fig1_concept_geometry.png" width="96%" alt="ATLAS-BC Geometric Principle and Empirical Verification"/>
</p>

## Highlights

- **Metric-Preserving Adjoint Query Transport (Theorem 1)**: Under invertible linear non-isometric drift ($W = U P$, $P \neq I$), inverse query-to-legacy pullbacks ($q_{\mathrm{inv}} = \Pi_{\mathbb{S}^{d-1}}(W^{-1} z_t) \equiv z_0$) cancel $\phi_t$'s metric stretch and revert rankings toward $\phi_0$ (losing up to `39.0 pp` mAP, confirmed against paired `Forward-MLP` `70.01%` vs. `Drift-MLP` `32.92%`). `ATLAS-BC` queries unmodified frozen $G_0$ via the adjoint identity $\langle W^\top z_t, g_0 \rangle = \langle z_t, W g_0 \rangle$ while bounding gallery-norm warp by $\frac{\kappa_{\max}-1}{\kappa_{\max}+1}$.
- **Smooth Regularized Local Polar Atlas (Theorems 2–3)**: Pairs a spectrally conditioned full polar anchor ($W_{\mathrm{glob}} = U_{\mathrm{glob}} P_{\mathrm{glob}}^{(\gamma,\kappa_{\max})}$) with a Bayesian-regularized smooth vMF local polar atlas ($\{Q_m\}_{m=1}^M \subset O(d)$) in $\phi_0$, overcoming linear non-rigid folding floors without piecewise boundary tearing under 1D Popoviciu Lipschitz and Lorentz-cone cosine bounds.
- **Single Fixed Hyperparameter Preset**: Uses one identical transport preset (`γ=0.65, κ_max=3.0, M=8, τ=12.0, λ_g=0.05, λ_l=0.35, β=0.95, K_NS=20, γ_pb=1.0, κ_pb=6.0, ρ_rel=2e-3`) across 22 benchmark–backbone configurations spanning 6 retrieval suites, 4 ViT backbones (including `428M CLIP ViT-L/14` and `DINOv2`), and `Tent` / `SAR-SAM` plug-ins.
- **Million-Vector FAISS Efficiency & Backfill Compatibility**: Fused TorchScript projection adds `213.1 µs` (`B=1`) / `4.07 µs/query` (`B=64`, `22,864 QPS` exact FP16; `14,733 QPS` on real FAISS `HNSW32` at `62.95%` mAP@100) with `55.0 MB` FP32 state (`d=512`), avoiding `14.0–56.0 min` GPU re-encoding per 1M refresh and suppressing the `-17.6` to `-22.1 pp` mixed-generation partial-backfill valley.

---

## Installation

```bash
git clone https://github.com/Sharizilla/ATLAS-BC.git
cd ATLAS-BC
pip install -r requirements.txt
# Optional: exact RTX 3090 lockfile (`torch 2.9.1+cu130`) for <=0.02 pp BF16 trajectory parity:
# pip install -r requirements-lock.txt
# Optional: editable install for importing `core` outside the repository root:
# pip install --no-deps -e .
```

Optional environment variables for local dataset and backbone directories (if unset, pretrained backbones load automatically from Hugging Face Hub):

```bash
export ATLAS_DATA_ROOT=/path/to/datasets/retrieval   # benchmark datasets directory
export ATLAS_MODEL_ROOT=/path/to/local/models        # optional local backbone cache
```

---

## Quickstart

### Standalone Transport Operator

```python
import torch
import torch.nn.functional as F
from core.atlas_transport import HierarchicalNonRigidAtlas

device = "cuda" if torch.cuda.is_available() else "cpu"
g0 = F.normalize(torch.randn(4096, 512, device=device), dim=-1)   # Frozen legacy gallery G_0
atlas = HierarchicalNonRigidAtlas(dim=512, device=device)         # Default preset (M=8, gamma=0.65, kappa_max=3.0)
atlas.fit_anchors(g0, seed=42)

# Single-hop streaming update from paired (phi_0(x), phi_t(x)) batch embeddings
z0_batch = F.normalize(torch.randn(64, 512, device=device), dim=-1)
zt_batch = F.normalize(z0_batch + 0.25 * torch.randn_like(z0_batch), dim=-1)
atlas.update(z0_batch, zt_batch)

# Zero-reindexing query transport against unmodified G_0 (score via q_adj @ g0.T)
q_adj = atlas.map_t_to_0_adjoint(zt_batch[:8])   # Adjoint query transport for frozen G_0
q_t20 = atlas.map_t_to_0(zt_batch[:8])           # Canonical pullback for frozen text bank T_0 / MV gallery
```

### Loading Pre-Adapted Checkpoints from Hugging Face

All 14 checkpoints (streaming LoRA / LayerNorm TTA adapters + `ATLAS-BC` transport state in `.safetensors`) are available at [`Sanicee/ATLAS-BC`](https://huggingface.co/Sanicee/ATLAS-BC):

```python
import torch
from core.checkpoints import load_atlas_from_hub
from core.tta_engine import extract_image_emb

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32

model, processor, controller, atlas, cfg = load_atlas_from_hub(
    "domainnet_clip_b16_lora",
    repo_id="Sanicee/ATLAS-BC",
    device=device,
    dtype=dtype,
)

# 1) Encode incoming test batch with adapted encoder phi_t
controller.set_adapted()
pixel_values = torch.randn(4, 3, 224, 224, device=device, dtype=dtype)
with torch.no_grad():
    zt = extract_image_emb(model, pixel_values)

# 2) Project adapted queries without re-indexing frozen gallery G_0
q_adj = atlas.map_t_to_0_adjoint(zt)   # Adjoint query transport -> search unmodified frozen G_0
q_t20 = atlas.map_t_to_0(zt)           # Conditioned canonical pullback -> match frozen T_0 / MV streams
```

---

## Reproducing Experiments

See [docs/REPRODUCE.md](docs/REPRODUCE.md) for dataset layout, hardware power/clock settings, and per-stage runtimes.

### Unit Tests & Theorem Verification

```bash
python3 -m unittest discover -s tests -v          # CPU/CUDA unit & hygiene tests
./reproduce_all.sh fast                           # Recompute Prop. 1 & Thms. 1-3 + build figures & tables
python3 scripts/verify_paper_numbers.py --strict  # Verify consistency across all 36 JSON logs & tables
```

### Running Individual Benchmarks

`scripts/download_datasets.py` supports selective dataset downloads via `--datasets`, and each runner accepts `--out_dir`:

```bash
# Cross-modal streaming TTA on Flickr30K-C (CLIP ViT-B/16)
python3 scripts/download_datasets.py --datasets flickr30k --skip_models
python3 scripts/run_streaming_benchmarks.py --benchmarks flickr30k_c \
  --model_dir clip_b16 --param_mode lora --lr 3e-4

# Multi-domain visual streaming TTA on DomainNet (CLIP ViT-B/16)
python3 scripts/download_datasets.py --datasets domainnet --skip_models
python3 scripts/run_streaming_benchmarks.py --benchmarks domainnet_stream \
  --model_dir clip_b16 --param_mode lora --lr 5e-5
```

### Full Benchmark Suite

```bash
python3 scripts/download_datasets.py              # Download & unpack all 6 benchmarks + CLIP ViT-L/14
NO_TQDM=1 ./reproduce_all.sh full                 # Run full single-GPU benchmark suite -> figures & tables
./reproduce_all.sh checkpoints                    # Optional: export & round-trip verify all 14 checkpoints
```

### Script Reference

| Experiment / Evaluation Block | Script | Output JSON (`outputs/`) |
| :--- | :--- | :--- |
| Visual, fine-grained & plug-in streams *(DomainNet, CUB-200-C, Tent, SAR)* | `scripts/run_streaming_benchmarks.py`, `scripts/run_visual_and_plugin_benchmarks.py` | `domainnet_*.json`, `cub200_c_*.json` |
| Cross-modal, landmark, open-set & ViT-L/14 streams *(Flickr30K-C, MSCOCO-5K-C, ROxford5k-C, SOP-C)* | `scripts/run_streaming_benchmarks.py`, `scripts/run_extended_benchmarks.py` | `flickr30k_c_*.json`, `mscoco5k_c_*.json`, `roxford5k_c_*.json`, `sop_c_*.json`, `vitl14_throughput.json` |
| Online alignment baselines, 31-step trajectories, geometry & Top-5 cases | `scripts/run_competitor_and_trajectory.py` | `competitor_matrix.json`, `trajectory_evolution.json`, `geometry_diagnostics.json`, `qualitative_cases.json` |
| 7-way ablation, 31-point sensitivity, stream order & 6-protocol 5-seed runs | `scripts/run_ablations_and_robustness.py` | `ablations_and_robustness.json` |
| 1M-vector exact FP16 scan, TorchScript latency & real FAISS ANN indices | `scripts/run_1m_scalability.py` | `scalability_1m_benchmark.json` |
| 0–100% partial gallery backfill & paired `Forward-MLP` comparison | `scripts/run_partial_backfill.py` | `partial_backfill.json` |
| Micro-ablations, competitor tuning sweeps & end-to-end batch update timing | `scripts/run_extended_diagnostics.py` | `extended_diagnostics.json` |
| Proposition 1 & Theorems 1–3 numerical verification + figure/table generation | `scripts/verify_theorems.py`, `scripts/generate_paper_assets.py` | `theorem_verification.json` |

---

## Headline Benchmark Results (Zero Re-Indexing)

| Benchmark | Backbone | Source `η=0` | Oracle (Re-idx) | Global `M=1` | Drift-MLP | **ATLAS-BC Adjoint** | **Δ vs Global (`mAP`)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DomainNet** (`C→P→S`) | CLIP ViT-B/16 | 60.17 / 33.25 | 72.89 / 64.21 | 72.67 / 60.80 | 60.66 / 34.05 | **73.06 / 64.25** | **+3.45 pp** *(>Oracle)* |
| **DomainNet** (`C→P→S`) | SigLIP 2 Base | 65.90 / 37.50 | 84.35 / 77.79 | 83.47 / 72.97 | 69.75 / 39.23 | **84.79 / 78.21** | **+5.24 pp** *(>Oracle)* |
| **DomainNet** (`C→P→S`) | DINOv2 ViT-B/14 | 61.05 / 46.84 | 68.87 / 57.77 | 68.98 / 56.03 | 61.82 / 47.66 | **69.64 / 57.44** | **+1.41 pp** *(>Ora R@1)* |
| **DomainNet** (`C→P→S`) | CLIP ViT-L/14 (428M) | 69.81 / 36.76 | 82.20 / 78.95 | 83.20 / 75.70 | 74.60 / 39.35 | **82.81 / 77.11** | **+1.41 pp** |
| **DomainNet (Tent)** | CLIP ViT-B/16 (LN) | 60.17 / 33.25 | 71.07 / 56.37 | 70.25 / 53.79 | 60.50 / 33.45 | **71.29 / 57.88** | **+4.09 pp** *(>Oracle)* |
| **DomainNet (SAR-SAM)** | CLIP ViT-B/16 (LN) | 60.17 / 33.25 | 72.12 / 59.50 | 69.92 / 57.22 | 60.00 / 33.61 | **71.13 / 61.08** | **+3.86 pp** *(>Oracle)* |
| **CUB-200-C** (4-corr) | CLIP ViT-L/14 (428M) | 63.82 / 36.93 | 77.11 / 56.45 | 73.73 / 50.94 | 66.21 / 38.19 | **74.58 / 54.03** | **+3.09 pp** |
| **ROxford5k-C** | CLIP ViT-B/16 | 62.86 / 27.26 | 82.86 / 49.68 | 74.29 / 41.71 | 62.86 / 28.87 | **75.71 / 45.55** | **+3.84 pp** |
| **SOP-C** (11.3k unseen) | DINOv2 ViT-B/14 | 56.30 / 35.87 | 58.34 / 37.70 | 58.18 / 37.76 | 57.97 / 37.38 | **58.13 / 37.80** | **+0.04 pp** *(>Oracle)* |
| **1M Distractor DB** | CLIP ViT-B/16 (`fp16`) | 59.67 / 25.43 | 74.55 / 65.93 | 74.10 / 60.55 | 59.39 / 26.61 | **74.21 / 62.46** | **+1.91 pp** (`22.9k QPS`) |

---

### Extended Results: Trajectories, Partial Backfill, 5-Seed Stability & 1M FAISS ANN

<p align="center">
  <img src="assets/fig2_trajectory_evolution.png" width="95%" alt="31-Step Long-Horizon Online Streaming Evolution"/>
</p>

<p align="center">
  <img src="assets/fig7_partial_backfill.png" width="95%" alt="Zero-Reindexing ATLAS-BC vs Partial Gallery Backfill"/>
</p>

- **6-Protocol 5-Seed Stability (Seeds `42 / 123 / 2026 / 7 / 99`, mAP %, $df=4$ paired $t$-test vs. Global)**:
  - DomainNet (CLIP-B/16, Sequential): ATLAS-BC `69.18 ± 0.32` (`p=4.5e-7`) vs. Global `67.64 ± 0.31`, Drift-MLP `34.06 ± 1.01`, Oracle `69.11 ± 0.17`
  - CUB-200-C (CLIP-B/16, Sequential): ATLAS-BC `39.70 ± 0.21` (`p=1.2e-7`) vs. Global `37.01 ± 0.19`, Drift-MLP `27.64 ± 0.24`, Oracle `42.30 ± 0.29`
  - DomainNet (CLIP-B/16, i.i.d.): ATLAS-BC `69.30 ± 0.72` (`p=6.6e-6`) vs. Global `67.81 ± 0.83`, Drift-MLP `34.69 ± 0.55`, Oracle `68.92 ± 0.84`
  - CUB-200-C (CLIP-B/16, i.i.d.): ATLAS-BC `40.08 ± 0.29` (`p=4.4e-8`) vs. Global `37.14 ± 0.24`, Drift-MLP `27.01 ± 0.33`, Oracle `42.41 ± 0.34`
  - DomainNet (DINOv2-B/14, i.i.d.): ATLAS-BC `57.47 ± 0.30` (`p=1.7e-6`) vs. Global `55.99 ± 0.34`, Drift-MLP `48.25 ± 0.45`, Oracle `57.62 ± 0.47`
  - ROxford5k-C (CLIP-B/16, i.i.d.): ATLAS-BC `43.67 ± 0.49` (`p=2.8e-5`) vs. Global `39.99 ± 0.71`, Drift-MLP `26.24 ± 1.24`, Oracle `47.79 ± 0.36`
- **Real FAISS ANN on 1M Cone-Matched Distractor DB (`faiss 1.16.1`, `4.9k` Real + `995.1k` Distractors, `d=512`)**:
  - `HNSW32` (`efSearch=64`): `62.95%` mAP@100 (`93.75%` exact recall, `14,733 QPS`) vs. Global `61.14%` & Drift-MLP `27.11%`
  - `IVF1024-Flat` (`nprobe=128`): `55.31%` mAP@100 (`90.47%` recall) vs. Global `55.19%` (coarse `nprobe=32`: `37.12%` vs. `40.61%`)
  - `IVF1024-PQ64` (`nprobe=128`, `61.0 MB`): `52.36%` mAP@100 (`1,273 QPS`) vs. Global `51.07%` (coarse `nprobe=32`: `35.71%` vs. `38.48%`)
- **Additional Pure-Visual & Large-VLM Open-Set Streams**:
  - CUB-200-C (DINOv2-B/14, 64-cluster pure-visual): `Source 84.81/66.14 → Oracle 84.90/66.54`; ATLAS-BC Adjoint `84.69 / 66.53` vs. Global `84.79 / 66.46` and Drift-MLP `84.93 / 66.13` (`0→t 85.12 / 66.79`).
  - ROxford5k-C (CLIP ViT-L/14, pure-visual): `Source 71.43/31.99 → Oracle 84.29/47.87`; ATLAS-BC Adjoint `80.00 / 47.48` (`+1.23 pp` mAP over Global `85.71 / 46.25`, vs. Pullback `70.00 / 36.53` and Drift-MLP `62.86 / 27.98`).
  - SOP-C (11,317 unseen classes, 128-cluster pure-visual): CLIP ViT-L/14 (`23.92 → 35.29%` Oracle) reaches `48.35 / 33.33` Adjoint (vs. Global `48.31 / 33.08`, Drift-MLP `39.47 / 27.04`, `0→t 50.31 / 34.44`) and SigLIP 2-B (`36.64 → 40.68%` Oracle) reaches `52.70 / 39.74` Adjoint (vs. Pullback `38.74%`, Drift-MLP `30.84%`, Global `40.55%`, `0→t 54.76 / 40.90 > Oracle`); under over-clustering on SOP-C CLIP-B/16 (`18.50% → 18.14%` Oracle), Canonical Pullback (`T_{t→0}`) yields `25.04 / 17.63` (vs. Global `19.21 / 13.81`).

---

## Released Checkpoints (`Sanicee/ATLAS-BC`)

All 14 checkpoints (`1262.7 MB` total across `.safetensors` + JSON metadata, `roundtrip_max_diff = 0.00e+00`) are published at [`Sanicee/ATLAS-BC`](https://huggingface.co/Sanicee/ATLAS-BC) alongside [`MANIFEST.json`](https://huggingface.co/Sanicee/ATLAS-BC/raw/main/MANIFEST.json) and [`SHA256SUMS.txt`](https://huggingface.co/Sanicee/ATLAS-BC/raw/main/SHA256SUMS.txt) (see [MODEL_CARD.md](MODEL_CARD.md) for architecture and usage details):

| Checkpoint Name | Benchmark | Backbone | Param Mode (`Objective`) | R@1 / mAP (%) | Size |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `domainnet_clip_b16_lora` | DomainNet (`C→P→S`) | CLIP ViT-B/16 | `lora` (`zeroshot_sar`) | **74.38 / 69.42** (`0→t` 74.05/69.13) | 55.9 MB |
| `domainnet_siglip2_b16_lora` | DomainNet (`C→P→S`) | SigLIP 2 Base | `lora` (`zeroshot_sar`) | **84.79 / 78.21** (`0→t` 84.52/77.87) | 124.6 MB |
| `domainnet_dinov2_b14_lora` | DomainNet (`C→P→S`) | DINOv2 ViT-B/14 | `lora` (`pure_visual_proto`) | **69.75 / 57.43** (`0→t` 69.92/57.59) | 124.6 MB |
| `domainnet_clip_l14_lora` | DomainNet (`C→P→S`) | CLIP ViT-L/14 | `lora` (`zeroshot_sar`) | **82.92 / 77.10** (`0→t` 83.64/76.96) | 124.9 MB |
| `domainnet_clip_b16_tent_ln` | DomainNet (`C→P→S`) | CLIP ViT-B/16 | `ln` (`tent`) | **71.29 / 57.88** (`0→t` 71.13/56.16) | 55.2 MB |
| `domainnet_clip_b16_sar_ln` | DomainNet (`C→P→S`) | CLIP ViT-B/16 | `ln` (`sar_sam`) | **71.13 / 61.08** (`0→t` 70.52/60.32) | 55.2 MB |
| `cub200c_clip_b16_lora` | CUB-200-C (4-corr) | CLIP ViT-B/16 | `lora` (`zeroshot_sar`) | **64.74 / 39.90** (`0→t` 66.34/40.86) | 55.9 MB |
| `cub200c_siglip2_b16_lora` | CUB-200-C (4-corr) | SigLIP 2 Base | `lora` (`zeroshot_sar`) | **67.31 / 44.71** (`0→t` 68.07/46.38) | 124.6 MB |
| `cub200c_clip_l14_lora` | CUB-200-C (4-corr) | CLIP ViT-L/14 | `lora` (`zeroshot_sar`) | **74.51 / 54.03** (`0→t` 75.75/54.28) | 124.9 MB |
| `flickr30kc_clip_b16_lora` | Flickr30K-C (4-corr) | CLIP ViT-B/16 | `lora` (`crossmodal_tcr`) | **I2T 82.80/68.20** (`I2I_MV` 99.54) | 55.9 MB |
| `mscoco5kc_clip_b16_lora` | MSCOCO-5K-C (4-corr) | CLIP ViT-B/16 | `lora` (`crossmodal_tcr`) | **I2T 55.42/41.38** (`I2I_MV` 100.00) | 55.9 MB |
| `roxford5kc_clip_b16_lora` | ROxford5k-C (Pure-Vis) | CLIP ViT-B/16 | `lora` (`pure_visual_proto`) | **75.71 / 45.55** (`0→t` 68.57/43.21) | 55.9 MB |
| `roxford5kc_dinov2_b14_lora` | ROxford5k-C (Pure-Vis) | DINOv2 ViT-B/14 | `lora` (`pure_visual_proto`) | **92.86 / 67.61** (`0→t` 92.86/67.76) | 124.6 MB |
| `sopc_dinov2_b14_lora` | SOP-C (11.3k unseen) | DINOv2 ViT-B/14 | `lora` (`pure_visual_proto`) | **58.15 / 37.80** (`0→t` 58.29/37.83) | 124.6 MB |

> Note: `domainnet_clip_b16_lora` exports the strong-drift (`lr=3e-4`) trajectory used in the online competitor, ablation, scalability, and backfill benchmarks (whereas the Headline Benchmark table above uses the cross-backbone default `lr=5e-5`), while `domainnet_siglip2_b16_lora` uses `lr=5e-5` (`84.79 / 78.21`). Across all matching-LR checkpoints, exported weights agree within `0.00–0.02 pp` in mAP (`0.00–0.11 pp` in Recall@1) under GPU BF16 accumulation.

---

## Repository Structure

```text
ATLAS-BC/
├── .github/workflows/
│   └── ci.yml                      # Automated CPU unit tests & reproducibility verification
├── core/
│   ├── __init__.py                 # Lazy PEP 562 package facade
│   ├── atlas_transport.py          # HierarchicalNonRigidAtlas & baselines (Global M=1, Chained, QDC, OrthoRes, Drift-MLP)
│   ├── checkpoints.py              # SafeTensors serialization & Hugging Face Hub loader (load_atlas_from_hub)
│   ├── drift_metrics.py            # Exact GPU Recall@K / mAP, Non-Rigid Folding Anisotropy, Boundary Tearing
│   ├── encoders.py                 # Offline/Hub CLIP, SigLIP 2, and DINOv2 loader with DualStateLoRALinear
│   ├── paths.py                    # Portable ATLAS_DATA_ROOT / ATLAS_MODEL_ROOT / ATLAS_OUT_DIR resolution
│   ├── progress.py                 # Adaptive TTY/non-TTY progress logging, GPU VRAM reset & run metadata
│   └── tta_engine.py               # DualStateAdapterController (LoRA & LN) + 6 streaming TTA objectives
├── configs/
│   ├── default.yaml                # Unified ATLAS-BC hyperparameters and reference paths
│   └── hf_manifest_v1.json         # Bundled checkpoint manifest for --strict verification
├── docs/
│   ├── REPRODUCE.md                # Environment, datasets, logging flags & full reproduction guide
│   └── THEOREMS_AND_PROOFS.md      # Complete formal proofs of Proposition 1 & Theorems 1–3
├── assets/                         # Visualization figures (concept geometry, trajectories, partial backfill)
├── outputs/                        # 36 experimental & numerical JSON logs (0 NaN / 0 Inf)
├── tests/                          # Pure-CPU unit & repository hygiene tests (21 tests: unittest / pytest)
├── scripts/
│   ├── check_env.py                # Dataset, model, PyTorch, and optional FAISS environment verifier
│   ├── data_corruptions.py         # Deterministic corruption & image loading helpers
│   ├── unpack_domainnet.py         # Unpack DomainNet parquet shards into JPEGs and manifest.json
│   ├── verify_theorems.py          # Automated verification of Proposition 1 & Theorems 1–3 + tight witnesses
│   ├── verify_paper_numbers.py     # Automated log/table/README/style consistency verifier
│   ├── generate_paper_assets.py    # Reproducible generator for all 8 publication figures & 10 LaTeX tables
│   ├── export_hf_checkpoints.py    # Exports & round-trip checks all 14 Hugging Face checkpoints
│   ├── run_extended_diagnostics.py # Online competitor tuning grid, micro-ablations & E2E batch timing
│   ├── run_synthetic_manifold_probe.py # Synthetic non-rigid folding & transport verification probe
│   ├── run_streaming_benchmarks.py # Core streaming benchmarks (DomainNet, CUB-200-C, Flickr30K-C)
│   ├── run_visual_and_plugin_benchmarks.py # Pure-visual DINOv2-B/14 (DomainNet, CUB-200-C) & Tent/SAR-SAM plug-ins
│   ├── run_extended_benchmarks.py  # Expanded main & supp tables (MSCOCO-5K-C, ROxford5k-C, SOP-C, CLIP ViT-L/14)
│   ├── run_ablations_and_robustness.py # 7-way ablation, 31-point sensitivity, reverse-order & 6-protocol 5-seed suite
│   ├── run_1m_scalability.py       # 1,000,000-vector exact fp16 & FAISS ANN (IVF-Flat, IVF-PQ64, HNSW32) benchmarks
│   ├── run_partial_backfill.py     # 0–100% partial gallery backfill vs. zero-reindexing ATLAS-BC
│   ├── run_competitor_and_trajectory.py # 31-step trajectories, Chained/QDC/OrthoRes baselines, geometry & cases
│   └── download_datasets.py        # Dataset & model downloader to $ATLAS_DATA_ROOT / $ATLAS_MODEL_ROOT
├── CITATION.cff                    # Structured citation metadata
├── MODEL_CARD.md                   # Model Zoo summary, intended use & limitations
├── pyproject.toml                  # Standard PEP 621 package configuration
├── reproduce_all.sh                # One-command reproduction pipeline (theorems / assets / fast / checkpoints / full)
├── requirements.txt
├── requirements-lock.txt           # Pinned RTX 3090 lockfile (torch 2.9.1+cu130)
└── LICENSE
```

---

## Citation

If you find **ATLAS-BC** useful in your research or vector retrieval systems, please cite:

```bibtex
@misc{chen2026atlasbc,
  title     = {Adjoint Transport via Locally Regularized Atlas for Streaming Backward-Compatible Image Retrieval},
  author    = {Chen, Hao},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25123134},
  url       = {https://doi.org/10.5281/zenodo.25123134},
  note      = {Preprint (submitted to IEEE Transactions on Image Processing). Code (v1.0.0): \url{https://doi.org/10.5281/zenodo.25118030}}
}
```
