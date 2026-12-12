# Reproduction Guide for ATLAS-BC

This document describes the tested environment, dataset preparation, logging flags, and end-to-end reproduction workflow for **ATLAS-BC** (*Adjoint Transport via Locally Regularized Atlas for Streaming Backward-Compatible Image Retrieval*).

---

## 1. Tested Hardware & Software Environment

- **GPU**: Single NVIDIA RTX 3090 (24 GB VRAM)
  - Thermal/power configuration for full benchmark parity: `270 W` power limit and `1650 MHz` SM clock cap (`9751 MHz` full memory clock). Running on an uncapped `390 W` GPU preserves all retrieval accuracy identically and shifts wall-clock encoding/projection timings by roughly 10%–18%.
- **Software**: Python `3.11`, PyTorch `2.9.1+cu130` (`CUDA 13.0`), `transformers 5.26.0`, `faiss-cpu 1.16.1`, pure PyTorch without custom CUDA/C++ compilation.
  - *Lockfile & cross-version BF16 variance note*: To match the single-GPU BF16 trajectories within `<= 0.02 pp` mAP, install the pinned environment via `pip install -r requirements-lock.txt`. Under strong-drift trajectories (`lr=3e-4` on DomainNet CLIP-B/16 and the 1M distractor benchmark), looser installs on newer PyTorch/CUDA toolchains (e.g., `torch 2.15+cu132`) may exhibit `0.4–1.7 pp` absolute end-point shifts in `bfloat16` gradient accumulation and minor small-batch CUDA kernel launch overhead variations (`+10.44%` to `+12.62%` on 1M scan); within every run, all competing baselines share the identical paired trajectory and relative margins (`+1.9 pp` to `+3.5 pp` over Global `M=1`) remain invariant.
- **Offline Availability**: All theorem tests, benchmark runners, and figure/table generators execute offline without external experiment-tracking logins.

Install dependencies (broad compatibility or pinned lockfile):

```bash
git clone https://github.com/Sharizilla/ATLAS-BC.git
cd ATLAS-BC
pip install -r requirements.txt          # broad PyTorch 2.4+ / CUDA compatibility
# Or, for exact paper BF16 trajectory parity on Linux + CUDA 13.0:
# pip install -r requirements-lock.txt
```

---

## 2. Dataset & Pretrained Model Layout

Set optional environment variables pointing to local storage before running GPU benchmarks (when unset, paths fall back cleanly to `configs/default.yaml`):

```bash
export ATLAS_DATA_ROOT=/path/to/datasets/retrieval
export ATLAS_MODEL_ROOT=/path/to/local/models
```

If `$ATLAS_MODEL_ROOT` is unset or does not contain a local snapshot, `core/paths.py` resolves backbones directly via Hugging Face Hub IDs (`openai/clip-vit-base-patch16`, `openai/clip-vit-large-patch14`, `google/siglip2-base-patch16-256`, `facebook/dinov2-base`).

To download and unpack all 6 retrieval benchmarks and `CLIP ViT-L/14` into `$ATLAS_DATA_ROOT` and `$ATLAS_MODEL_ROOT`:

```bash
python3 scripts/download_datasets.py
python3 scripts/check_env.py
```

Expected layout under `$ATLAS_DATA_ROOT`:

```text
retrieval/
├── domainnet/      # manifest.json + images/{real,clipart,painting,sketch}/
├── cub200/         # CUB_200_2011/{images,images.txt,image_class_labels.txt,train_test_split.txt,classes.txt}
├── flickr30k/      # images/*.jpg + captions/*.txt
├── mscoco5k/       # manifest.json + images/
├── roxford5k/      # {corpus,query,qrels}-00000-of-00001.parquet
└── sop/            # {corpus,query,qrels}-00000-of-00001.parquet
```

---

## 3. Progress Logging & Determinism

All long-running scripts use `core/progress.py`:
- **Interactive terminal (TTY)**: renders dynamic `tqdm` bars with ETA, pair cosine, and live peak VRAM.
- **Non-TTY / background logs**: pass `--no-tqdm` or set `NO_TQDM=1` to emit clean single-line `flush=True` progress logs (`--log-interval 10`) without `\r` control characters.
- **Local telemetry & provenance**: batch telemetry appends to `outputs/metrics.jsonl`, and every saved JSON includes `run_meta` (`git_commit`, `seed`, `cmd`, Python/PyTorch/CUDA versions, GPU power/clock limits).

---

## 4. Fast Verification (~18 s) vs. Full Single-GPU Reproduction (~3 h)

### Fast Verification (CPU or GPU, Using Frozen Logs)

```bash
python3 -m unittest discover -s tests -v          # pure-CPU 21-test unit & hygiene suite (or: pytest -v)
./reproduce_all.sh fast
python3 scripts/verify_paper_numbers.py --strict  # stdlib-only verifier: checks all 36 JSONs, tables, README & hf_manifest_v1.json
# Optional overrides for custom output directory or custom MANIFEST.json path:
# python3 scripts/verify_paper_numbers.py --strict --out_dir /path/to/outputs --manifest /path/to/MANIFEST.json
```

This mode recomputes Proposition 1 and Theorems 1–3 live into a temporary file without dirtying `git status` (`scripts/verify_theorems.py`), regenerates all 8 publication vector figures and 10 LaTeX tables from the bundled `outputs/*.json` logs into `./paper/figures/` and `./paper/tables/` (git-ignored to keep the working tree clean; export `ATLAS_DATA_ROOT` when regenerating real qualitative thumbnails in `Fig. 6` / `Fig. S-2`), and confirms `total_issues = 0`. Note that `fast` mode validates only the theorem suite and the bundled-log-to-paper/README consistency pipeline; run `./reproduce_all.sh full` below to recompute all GPU benchmarks from scratch.

### Full From-Scratch GPU Run (Single RTX 3090, 270 W / 1650 MHz)

```bash
NO_TQDM=1 ./reproduce_all.sh full
```

Approximate per-stage runtimes observed sequentially on a single RTX 3090 (`270 W / 1650 MHz`):

| Stage | Command | Outputs | Approx. Time |
| :--- | :--- | :--- | :---: |
| Theorems | `python3 scripts/verify_theorems.py --out outputs/theorem_verification.json` | `theorem_verification.json` | `< 5 s` |
| Core VLM Streams | `python3 scripts/run_streaming_benchmarks.py ...` (4 calls in `reproduce_all.sh`) | 5 benchmark JSONs | `~23 min` |
| DINOv2 & Tent/SAR | `python3 scripts/run_visual_and_plugin_benchmarks.py` | 4 JSONs (incl. CUB DINOv2) | `~14 min` |
| Expanded & ViT-L/14 | `python3 scripts/run_extended_benchmarks.py --blocks mscoco roxford sop vitl14 --overwrite` | 15 extended benchmark JSONs (all 22/22 pairs) | `~54 min` |
| Ablations & 5-Seed | `python3 scripts/run_ablations_and_robustness.py --include_multiseed` | `ablations_and_robustness.json` | `~48 min` |
| 1M DB & Backfill | `python3 scripts/run_1m_scalability.py --data_root $ATLAS_DATA_ROOT && python3 scripts/run_partial_backfill.py` | `scalability_1m_benchmark.json`, `partial_backfill.json` | `~15 min` |
| Trajectories & Cases | `python3 scripts/run_competitor_and_trajectory.py` | 5 JSONs (`trajectory_evolution.json`, etc.) | `~22 min` |
| Extended Diagnostics | `python3 scripts/run_extended_diagnostics.py` | `extended_diagnostics.json` | `~9 min` |
| Checkpoints (Optional) | `./reproduce_all.sh checkpoints` | 14 `.safetensors` bundles + `SHA256SUMS.txt` | `~30 min` |
