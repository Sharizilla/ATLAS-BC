# ATLAS-BC Model Card (`Sanicee/ATLAS-BC`)

- **Model Family**: Pre-adapted streaming TTA LoRA / LayerNorm adapters paired with closed-form `ATLAS-BC` representation transport state (`HierarchicalNonRigidAtlas`).
- **Hub Repository**: [`Sanicee/ATLAS-BC`](https://huggingface.co/Sanicee/ATLAS-BC)
- **Source Code Repository**: [`Sharizilla/ATLAS-BC`](https://github.com/Sharizilla/ATLAS-BC) (Zenodo Archive DOI: [`10.5281/zenodo.25118030`](https://doi.org/10.5281/zenodo.25118030))
- **Preprint**: [`10.5281/zenodo.25123134`](https://doi.org/10.5281/zenodo.25123134)
- **License**: MIT

## Summary

All 14 checkpoints (`1262.7 MB` total across `.safetensors` + JSON metadata) were exported under one fixed transport preset (`γ=0.65, κ_max=3.0, M=8, τ=12.0, λ_g=0.05, λ_l=0.35, β=0.95, K_NS=20, γ_pb=1.0, κ_pb=6.0, ρ_rel=2e-3`) on a single RTX 3090 (`270 W / 1650 MHz`) with round-trip consistency (`roundtrip_max_diff = 0.00e+00`, `SHA256SUMS.txt` 56/56 pass).

## Model Zoo (14 Checkpoints)

| Checkpoint | Benchmark / Backbone | Mode | R@1 / mAP (%) | Size |
| :--- | :--- | :--- | :---: | :---: |
| `domainnet_clip_b16_lora` | DomainNet / CLIP-B/16 | `LoRA (SAR)` | **74.38/69.42** (`0→t` 74.05/69.13) | 55.9 MB |
| `domainnet_siglip2_b16_lora` | DomainNet / SigLIP2-B | `LoRA (SAR)` | **84.79/78.21** (`0→t` 84.52/77.87) | 124.6 MB |
| `domainnet_dinov2_b14_lora` | DomainNet / DINOv2-B/14 | `LoRA (Proto)` | **69.75/57.43** (`0→t` 69.92/57.59) | 124.6 MB |
| `domainnet_clip_l14_lora` | DomainNet / CLIP-L/14 | `LoRA (SAR)` | **82.92/77.10** (`0→t` 83.64/76.96) | 124.9 MB |
| `domainnet_clip_b16_tent_ln` | DomainNet / CLIP-B/16 | `LN (Tent)` | **71.29/57.88** (`0→t` 71.13/56.16) | 55.2 MB |
| `domainnet_clip_b16_sar_ln` | DomainNet / CLIP-B/16 | `LN (SAR)` | **71.13/61.08** (`0→t` 70.52/60.32) | 55.2 MB |
| `cub200c_clip_b16_lora` | CUB-200-C / CLIP-B/16 | `LoRA (SAR)` | **64.74/39.90** (`0→t` 66.34/40.86) | 55.9 MB |
| `cub200c_siglip2_b16_lora` | CUB-200-C / SigLIP2-B | `LoRA (SAR)` | **67.31/44.71** (`0→t` 68.07/46.38) | 124.6 MB |
| `cub200c_clip_l14_lora` | CUB-200-C / CLIP-L/14 | `LoRA (SAR)` | **74.51/54.03** (`0→t` 75.75/54.28) | 124.9 MB |
| `flickr30kc_clip_b16_lora` | Flickr30K-C / CLIP-B/16 | `LoRA (TCR)` | **I2T 82.80/68.20** (`I2I_MV` 99.54) | 55.9 MB |
| `mscoco5kc_clip_b16_lora` | MSCOCO-5K-C / CLIP-B/16 | `LoRA (TCR)` | **I2T 55.42/41.38** (`I2I_MV` 100.00) | 55.9 MB |
| `roxford5kc_clip_b16_lora` | ROxford5k-C / CLIP-B/16 | `LoRA (Proto)` | **75.71/45.55** (`0→t` 68.57/43.21) | 55.9 MB |
| `roxford5kc_dinov2_b14_lora` | ROxford5k-C / DINOv2-B/14 | `LoRA (Proto)` | **92.86/67.61** (`0→t` 92.86/67.76) | 124.6 MB |
| `sopc_dinov2_b14_lora` | SOP-C / DINOv2-B/14 | `LoRA (Proto)` | **58.15/37.80** (`0→t` 58.29/37.83) | 124.6 MB |

> Note: `domainnet_clip_b16_lora` exports the strong-drift (`lr=3e-4`) trajectory matching Tables III–V (and Supp. Table S-V) in the manuscript (whereas Table I evaluates DomainNet CLIP-B/16 at `lr=5e-5`), while `domainnet_siglip2_b16_lora` uses `lr=5e-5` matching both Table I and Table III (`84.79/78.21`). Across all matching-LR Table I checkpoints, exported weights agree with Table I within `0.00–0.02 pp` in mAP (`0.00–0.11 pp` in Recall@1) due to independent exporter RNG ordering and GPU BF16 accumulation non-associativity.

## Intended Use & Limitations

- **Intended Use**: Evaluating and deploying zero-reindexing streaming backward-compatible image and cross-modal retrieval when a backbone (`CLIP`, `SigLIP 2`, `DINOv2`) evolves online via parameter-efficient TTA (`LoRA` or `LayerNorm`) against a frozen legacy index `G_0`. Validated across 6-protocol 5-seed i.i.d. and sequential runs (`DomainNet CLIP-B/16`: `69.30 ± 0.72` i.i.d., `69.18 ± 0.32` seq; `CUB-200-C CLIP-B/16`: `40.08 ± 0.29` i.i.d., `39.70 ± 0.21` seq; `ROxford5k-C`, `DomainNet DINOv2`, all $p \le 2.8{\times}10^{-5}$) and `1M`-vector cone-matched distractor exact + real `FAISS` (`HNSW32` `62.95%` @ `14,733 QPS`, `IVF1024-Flat`, `IVF1024-PQ64`) ANN indices.
- **Limitations**: Designed for same-backbone streaming adaptation rather than offline cross-architecture migrations with incompatible embedding dimensions (`d_0 != d_t`). Under destructive over-clustering (`SOP-C CLIP-B/16`, 128 clusters across 11.3k classes), Conditioned Canonical Pullback (`map_t_to_0`) serves as an analytical diagnostic fallback (`25.04/17.63`), whereas larger 768-D backbones (`DINOv2-B/14`, `SigLIP 2-B`, `CLIP-L/14`) achieve constructive adaptation on `SOP-C`; label-free online operator selection remains an open direction.

## Loading Example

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
controller.set_adapted()
pixel_values = torch.randn(4, 3, 224, 224, device=device, dtype=dtype)  # replace with preprocessed images
with torch.no_grad():
    zt = extract_image_emb(model, pixel_values)
q_adj = atlas.map_t_to_0_adjoint(zt)
```

## Citation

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
