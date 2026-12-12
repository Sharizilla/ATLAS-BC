"""Online streaming TTA engine for CLIP, SigLIP 2, and DINOv2 visual encoders.

Provides:
1. Shared-backbone dual-state switching for both Dual-State LoRA and
   standard LayerNorm TTA (matching TCR / SAR / Tent parameterizations).
2. Unsupervised online TTA objectives on unlabeled query streams:
   - `crossmodal_tcr`: Top-K cross-modal entropy minimization against frozen
     text index + uniformity regularization + flip view consistency.
   - `zeroshot_sar`: Reliability-filtered entropy minimization + marginal
     diversity (InfoMax) + view consistency over zero-shot text prototypes.
   - `pure_visual`: Prompt-free dual-view contrastive InfoNCE + uniformity.
"""

from __future__ import annotations

import math
from typing import Dict, List, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders import DualStateLoRALinear, set_lora_scale


def extract_image_emb(model: nn.Module, pixel_values: torch.Tensor) -> torch.Tensor:
    """Unified L2-normalized image embedding extraction across CLIP, SigLIP2, and DINOv2."""
    if hasattr(model, "get_image_features"):
        out = model.get_image_features(pixel_values=pixel_values)
    else:
        out = model(pixel_values=pixel_values)
    if not isinstance(out, torch.Tensor):
        if hasattr(out, "image_embeds") and out.image_embeds is not None:
            out = out.image_embeds
        elif hasattr(out, "pooler_output") and out.pooler_output is not None:
            out = out.pooler_output
        elif hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
            out = out.last_hidden_state[:, 0]
        else:
            out = out[0]
    return F.normalize(out.float(), p=2, dim=-1, eps=1e-8)


def extract_text_emb(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Unified L2-normalized text embedding extraction across transformers CLIP/SigLIP2."""
    kwargs = {"input_ids": input_ids}
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    out = model.get_text_features(**kwargs)
    if not isinstance(out, torch.Tensor):
        if hasattr(out, "text_embeds") and out.text_embeds is not None:
            out = out.text_embeds
        elif hasattr(out, "pooler_output") and out.pooler_output is not None:
            out = out.pooler_output
        else:
            out = out[0]
    return F.normalize(out.float(), p=2, dim=-1, eps=1e-8)


class DualStateAdapterController:
    """Unified dual-state controller supporting LoRA or LayerNorm TTA with zero extra model copy."""

    def __init__(
        self,
        model: nn.Module,
        param_mode: Literal["lora", "ln"] = "lora",
        lora_modules: Optional[List[DualStateLoRALinear]] = None,
    ):
        self.model = model
        self.param_mode = param_mode
        self.lora_modules = lora_modules or []
        self._ln_params: List[nn.Parameter] = []
        self._ln_frozen_backup: List[torch.Tensor] = []
        self._ln_live_backup: List[torch.Tensor] = []
        self._is_frozen: bool = False

        if param_mode == "lora":
            self.trainable_params = [
                p for m in self.lora_modules for p in (m.lora_a, m.lora_b) if p.requires_grad
            ]
        elif param_mode == "ln":
            for p in model.parameters():
                p.requires_grad_(False)
            vision_root = getattr(model, "vision_model", model)
            for mod in vision_root.modules():
                if isinstance(mod, nn.LayerNorm):
                    for p in mod.parameters():
                        p.requires_grad_(True)
                        self._ln_params.append(p)
                        self._ln_frozen_backup.append(p.detach().clone())
            self.trainable_params = list(self._ln_params)
        else:
            raise ValueError(f"Unsupported param_mode: {param_mode}")

    @torch.no_grad()
    def set_frozen(self) -> None:
        if self._is_frozen:
            return
        self._is_frozen = True
        if self.param_mode == "lora":
            set_lora_scale(self.lora_modules, 0.0)
        else:
            self._ln_live_backup = [p.detach().clone() for p in self._ln_params]
            for p, fz in zip(self._ln_params, self._ln_frozen_backup):
                p.data.copy_(fz)

    @torch.no_grad()
    def set_adapted(self) -> None:
        self._is_frozen = False
        if self.param_mode == "lora":
            set_lora_scale(self.lora_modules, 1.0)
        else:
            if self._ln_live_backup:
                for p, live in zip(self._ln_params, self._ln_live_backup):
                    p.data.copy_(live)

    @torch.no_grad()
    def reset(self) -> None:
        self._is_frozen = False
        if self.param_mode == "lora":
            for m in self.lora_modules:
                nn.init.kaiming_uniform_(m.lora_a, a=math.sqrt(5))
                nn.init.zeros_(m.lora_b)
                m.lora_scale = 1.0
        else:
            for p, fz in zip(self._ln_params, self._ln_frozen_backup):
                p.data.copy_(fz)
            self._ln_live_backup = []


def uniformity_loss(z: torch.Tensor, t: float = 2.0) -> torch.Tensor:
    """Wang & Isola hyperspherical uniformity loss (prevents query collapse)."""
    b = z.shape[0]
    if b < 2:
        return z.new_zeros(())
    sq_pdist = (2.0 - 2.0 * (z @ z.T)).clamp_min(0.0)
    mask = ~torch.eye(b, dtype=torch.bool, device=z.device)
    return torch.log(torch.exp(-t * sq_pdist[mask]).mean().clamp_min(1e-8))


def tta_step(
    model: nn.Module,
    controller: DualStateAdapterController,
    optimizer: torch.optim.Optimizer,
    pixel_values: torch.Tensor,
    objective: Literal["crossmodal_tcr", "zeroshot_sar", "tent", "sar_sam", "pure_visual", "pure_visual_proto"],
    prototypes: Optional[torch.Tensor] = None,
    logit_scale: float = 25.0,
    unif_weight: float = 0.25,
    view_weight: float = 0.5,
    topk_cm: int = 32,
    sam_rho: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Run one single-pass online TTA step and return strictly paired (z0, zt).

    Supports:
      - `crossmodal_tcr`   : TCR (ICLR'25)-style top-K entropy + uniformity + view consistency.
      - `zeroshot_sar`     : Reliable entropy + InfoMax diversity + uniformity + view consistency.
      - `tent`             : Tent (ICLR'21) pure entropy minimization (standard TTA plug-in baseline).
      - `sar_sam`          : SAR (ICLR'23) sharpness-aware two-step reliable entropy minimization.
      - `pure_visual`      : Prompt-free dual-view InfoNCE + uniformity (zero text/VLM).
      - `pure_visual_proto`: Pure-visual k-means frozen visual-anchor entropy + view + uniformity (for DINOv2).
    """
    # 1. Exact paired frozen feature z_0 (zero grad, zero extra VRAM)
    controller.set_frozen()
    with torch.no_grad():
        z0 = extract_image_emb(model, pixel_values)

    # 2. Adapted online forward pass
    controller.set_adapted()
    optimizer.zero_grad(set_to_none=True)
    need_flip = objective in ("crossmodal_tcr", "zeroshot_sar", "pure_visual", "pure_visual_proto")
    need_view = objective in ("crossmodal_tcr", "zeroshot_sar", "pure_visual_proto")
    need_unif = objective in ("crossmodal_tcr", "zeroshot_sar", "pure_visual", "pure_visual_proto")
    x_flip = torch.flip(pixel_values, dims=[-1]) if need_flip else None

    def _compute_loss() -> torch.Tensor:
        zt = extract_image_emb(model, pixel_values)
        loss_view = zt.new_zeros(())
        if need_view and x_flip is not None:
            with torch.no_grad():
                zt_flip = extract_image_emb(model, x_flip)
            loss_view = (1.0 - (zt * zt_flip).sum(dim=-1)).mean()
        loss_unif = uniformity_loss(zt, t=2.0) if need_unif else zt.new_zeros(())

        if objective == "crossmodal_tcr":
            if prototypes is None:
                raise ValueError("crossmodal_tcr requires frozen text bank `prototypes`.")
            sims = logit_scale * (zt @ prototypes.T)
            k = min(topk_cm, sims.shape[-1])
            top_logits, _ = torch.topk(sims, k=k, dim=-1)
            probs = F.softmax(top_logits, dim=-1)
            ent = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1)
            rel_w = (ent < 0.65 * math.log(k)).float()
            loss_ent = ((ent * rel_w).sum() / rel_w.sum()) if rel_w.sum() > 0 else ent.mean()
            return loss_ent + unif_weight * loss_unif + view_weight * loss_view

        if objective == "zeroshot_sar":
            if prototypes is None:
                raise ValueError("zeroshot_sar requires zero-shot class `prototypes`.")
            logits = logit_scale * (zt @ prototypes.T)
            probs = F.softmax(logits, dim=-1)
            ent = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1)
            num_c = prototypes.shape[0]
            rel_w = (ent < 0.55 * math.log(max(num_c, 2))).float()
            loss_ent = ((ent * rel_w).sum() / rel_w.sum()) if rel_w.sum() > 0 else ent.mean()
            p_mean = probs.mean(dim=0)
            loss_div = (p_mean * torch.log(p_mean.clamp_min(1e-8))).sum()
            return loss_ent + 0.8 * loss_div + unif_weight * loss_unif + view_weight * loss_view

        if objective == "tent":
            if prototypes is None:
                raise ValueError("tent requires classifier `prototypes`.")
            logits = logit_scale * (zt @ prototypes.T)
            probs = F.softmax(logits, dim=-1)
            ent = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1)
            return ent.mean()

        if objective == "sar_sam":
            if prototypes is None:
                raise ValueError("sar_sam requires classifier `prototypes`.")
            logits = logit_scale * (zt @ prototypes.T)
            probs = F.softmax(logits, dim=-1)
            ent = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1)
            num_c = prototypes.shape[0]
            rel_w = (ent < 0.40 * math.log(max(num_c, 2))).float()
            return ((ent * rel_w).sum() / rel_w.sum()) if rel_w.sum() > 0 else ent.mean()

        if objective == "pure_visual":
            zt_flip_grad = extract_image_emb(model, x_flip)
            logits_v = 14.0 * (zt @ zt_flip_grad.T)
            targets = torch.arange(zt.shape[0], device=zt.device)
            loss_nce = 0.5 * (F.cross_entropy(logits_v, targets) + F.cross_entropy(logits_v.T, targets))
            return loss_nce + unif_weight * loss_unif

        if objective == "pure_visual_proto":
            if prototypes is None:
                raise ValueError("pure_visual_proto requires unsupervised visual anchors `prototypes`.")
            logits = 18.0 * (zt @ prototypes.T)
            probs = F.softmax(logits, dim=-1)
            ent = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1)
            p_mean = probs.mean(dim=0)
            loss_div = (p_mean * torch.log(p_mean.clamp_min(1e-8))).sum()
            return 0.6 * ent.mean() + 0.6 * loss_div + unif_weight * loss_unif + view_weight * loss_view

        raise ValueError(f"Unknown objective: {objective}")

    if objective == "sar_sam":
        # Two-step Sharpness-Aware Minimization (ICLR'23 SAR)
        loss = _compute_loss()
        loss.backward()
        grad_norm = torch.sqrt(
            sum(p.grad.float().norm().square() for p in controller.trainable_params if p.grad is not None)
            + 1e-12
        )
        e_ws = []
        with torch.no_grad():
            for p in controller.trainable_params:
                if p.grad is None:
                    e_ws.append(None)
                else:
                    e_w = (sam_rho / grad_norm) * p.grad.to(p.dtype)
                    p.add_(e_w)
                    e_ws.append(e_w)
        optimizer.zero_grad(set_to_none=True)
        loss2 = _compute_loss()
        loss2.backward()
        with torch.no_grad():
            for p, e_w in zip(controller.trainable_params, e_ws):
                if e_w is not None:
                    p.sub_(e_w)
        torch.nn.utils.clip_grad_norm_(controller.trainable_params, max_norm=1.0)
        optimizer.step()
        loss_val = float(loss2.detach().item())
    else:
        loss = _compute_loss()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(controller.trainable_params, max_norm=1.0)
        optimizer.step()
        loss_val = float(loss.detach().item())

    # Post-update paired embedding zt_post for exact transport update
    with torch.no_grad():
        zt_post = extract_image_emb(model, pixel_values)
        pair_cos = float((z0 * zt_post).sum(dim=-1).mean().item())

    return z0.detach(), zt_post.detach(), {
        "loss": loss_val,
        "pair_cos": pair_cos,
    }
