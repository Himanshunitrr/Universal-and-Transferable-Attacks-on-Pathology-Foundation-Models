"""
Shared utilities for faithful UTAP (Universal and Transferable Adversarial Perturbations)
implementation matching Nature Light: Science & Applications (2026), s41377-026-02347-w:
  1. Pay No Attention (PNA): zero gradients through ViT self-attention weights during backprop.
  2. Patch-Level Random Masking: binary mask over ViT patch grid (n_M ~ 51% active tiles).
"""

from contextlib import contextmanager
import random
import numpy as np
import torch
import torch.nn as nn


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def random_patch_mask(
    image_size: int = 224,
    patch_size: int = 14,
    n_active_tiles: int = 130,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Generate a patch-level binary mask M in {0, 1}^{1 x 1 x H x W}.
    Partitions the image into (H // patch_size) x (W // patch_size) non-overlapping tiles
    and uniformly selects `n_active_tiles` without replacement to set to 1.
    Default for 224x224, patch_size=14: 16x16=256 tiles, n_active_tiles=130 (~51%).
    """
    grid_h = image_size // patch_size
    grid_w = image_size // patch_size
    total_tiles = grid_h * grid_w
    k = min(max(1, n_active_tiles), total_tiles)

    perm = torch.randperm(total_tiles, device=device)
    flat = torch.zeros(total_tiles, device=device, dtype=dtype)
    flat[perm[:k]] = 1.0
    grid = flat.view(1, 1, grid_h, grid_w)
    mask = grid.repeat_interleave(patch_size, dim=2).repeat_interleave(patch_size, dim=3)
    return mask


@contextmanager
def pay_no_attention(model: nn.Module):
    """
    Context manager implementing Pay No Attention (PNA, Wei et al. AAAI 2022) as used in UTAP:
    During forward pass, attention weights are computed normally, then detached before
    multiplying by Values (V), so gradients through self-attention maps (Q, K, softmax) are 0.

    Supports:
      - timm VisionTransformer Attention modules (disables fused_attn and hooks attn_drop)
      - OpenCLIP / CONCH Attention modules with attn_drop or MultiheadAttention
    """
    hooks = []
    saved_fused = []

    def _detach_hook(_module, _inp, output):
        return output.detach()

    for module in model.modules():
        # timm Attention / MemEffAttention / EVA Attention
        if hasattr(module, "attn_drop") and isinstance(module.attn_drop, nn.Module):
            if hasattr(module, "fused_attn"):
                saved_fused.append((module, module.fused_attn))
                module.fused_attn = False
            hooks.append(module.attn_drop.register_forward_hook(_detach_hook))

    try:
        yield len(hooks)
    finally:
        for h in hooks:
            h.remove()
        for module, orig_val in saved_fused:
            module.fused_attn = orig_val
