"""MAGI-2 adapter for vLLM Ascend's llm-compressor INT8 dynamic MoE recipe.

A routed bank holds E independent [N, K] matrices. Quantizing each of the
E*N rows separately implements the Linear CHANNEL weight observer. Routing
and the final output heads are never passed here. See docs/QUANT_RECIPES.md.
"""
from __future__ import annotations

import torch


# Changing the quantizer or physical [E,K,N] cache layout requires a new key.
CACHE_VERSION = "int8-channel-127.5-kn-v2"


def recipe_info() -> dict:
    return dict(
        weight_granularity="channel",
        activation_granularity="token",
        symmetric=True,
        dynamic_activations=True,
        quant_scheme="INT8",
    )


@torch.no_grad()
def quantize_channels(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Static weights only. The activation path uses native per-token scales.

    The compressed-tensors signed int8 range is [-128,127]. Its symmetric
    half-range is (127 - (-128)) / 2. Keep the checkpoint dtype when deriving
    the channel scale, and return it in the engine's FP32 host format.
    """
    if rows.ndim != 2 or not rows.is_floating_point() or not rows.shape[1]:
        raise ValueError("Expected floating-point weights [output, input]")
    scale = (rows.abs().amax(dim=-1).float() / 127.5).to(rows.dtype)
    scale = torch.where(scale == 0, torch.finfo(rows.dtype).eps, scale)
    q = (rows / scale[:, None]).float().round_().clamp_(-128, 127)
    return q.to(torch.int8), scale.float()
