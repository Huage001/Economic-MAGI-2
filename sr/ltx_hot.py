"""Rank-local, serial LTX inference cache. One instance per long-lived SP worker."""

from __future__ import annotations

import gc
import math
import os
import sys
from collections import Counter
from contextlib import nullcontext
from copy import copy
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch


class HotModels:
    """Keep weights across calls to refine_distributed. Never retain job latents or RNGs."""

    def __init__(self):
        self._signature = None
        self._device = None
        self._models = {}
        self._loads = Counter()
        self._hits = Counter()
        self._grid = None
        self._sparse = ()
        self._manager = None
        self._context_key = None
        self.contexts = None
        self._calls = 0

    def prepare(self, api, device, dtype, rank, ws, paths, spatial, temporal, factory, adapter):
        from ltx_block_sparse import enabled_from_env, keep_from_env

        signature = (
            device, dtype, rank, ws, paths, str(spatial), str(temporal), factory, adapter,
            keep_from_env() if enabled_from_env() else None,
            os.getenv("LTX_AUDIO_NPU", "1"), os.getenv("LTX_PARALLEL", "sp"),
            os.getenv("LTX_TP_ROW"), os.getenv("LTX_TP_NORM"),
        )
        if self._signature is not None and signature != self._signature:
            self.close()
        self._signature = signature
        self._device = device
        # Keep _audio's original CPU mel processing, trimming and validation.
        # Only replace the build/dispose callbacks on this request's private API.
        local = copy(api)
        local.AudioConditioner = partial(self._audio_conditioner, api.AudioConditioner)
        local.VideoUpsampler = partial(self._upsampler, api.VideoUpsampler, str(spatial))
        return local

    def get(self, name, build):
        if name not in self._models:
            self._models[name] = build()
            self._loads[name] += 1
        else:
            self._hits[name] += 1
        return self._models[name]

    def context_hit(self, prompt, path):
        """Called on rank zero only. Its decision is broadcast with the video shape."""
        key = (prompt, None)
        if path:
            path = Path(path)
            stat = path.stat()
            key = (prompt, str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns)
        if key != self._context_key:
            self.contexts = None
            self._context_key = key
        return self.contexts is not None

    def use_contexts(self, pair=None):
        if pair is None:
            if self.contexts is None:
                raise RuntimeError("LTX text cache out of sync across ranks")
            self._hits["context"] += 1
        else:
            self.contexts = pair
            self._loads["context"] += 1
        return self.contexts

    def _audio_conditioner(self, factory, checkpoint, dtype, device):
        def build():
            return factory(checkpoint, dtype, device)._encoder_builder.build(device=device, dtype=dtype).eval()

        encoder = self.get("audio_encoder", build)
        return lambda fn: fn(encoder)

    def _upsampler(self, factory, spatial, checkpoint, path, dtype, device):
        from ltx_core.model.upsampler import upsample_video

        def build():
            wrapper = factory(checkpoint, path, dtype, device)

            def stats_only():
                encoder = wrapper._encoder_builder.build(device=device, dtype=dtype).eval()
                # Both upsamplers only use the VAE's channel statistics.
                return SimpleNamespace(per_channel_statistics=encoder.per_channel_statistics)

            stats = self.get("vae_stats", stats_only)
            upsampler = wrapper._upsampler_builder.build(device=device, dtype=dtype).eval()
            return partial(upsample_video, video_encoder=stats, upsampler=upsampler)

        return self.get("spatial_up" if path == spatial else "temporal_up", build)

    def stage(self, build, grid):
        """Install SP and sparse layers once. Their inner kernels track the current grid."""
        from ltx_block_sparse import LtxBlockSparseAttention

        def resident():
            stage = build()
            # This builder is eager. X0Model wraps SequenceParallelModelWrapper
            # when ws > 1. The normal gpu_model context disposes weights to meta.
            model = stage._build_transformer()
            velocity = model.velocity_model
            manager = getattr(velocity, "attention_manager", None)
            base = velocity.model if manager is not None else velocity
            kernels = []
            if getattr(stage._transformer_builder, "sparse_op", None) is not None:
                for block in base.transformer_blocks:
                    attn = block.attn1.attention_function
                    if manager is not None:
                        attn = attn.original_attention
                    if not isinstance(attn, LtxBlockSparseAttention) or attn.sp_mgr is not manager:
                        raise RuntimeError("Unexpected resident LTX sparse attention layout")
                    kernels.append(attn)
                if not kernels:
                    raise RuntimeError("LTX sparse attention was requested but no layers were patched")
            self._manager = manager
            self._sparse = tuple(kernels)
            stage._transformer_ctx = lambda **kwargs: nullcontext(model)
            return stage

        stage = self.get("dit", resident)
        n = math.prod(grid)
        if self._manager is not None:
            self._manager.max_tokens = max(65536, n + self._manager.world_size)
            self._manager.key_padding = 0
        if self._grid != grid:
            for kernel in self._sparse:
                kernel.grid, kernel.n = grid, n
            self._grid = grid
        return stage

    def stats(self):
        info = {
            "calls": self._calls,
            "loads": dict(self._loads),
            "hits": dict(self._hits),
            "resident": sorted(self._models) + (["context"] if self.contexts is not None else []),
            "grid": self._grid,
            "sparse_blocks": len(self._sparse),
        }
        if self._device is not None and self._device.type == "npu":
            info["allocated_mib"] = round(torch.npu.memory_allocated(self._device) / 2**20)
        return info

    def finish(self, rank):
        self._calls += 1
        if rank == 0 or self._calls == 1:
            print(f"[LTX-HOT rank={rank}] {self.stats()}", flush=True)

    def close(self):
        if self._signature is None:
            return
        from ltx_block_sparse import _plan_on_device
        from ltx_stage import _MASK_CACHE, _empty_cache

        self._models.clear()
        self._sparse = ()
        self._manager = self.contexts = self._context_key = self._grid = None
        _MASK_CACHE.clear()
        _plan_on_device.cache_clear()
        if "ltx_int8" in sys.modules:
            sys.modules["ltx_int8"]._rotation.cache_clear()
        # The distributed decoder patch holds a bound method back to the decoder.
        gc.collect()
        _empty_cache(self._device)
        self._signature = self._device = None
