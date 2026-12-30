"""NCCL sequence parallelism and tiled multi-GPU decoding for LTX-2.5."""

from __future__ import annotations

from dataclasses import dataclass
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist

from ltx_stage import (
    _api,
    _audio,
    _checked,
    _contexts,
    _empty_cache,
    _joint_refine,
    _cuda_attention,
    _sigma_schedule,
    _temporal_x2,
    enable_eager_compat,
)


class _NCCLHeadExchange:
    """Drop-in replacement for CUDA ltx_kernels.All2All using NCCL dist.all_to_all_single."""

    def __init__(self, group: dist.ProcessGroup | None) -> None:
        self.group = group
        self.world_size = dist.get_world_size(group)

    def send_recv_heads(self, x: torch.Tensor, copy_out: bool = False) -> torch.Tensor:
        # x: [B, S_local, H, D] -> [B, S_local * ws, H // ws, D]
        ws = self.world_size
        b, s, h, d = x.shape
        lh = h // ws
        send = x.view(b, s, ws, lh, d).permute(2, 0, 1, 3, 4).contiguous()
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=self.group)
        # recv: [ws, B, S_local, lh, D] -> [B, ws * S_local, lh, D]
        return recv.permute(1, 0, 2, 3, 4).reshape(b, ws * s, lh, d).contiguous()

    def gather_heads(self, x: torch.Tensor, copy_out: bool = False) -> torch.Tensor:
        # x: [B, ws * S_local, lh, D] -> [B, S_local, ws * lh, D]
        ws = self.world_size
        b, s_full, lh, d = x.shape
        s = s_full // ws
        send = x.view(b, ws, s, lh, d).permute(1, 0, 2, 3, 4).contiguous()
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=self.group)
        # recv: [ws, B, S_local, lh, D] -> [B, S_local, ws * lh, D]
        return recv.permute(1, 2, 0, 3, 4).reshape(b, s, ws * lh, d).contiguous()


class NCCLAttentionManager:
    """NCCL AttentionManager compatible with ltx_core.multigpu.transformer.sequence_parallel."""

    def __init__(self, group: dist.ProcessGroup | None = None, max_tokens: int = 131072) -> None:
        self.group = group
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        self.max_tokens = max_tokens
        self.copy_out = False
        self.key_padding = 0
        self.all2all_heads = _NCCLHeadExchange(group)
        self.all2all_q = self.all2all_heads
        self.all2all_k = self.all2all_heads
        self.all2all_v = self.all2all_heads

    def send_recv_qkv(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Fuse Q, K, V into ONE NCCL all_to_all_single (3x fewer collective launches per layer!).
        ws = self.world_size
        b, s, h, d = q.shape
        lh = h // ws
        # Stack along dim 2: [B, S, 3, H, D] -> [ws, B, S, 3, lh, D]
        qkv = torch.stack((q, k, v), dim=2).view(b, s, 3, ws, lh, d)
        send = qkv.permute(3, 0, 1, 2, 4, 5).contiguous()
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=self.group)
        # recv: [ws, B, S, 3, lh, D] -> [B, ws * S, 3, lh, D]
        out = recv.permute(1, 0, 2, 3, 4, 5).reshape(b, ws * s, 3, lh, d)
        t_q, t_k, t_v = out.unbind(dim=2)
        return t_q.contiguous(), t_k.contiguous(), t_v.contiguous()

    def gather_heads(self, heads_local: torch.Tensor) -> torch.Tensor:
        return self.all2all_heads.gather_heads(heads_local)


def _broadcast_tensor(t: torch.Tensor | None, src: int, device: torch.device) -> torch.Tensor:
    meta = [tuple(t.shape), t.dtype] if dist.get_rank() == src else [None, None]
    dist.broadcast_object_list(meta, src=src)
    shape, dtype = meta
    if dist.get_rank() == src:
        buf = t.to(device=device, dtype=dtype).contiguous()
    else:
        buf = torch.empty(shape, device=device, dtype=dtype)
    dist.broadcast(buf, src=src)
    return buf


def _patch_distributed_conv_decoder(decoder_mod: torch.nn.Module, group: dist.ProcessGroup | None) -> None:
    """Distribute spatial tiles within each temporal group across all ranks via NCCL all_reduce."""
    rank = dist.get_rank(group)
    ws = dist.get_world_size(group)
    if ws <= 1 or not hasattr(decoder_mod, "_accumulate_temporal_group_into_buffer"):
        return

    from ltx_core.tiling import scale_by_masks_1d

    orig = decoder_mod._accumulate_temporal_group_into_buffer

    def _dist_accum(group_tiles, buffer, latent, timestep, generator, *, complementary):
        if len(group_tiles) <= 1:
            # Single spatial tile: decode on rank 0 and broadcast (still saves redundant compute on ranks 1..7).
            if rank == 0:
                w = orig(group_tiles, buffer, latent, timestep, generator, complementary=complementary)
            else:
                w = None if complementary else torch.zeros_like(buffer)
            dist.broadcast(buffer, src=0, group=group)
            if w is not None:
                dist.broadcast(w, src=0, group=group)
            return w

        temporal_slice = group_tiles[0].out_coords[2]
        weights = None if complementary else torch.zeros_like(buffer)
        for idx, tile in enumerate(group_tiles):
            if idx % ws != rank:
                continue
            decoded_tile = decoder_mod.forward(latent[tile.in_coords], timestep, generator)
            temporal_offset = tile.out_coords[2].start - temporal_slice.start
            expected_temporal_len = tile.out_coords[2].stop - tile.out_coords[2].start
            actual_temporal_len = min(expected_temporal_len, decoded_tile.shape[2], buffer.shape[2] - temporal_offset)
            chunk_coords = (
                slice(None),
                slice(None),
                slice(temporal_offset, temporal_offset + actual_temporal_len),
                tile.out_coords[3],
                tile.out_coords[4],
            )
            decoded_slice = decoded_tile[:, :, :actual_temporal_len, :, :]
            masks = tuple(m.to(device=buffer.device, dtype=torch.float32) for m in tile.masks_1d)
            masks = (*masks[:2], masks[2][:actual_temporal_len], *masks[3:])
            buffer[chunk_coords] += scale_by_masks_1d(decoded_slice, masks)
            if weights is not None:
                strength = torch.ones(decoded_slice.shape, device=buffer.device, dtype=torch.float32)
                weights[chunk_coords] += scale_by_masks_1d(strength, masks)

        # Sum partial spatial tiles across all ranks (disjoint ownership -> exact sum!).
        dist.all_reduce(buffer, op=dist.ReduceOp.SUM, group=group)
        if weights is not None:
            dist.all_reduce(weights, op=dist.ReduceOp.SUM, group=group)
        return weights

    decoder_mod._accumulate_temporal_group_into_buffer = _dist_accum


@dataclass(frozen=True)
class _SPBuilderWrapper:
    base: object
    sp_mgr: object = None
    sp_op: object = None
    sparse_op: object = None

    def __getattr__(self, name):
        return getattr(self.base, name)

    def build(self, device=None, dtype=None, dst=None, **kwargs):
        model = self.base.build(device=device, dtype=dtype, dst=dst, **kwargs)
        if self.sparse_op is not None:
            self.sparse_op.mutator(model)
        if self.sp_mgr is not None:
            self.sp_op.mutator(model)
            from ltx_core.multigpu.transformer.sequence_parallel import SequenceParallelModelWrapper
            return SequenceParallelModelWrapper(model, self.sp_mgr)
        return model


@torch.inference_mode()
def refine_distributed(
    latent: torch.Tensor | None,
    waveform: torch.Tensor | None,
    prompt: str,
    *,
    fps: float,
    seed: int,
    device: torch.device,
    transformer_path: str,
    video_vae_path: str,
    audio_vae_path: str,
    text_encoder_path: str | None,
    upscaler_path: str,
    temporal_upscaler_path: str | None = None,
    context_path: Path | None = None,
    stage_factory=None,
    prompt_adapter=None,
    sigmas=None,
    tiling_config="default",
    dtype: torch.dtype = torch.bfloat16,
    hot=None,
) -> torch.Tensor | None:
    """Run LTX-2.5 spatial x2 + 8-card SP 22B W8A8 DiT + distributed VideoDecoder.

    Pass one ltx_hot.HotModels per rank to reuse weights across serial jobs.
    Returns CPU uint8 [frames, H*2, W*2, 3] on rank 0, None on other ranks.
    """
    enable_eager_compat()
    rank = dist.get_rank()
    ws = dist.get_world_size()
    mode = os.getenv("LTX_PARALLEL", "sp").upper()
    temporal_x2 = _temporal_x2(fps, temporal_upscaler_path)
    api = _api()
    schedule = _sigma_schedule(api.sigmas if sigmas is None else sigmas)
    steps = len(schedule) - 1
    if mode not in ("TP", "SP") or (steps and mode == "TP" and (stage_factory is None or ws <= 1)):
        raise ValueError("TP needs the multi-rank ConvRot stage")

    paths = api.ModelPaths.from_split(
        transformer_path=str(transformer_path),
        video_vae_path=str(video_vae_path),
        audio_vae_path=str(audio_vae_path),
        text_encoder_path=str(text_encoder_path) if text_encoder_path else None,
    )

    # Keep the configured path stable across 12.5 and 25 fps requests. The
    # temporal upsampler is skipped below without rebuilding the resident DiT.
    if hot is not None:
        api = hot.prepare(
            api, device, dtype, rank, ws, paths, upscaler_path, temporal_upscaler_path, stage_factory, prompt_adapter
        )
    t0 = time.perf_counter()
    out_fps = fps * 2.0 if temporal_x2 else fps
    if rank == 0:
        latent = _checked(latent, "normalized LTX latent")
        waveform = _checked(waveform, "MAGI waveform")
        t_in, h_lat, w_lat = latent.shape[-3:]
        t_out = t_in * 2 - 1 if temporal_x2 else t_in
        frames = (t_out - 1) * 8 + 1
        print(
            f"[LTX-{mode}{ws}] {w_lat * 32}x{h_lat * 32} -> {w_lat * 64}x{h_lat * 64}, "
            f"{(t_in - 1) * 8 + 1}->{frames} frames ({fps:g}->{out_fps:g} fps)",
            flush=True,
        )
        # A decode-only request must leave the current prompt and DiT grid intact.
        reuse_text = False
        t_text = t_audio = 0.0
        if steps:
            reuse_text = hot is not None and hot.context_hit(prompt, context_path)
            if not reuse_text:
                v_ctx, a_ctx = _contexts(
                    api, paths, prompt, device, dtype, context_path, None, prompt_adapter
                )
                _empty_cache(device)
            t_text = time.perf_counter() - t0

            t1 = time.perf_counter()
            duration = frames / out_fps if temporal_x2 else waveform.shape[-1] / 44100
            audio = _audio(api, paths.audio_vae(), waveform, duration, device=device)
            t_audio = time.perf_counter() - t1

        t2 = time.perf_counter()
        video = latent.to(device=device, dtype=dtype)
        if temporal_x2:
            t_upsampler = api.VideoUpsampler(paths.video_vae(), str(temporal_upscaler_path), dtype, device)
            video = _checked(t_upsampler(video), "temporally upscaled LTX latent")
            if video.shape != (1, 128, t_out, h_lat, w_lat):
                raise RuntimeError(f"Expected temporal x2 shape (1,128,{t_out},{h_lat},{w_lat}), got {tuple(video.shape)}")
            del t_upsampler
            _empty_cache(device)
        upsampler = api.VideoUpsampler(paths.video_vae(), str(upscaler_path), dtype, device)
        video = _checked(upsampler(video), "upscaled LTX latent")
        if video.shape != (1, 128, t_out, h_lat * 2, w_lat * 2):
            raise RuntimeError(f"Expected spatial x2 shape (1,128,{t_out},{h_lat*2},{w_lat*2}), got {tuple(video.shape)}")
        del upsampler
        _empty_cache(device)
        t_up = time.perf_counter() - t2
        shape_info = [t_out, h_lat, w_lat, frames, out_fps, reuse_text]
    else:
        v_ctx = a_ctx = audio = video = None
        shape_info = [0, 0, 0, 0, 0.0, False]
        t_text = t_audio = t_up = 0.0

    dist.broadcast_object_list(shape_info, src=0)
    t_lat, h_lat, w_lat, frames, out_fps, reuse_text = shape_info
    if steps:
        if reuse_text:
            contexts = hot.use_contexts()
        else:
            contexts = (
                _broadcast_tensor(v_ctx, 0, device).to(dtype=dtype),
                _broadcast_tensor(a_ctx, 0, device).to(dtype=dtype),
            )
            if hot is not None:
                hot.use_contexts(contexts)
            del v_ctx, a_ctx
        audio = _broadcast_tensor(audio, 0, device).to(dtype=dtype)
    video = _broadcast_tensor(video, 0, device).to(dtype=dtype)

    # Build LTX-2.5 22B W8A8 transformer in parallel on all ranks & install Veda 20% Block-Sparse + NCCL SP!
    t3 = time.perf_counter()
    grid = (t_lat, h_lat * 2, w_lat * 2)

    def build_stage():
        from ltx_block_sparse import create_block_sparse_video_attn_op, enabled_from_env, keep_from_env
        from ltx_core.multigpu.transformer.sequence_parallel import create_video_self_attention_module_ops

        factory = stage_factory or api.DiffusionStage.from_checkpoint
        stage = factory(paths.transformer(), dtype, device).with_attention(_cuda_attention)
        mgr = NCCLAttentionManager(max_tokens=max(65536, t_lat * h_lat * w_lat * 4 + ws)) if ws > 1 and mode == "SP" else None
        sp_attn_op = create_video_self_attention_module_ops(mgr) if mgr is not None else None
        sparse_op = (
            create_block_sparse_video_attn_op(grid, keep=keep_from_env(), sp_mgr=mgr)
            if enabled_from_env() else None
        )
        if mgr is not None or sparse_op is not None:
            stage = stage.with_builder(_SPBuilderWrapper(stage._transformer_builder, mgr, sp_attn_op, sparse_op))
        return stage

    if steps:
        stage = build_stage() if hot is None else hot.stage(build_stage, grid)
        # Identical RNG seed across all ranks so initial Gaussian noise matches bit-for-bit!
        rng = torch.Generator(device=device).manual_seed(seed)
        if rank == 0:
            print(f"[LTX-{mode}{ws}] audio {tuple(audio.shape)} frozen, joint {mode}{ws} forward enabled", flush=True)
        result = _joint_refine(api, stage, video, audio, contexts, out_fps, schedule, rng)
        del stage, audio, contexts
    else:
        result = video
    if rank == 0 and os.getenv("LTX_SAVE_CHECK_LATENT"):
        from safetensors.torch import save_file
        save_file({"latent": result.detach().cpu().contiguous()}, os.environ["LTX_SAVE_CHECK_LATENT"])
    del video
    _empty_cache(device)
    dist.barrier()
    t_dit = time.perf_counter() - t3 if steps else 0.0

    # Parallel multi-GPU tiled VideoDecoder!
    t4 = time.perf_counter()
    if tiling_config == "default":
        tiling_config = api.TileSizeConfig.default()

    def build_decoder():
        wrapper = api.VideoDecoder(paths.video_vae(), dtype, device, memory_efficient=False)
        decoder = wrapper._prepared_builder().build(device=device, dtype=dtype).eval()
        # The contiguous BF16 fallback can materialize a full im2col buffer
        # for each 3D convolution, even with the default spatial tiling.
        if (device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
                and torch.backends.cudnn.is_available()
                and os.getenv("LTX_DECODER_CHANNELS_LAST", "1") == "1"):
            torch.nn.utils.convert_conv3d_weight_memory_format(decoder, torch.channels_last_3d)
        _patch_distributed_conv_decoder(decoder, group=None)
        return decoder

    dec_mod = build_decoder() if hot is None else hot.get("video_decoder", build_decoder)
    rng_dec = torch.Generator(device=device).manual_seed(seed)
    output = torch.empty((frames, h_lat * 64, w_lat * 64, 3), device="cpu", dtype=torch.uint8) if rank == 0 else None
    offset = 0
    for piece in dec_mod.decode_video(result.to(device=device, dtype=dtype), tiling_config=tiling_config, generator=rng_dec):
        if rank == 0:
            if piece.ndim != 4 or piece.shape[1:] != output.shape[1:] or offset + len(piece) > frames:
                raise RuntimeError(f"Unexpected LTX decoder chunk {tuple(piece.shape)}")
            for block in piece.split(8):
                if not torch.isfinite(block).all().item():
                    raise ValueError("decoded RGB has nonfinite values")
                u8 = block.float().clamp_(0, 1).mul_(255).round_().to(torch.uint8).cpu()
                output[offset : offset + len(block)].copy_(u8)
                offset += len(block)
    del dec_mod, result
    _empty_cache(device)
    dist.barrier()
    t_dec = time.perf_counter() - t4

    if rank == 0:
        if offset != frames:
            raise RuntimeError(f"LTX decoded {offset} frames instead of {frames}")
        print(
            f"[LTX-{mode}{ws}][timing] text={t_text:.2f}s audio_vae={t_audio:.2f}s upsample={t_up:.2f}s "
            f"dit_{steps}step={t_dit:.2f}s video_vae={t_dec:.2f}s total={t_text+t_audio+t_up+t_dit+t_dec:.2f}s",
            flush=True,
        )
    if hot is not None:
        hot.finish(rank)
    return output
