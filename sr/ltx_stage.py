"""LTX-2.5 distilled stage 2 for a normalized UniLatent output and MAGI stereo PCM.

Targets Lightricks/LTX-2 at c3a7efb18256cba2d76cc32f5b47811d7c9ad642
(ltx-core/ltx-pipelines 1.6.3). See a2vid_two_stage.py and chunks/operators.py.
The caller retains the original waveform for muxing. No LTX audio decoder runs.
"""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def enable_eager_compat():
    # PyTorch 2.7 lacks this compile annotation. The Ascend path runs eager.
    if not hasattr(torch.compiler, "nested_compile_region"):
        torch.compiler.nested_compile_region = lambda fn: fn


def _api():
    enable_eager_compat()
    # Keep the MAGI environment independent of the LTX transformers version.
    from ltx_core.components.noisers import GaussianNoiser
    from ltx_core.model.audio_vae import encode_audio
    from ltx_core.model.video_vae import TileSizeConfig
    from ltx_core.types import Audio, AudioLatentShape
    from ltx_pipelines.utils.blocks import (
        AudioConditioner,
        DiffusionStage,
        PromptEncoder,
        VideoDecoder,
        VideoUpsampler,
    )
    from ltx_pipelines.utils.constants import STAGE_2_DISTILLED_SIGMAS
    from ltx_pipelines.utils.denoisers import SimpleDenoiser
    from ltx_pipelines.utils.model_paths import ModelPaths
    from ltx_pipelines.utils.types import ModalitySpec, VideoAudio

    return SimpleNamespace(
        GaussianNoiser=GaussianNoiser,
        encode_audio=encode_audio,
        TileSizeConfig=TileSizeConfig,
        Audio=Audio,
        AudioLatentShape=AudioLatentShape,
        AudioConditioner=AudioConditioner,
        DiffusionStage=DiffusionStage,
        PromptEncoder=PromptEncoder,
        VideoDecoder=VideoDecoder,
        VideoUpsampler=VideoUpsampler,
        sigmas=STAGE_2_DISTILLED_SIGMAS[-3:],
        SimpleDenoiser=SimpleDenoiser,
        ModelPaths=ModelPaths,
        ModalitySpec=ModalitySpec,
        VideoAudio=VideoAudio,
    )


def _checked(x, name):
    if not isinstance(x, torch.Tensor) or not x.is_floating_point() or not x.numel():
        raise ValueError(f"{name} must be a nonempty floating tensor")
    if not torch.isfinite(x).all().item():
        raise ValueError(f"{name} has nonfinite values")
    return x


def _context_tensor(x, name):
    x = _checked(x, name)
    if x.ndim == 2:
        x = x.unsqueeze(0)
    if x.ndim != 3 or x.size(0) != 1:
        raise ValueError(f"{name} must have shape [1,tokens,channels]")
    return x


def _contexts(api, paths, prompt, device, dtype, context_path, save_path, prompt_adapter=None):
    tag = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    # Optional transparent disk context cache so repeated prompts skip loading 26 GB Gemma 4 12B (~20s -> 0.01s).
    cache_dir = os.getenv("LTX_CONTEXT_CACHE_DIR", "").strip()
    auto_cache_file = None
    if not context_path and not save_path and cache_dir:
        cand = Path(cache_dir) / f"{tag[:24]}.safetensors"
        if cand.is_file():
            context_path = cand
            print(f"[LTX] prompt context cache HIT: {cand.name}", flush=True)
        else:
            auto_cache_file = cand
            save_path = cand
    if context_path:
        with safe_open(str(context_path), framework="pt", device="cpu") as f:
            if (f.metadata() or {}).get("prompt_sha256", tag) != tag:
                raise ValueError("The cached LTX context was made for another prompt")
            for suffix in ("encoding", "context", "prompt_embeds"):
                keys = ("video_" + suffix, "audio_" + suffix)
                if all(k in f.keys() for k in keys):
                    video, audio = (f.get_tensor(k) for k in keys)
                    break
            else:
                raise ValueError("Provide both projected LTX video_encoding and audio_encoding")
    else:
        encoder = api.PromptEncoder(paths, dtype, device)
        if prompt_adapter is not None:
            encoder = prompt_adapter(encoder, attention=_npu_attention if device.type == "npu" else None)
        ctx = encoder([prompt], enhance_first_prompt=False)[0]
        video, audio = ctx.video_encoding, ctx.audio_encoding
    video = _context_tensor(video, "video context")
    audio = _context_tensor(audio, "audio context")
    if save_path:
        if context_path:
            raise ValueError("Choose either a context input or a cache destination")
        file = Path(save_path)
        file.parent.mkdir(parents=True, exist_ok=True)
        if file.exists():
            raise FileExistsError(file)
        tmp_file = file.with_suffix(f".tmp.{os.getpid()}")
        save_file(
            {"video_encoding": video.cpu().contiguous(), "audio_encoding": audio.cpu().contiguous()},
            str(tmp_file),
            metadata={"prompt_sha256": tag},
        )
        os.replace(tmp_file, file)
    return video, audio


def _temporal_x2(fps, temporal_upscaler_path):
    """Use the configured temporal model only for half-rate source material."""
    if fps == 25:
        return False
    if fps != 12.5:
        raise ValueError(f"Expected a 12.5 or 25 fps source, got {fps}")
    if not temporal_upscaler_path:
        raise ValueError("A 12.5 fps source requires a temporal x2 upscaler")
    return True


def _audio(api, checkpoint, waveform, duration, device=None):
    # Decode MAGI's EAR latent upstream. LTX has its own audio VAE and frame rate.
    # Compute mel features on the host (no complex NPU STFT), then run the heavy Conv2D AudioEncoder on NPU (~30x faster!).
    samples = round(duration * 44100)
    pcm = waveform.detach().to(device="cpu", dtype=torch.float32)[..., :samples].contiguous()
    if pcm.shape[-1] < samples:
        pcm = torch.nn.functional.pad(pcm, (0, samples - pcm.shape[-1]))
    clip = api.Audio(waveform=pcm, sampling_rate=44100)
    shape = api.AudioLatentShape.from_duration(batch=1, duration=duration, channels=8, mel_bins=16)
    use_npu = device is not None and torch.device(device).type == "npu" and os.getenv("LTX_AUDIO_NPU", "1") == "1"
    if use_npu:
        from ltx_core.model.audio_vae.ops import AudioProcessor

        enc = api.AudioConditioner(checkpoint, torch.bfloat16, torch.device(device))

        def _run_hybrid(encoder):
            proc = AudioProcessor(
                target_sample_rate=encoder.sample_rate,
                mel_bins=encoder.mel_bins,
                mel_hop_length=encoder.mel_hop_length,
                n_fft=encoder.n_fft,
            )
            mel = proc.waveform_to_mel(clip)
            return encoder(mel.to(device=device, dtype=torch.bfloat16)).float()

        z = enc(_run_hybrid)
    else:
        enc = api.AudioConditioner(checkpoint, torch.float32, torch.device("cpu"))
        z = enc(lambda encoder: api.encode_audio(clip, encoder, None))
    z = _checked(z, "LTX audio latent")
    if z.ndim != 4 or z.shape[:2] != (1, 8) or z.shape[-1] != 16 or z.shape[2] < shape.frames:
        raise ValueError(
            f"Invalid LTX audio shape {tuple(z.shape)}, expected at least [1,8,{shape.frames},16]"
        )
    return z[:, :, : shape.frames].contiguous()


_MASK_CACHE: dict[tuple, tuple[int, torch.Tensor | None]] = {}


def _npu_mask(mask, batch, queries, keys):
    # PyTorch bool True means keep. Ascend fused attention expects True to drop.
    if mask is None:
        return None
    key = (id(mask), mask.data_ptr(), tuple(mask.shape), mask.dtype, batch, queries, keys)
    try:
        ver = mask._version
    except RuntimeError:
        ver = 0
    hit = _MASK_CACHE.get(key)
    if hit is not None and hit[0] == ver and hit[2] is mask:
        return hit[1]
    if mask.dtype == torch.bool:
        invalid = ~mask
    else:
        if not ((mask == 0) | (mask <= -1000)).all().item():
            raise ValueError("LTX fused attention expects a binary padding mask")
        invalid = mask < 0
    if not invalid.any().item():
        res = None
    else:
        if invalid.ndim == 2:
            invalid = invalid.unsqueeze(0)
        if invalid.ndim == 3:
            invalid = invalid.unsqueeze(1)
        res = invalid.expand(batch, -1, queries, keys).contiguous()
    if len(_MASK_CACHE) > 32:
        _MASK_CACHE.clear()
    _MASK_CACHE[key] = (ver, res, mask)
    return res


def _npu_attention(q, k, v, heads, mask=None):
    b, n, d = q.shape
    limit = int(os.getenv("LTX_ATTN_QUERY_CHUNK", "32768" if n > 65536 and heads > 8 else "0"))
    if not 0 < limit < n:
        return _npu_attention_impl(q, k, v, heads, mask)
    # Split only independent queries. Audio-to-video and text-to-video
    # attention keep their entire conditioning sequences on every call.
    result = v.new_empty((b, n, d))
    for start in range(0, n, limit):
        part = slice(start, start + limit)
        local_mask = mask[..., part, :] if mask is not None and mask.ndim > 1 and mask.size(-2) == n else mask
        result[:, part] = _npu_attention_impl(q[:, part].contiguous(), k, v, heads, local_mask)
    return result


def _npu_attention_impl(q, k, v, heads, mask=None):
    import torch_npu

    b, n, d = q.shape
    width = d // heads
    dtype = v.dtype
    use_bsnd = os.getenv("LTX_NPU_ATTN_BSND", "0") == "1"
    if use_bsnd:
        # Zero-copy BSND layout avoids 4x huge [B,S,H,D]->[B,H,S,D] contiguous copies per layer!
        q4 = (q if q.dtype == dtype else q.to(dtype)).reshape(b, n, heads, width)
        k4 = (k if k.dtype == dtype else k.to(dtype)).reshape(b, -1, heads, width)
        v4 = v.reshape(b, -1, heads, width)
        invalid = _npu_mask(mask, b, n, k4.size(1))
        out = torch_npu.npu_fusion_attention(
            q4,
            k4,
            v4,
            head_num=heads,
            input_layout="BSND",
            scale=width**-0.5,
            atten_mask=invalid,
            keep_prob=1.0,
            sparse_mode=0,
        )[0]
        return out.reshape(b, n, d)
    q, k, v = (x.to(dtype).reshape(b, -1, heads, width).transpose(1, 2).contiguous() for x in (q, k, v))
    invalid = _npu_mask(mask, b, n, k.size(-2))
    out = torch_npu.npu_fusion_attention(
        q,
        k,
        v,
        head_num=heads,
        input_layout="BNSD",
        scale=width**-0.5,
        atten_mask=invalid,
        keep_prob=1.0,
        sparse_mode=0,
    )[0]
    return out.transpose(1, 2).reshape(b, n, d)


def _empty_cache(device):
    if device.type == "npu":
        torch.npu.synchronize(device)
        torch.npu.empty_cache()


def _sigma_schedule(sigmas):
    """Validate in the same FP32 precision used by the sampler. [0] skips diffusion."""
    sigma = torch.as_tensor(sigmas, device="cpu", dtype=torch.float32)
    if (
        sigma.ndim != 1
        or not sigma.numel()
        or sigma[0] > 1
        or sigma[-1] != 0
        or not (sigma[:-1] > sigma[1:]).all()
    ):
        raise ValueError("Expected decreasing LTX stage-2 sigmas ending at 0")
    return sigma


def _joint_refine(api, stage, video, audio, contexts, fps, sigmas, generator):
    """No RNG draws or Euler updates on the audio stream, even at BF16 precision."""
    sigma = _sigma_schedule(sigmas)
    steps = len(sigma) - 1
    if not steps:
        return video
    video_spec = api.ModalitySpec(
        latent=video, conditioning_fps=fps, context=contexts[0], noise_scale=sigma[0].item(), frozen=False
    )
    audio_spec = api.ModalitySpec(
        latent=audio, conditioning_fps=fps, context=contexts[1], noise_scale=0.0, frozen=True
    )
    gaussian = api.GaussianNoiser(generator=generator)
    joint = api.SimpleDenoiser()
    reference = audio.detach().cpu().clone()
    forwards = 0

    def noiser(state, noise_scale):
        # create_noised_state calls the noiser before it sets the frozen mask.
        return state if noise_scale == 0 else gaussian(state, noise_scale)

    def denoiser(transformer, video_state, audio_state, sigmas, step_index, v_context=None, a_context=None):
        nonlocal forwards
        if step_index != forwards or forwards >= steps:
            raise RuntimeError(f"Unexpected LTX denoising step {step_index} after {forwards} forwards")
        if audio_state is None or not audio_state.frozen or a_context is None:
            raise RuntimeError("LTX must condition every forward on clean audio")
        v, _ = joint(transformer, video_state, audio_state, sigmas, step_index, v_context, a_context)
        forwards += 1
        # LTX's Euler loop leaves a state untouched when its prediction is None.
        return api.VideoAudio(video=v, audio=None)

    v, a = stage(
        denoiser=denoiser,
        sigmas=sigma.to(video.device),
        noiser=noiser,
        modalities=api.VideoAudio(video=video_spec, audio=audio_spec),
    )
    if forwards != steps:
        raise RuntimeError(f"LTX executed {forwards} joint forwards, expected {steps}")
    if a is None or not torch.equal(a.latent.cpu(), reference):
        raise RuntimeError("LTX refinement changed frozen audio")
    if v is None or v.latent.shape != video.shape:
        raise RuntimeError("Unexpected LTX output video geometry")
    return _checked(v.latent, "refined video")


@torch.inference_mode()
def refine(
    latent,
    waveform,
    prompt,
    *,
    fps,
    seed,
    device,
    transformer_path,
    video_vae_path,
    audio_vae_path,
    text_encoder_path,
    upscaler_path,
    temporal_upscaler_path=None,
    context_path=None,
    save_context_path=None,
    stage_factory=None,
    prompt_adapter=None,
    stage_options=None,
    attention=None,
    text_device=None,
    decoder_device=None,
    sigmas=None,
    tiling_config="default",
    dtype=torch.bfloat16,
):
    """Return CPU uint8 [frames,height,width,3]. Input PCM shape [1,2,samples] at 44.1 kHz.

    Pass an optional stage_factory(path,dtype,device,**stage_options) for a custom
    transformer builder. For ConvRot also supply prompt_adapter to load quantized
    connectors from the DiT. Context files must contain BOTH Gemma projection outputs.
    LTX doubles spatial resolution and also doubles time for 12.5 fps sources.
    """
    enable_eager_compat()
    latent = _checked(latent, "normalized LTX latent")
    waveform = _checked(waveform, "MAGI waveform")
    if latent.ndim != 5 or latent.shape[:2] != (1, 128):
        raise ValueError("Expected normalized LTX video [1,128,T,H,W]")
    if waveform.ndim != 3 or waveform.shape[:2] != (1, 2):
        raise ValueError("Expected stereo waveform [1,2,samples]")
    temporal_x2 = _temporal_x2(fps, temporal_upscaler_path)
    device = torch.device(device)
    text_device = torch.device(text_device or device)
    decoder_device = torch.device(decoder_device or device)
    api = _api()
    schedule = _sigma_schedule(api.sigmas if sigmas is None else sigmas)
    steps = len(schedule) - 1
    if steps and not context_path and not text_encoder_path:
        raise ValueError("An LTX text encoder or a precomputed context pair is required")
    paths = api.ModelPaths.from_split(
        transformer_path=str(transformer_path),
        video_vae_path=str(video_vae_path),
        audio_vae_path=str(audio_vae_path),
        text_encoder_path=str(text_encoder_path) if text_encoder_path else None,
    )
    t, h, w = latent.shape[-3:]
    out_fps = fps * 2.0 if temporal_x2 else fps
    t_out = t * 2 - 1 if temporal_x2 else t
    frames = (t_out - 1) * 8 + 1
    print(
        f"[LTX] {w * 32}x{h * 32} -> {w * 64}x{h * 64}, "
        f"{(t - 1) * 8 + 1}->{frames} frames ({fps:g}->{out_fps:g} fps)",
        flush=True,
    )
    t_text = t_audio = 0.0
    if steps:
        t0 = time.perf_counter()
        contexts = _contexts(
            api, paths, prompt, text_device, dtype, context_path, save_context_path, prompt_adapter
        )
        contexts = tuple(x.to(device=device, dtype=dtype) for x in contexts)
        _empty_cache(text_device)
        t_text = time.perf_counter() - t0

        t1 = time.perf_counter()
        # At 25 fps the final repeated MAGI frame has PCM but no VAE token.
        duration = frames / out_fps if temporal_x2 else waveform.shape[-1] / 44100
        audio = _audio(api, paths.audio_vae(), waveform, duration, device=device).to(device=device, dtype=dtype)
        t_audio = time.perf_counter() - t1

    t2 = time.perf_counter()
    video = latent.to(device=device, dtype=dtype)
    if temporal_x2:
        t_upsampler = api.VideoUpsampler(paths.video_vae(), str(temporal_upscaler_path), dtype, device)
        video = _checked(t_upsampler(video), "temporally upscaled LTX latent")
        if video.shape != (1, 128, t_out, h, w):
            raise RuntimeError(f"Expected temporal x2 upsampler shape (1,128,{t_out},{h},{w}), got {tuple(video.shape)}")
        del t_upsampler
        _empty_cache(device)
    # VideoUpsampler uses the VAE channel statistics to undo and redo normalization.
    upsampler = api.VideoUpsampler(paths.video_vae(), str(upscaler_path), dtype, device)
    video = _checked(upsampler(video), "upscaled LTX latent")
    if video.shape != (1, 128, t_out, h * 2, w * 2):
        raise RuntimeError(f"Expected upscaled shape (1,128,{t_out},{h * 2},{w * 2}), received {tuple(video.shape)}")
    del upsampler
    _empty_cache(device)
    t_up = time.perf_counter() - t2

    if steps:
        t3 = time.perf_counter()
        factory = stage_factory or api.DiffusionStage.from_checkpoint
        stage = factory(paths.transformer(), dtype, device, **(stage_options or {}))
        if attention is None and device.type == "npu" and hasattr(stage, "with_attention"):
            attention = _npu_attention
        if attention is not None:
            stage = stage.with_attention(attention)
        if device.type == "npu" and hasattr(stage, "_transformer_builder") and hasattr(stage, "with_builder"):
            from ltx_block_sparse import create_block_sparse_video_attn_op, enabled_from_env, keep_from_env

            if enabled_from_env():
                sparse_op = create_block_sparse_video_attn_op((t_out, h * 2, w * 2), keep=keep_from_env())
                base_b = stage._transformer_builder
                stage = stage.with_builder(base_b.with_module_ops((*base_b.module_ops, sparse_op)))
        rng = torch.Generator(device=device).manual_seed(seed)
        print(f"[LTX] audio {tuple(audio.shape)} frozen, joint forward enabled", flush=True)
        result = _joint_refine(api, stage, video, audio, contexts, out_fps, schedule, rng)
        del stage, video, audio, contexts
        _empty_cache(device)
        t_dit = time.perf_counter() - t3
    else:
        result = video
        t_dit = 0.0

    t4 = time.perf_counter()
    if not steps or decoder_device != device:
        rng = torch.Generator(device=decoder_device).manual_seed(seed)
    if tiling_config == "default":
        tiling_config = api.TileSizeConfig.default()
    decoder = api.VideoDecoder(paths.video_vae(), dtype, decoder_device, memory_efficient=False)
    output = torch.empty((frames, h * 64, w * 64, 3), device="cpu", dtype=torch.uint8)
    offset = 0
    for piece in decoder(result.to(decoder_device), tiling_config=tiling_config, generator=rng):
        if piece.ndim != 4 or piece.shape[1:] != output.shape[1:] or offset + len(piece) > frames:
            raise RuntimeError(f"Unexpected LTX decoder chunk {tuple(piece.shape)}")
        for block in piece.split(8):
            if block.device.type == "npu":
                # Convert BF16 -> FP32 -> uint8 on NPU before D2H (2x less PCIe, ~50x faster than CPU FP32 loop).
                if not torch.isfinite(block).all().item():
                    raise ValueError("decoded RGB has nonfinite values")
                u8 = block.float().clamp_(0, 1).mul_(255).round_().to(torch.uint8).cpu()
                output[offset : offset + len(block)].copy_(u8)
            else:
                pixels = _checked(block.cpu().float(), "decoded RGB")
                output[offset : offset + len(block)].copy_(pixels.clamp(0, 1).mul_(255).round_().to(torch.uint8))
            offset += len(block)
    if offset != frames:
        raise RuntimeError(f"LTX decoded {offset} frames instead of {frames}")
    t_dec = time.perf_counter() - t4
    print(
        f"[LTX][timing] text={t_text:.2f}s audio_vae={t_audio:.2f}s upsample={t_up:.2f}s "
        f"dit_{steps}step={t_dit:.2f}s video_vae={t_dec:.2f}s total={t_text+t_audio+t_up+t_dit+t_dec:.2f}s",
        flush=True,
    )
    return output
