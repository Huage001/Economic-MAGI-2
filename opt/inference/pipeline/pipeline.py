# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.
# Modified for CUDA: limit accelerator residency of the auxiliary models and use host audio processing.

"""MAGI-2 end to end: prompt (+ first frame, + references) -> video and audio latents -> mp4.

Every rank holds its share of the transformer and runs every denoising step. Rank 0 alone holds the text encoder and
the VAEs: it encodes the request, broadcasts the conditions, and decodes and saves the result.
"""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import subprocess
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
import torch
from PIL import Image

from inference.common.magi2_config import Magi2Config
from inference.infra import parallel
from inference.infra.checkpoint import load_model
from inference.infra.precision import bf16_requested, text_encoder_mode
from inference.model.ear_vae import AudioVAE
from inference.model.magi2 import Magi2Transformer
from inference.model.teacache import TeaCache
from inference.model.hybrid_attention import AttentionPlan
from inference.model.text_encoder import JointTextEncoder
from inference.model.turbo_vaed import get_turbo_vaed
from inference.model.vae2_2 import get_vae2_2
from inference.prompt_enhancement import enhance_prompt
from inference.utils import print_mem_info_rank_0, print_rank_0

from .data_proxy import References, Sequence
from .references import (
    FFMPEG,
    load_image,
    load_reference_audio,
    parse_groups,
    prepare_reference_image,
    prepare_reference_video,
    split_groups,
)

from .sr_bundle import SIZES, resolve_size, sr_fraction

ASPECT_RATIOS = tuple(SIZES["720p"])
FRAME_RATES = (25.0, 12.5)
# Frames of the uint8 conversion per GPU chunk after the decode.
_DECODE_CHUNK = 16


@contextmanager
def _host_threads():
    """Let rank 0 use extra CPU cores for Qwen and the VAEs only while the other ranks are waiting."""
    previous = torch.get_num_threads()
    count = int(os.getenv("MAGI2_HOST_THREADS", "32"))
    if count < 1:
        raise ValueError("MAGI2_HOST_THREADS must be positive")
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    torch.set_num_threads(min(count, available))
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@dataclass
class Request:
    prompt: str
    # First frame (image-to-video); None for text-to-video.
    image: Optional[str] = None
    # Reference media, in slot order: [{"image_path"|"video_path"|"audio_path": path}, ...] (or the JSON of it).
    reference_groups: list = field(default_factory=list)
    seconds: float = 10.0
    resolution: str = "720p"
    aspect_ratio: str = "16:9"
    fps: float = 25.0
    seed: int = 42
    enhance_prompt: bool = True
    sr_start: float = 1.0


# ---------------------------------------------------------------------------
# Geometry and media
# ---------------------------------------------------------------------------


def _snap(frames: float) -> float:
    """A frame count within 1e-6 of an integer counts as that integer."""
    return round(frames) if math.isclose(frames, round(frames), rel_tol=0.0, abs_tol=1e-6) else frames


def tail_frames(fps: float) -> int:
    """Copies of the last decoded frame that end a clip: one at 25 fps, none at 12.5 fps."""
    return 1 if fps == 25.0 else 0


def latent_lengths(seconds: float, fps: float, stride: int) -> tuple[int, int]:
    """(video, audio) latent frames of a ``seconds`` request at ``fps``. The video VAE decodes 1 + stride * k frames,
    and the ``tail_frames`` after them make the clip at least ``seconds`` long (10 s at 25 fps: 63 latents, 249
    decoded frames, 250 saved; at 12.5 fps: 32 latents, 125 frames); the audio (44.1 kHz / 1024) covers the clip."""
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("the duration must be positive and finite")
    tail = tail_frames(fps)
    video = max(1, math.ceil((_snap(seconds * fps) - 1 - tail) / stride) + 1)
    clip = (1 + stride * (video - 1) + tail) / fps
    return video, max(1, math.ceil(clip * 44100 / 1024))


def resizecrop(image: Image.Image, th: int, tw: int) -> Image.Image:
    """Center-crop ``image`` to the th:tw aspect ratio."""
    w, h = image.size
    if w == tw and h == th:
        return image
    if h / w > th / tw:
        new_w, new_h = int(w), int(int(w) * th / tw)
    else:
        new_w, new_h = int(int(h) * tw / th), int(h)
    left, top = (w - new_w) / 2, (h - new_h) / 2
    return image.crop((left, top, (w + new_w) / 2, (h + new_h) / 2))


def _vae_input(frames: np.ndarray, device) -> torch.Tensor:
    """[T, H, W, 3] uint8 -> [1, 3, T, H, W] fp32 in [-1, 1]."""
    value = torch.as_tensor(frames).to(device).permute(3, 0, 1, 2).unsqueeze(0)
    return value.to(torch.float32).div_(127.5).sub_(1)


def save_video(path: str, frames: np.ndarray, fps: float, audio=None, sample_rate=44100):
    """Write [T, H, W, 3] uint8 ``frames`` as H.264 at ``fps``, with the [S, 2] ``audio`` as AAC."""
    T, H, W, _ = frames.shape
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [FFMPEG, "-y", "-loglevel", "error"]
        cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "pipe:"]
        if audio is not None:
            wav = os.path.join(tmp, "audio.wav")
            sf.write(wav, audio, sample_rate)
            cmd += ["-i", wav]
        preset = os.getenv("MAGI2_FFMPEG_PRESET", "fast")
        ff_threads = os.getenv("MAGI2_FFMPEG_THREADS", "8")
        cmd += ["-threads", ff_threads, "-c:v", "libx264", "-crf", "17", "-preset", preset, "-pix_fmt", "yuv420p", "-bf", "0"]
        if audio is not None:
            cmd += ["-c:a", "aac", "-shortest"]
        # Written aside and moved in whole, so an interrupted run leaves no partial mp4 at ``path``.
        staged = os.path.join(tmp, "video.mp4")
        subprocess.run(cmd + [staged], input=memoryview(np.ascontiguousarray(frames)), check=True)
        shutil.move(staged, path)


# ---------------------------------------------------------------------------
# Denoising: Euler on a shifted schedule, no classifier-free guidance
# ---------------------------------------------------------------------------


def sample_noise(shape, *, seed: int, stream: str, device) -> torch.Tensor:
    """fp32 standard normal noise of one stream ("base_video", "base_audio") of a request seed, drawn on the host from
    the stream's own generator: the same on every GPU."""
    digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
    generator = torch.Generator("cpu").manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63) - 1))
    return torch.randn(shape, generator=generator).to(device)


def _shift(t: torch.Tensor, shift: float) -> torch.Tensor:
    return shift * t / (1 + (shift - 1) * t)


@torch.no_grad()
def denoise(
    model: Magi2Transformer,
    seq: Sequence,
    *,
    video: torch.Tensor,
    audio: torch.Tensor,
    first_frame: Optional[torch.Tensor],
    steps: int,
    video_shift: float,
    audio_shift: float,
    sr_start: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Euler from noise video [C, T, H, W] / audio [A, 64] on the shifted schedules, every step
    x <- x - v(x, t) (t - t_next). ``first_frame`` [C, 1, H, W] (image-to-video) is held clean at time 0."""
    fraction = sr_fraction(sr_start)
    stop = math.ceil(steps * fraction)
    schedule = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    video_ts, audio_ts = _shift(schedule, video_shift), _shift(schedule, audio_shift)
    T = video.shape[1]

    def hold(x: torch.Tensor) -> torch.Tensor:
        return x if first_frame is None else torch.cat([first_frame.to(x), x[:, 1:]], dim=1)

    plan = AttentionPlan.from_env()
    # Reserve the handoff step for a fresh prediction even with TeaCache.
    tea = TeaCache.from_env(steps=stop, video_rows=seq.V, audio_rows=seq.A,
                            time_channels=seq.cfg.time_channel_dim,
                            fixed_video_rows=seq.grid[1]*seq.grid[2] if first_frame is not None else 0)
    seq.optimization_trace = []
    seq.teacache_enabled = tea.enabled
    print_rank_0(f"[magi2] {plan}, TeaCache threshold={tea.threshold:g}, max_skip={tea.max_skip}")
    for i in range(stop):
        video = hold(video)
        video_t = video_ts[i].repeat(T)
        if first_frame is not None:
            video_t[0] = 0
        v_video, v_audio = seq.forward(
            model, video, video_t, audio, audio_t=float(audio_ts[i]), step=i, plan=plan, tea=tea
        )
        # Keep every scheduled evaluation time. At handoff jump directly from the
        # last evaluated x_t to x0 = x_t - t*v(x_t,t) on each modality's clock.
        j = steps if i == stop - 1 else i + 1
        video = hold(video - v_video * (video_ts[i] - video_ts[j]).to(video.device))
        audio = audio - v_audio * (audio_ts[i] - audio_ts[j]).to(audio.device)
        event = tea.history[-1].copy() if tea.enabled else dict(step=i, stage=plan.stage(i, seq.V), skipped=False)
        seq.optimization_trace.append(event)
        action = "reuse" if event["skipped"] else "compute"
        print_rank_0(f"[magi2] step {i + 1}/{stop} {event['stage']} {action} distance={event.get('distance')}")
    if seq.optimization_trace[-1]["skipped"]:
        raise RuntimeError("Final denoising step requires a fresh velocity")
    seq.handoff = dict(sr_start=fraction, base_steps=stop, scheduled_steps=steps,
                       x0_predicted=stop < steps, last_video_t=float(video_ts[stop-1]),
                       last_audio_t=float(audio_ts[stop-1]))
    if tea.enabled:
        print_rank_0(tea.summary())
    return video, audio


# ---------------------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------------------


class Magi2Pipeline:
    def __init__(self, config: Magi2Config, device: torch.device, *, calibration: bool = False) -> None:
        ec = config.evaluation_config
        self.config, self.ec, self.device = config, ec, device
        self._calibration = calibration
        self.sr_export = os.environ.get("MAGI2_SR_EXPORT") == "1"

        self.turbo_vae = None
        if os.getenv("MAGI2_WARMUP", "0") == "1" and device.type == "cuda":
            from inference.model.cuda_warmup import warmup

            warmup(device)
            print_rank_0("[magi2] kernel and collective warmup complete")
        print_rank_0("[magi2] loading the transformer")
        loader = load_model
        if os.environ.get("MAGI2_QUANT") in ("int4", "nvfp4"):
            from cuda_rr.loader import load_model as loader
            from magi2_int4.convert import AUDIO

            root = Path(os.environ["MAGI2_NVFP4_DIR" if os.environ["MAGI2_QUANT"]=="nvfp4" else "MAGI2_RR_DIR"]).resolve(strict=True)
            ec.model_path = str(root)
            ec.audio_latent_stats_path = str(root / AUDIO)
            ec.offload_text_encoder = True
        elif bf16_requested() and os.getenv("MAGI2_BF16_DIR"):
            root = Path(os.environ["MAGI2_BF16_DIR"]).expanduser().resolve(strict=True)
            ec.model_path = str(root)
            ec.audio_latent_stats_path = str(root / "audio_latent_stats.safetensors")
        self.model = loader(config.arch_config, ec.model_path, device)
        print_mem_info_rank_0("[magi2] after DiT load")
        self.last_timings: dict = {}

        # Pipeline parallel text encoding on four or eight GPUs.
        default_text_mode = (
            "pp_w8a8"
            if (device.type == "cuda" and parallel.world_size() in (4, 8))
            else ("stream" if device.type == "cuda" else "cpu")
        )
        text_mode = text_encoder_mode(default_text_mode)
        self.pp_text_encoder = None
        self.text_encoder = None
        if text_mode in ("pp_w8a8", "pp_bf16") and device.type == "cuda":
            from inference.model.text_encoder import DistributedPPTextEncoder

            print_rank_0(f"[magi2] loading Qwen3.5-27B in {text_mode} across {parallel.world_size()} GPUs")
            self.pp_text_encoder = DistributedPPTextEncoder(ec.txt_model_path, device, mode=text_mode)
            print_mem_info_rank_0("[magi2] after Qwen PP load")

        if calibration:
            if self.sr_export:
                raise ValueError("Calibration requires no SR export")
            if self.pp_text_encoder is None and parallel.is_main():
                with _host_threads():
                    self.text_encoder = JointTextEncoder(ec.txt_model_path, device, offload=True)
            # Text-only requests need neither VAE. Denoise both video and audio as usual.
            return

        # Preload TurboVAED on every rank when parallel VAE is active so first request pays zero load latency.
        if (
            not self.sr_export
            and ec.video_decoder == "turbo"
            and parallel.world_size() > 1
            and os.getenv("MAGI2_PARALLEL_VAE", "0") == "1"
            and not os.getenv("MAGI2_VIDEO_DEVICE")
            and not parallel.is_main()
        ):
            self.turbo_vae = get_turbo_vaed(ec.turbo_vae_model_path, device, torch.bfloat16)

        if parallel.is_main():
            with _host_threads():
                self.video_device = torch.device(os.getenv("MAGI2_VIDEO_DEVICE", str(device)))
                self.turbo_dtype = torch.float32 if self.video_device.type == "cpu" else torch.bfloat16
                audio_dev_env = os.getenv("MAGI2_AUDIO_DEVICE", str(device) if device.type == "cuda" else "cpu")
                self.audio_device = torch.device(audio_dev_env)
                self.vae = None
                if self.pp_text_encoder is None:
                    print_rank_0("[magi2] loading the text encoder on the host")
                    self.text_encoder = JointTextEncoder(ec.txt_model_path, device, offload=ec.offload_text_encoder)
                enc_desc = (
                    f"{text_mode} (PP{parallel.world_size()})"
                    if self.pp_text_encoder is not None
                    else str(self.text_encoder.projection_device)
                )
                print_rank_0(
                    f"[magi2] Qwen={enc_desc}, video VAE on {self.video_device}, audio VAE on {self.audio_device}"
                )
                if self.sr_export:
                    self.turbo_vae = None
                elif ec.video_decoder == "turbo":
                    self.turbo_vae = get_turbo_vaed(ec.turbo_vae_model_path, self.video_device, self.turbo_dtype)
                else:
                    self._wan_vae()
                self.audio_vae = AudioVAE(ec.audio_vae_model_path, ec.audio_latent_stats_path, self.audio_device)
        self._offload_non_dit = os.getenv("MAGI2_OFFLOAD_NON_DIT", "0") == "1" and device.type == "cuda"
        if self._offload_non_dit:
            if self.turbo_vae is not None:
                self.turbo_vae.cpu()
            if parallel.is_main() and getattr(self, "audio_vae", None) is not None and self.audio_device.type == "cuda":
                self.audio_vae.to(torch.device("cpu"))
            torch.cuda.empty_cache()
        if hasattr(self.model, "_rr_pending") and os.getenv("MAGI2_RESIDENT_SR") != "1":
            from cuda_rr.streaming import materialize
            materialize(self.model, self.device)
        parallel.barrier()
        print_mem_info_rank_0("[magi2] models loaded")

    # Rank 0: encoders

    def _wan_vae(self):
        """The default text-to-video path never needs the Wan encoder or decoder."""
        if self.vae is None:
            self.vae = get_vae2_2(self.ec.vae_model_path, self.video_device, weight_dtype=torch.float32)
        return self.vae

    @torch.no_grad()
    def _encode_image(self, path: str, width: int, height: int) -> torch.Tensor:
        """First frame -> [C, 1, h, w] latent: center-cropped to the aspect ratio, then lanczos-resized."""
        image = resizecrop(load_image(path), height, width).resize((width, height), Image.Resampling.LANCZOS)
        pixels = torch.from_numpy(np.asarray(image).astype(np.float32) / 255.0).permute(2, 0, 1)
        pixels = (2.0 * pixels - 1.0).to(self.video_device, torch.bfloat16)
        return self._wan_vae().encode(pixels[None, :, None].float())[0]

    @torch.no_grad()
    def _encode_frames(self, frames: np.ndarray) -> torch.Tensor:
        return self._wan_vae().encode(_vae_input(frames, self.video_device))[0]

    @torch.no_grad()
    def _encode_conditions(self, request: Request, width: int, height: int, *, pre_text: Optional[torch.Tensor] = None) -> dict:
        """Everything the denoising needs from the request, on the host."""
        groups = parse_groups(request.reference_groups)
        images, videos, audios, parents = split_groups(groups)

        if pre_text is not None:
            text = pre_text
        else:
            prompt = request.prompt
            if request.enhance_prompt and not groups:
                prompt = enhance_prompt(prompt, request.image)
                print_rank_0(f"[magi2] prompt enhanced ({len(prompt)} chars)")
            text = self.text_encoder.encode(prompt, groups)
        print_rank_0(f"[magi2] text features {tuple(text.shape)}")

        own_track = [p >= 0 and path == videos[p] for path, p in zip(audios, parents)]
        return {
            "text": text,
            "audio_parents": parents,
            "first_frame": None if request.image is None else self._encode_image(request.image, width, height).cpu(),
            "ref_audios": self._encode_ref_audios(audios, own_track),
            "ref_images": [self._encode_frames(prepare_reference_image(p)).cpu() for p in images],
            "ref_videos": [self._encode_frames(prepare_reference_video(p)).cpu() for p in videos],
        }

    def _encode_ref_audios(self, audios: list[str], own_track: list[bool]) -> list[torch.Tensor]:
        if not audios:
            return []
        if getattr(self, "_offload_non_dit", False) and self.audio_device.type == "cuda":
            self.audio_vae.to(self.audio_device)
        try:
            return [
                self.audio_vae.encode(torch.from_numpy(load_reference_audio(path, own_track=own))).cpu()
                for path, own in zip(audios, own_track)
            ]
        finally:
            if getattr(self, "_offload_non_dit", False) and self.audio_device.type == "cuda":
                self.audio_vae.to(torch.device("cpu"))
                torch.cuda.empty_cache()

    def _turbo_for_window(self):
        if self.turbo_vae is None:
            self.turbo_vae = get_turbo_vaed(self.ec.turbo_vae_model_path, self.device, torch.bfloat16)
        elif self._offload_non_dit:
            self.turbo_vae.to(self.device)
        return self.turbo_vae

    # Rank 0: decoders

    @torch.no_grad()
    def _decode_video(self, latent: torch.Tensor, tail: int) -> np.ndarray:
        """[C, T, H, W] latent -> [T' + tail, H', W', 3] uint8, ending in ``tail`` copies of the last frame."""
        if self.ec.video_decoder == "turbo":
            if self._offload_non_dit:
                self.turbo_vae.to(self.video_device)
            try:
                video = self.turbo_vae.decode(latent[None].to(self.video_device, self.turbo_dtype))[0]
            finally:
                if self._offload_non_dit:
                    self.turbo_vae.cpu()
                    torch.cuda.empty_cache()
        else:
            video = self._wan_vae().decode(latent[None].to(self.video_device, torch.float32))[0]
        chunks = []
        for start in range(0, video.shape[1], _DECODE_CHUNK):
            chunk = video[:, start : start + _DECODE_CHUNK].float()
            if not torch.isfinite(chunk).all():
                raise ValueError("nonfinite video decoder output")
            chunk = chunk.mul(0.5).add(0.5).clamp(0, 1).mul(255)
            chunks.append(chunk.permute(1, 2, 3, 0).to(torch.uint8).cpu())
        return torch.cat(chunks + [chunks[-1][-1:]] * tail).numpy()

    @torch.no_grad()
    def _decode_audio(self, latent: torch.Tensor) -> np.ndarray:
        """[A, 64] latent -> [S, 2] float32 waveform at 44.1 kHz."""
        waveform = self.audio_vae.decode(latent.to(self.audio_device)).T.float().cpu().numpy()
        if not np.isfinite(waveform).all():
            raise ValueError("nonfinite audio decoder output")
        return waveform

    # Generation

    @torch.no_grad()
    def generate(self, request: Request, *, sr_path: Optional[str] = None) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """Run one request on every rank. Rank 0 returns (frames [T, H, W, 3] uint8 at ``request.fps``, audio
        [S, 2]); the other ranks return None."""
        if self._calibration and (request.image or request.reference_groups or sr_path):
            raise ValueError("Calibration only supports text prompts")
        width, height = resolve_size(request.resolution, request.aspect_ratio)
        if request.fps not in FRAME_RATES:
            raise ValueError(f"fps {request.fps!r} not in {list(FRAME_RATES)}")
        if sr_fraction(request.sr_start) < 1 and not sr_path:
            raise ValueError("Early denoising termination requires SR export")
        if self.sr_export and not sr_path:
            raise ValueError("Latent export requires a destination")
        dev, ec = self.device, self.ec
        T, A = latent_lengths(request.seconds, request.fps, ec.vae_stride[0])
        print_rank_0(
            f"[magi2] {width}x{height} at {request.fps:g} fps, {T} video / {A} audio latents, seed {request.seed}"
        )

        t_all = time.perf_counter()
        t_enc0 = time.perf_counter()
        pre_text = None
        if self.pp_text_encoder is not None:
            groups_pp = parse_groups(request.reference_groups) if parallel.is_main() else []
            prompt_pp = request.prompt
            if parallel.is_main() and request.enhance_prompt and not groups_pp:
                prompt_pp = enhance_prompt(prompt_pp, request.image)
                print_rank_0(f"[magi2] prompt enhanced ({len(prompt_pp)} chars)")
            pre_text = self.pp_text_encoder.encode_distributed(prompt_pp, groups_pp)

        cond = None
        if parallel.is_main():
            with _host_threads():
                cond = self._encode_conditions(request, width, height, pre_text=pre_text)
        cond = parallel.broadcast_object(cond)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_enc = time.perf_counter() - t_enc0

        def to(tensors: list[torch.Tensor]) -> list[torch.Tensor]:
            return [t.to(dev) for t in tensors]

        grid = (T, height // ec.vae_stride[1], width // ec.vae_stride[2])
        refs = References(
            audios=to(cond["ref_audios"]),
            images=to(cond["ref_images"]),
            videos=to(cond["ref_videos"]),
            audio_parents=cond["audio_parents"],
        )
        seq = Sequence(
            ec.data_proxy_config,
            grid=grid,
            fps=request.fps,
            stride=ec.vae_stride[0],
            audio_len=A,
            text=cond["text"].to(dev),
            refs=refs,
            device=dev,
        )
        print_rank_0(f"[magi2] {seq.valid} tokens")
        # Direct CLI runs can inherit a service environment without constructing IntegratedSR.
        if hasattr(self.model, "_rr_pending"):
            from cuda_rr.streaming import materialize
            materialize(self.model, self.device)
        t_den0 = time.perf_counter()
        video, audio = denoise(
            self.model,
            seq,
            video=sample_noise((1, ec.z_dim, *grid), seed=request.seed, stream="base_video", device=dev)[0],
            audio=sample_noise((1, A, 64), seed=request.seed, stream="base_audio", device=dev)[0],
            first_frame=None if cond["first_frame"] is None else cond["first_frame"].to(dev),
            steps=ec.num_inference_steps,
            video_shift=ec.shift,
            audio_shift=ec.audio_shift,
            sr_start=request.sr_start,
        )
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_den = time.perf_counter() - t_den0
        opt_trace = list(getattr(seq, "optimization_trace", []))
        handoff = seq.handoff
        teacache_enabled = seq.teacache_enabled
        valid_tokens = seq.valid
        del seq
        pool = getattr(self.model, "_expert_pool", None)
        if getattr(pool, "is_rr_pool", False):
            pool.release_workspace()
        print_mem_info_rank_0("[magi2] denoising done")
        if self._calibration:
            return None

        if dev.type == "cuda":
            torch.cuda.empty_cache()
        t_vvae0 = time.perf_counter()
        frames = None
        try:
            if (not self.sr_export and ec.video_decoder == "turbo" and parallel.world_size() > 1
                    and os.getenv("MAGI2_PARALLEL_VAE", "0") == "1" and not os.getenv("MAGI2_VIDEO_DEVICE")):
                from inference.model.parallel_decode import decode_turbo_parallel

                frames = decode_turbo_parallel(self._turbo_for_window, video, tail_frames(request.fps))
            if dev.type == "cuda":
                torch.cuda.synchronize()
        finally:
            if self._offload_non_dit and self.turbo_vae is not None:
                self.turbo_vae.cpu()
                torch.cuda.empty_cache()
        t_vvae = time.perf_counter() - t_vvae0
        if not parallel.is_main():
            return None
        with _host_threads():
            t_avae0 = time.perf_counter()
            if self._offload_non_dit and self.audio_device.type == "cuda":
                self.audio_vae.to(self.audio_device)
            try:
                waveform = self._decode_audio(audio)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
            finally:
                if self._offload_non_dit and self.audio_device.type == "cuda":
                    self.audio_vae.to(torch.device("cpu"))
                    torch.cuda.empty_cache()
            t_avae = time.perf_counter() - t_avae0
            if sr_path is not None:
                from .sr_bundle import save_wan

                save_wan(sr_path, request, video, audio, waveform)
                print_rank_0(f"[magi2] saved normalized Wan latent and clean stereo PCM to {sr_path}")
                if self.sr_export:
                    return None
            if frames is None:
                t_vvae0 = time.perf_counter()
                frames = self._decode_video(video, tail_frames(request.fps))
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t_vvae = time.perf_counter() - t_vvae0
            self.last_timings = {
                **handoff,
                "width": width,
                "height": height,
                "fps": request.fps,
                "seconds": request.seconds,
                "frames": int(frames.shape[0]),
                "video_latents": T,
                "audio_latents": A,
                "valid_tokens": valid_tokens,
                "teacache": teacache_enabled,
                "sparse_attention": any(e["stage"] != "full" for e in opt_trace),
                "text_encode_s": round(t_enc, 3),
                "denoise_s": round(t_den, 3),
                "video_vae_s": round(t_vvae, 3),
                "audio_vae_s": round(t_avae, 3),
                "mux_s": 0.0,
                "total_s": round(time.perf_counter() - t_all, 3),
                "skipped_steps": [e["step"] + 1 for e in opt_trace if e.get("skipped")],
                "stages": [e["stage"] for e in opt_trace],
            }
            return frames, waveform

    def run(self, request: Request, output_path: str) -> None:
        t_run0 = time.perf_counter()
        capture = self.sr_export or os.getenv("MAGI2_SR_CAPTURE") == "1"
        destination = os.path.splitext(output_path)[0] + ".wan.safetensors" if capture else None
        result = self.generate(request, sr_path=destination)
        if result is not None:
            frames, waveform = result
            t_mux0 = time.perf_counter()
            save_video(output_path, frames, request.fps, waveform, self.audio_vae.sample_rate)
            t_mux = time.perf_counter() - t_mux0
            self.last_timings["mux_s"] = round(t_mux, 3)
            self.last_timings["total_s"] = round(time.perf_counter() - t_run0, 3)
            print_rank_0(
                f"[magi2] saved {output_path} | timings: text={self.last_timings["text_encode_s"]}s "
                f"denoise={self.last_timings["denoise_s"]}s vvae={self.last_timings["video_vae_s"]}s "
                f"avae={self.last_timings["audio_vae_s"]}s mux={self.last_timings["mux_s"]}s "
                f"total={self.last_timings["total_s"]}s"
            )
        parallel.barrier()
