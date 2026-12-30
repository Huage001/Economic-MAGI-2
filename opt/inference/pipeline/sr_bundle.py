"""Lossless handoff of normalized latents and the source audio between independent processes."""

from __future__ import annotations

import math
import os
import re
import struct
from pathlib import Path
import tempfile

SIZES = {
    "256p": {"16:9": (448, 256)},
    "540p": {
        "16:9": (896, 512), "9:16": (512, 896), "4:3": (832, 624),
        "3:4": (624, 832), "1:1": (720, 720), "21:9": (1120, 480),
    },
    "720p": {
        "16:9": (1280, 720), "9:16": (720, 1280), "4:3": (1120, 832),
        "3:4": (832, 1120), "1:1": (960, 960), "21:9": (1472, 640),
    },
}
SHAPES = {k: v["16:9"] for k, v in SIZES.items()}
SHAPES["512p"] = SHAPES["540p"]
FPS = 12.5
RATE = 44100


# Match ltx_pipelines.utils.constants.STAGE_2_DISTILLED_SIGMA_VALUES.
# Keep the offline CLI import free of PyTorch. Tests compare to the vendored table.
LTX_STAGE2 = (0.909375, 0.725, 0.421875, 0.0)
# The full schedule, model metrics and timing share one 64 KiB socket reply.
LTX_MAX_STEPS = 2048


def ltx_schedule(ltx_noise=None, ltx_steps=None):
    """Euler schedule for the video only. The first sigma also sets the noise mix."""
    if ltx_noise is not None and (
        type(ltx_noise) not in (float, int) or not 0 <= ltx_noise <= 1
    ):
        raise ValueError("ltx_noise must be a finite number from 0 to 1")
    if ltx_steps is not None and (
        type(ltx_steps) is not int or not 0 <= ltx_steps <= LTX_MAX_STEPS
    ):
        raise ValueError(f"ltx_steps must be an integer from 0 to {LTX_MAX_STEPS}")
    if ltx_noise == 0 or ltx_steps == 0:
        if ltx_noise not in (None, 0) or ltx_steps not in (None, 0):
            raise ValueError("Zero noise or zero steps bypasses LTX denoising. Omit the other value or set it to 0.")
        return dict(ltx_noise=0.0, ltx_steps=0, ltx_sigmas=[0.0])

    # Use the trained suffix, including its starting noise, for short refinements.
    # Explicit three-step requests still use the complete original schedule.
    steps = 2 if ltx_steps is None else ltx_steps
    profile = LTX_STAGE2[-(steps + 1):]
    noise = profile[0] if ltx_noise is None else float(ltx_noise)
    segments = len(profile) - 1
    sigmas = [noise]
    for i in range(1, steps):
        k, r = divmod(i * segments, steps)
        a, b = profile[k:k+2]
        sigmas.append((a + (b-a) * (r/steps)) * (noise/profile[0]))
    sigmas.append(0.0)
    # The model uses fp32 timesteps. Reject underflow or collapsed intervals
    # before any distributed worker enters a collective.
    fp32 = struct.unpack(f"{len(sigmas)}f", struct.pack(f"{len(sigmas)}f", *sigmas))
    if any(x <= y for x, y in zip(fp32, fp32[1:])):
        raise ValueError("ltx_noise is too small to resolve the requested steps at FP32 precision")
    return dict(ltx_noise=noise, ltx_steps=steps, ltx_sigmas=sigmas)


def sr_fraction(value):
    """Accept a fraction (1 is full), a numeric percentage, or an explicit %."""
    error = "sr_start must be in (0, 1] or a percentage up to 100% (e.g. 0.75 or 75%)"
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError(error)
    text = str(value).strip()
    percent = text.endswith("%")
    try:
        ratio = float(text[:-1] if percent else text)
    except (ValueError, OverflowError):
        raise ValueError(error) from None
    if percent or ratio > 1:
        ratio /= 100
    if not 0 < ratio <= 1:
        raise ValueError(error)
    return ratio


def resolve_size(resolution, aspect_ratio="16:9"):
    """Use explicit pixels unchanged. Aspect ratios only select a preset."""
    name = str(resolution).strip().lower()
    name = "540p" if name == "512p" else name
    if name in SIZES:
        if aspect_ratio not in SIZES[name]:
            raise ValueError(f"Unsupported aspect ratio {aspect_ratio!r} for {name}")
        return SIZES[name][aspect_ratio]
    m = re.fullmatch(r"([0-9]+)\s*[x×]\s*([0-9]+)", name)
    if not m:
        raise ValueError("Use 256p, 512p, 540p, 720p or explicit WIDTHxHEIGHT")
    w, h = map(int, m.groups())
    if w < 16 or h < 16 or w % 16 or h % 16:
        raise ValueError("Width and height must be positive multiples of 16 pixels")
    return w, h


def geometry(resolution, seconds, fps=FPS):
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Seconds must be positive")
    if fps not in (12.5, 25.0):
        raise ValueError("Source fps must be 12.5 or 25")
    w, h = resolve_size(resolution)
    nominal = seconds * fps
    if abs(nominal - round(nominal)) <= 1e-6:
        nominal = round(nominal)
    tail = int(fps == 25.0)
    t = max(1, math.ceil((nominal - 1 - tail) / 4) + 1)
    frames = 4 * (t - 1) + 1 + tail
    mult = 1 if tail else 2
    # UniLatent pads odd spatial grids on the right and bottom. Crop after decode.
    lh, lw = (h + 31) // 32, (w + 31) // 32
    return dict(
        size=[w, h], output=[w * 2, h * 2],
        fps=fps, frames=frames, temporal_factor=mult, output_fps=25.0,
        output_frames=(frames - 1) * mult + 1, working_frames=8 * (t // 2) + 1,
        wan=[1, 48, t, h // 16, w // 16],
        ltx=[1, 128, 1 + t // 2, lh, lw],
        upscaled=[1, 128, 1 + mult * (t // 2), lh * 2, lw * 2],
    )


def validate(tensors, meta, kind):
    import torch

    if meta.get("format") != "magi2-ltx25-v1" or meta.get("space") != kind or kind not in {"wan", "ltx"}:
        raise ValueError("Wrong latent format or processing stage")
    if float(meta["fps"]) not in (12.5, 25.0) or int(meta["audio_rate"]) != RATE or not meta["prompt"].strip():
        raise ValueError("Invalid fps, sample rate, or prompt")
    geo = geometry(meta["resolution"], float(meta["seconds"]), float(meta["fps"]))
    if int(meta["frames"]) != geo["frames"] or list(tensors["video"].shape) != geo[kind]:
        raise ValueError(f"Inconsistent {kind} latent shape or timing, expected {geo}")
    pcm = tensors["waveform"]
    duration = geo["frames"] / geo["fps"]
    if pcm.shape != (1, 2, round(RATE * duration)) or pcm.dtype != torch.float32:
        raise ValueError("Expected exactly aligned stereo float32 PCM at 44100 Hz")
    if kind == "wan" and tensors["ear"].shape != (math.ceil(duration * RATE / 1024), 64):
        raise ValueError("Unexpected EAR audio geometry")
    if not all(x.is_floating_point() and torch.isfinite(x).all() for x in tensors.values()):
        raise ValueError("Nonfinite or nonfloating latent/PCM")
    return geo


def write(path, tensors, meta):
    from safetensors.torch import save_file

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.detach().to("cpu").contiguous() for k, v in tensors.items()}
    meta = {k: str(v) for k, v in meta.items()}
    validate(tensors, meta, meta["space"])
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False) as f:
        tmp = Path(f.name)
    try:
        save_file(tensors, str(tmp), metadata=meta)
        # Atomic exclusive publication to keep previous jobs intact.
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_wan(path, request, video, ear, waveform):
    import torch

    w, h = resolve_size(request.resolution, request.aspect_ratio)
    name = request.resolution if request.aspect_ratio == "16:9" else f"{w}x{h}"
    geo = geometry(name, request.seconds, request.fps)
    n = round(geo["frames"] * RATE / request.fps)
    pcm = torch.as_tensor(waveform, dtype=torch.float32)[:n].T.unsqueeze(0)
    write(
        path,
        {"video": video.unsqueeze(0), "ear": ear, "waveform": pcm},
        dict(
            format="magi2-ltx25-v1",
            space="wan",
            resolution=name,
            seconds=request.seconds,
            prompt=request.prompt,
            seed=request.seed,
            frames=geo["frames"],
            fps=request.fps,
            audio_rate=RATE,
            sr_start=sr_fraction(getattr(request, "sr_start", 1.0)),
        ),
    )


def read(path, kind):
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        tensors = {k: f.get_tensor(k) for k in f.keys()}
        meta = f.metadata() or {}
    return tensors, meta, validate(tensors, meta, kind)
