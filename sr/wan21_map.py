"""Windowed normalized Wan2.2 -> Wan2.1 using an existing uni_sp.ResidentMapper."""

from __future__ import annotations

import math

import torch
import torch.distributed as dist
import torch.nn.functional as F


def _windows(steps, size):
    # map_long.windows: distribute the starts evenly, including both endpoints.
    # A restarted causal decoder treats its first token as a still. The earlier
    # window owns the entire overlap, even when rounding increases its length.
    overlap = min(4, size // 2)
    intervals = math.ceil((steps - size) / (size - overlap))
    seen = 0
    for i in range(intervals + 1):
        start = round(i * (steps - size) / max(1, intervals))
        stop = start + size
        yield start, stop, seen - start
        seen = stop


@torch.inference_mode()
def _encode(mapper, part):
    _, _, size, h, w = part.shape
    # The 16x backbone uses reflection padding of radius four. Only extend
    # axes too small for that operation. Odd sizes and time need no alignment.
    if min(h, w) < 5:
        part = F.pad(part.float(), (0, max(5 - w, 0), 0, max(5 - h, 0), 0, 0), mode="replicate")
    raw = part.contiguous().to(mapper.device, torch.float32) * mapper.std + mapper.mean
    try:
        with torch.autocast(
            mapper.device.type, dtype=mapper.dtype, enabled=mapper.dtype != torch.float32, cache_enabled=False
        ):
            # finish_encode already applies wan21_to_u. No LTX endpoint or
            # additional normalization is involved in this direction.
            u = mapper.src.encode(mapper.enc, raw.contiguous(), t_phys=4 * (size - 1) + 1, align_ctx=None)
    finally:
        mapper.src.interface._last_f_mid = None
        mapper.src.interface._cached_state = None
    expected = (1, 16, size, 2 * part.size(-2), 2 * part.size(-1))
    if tuple(u.shape) != expected or not u.is_floating_point():
        raise RuntimeError(f"Expected float Wan2.1 {expected}, got {tuple(u.shape)} {u.dtype}")
    y = u.float().contiguous().cpu()
    if not torch.isfinite(y).all().item():
        raise RuntimeError("Nonfinite Wan2.1 latent")
    return y[..., : 2 * h, : 2 * w]


def _check_group(mapper, error, spec=None):
    reports = [(error, spec)]
    if mapper.ws > 1:
        reports = [None] * mapper.ws
        dist.all_gather_object(reports, (error, spec), group=mapper.group)
    errors = [f"rank {r}: {err}" for r, (err, _) in enumerate(reports) if err]
    if errors:
        raise RuntimeError("Wan2.1 mapping failed: " + " | ".join(errors))
    if any(other != spec for _, other in reports):
        raise RuntimeError(f"Wan2.1 mapping settings differ across ranks: {reports}")


@torch.inference_mode(False)
@torch.no_grad()
def map_wan21(mapper, video: torch.Tensor, *, max_tokens: int = 5) -> torch.Tensor:
    """Call serially on every Gloo rank with the same normalized CPU [1,48,T,H,W].

    Each rank returns contiguous normalized CPU float32 [1,16,T,2H,2W].
    Keep collective buffers writable by Gloo even under an outer inference_mode.
    """
    error = spec = None
    try:
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        if (
            video.device.type != "cpu" or not video.is_floating_point() or video.ndim != 5
            or tuple(video.shape[:2]) != (1, 48) or min(video.shape[2:]) < 1
        ):
            raise ValueError("Expected a floating CPU Wan2.2 latent [1,48,T,H,W] with positive dimensions")
        _, _, steps, h, w = video.shape
        size = min(max_tokens, steps)
        spec = (tuple(video.shape), str(video.dtype), size)
        output = torch.zeros((1, 16, steps, 2 * h, 2 * w), dtype=torch.float32, device="cpu")
        spans = list(_windows(steps, size))
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    _check_group(mapper, error, spec)

    try:
        # Synchronize after each wave so an early failure on a long clip is
        # reported before the remaining ranks start the next set of windows.
        for base in range(0, len(spans), mapper.ws):
            idx = base + mapper.rank
            try:
                if idx < len(spans):
                    start, stop, discard = spans[idx]
                    part = video[:, :, start:stop]
                    if not torch.isfinite(part).all().item():
                        raise ValueError("Nonfinite Wan2.2 latent")
                    output[:, :, start + discard:stop].copy_(_encode(mapper, part)[:, :, discard:])
            except Exception as exc:
                error = f"window {idx}: {type(exc).__name__}: {exc}"
            _check_group(mapper, error)
    finally:
        cleanup_error = None
        try:
            with torch.inference_mode():
                mapper._clear_request()
        except Exception as exc:
            cleanup_error = f"cleanup: {type(exc).__name__}: {exc}"
        _check_group(mapper, cleanup_error)

    # Each frame has one owner and all other contributions are zero. Reduce
    # the bit patterns to preserve even negative zero and FP32 subnormals.
    if mapper.ws > 1:
        dist.all_reduce(output.view(torch.int32), op=dist.ReduceOp.SUM, group=mapper.group)
    return output
