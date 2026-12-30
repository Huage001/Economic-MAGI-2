"""Request-local TeaCache adaptation for MAGI-2's joint audio/video transformer.

Based on Liu et al., Timestep Embedding Tells (https://github.com/ali-vilab/TeaCache).
MAGI-2 injects time by replacing the first channels of the adapter output. We
measure their change separately from latent features, then cache the *residual*
of the complete block stack in unsorted local row order. Default rescaling is
the identity. Any polynomial must be calibrated on this model and metric.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Sequence

import torch
import torch.distributed as dist


def _offload_cache(hidden) -> bool:
    if hidden.device.type != "npu":
        return False
    if os.environ.get("MAGI2_QUANT") == "int4":
        return hidden.nbytes >= 256 * 1024**2
    # At SP1 the two cached 720p/10s residuals can occupy >10 GiB.
    # Keep short clips resident and leave the SP4/8 policy unchanged.
    if os.getenv("MAGI2_W8A8") == "1" or os.getenv("MAGI2_QUANT") in ("bf16", "w8a8"):
        ranks = dist.get_world_size() if dist.is_initialized() else 1
        return ranks <= 2 and hidden.nbytes >= 1024**3
    return False


class TeaCache:
    """Create one instance per denoise call, with identical parameters on every rank."""

    def __init__(
        self,
        *,
        steps: int,
        video_rows: int,
        audio_rows: int,
        fixed_video_rows: int = 0,
        time_channels: int = 64,
        threshold: float = 0.0,
        max_skip: int = 1,
        time_weight: float = 0.25,
        coeffs: Sequence[float] = (1.0, 0.0),
    ) -> None:
        if steps < 1 or audio_rows < 0 or not 0 <= fixed_video_rows <= video_rows or time_channels < 1:
            raise ValueError("invalid step count or MAGI-2 sequence dimensions")
        if not math.isfinite(threshold) or threshold < 0 or max_skip < 0:
            raise ValueError("TeaCache threshold and max_skip must be finite and nonnegative")
        if not 0 <= time_weight <= 1 or not coeffs or not all(math.isfinite(c) for c in coeffs):
            raise ValueError("invalid TeaCache time weight or polynomial")
        self.steps, self.threshold, self.max_skip = steps, threshold, max_skip
        self.time_channels, self.time_weight = time_channels, time_weight
        self.coeffs = tuple(coeffs)
        # Original sequence order: generated video, generated audio, prompt,
        # references, padding. The fixed first frame does not participate.
        self.spans = ((fixed_video_rows, video_rows), (video_rows, video_rows + audio_rows))
        self.enabled = threshold > 0 and max_skip > 0
        self.reset()

    @classmethod
    def from_env(cls, **layout) -> TeaCache:
        """Enable with MAGI2_TEACACHE_THRESHOLD > 0. Coefficients are highest power first."""
        coeffs = os.environ.get("MAGI2_TEACACHE_COEFFS", "").strip()
        return cls(
            **layout,
            threshold=float(os.environ.get("MAGI2_TEACACHE_THRESHOLD", "0")),
            max_skip=int(os.environ.get("MAGI2_TEACACHE_MAX_SKIP", "1")),
            time_weight=float(os.environ.get("MAGI2_TEACACHE_TIME_WEIGHT", "0.25")),
            coeffs=tuple(float(c) for c in coeffs.strip("[]").split(",")) if coeffs else (1.0, 0.0),
        )

    def reset(self) -> None:
        self._previous = self._residual = self._stage = self._row_start = None
        self._accumulated = 0.0
        self._consecutive = 0
        self.history: list[dict] = []

    def summary(self) -> str:
        hits = [r["step"] + 1 for r in self.history if r["skipped"]]
        return (
            f"[magi2] TeaCache threshold={self.threshold:g}, max_skip={self.max_skip}, "
            f"time_weight={self.time_weight:g}, reused={len(hits)}/{len(self.history)}, "
            f"steps (1-based)={hits}"
        )

    @staticmethod
    def _l1_pair(now: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
        # Bound the temporary FP32 storage for long clips with width 24,576.
        pair = now.new_zeros(2, dtype=torch.float32)
        for i in range(0, now.shape[0], 2048):
            a, b = now[i : i + 2048].float(), prev[i : i + 2048].float()
            pair += torch.stack(((a - b).abs_().sum(), b.abs().sum()))
        return pair

    def _distance(self, hidden: torch.Tensor, row_start: int, forced: bool, distributed: bool) -> float:
        # Each rank owns a different slice. Reduce absolute sums before taking
        # ratios. A shard containing only text still joins the collective.
        stats = hidden.new_zeros(9, dtype=torch.float32)
        if forced:
            stats[8] = 1.0
        else:
            for j, (start, stop) in enumerate(self.spans):
                start = max(start - row_start, 0)
                stop = min(stop - row_start, len(hidden))
                if start >= stop:
                    continue
                x, y = hidden[start:stop], self._previous[start:stop]
                if y.device != hidden.device:
                    y = y.to(hidden.device)
                n = self.time_channels
                stats[4 * j : 4 * j + 2] = self._l1_pair(x[:, :n], y[:, :n])
                stats[4 * j + 2 : 4 * j + 4] = self._l1_pair(x[:, n:], y[:, n:])
        if distributed:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        values = stats.cpu().tolist()
        if values[8] or not all(map(math.isfinite, values)):
            return math.inf
        score = 0.0
        for j, (start, stop) in enumerate(self.spans):
            if start == stop:
                continue
            dt, t, dx, x = values[4 * j : 4 * j + 4]
            # A large audio change cannot be diluted by many more video rows.
            score = max(
                score, self.time_weight * dt / max(t, 1e-12) + (1.0 - self.time_weight) * dx / max(x, 1e-12)
            )
        return score

    @torch.no_grad()
    def apply(
        self,
        hidden: torch.Tensor,
        *,
        step: int,
        row_start: int,
        stage: str,
        compute: Callable[[torch.Tensor], torch.Tensor],
        consume_input: bool = False,
    ) -> torch.Tensor:
        """Wrap the block stack. Only consume_input permits compute to overwrite hidden."""
        if not 0 <= step < self.steps:
            raise ValueError("TeaCache takes zero-based denoising steps")
        if step == 0:
            self.reset()
        if not self.enabled:
            return compute(hidden)
        if hidden.ndim != 2 or hidden.shape[1] <= self.time_channels or row_start < 0:
            raise ValueError("expected a [local_rows, time_channels + content_channels] input")

        offload_cpu = _offload_cache(hidden)
        save = 4 <= step < self.steps - 2
        if consume_input and not offload_cpu:
            raise ValueError("consume_input requires host-side TeaCache")
        # All ranks always evaluate steps 1..4, the first sparse step (5), and
        # the final denoise. Never reuse across attention schedules or requests.
        last = step == self.steps - 1
        skip = False
        distance = None
        if step >= 5 and not last:
            distributed = dist.is_initialized() and dist.get_world_size() > 1
            stale = (
                self._previous is None
                or self._residual is None
                or self._stage != stage
                or self._row_start != row_start
                or self._previous.shape != hidden.shape
                or self._previous.dtype != hidden.dtype
                or (self._previous.device != hidden.device and not (offload_cpu and self._previous.device.type == "cpu"))
                or not self.history
                or self.history[-1]["step"] != step - 1
            )
            score = self._distance(hidden, row_start, stale, distributed)
            if math.isfinite(score):
                distance = score
                estimate = 0.0
                for coefficient in self.coeffs:
                    estimate = estimate * score + coefficient
                if math.isfinite(estimate) and estimate >= 0:
                    self._accumulated += estimate
                    skip = self._accumulated < self.threshold and self._consecutive < self.max_skip
            # A single decision protects the subsequent model-parallel collectives.
            if distributed:
                decision = hidden.new_tensor([int(skip)], dtype=torch.int32)
                dist.broadcast(decision, src=0)
                skip = bool(decision.item())

        if skip:
            result = hidden + (self._residual.to(hidden.device) if offload_cpu else self._residual)
            self._consecutive += 1
        else:
            self._previous = self._residual = None
            self._consecutive = 0
            self._accumulated = 0.0
            if offload_cpu and self._stage != stage:
                torch.npu.empty_cache()
            # A long, already sorted embedding can serve as the stream buffer.
            # Save the pristine input on the host before compute overwrites it.
            if consume_input and save:
                self._previous = hidden.detach().to("cpu", copy=True)
            result = compute(hidden)
            if save:
                original = self._previous.to(result.device) if consume_input else hidden
                residual = (result - original).detach()
                self._residual = residual.cpu() if offload_cpu else residual
                del residual, original

        if save:
            if skip or not consume_input:
                self._previous = hidden.detach().cpu() if offload_cpu else hidden.detach().clone()
        else:
            self._previous = self._residual = None
        self._stage, self._row_start = stage, row_start
        self.history.append(dict(step=step, stage=stage, skipped=skip, distance=distance))
        return result
