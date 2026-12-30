"""Run the Wan2.1 grid in MAGI or standalone workers, one replica per rank."""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from time import perf_counter

import torch
import torch.distributed as dist

from flash_grid import compute_tile, iter_rgb, plan, stitch_latent
from inference.pipeline.sr_bundle import read
from models import BASE, ROOT
from run_sr import SOURCE, mux, wan_outputs
from wan21_map import map_wan21

WEIGHTS = Path(os.getenv("WAN21_FLASH_WEIGHTS", Path(os.getenv("MAGI2_ASSETS", ROOT)) / "sr/ckpt/FlashVSR/weights"))
MANIFEST = BASE / "vendor/flash/weights.sha256"


def available():
    try:
        from vendor.flash.paths import LEGACY_PAIR, flash_pair
        pair = dict(zip(LEGACY_PAIR, flash_pair(WEIGHTS)))
        names = [Path(line.split()[1]).name for line in MANIFEST.read_text().splitlines()]
        files = [pair.get(name, WEIGHTS / name) for name in names]
        return len(files) == 5 and all(f.is_file() and f.stat().st_size > 0 for f in files)
    except (OSError, IndexError):
        return False


def _phase(sr, stage, fn, report=lambda _: None):
    """Coordinate local work before the next collective, including rank-local errors."""
    value = info = error = None
    try:
        value = fn()
        info = report(value)
    except Exception as exc:
        error = f"rank {sr.rank} {type(exc).__name__}: {exc}"
    reports = [None] * sr.ws
    with torch.inference_mode(False):
        dist.all_gather_object(reports, (error, info), group=sr.ctrl)
    errors = [err for err, _ in reports if err]
    if errors:
        raise RuntimeError(f"Wan2.1 {stage}: " + " | ".join(errors))
    return value, [data for _, data in reports]


def _activate(sr):
    sr.release_cache()
    if sr.flash_net is None:
        from vendor.flash.wan_sr import WanFlashVSR
        sr.flash_net = WanFlashVSR(device=sr.device, weights=WEIGHTS)
        sr.flash_loads += 1
    else:
        sr.flash_net.dit.to(sr.device)
    torch.cuda.synchronize(sr.device)
    return sr.flash_loads


def _park(sr):
    if getattr(sr, "standalone", False):
        # Cold workers won't serve another request. Don't copy the DiT to CPU.
        sr.flash_net = None
        sr.release_cache()
        return
    # Keep the fixed cross-attention KV and auxiliary modules on this rank.
    # Return DiT memory to MAGI, retaining a BF16 host copy between requests.
    if sr.flash_net is not None:
        for block in sr.flash_net.dit.blocks:
            block.self_attn.local_attn_mask = None
        sr.flash_net.dit.to("cpu")
    sr.release_cache()


def _write_report(job, name, report):
    with tempfile.NamedTemporaryFile(dir=job, mode="w", delete=False) as f:
        tmp = Path(f.name)
        json.dump(report, f, indent=2)
    try:
        os.link(tmp, job / name)
    finally:
        tmp.unlink(missing_ok=True)


def _prepare(job, scale, workers):
    tensors, meta, geo = read(job / SOURCE, "wan")
    limit = int(os.getenv("WAN21_TILE_AREA", "3072"))
    if not 64 <= limit <= 15500:
        raise ValueError("WAN21_TILE_AREA must be in [64, 15500]")
    stages = []
    scratch = 0
    for factor in ([2, 4] if scale == 4 else [2]):
        h, w = (n * factor for n in geo["wan"][-2:])
        tiles = plan(h, w, max_area=limit, workers=workers)
        area = sum(t.shape[0] * t.shape[1] for t in tiles)
        # float32 BCTHW (16 channels) or uint8 THWC on the padded tile grid
        scratch += area * (256 * geo["wan"][2] if factor < scale else 768 * geo["frames"])
        stages.append((factor, tiles))
    if scratch + (1 << 30) > shutil.disk_usage(job).free:
        raise RuntimeError(f"Insufficient temporary storage for {scratch / 2**30:.2f} GiB of tiles")
    geo.update(output=[s*scale for s in geo["size"]], output_fps=geo["fps"], output_frames=geo["frames"])
    return tensors, meta, geo, stages


@torch.no_grad()
def run_flash(sr, job, scale):
    start = perf_counter()
    output, result = wan_outputs(scale)
    (tensors, meta, geo, stages), _ = _phase(sr, "input", lambda: _prepare(job, scale, sr.ws))
    steps, h, w = geo["wan"][-3:]
    # Preserve the original 7-token short clip in one pass when it fits.
    window = int(os.getenv("WAN21_MAP_TOKENS", "7" if h*w <= 2000 else "5"))
    target = 21 if h*w > 2000 else 17
    torch.cuda.reset_peak_memory_stats(sr.device)
    _, free = _phase(sr, "workspace", lambda: sr.lend_experts(target), float)
    if min(free) < target - 3:
        raise RuntimeError(f"Not enough free HBM for Wan2.1: {min(free):.2f} GiB")
    mapped_at = perf_counter()
    video = map_wan21(sr.mapper, tensors["video"], max_tokens=window)
    if getattr(sr, "standalone", False):
        sr.mapper = None
    loaded_at = perf_counter()
    metrics = []
    with ExitStack() as stack:
        def scratch():
            if not sr.rank:
                return stack.enter_context(tempfile.TemporaryDirectory(dir=job, prefix=".wan21-"))

        _, dirs = _phase(sr, "scratch", scratch, lambda x: x)
        folder = Path(dirs[0])
        try:
            _, loads = _phase(sr, "weights", lambda: _activate(sr), int)
            load_s = perf_counter() - loaded_at
            for factor, tiles in stages:
                begin = perf_counter()
                stage = folder / f"x{factor}"
                t, h, w = video.shape[-3:]
                intermediate = factor < scale

                def render_tiles():
                    from vendor.flash.wan_sr.attention import attention_counts

                    stage.mkdir(exist_ok=True)
                    before = attention_counts()
                    local = []
                    for idx in range(sr.rank, len(tiles), sr.ws):
                        rec = compute_tile(sr.flash_net, video, tiles, idx, stage,
                                           latent_only=intermediate, seed=0)
                        local.append(rec["total_s"])
                    after = attention_counts()
                    calls = {key: after.get(key, 0) - before.get(key, 0) for key in ("bsa", "dense")}
                    return sum(local), calls

                # Use the existing control collective. Idle ranks contribute zero.
                _, reports = _phase(sr, f"x{factor} tiles", render_tiles, lambda x: x)
                times, counts = zip(*reports)
                calls = {key: sum(c[key] for c in counts) for key in ("bsa", "dense")}
                if intermediate:
                    video, _ = _phase(sr, "latent blend", lambda: stitch_latent(tiles, stage, h, w, t))
                metrics.append(dict(scale=factor, tiles=len(tiles), tile_hw=tiles[0].shape,
                                    elapsed_s=round(perf_counter()-begin, 3),
                                    attention_calls=calls,
                                    compute_by_rank_s=[round(s, 3) for s in times]))
                if not sr.rank:
                    print(f"[Wan21] {metrics[-1]}", flush=True)
        finally:
            park_at = perf_counter()
            _phase(sr, "park", lambda: _park(sr))
            park_s = perf_counter() - park_at
        del video

        def encode():
            mux(job, iter_rgb(tiles, stage, h, w, steps), tensors["waveform"], geo,
                streaming=True, output_name=output)

        mux_s = sr.overlap_mux(encode)
        sr.flash_calls += 1
        _, peak = _phase(sr, "memory", lambda: torch.cuda.max_memory_allocated(sr.device), int)
    if sr.rank:
        return {}
    sr.last = dict(job=str(job), backend="wan21", scale=scale, video=output, source=geo["size"],
                   output=geo["output"], output_frames=geo["frames"], output_fps=geo["fps"],
                   sr_start=float(meta.get("sr_start", 1)), audio="source_pcm", audio_forward=False,
                   pcm_sha256=hashlib.sha256(tensors["waveform"].numpy().tobytes()).hexdigest(),
                   fixed_context="posi_prompt.pth", noise_seed=0, map_tokens=min(steps, window),
                   stages=metrics, mode="grid", workers=sr.ws, loads_by_rank=loads,
                   map_s=round(loaded_at-mapped_at, 3), activate_s=round(load_s, 3), park_s=round(park_s, 3),
                   min_free_gib=round(min(free), 2), max_peak_mib=round(max(peak)/2**20),
                   mux_s=round(mux_s, 3), wall_s=round(perf_counter()-start, 3), **sr.restore_stats)
    _write_report(job, result, sr.last)
    return sr.last
