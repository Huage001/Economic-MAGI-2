"""Multi-NPU HCCL SP CLI entry point for LTX-2.5 stage-2 spatial x2 refinement + mux."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from inference.pipeline.sr_bundle import ltx_schedule, read
from ltx_stage import enable_eager_compat
from models import ltx_args
from run_sr import MAPPED, OUTPUT, mux


from fixed_sr import PROMPT, TAG, CONTEXT, validate


def prepare_runtime():
    enable_eager_compat()
    from ltx_core import devices
    original = devices.supports_float64
    devices.supports_float64 = lambda dev: (
        False if devices.resolve_device(dev).type == "npu" else original(dev)
    )
    torch.set_num_threads(int(os.getenv("SR_CPU_THREADS", "8")))


@torch.inference_mode()
def run_job(job, device, context=CONTEXT, hot=None, during_mux=None, *, ltx_noise=None, ltx_steps=None):
    from ltx_int8 import make_stage
    from ltx_sp import refine_distributed
    t0 = time.perf_counter()
    rank = dist.get_rank()
    schedule = ltx_schedule(ltx_noise, ltx_steps)
    if hot is None:
        validate(context)
        torch.npu.reset_peak_memory_stats(device)
    paths = ltx_args()
    paths["text_encoder_path"] = None
    mode = os.getenv("LTX_PARALLEL", "sp").lower()
    if mode not in ("sp", "tp"):
        raise ValueError("Expected LTX_PARALLEL=sp or tp")
    if mode == "tp" and "int8-convrot" not in paths["transformer_path"]:
        raise ValueError("Tensor parallel currently requires LTX 2.5 INT8 ConvRot")
    opts = {"stage_factory": make_stage} if "int8-convrot" in paths["transformer_path"] else {}

    info = [None, None, None, None]
    pcm = video_lat = None
    if rank == 0:
        try:
            tensors, meta, geo = read(job / MAPPED, "ltx")
            pcm = tensors["waveform"]
            digest = lambda: hashlib.sha256(pcm.numpy().tobytes()).hexdigest()
            before = digest()
            video_lat = tensors["video"]
            info = [PROMPT, int(meta["seed"]), geo["fps"], None]
        except Exception as exc:
            info[3] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(info, src=0)
    prompt, seed, fps, error = info
    if error:
        raise RuntimeError(f"Reading LTX input failed: {error}")
    if rank == 0:
        print(f"[LTX] video noise={schedule['ltx_noise']:g}, steps={schedule['ltx_steps']}", flush=True)

    frames = refine_distributed(
        video_lat,
        pcm,
        prompt,
        fps=fps,
        seed=seed,
        device=device,
        context_path=context,
        **paths,
        hot=hot,
        sigmas=schedule["ltx_sigmas"],
        **opts,
    )
    if hot is None:
        peak = torch.tensor([round(torch.npu.max_memory_allocated(device) / 2**20)], dtype=torch.int32, device=device)
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        peak_mib = peak.item()

    def encode():
        if hashlib.sha256(pcm.numpy().tobytes()).hexdigest() != before:
            raise RuntimeError("Source audio changed unexpectedly")
        mux(job, frames, pcm, geo)

    if during_mux is not None:
        t_mux = during_mux(encode if rank == 0 else None)

    def publish():
        if during_mux is None:
            start = time.perf_counter()
            encode()
            elapsed = time.perf_counter()-start
        else:
            elapsed = t_mux
        result = dict(
            **geo, **schedule,
            video=OUTPUT,
            seed=seed,
            pcm_sha256=before,
            audio_noise=0,
            audio_update=False,
            audio_forward=bool(schedule["ltx_steps"]),
            spatial_factor=2,
            block_sparse_keep=float(os.getenv("LTX_BLOCK_KEEP", "0.20")) if os.getenv("LTX_BLOCK_SPARSE", "1") != "0" else 1.0,
            sp_ranks=dist.get_world_size() if mode == "sp" else 1,
            tp_ranks=dist.get_world_size() if mode == "tp" else 1,
            sr_prompt_sha256=TAG, sr_prompt=PROMPT, sr_text_encoded=False,
            hot=hot.stats() if hot is not None else None,
            mux_s=round(elapsed, 2),
            total_refine_s=round(time.perf_counter() - t0, 2),
        )
        if hot is None:
            result["max_peak_mib"] = peak_mib
        (job / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"[LTX-{mode.upper()}{dist.get_world_size()}] mux={elapsed:.2f}s wall_total={time.perf_counter()-t0:.2f}s", flush=True)
        return result

    # Signal rank-zero I/O failures before peers enter the memory-stat collective.
    status = [None]
    result = None
    if rank == 0:
        try:
            result = publish()
        except Exception as exc:
            status[0] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(status, src=0)
    if status[0]:
        raise RuntimeError(f"Publishing LTX result failed: {status[0]}")
    return result


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("context", nargs="?", type=Path, default=CONTEXT)
    parser.add_argument("--ltx-noise", type=float)
    parser.add_argument("--ltx-steps", type=int)
    args = parser.parse_args()
    ltx_schedule(args.ltx_noise, args.ltx_steps)
    job, context = args.job.resolve(), args.context.resolve()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")
    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    try:
        prepare_runtime()
        run_job(job, device, context, ltx_noise=args.ltx_noise, ltx_steps=args.ltx_steps)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
