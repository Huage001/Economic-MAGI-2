"""Standalone full-context Wan2.2 -> Wan2.1 -> FlashVSR, at the source FPS.

From the repository root with the normal MAGI-2 weights and environment:

    source env.sh
    python sr/wan21_parallel.py --job output/example --workers 4 --scale 2 --verify

The job must contain sample_000.wan.safetensors. Use a fresh output location
for each scale. Each rank loads a full replica. For inputs that exceed the
full-frame attention or memory budget use the existing tiled Wan2.1 backend.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from copy import copy
from datetime import timedelta
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

from run_sr import ROOT, SOURCE, mux, preflight, reserve_card, wan_outputs, worker_cards


def launch(args):
    from inference.pipeline.sr_bundle import read
    from wan21_pipeline import grids

    source = args.job / SOURCE
    if not source.is_file():
        raise SystemExit(f"Input missing: {source}")
    cards = worker_cards(args)
    with ExitStack() as stack:
        lock = stack.enter_context((args.job / ".run.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in wan_outputs(args.scale):
            if (args.job / name).exists():
                raise FileExistsError(args.job / name)
        preflight(("wan21",), None)
        geo = read(source, "wan")[2]
        t, h, w = geo["wan"][-3:]
        grids((1, 16, t, 2*h, 2*w), args.scale)
        if args.workers > 1 and min(h, w) < 5:
            raise ValueError("Multi-rank mapping requires at least five Wan2.2 cells per axis")
        for card in sorted(cards):
            stack.enter_context(reserve_card(card))
        env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=",".join(map(str, cards)))
        env.setdefault("HCCL_NPU_SOCKET_PORT_RANGE", "auto")
        env.setdefault("HCCL_HOST_SOCKET_PORT_RANGE", "auto")
        env.setdefault("FLASHVSR_ATTN", "bsa")
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
               f"--nproc_per_node={args.workers}", str(Path(__file__).resolve()), "--worker",
               "--job", str(args.job), "--scale", str(args.scale), "--transport", args.transport]
        if args.verify:
            cmd.append("--verify")
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def verify(pipe, mapper, source, video, rgb, scale):
    """Rerun the full context locally, without any point-to-point or collective calls."""
    import torch
    from wan21_map import _encode

    try:
        expected = _encode(mapper, source)
    finally:
        mapper._clear_request()
    if not torch.equal(video, expected):
        raise RuntimeError("Multi-rank mapper differs from the single-rank reference")
    serial = copy(pipe)
    serial.link = SimpleNamespace(rank=0, world=1)
    if not torch.equal(rgb, serial.run(expected, scale)):
        raise RuntimeError("Multi-rank RGB differs from the single-rank reference")


def render(sr, args):
    import torch
    import torch.distributed as dist
    from flash_backend import WEIGHTS, _phase, _write_report
    from inference.pipeline.sr_bundle import read
    from vendor.flash.wan_sr.attention import attention_counts
    from wan21_pipeline import FlashPipeline, Link, mapped, stages

    tensors, meta, geo = read(args.job / SOURCE, "wan")
    link = Link(sr.device, args.transport)
    pipe = FlashPipeline(link, WEIGHTS)
    torch.npu.synchronize()
    dist.barrier()
    before = attention_counts()
    start = perf_counter()
    video = mapped(sr.mapper, tensors["video"], link)
    torch.npu.synchronize()
    middle = perf_counter()
    rgb = pipe.run(video, args.scale)
    torch.npu.synchronize()
    end = perf_counter()
    after = attention_counts()
    local = dict(rank=sr.rank, bytes_sent=link.sent,
                 bsa=after.get("bsa", 0) - before.get("bsa", 0),
                 dense=after.get("dense", 0) - before.get("dense", 0))
    ranks = [None] * sr.ws
    dist.all_gather_object(ranks, local)
    if os.getenv("FLASHVSR_ATTN", "bsa") == "bsa" and any(r["dense"] or not r["bsa"] for r in ranks):
        raise RuntimeError(f"Expected BSA on every worker: {ranks}")

    output, report = wan_outputs(args.scale)
    geo.update(output=[d * args.scale for d in geo["size"]],
               output_frames=geo["frames"], output_fps=geo["fps"])
    if args.verify:
        def compare():
            if sr.rank == 0:
                verify(pipe, sr.mapper, tensors["video"], video, rgb, args.scale)

        # Propagate a rank-zero mismatch before any other rank waits for mux.
        _phase(sr, "single-rank comparison", compare)

    def frames():
        for part in rgb[0].permute(1, 2, 3, 0).split(4):
            batch = part.float()
            if not torch.isfinite(batch).all().item():
                raise FloatingPointError("Nonfinite FlashVSR output")
            yield from batch.mul(255).round_().clamp_(0, 255).byte().contiguous().cpu().numpy()

    def encode():
        mux(args.job, frames(), tensors["waveform"], geo, streaming=True, output_name=output)

    mux_s = sr.overlap_mux(encode)
    if sr.rank == 0:
        result = dict(backend="wan21", mode="pipeline", scale=args.scale, video=output,
                      source=geo["size"], output=geo["output"], output_frames=geo["frames"],
                      output_fps=geo["fps"], sr_start=float(meta.get("sr_start", 1)),
                      workers=sr.ws, transport=args.transport, ranks=ranks, verified=args.verify,
                      mapper_stages=stages(sr.ws), mapper_sha256=hashlib.sha256(video.numpy()).hexdigest(),
                      noise_seed=0, map_s=middle-start, flash_s=end-middle, mux_s=mux_s)
        _write_report(args.job, report, result)
        print(json.dumps(result), flush=True)


def worker(args):
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401
    from wan21_cli import StandaloneWan

    local = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.set_num_threads(int(os.getenv("SR_CPU_THREADS", "4")))
    dist.init_process_group("gloo", timeout=timedelta(minutes=30))
    try:
        render(StandaloneWan(torch.device(f"npu:{local}")), args)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--scale", type=int, choices=(2, 4), default=2)
    parser.add_argument("--transport", choices=("hccl", "gloo"), default="hccl")
    parser.add_argument("--verify", action="store_true", help="Compare mapped latent and float RGB to one rank")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.job = args.job.resolve()
    args.npu = None  # worker_cards uses the existing visible-device order.
    sys.path.append(os.getenv("MAGI2_SR_DEPS", str(ROOT / "sr/deps")))
    if args.worker:
        worker(args)
    else:
        launch(args)
