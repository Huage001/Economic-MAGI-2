"""Standalone Wan2.1 postprocessing on one, two, four or eight CUDA workers."""
from __future__ import annotations

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist


class StandaloneWan:
    """The standalone process owns the entire card. No MAGI heads need to move."""

    standalone = True

    def __init__(self, device):
        from uni_sp import ResidentMapper

        self.rank = dist.get_rank()
        self.ws = dist.get_world_size()
        self.device = device
        self.ctrl = dist.group.WORLD
        self.mapper = ResidentMapper(device, self.ctrl, wan_only=True)
        self.flash_net = None
        self.flash_loads = self.flash_calls = 0
        self.restore_stats = {}

    def release_cache(self):
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        return torch.cuda.mem_get_info(self.device)[0] / 2**30

    def lend_experts(self, target):
        return self.release_cache()

    def overlap_mux(self, encode):
        started = perf_counter()
        error = None
        if self.rank == 0:
            try:
                encode()
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        # Keep all workers alive until rank zero finishes reading their tiles.
        status = [error]
        with torch.inference_mode(False):
            dist.broadcast_object_list(status, src=0, group=self.ctrl)
        if status[0]:
            raise RuntimeError(f"Wan2.1 mux failed: {status[0]}")
        return perf_counter() - started


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", type=Path)
    parser.add_argument("--scale", type=int, choices=(2, 4), default=2)
    args = parser.parse_args()
    from flash_backend import run_flash

    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    torch.set_num_threads(int(os.getenv("SR_CPU_THREADS", "8")))
    # Only CPU metadata and the mapped latent cross ranks. FlashVSR does
    # not need an NCCL process group, even for a one-rank torchrun job.
    dist.init_process_group(backend="gloo", timeout=timedelta(minutes=30))
    try:
        sr = StandaloneWan(torch.device(f"cuda:{local}"))
        result = run_flash(sr, args.job.resolve(), args.scale)
        if not sr.rank:
            print(json.dumps(result, ensure_ascii=False), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
