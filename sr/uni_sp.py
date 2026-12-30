"""Multi-GPU UniLatent Wan2.2 -> LTX-2.5 mapper for resident and CLI jobs."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist

from inference.pipeline.sr_bundle import read, write
from models import uni_args
from uni_route import _api, _ltx, _pad_wan_spatial, _plugins, _stats, _wan, _windows

SOURCE = "sample_000.wan.safetensors"
MAPPED = "sample_000.ltx.safetensors"


class ResidentMapper:
    """Load grafts once per rank. All members of the caller's Gloo group call run in order."""

    @torch.inference_mode()
    def __init__(self, device: torch.device, group: dist.ProcessGroup | None, *, wan_only=False):
        t0 = time.perf_counter()
        self.device = device = torch.device(device)
        self.group = group
        self.rank = dist.get_rank(group)
        self.ws = dist.get_world_size(group)
        self.root = dist.get_global_rank(group, 0) if group is not None else 0

        args = uni_args()
        self.dtype = dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        fm = _api(args["repo"])
        src, enc, dst, dec = _plugins(fm, Path(args["weights"]), wan_only=wan_only)
        wan = _wan(args["wan_vae"], args["repo"], anchor=False)
        wan.encoder = None
        wan.quant_conv = None
        wan.decoder.up_blocks = wan.decoder.up_blocks[:2]
        anchor = _wan(args["anchor_vae"], args["repo"], anchor=True)
        self.mean, self.std = (_stats(a, device) for a in (wan.config.latents_mean, wan.config.latents_std))
        for m in (src, enc, dst, dec):
            if m is not None:
                m.to(device)

        def graft(model):
            return SimpleNamespace(model=model.to(device=device, dtype=dtype), device=device, dtype=dtype)

        anchor_ad = graft(anchor)
        src.attach_anchor_vae(anchor_ad)
        src.attach_graft_vae(graft(wan))
        if not wan_only:
            ltx = _ltx(args["ltx_vae"])
            self.lmean, self.lstd = (_stats(a, device) for a in (ltx.latents_mean, ltx.latents_std))
            dst.attach_anchor_vae(anchor_ad)
            dst.attach_graft_vae(graft(ltx))
        self.src, self.enc, self.dst, self.dec = src, enc, dst, dec
        self.wan, self.anchor = wan, anchor
        self.load_s = time.perf_counter() - t0
        self._initial_load_s = self.load_s
        if self.rank == 0:
            print(f"[UNI-SP{self.ws}] resident mapper load={self.load_s:.2f}s", flush=True)

    def _map_windows(self, video: torch.Tensor, max_wan_tokens: int):
        video = _pad_wan_spatial(video)
        raw = video.to(device=self.device, dtype=torch.float32) * self.std + self.mean
        if raw.size(2) % 2 == 0:
            raw = torch.cat((raw, raw[:, :, -1:]), dim=2)
        wins = list(_windows(raw.size(2), max_wan_tokens))

        local_results: list[tuple[int, torch.Tensor]] = []
        for idx, (span, discard) in enumerate(wins):
            if idx % self.ws != self.rank:
                continue
            part = raw[:, :, span].contiguous()
            frames = 4 * (part.size(2) - 1) + 1
            with torch.autocast(self.device.type, enabled=self.device.type == "cuda", dtype=self.dtype, cache_enabled=False):
                u = self.src.encode(self.enc, part, t_phys=frames, align_ctx=None)
                self.src.interface._last_f_mid = None
                y = self.dst.decode(self.dec, u, t_phys=frames, align_ctx=None)
                self.dst.endpoint._last_f_mid = None
            chunk = ((y[:, :, discard:].float() - self.lmean) / self.lstd).contiguous().cpu()
            local_results.append((idx, chunk))
            del part, u, y
        return len(wins), local_results

    def _clear_request(self):
        # An interrupted graft can leave the mid-layer features and Wan convolution history alive.
        self.src.interface._last_f_mid = None
        if self.dst is not None:
            self.dst.endpoint._last_f_mid = None
        self.src.interface._cached_state = None
        self.wan.clear_cache()
        self.anchor.clear_cache()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def run(self, job: Path, max_wan_tokens: int = 7) -> None:
        # The CLI's first job includes model loading. Subsequent jobs only load the source bundle.
        t0 = time.perf_counter() - self._initial_load_s
        self._initial_load_s = 0.0
        job = Path(job)
        try:
            try:
                tensors, meta, geo = read(job / SOURCE, "wan")
                t1 = time.perf_counter()
                count, chunks = self._map_windows(tensors["video"], max_wan_tokens)
            finally:
                self._clear_request()
            packet = (None, chunks)
        except Exception as exc:
            packet = (f"rank {self.rank}: {type(exc).__name__}: {exc}", [])

        # Gloo handles CPU tensors independently of the DiT's default NCCL group.
        # Also synchronize failures so no rank enters refinement before the file exists.
        gathered = [None] * self.ws if self.rank == 0 else None
        # Gloo may fill receive buffers on a worker outside inference mode.
        with torch.inference_mode(False):
            dist.gather_object(packet, gathered, dst=self.root, group=self.group)
        status = [None]
        if self.rank == 0:
            try:
                errors = [error for error, _ in gathered if error]
                if errors:
                    raise RuntimeError(" | ".join(errors))
                t_map = time.perf_counter() - t1
                by_idx = {i: chunk for _, bucket in gathered for i, chunk in bucket}
                z = torch.cat([by_idx[i] for i in range(count)], dim=2)
                if list(z.shape) != geo["ltx"] or not torch.isfinite(z).all().item():
                    raise RuntimeError(f"Invalid distributed LTX latent {tuple(z.shape)} vs {geo['ltx']}")
                write(job / MAPPED, {"video": z, "waveform": tensors["waveform"]}, dict(meta, space="ltx"))
                print(
                    f"[UNI-SP{self.ws}] Mapped {geo['wan']} -> {geo['ltx']} ({count} windows) "
                    f"load={t1-t0:.2f}s map={t_map:.2f}s total={time.perf_counter()-t0:.2f}s -> {job / MAPPED}",
                    flush=True,
                )
            except Exception as exc:
                status[0] = f"{type(exc).__name__}: {exc}"
        with torch.inference_mode(False):
            dist.broadcast_object_list(status, src=self.root, group=self.group)
        if status[0]:
            raise RuntimeError(f"UniLatent mapping failed: {status[0]}")


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: uni_sp.py <job_dir> [max_wan_tokens]")

    job = Path(sys.argv[1]).resolve()
    max_wan_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else int(os.getenv("UNI_MAX_WAN_TOKENS", "7"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(backend="gloo")
    try:
        torch.set_num_threads(int(os.getenv("SR_CPU_THREADS", "8")))
        ResidentMapper(device, dist.group.WORLD).run(job, max_wan_tokens)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
