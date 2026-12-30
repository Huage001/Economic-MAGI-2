"""One NCCL pool. Keep LTX packed and lend MAGI expert memory to SR."""
from __future__ import annotations

from datetime import timedelta
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import tempfile
import time

import torch
import torch.distributed as dist

from fixed_sr import CONTEXT, TAG, validate
from inference.model.expert_pool import ExpertPool
from inference.pipeline.sr_bundle import geometry, read, write, RATE
from ltx_hot import HotModels
from ltx_sp_cli import prepare_runtime, run_job
from models import ROOT, locate_temporal_upscaler
from run_sr import SOURCE, preflight, workspace_gib
from uni_sp import ResidentMapper

GIB = 1 << 30


class IntegratedSR:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.device = pipeline.device
        self.rank = dist.get_rank()
        self.ws = dist.get_world_size()
        if self.ws not in (1, 2, 4, 8) or os.environ.get("LTX_PARALLEL") != "tp":
            raise RuntimeError("Integrated SR requires LTX_PARALLEL=tp and 1, 2, 4 or 8 workers")
        preflight(("map", "refine"), validate(CONTEXT))
        if not locate_temporal_upscaler():
            raise RuntimeError("A temporal x2 upscaler is required")
        self.bf16 = getattr(pipeline.model, "_loaded_layer_info", {}).get("quant_mode") == "bf16"
        self.int4 = None
        deferred = hasattr(pipeline.model, "_rr_pending")
        # Defer CUDA stream placement until the LTX/mapper footprint is known.
        if not deferred and hasattr(pipeline.model, "_rr_resident_heads"):
            from int4_residency import Int4Residency
            self.int4 = Int4Residency(pipeline.model, self.device)
        elif not deferred and pipeline.model._expert_pool is not None and not self.bf16:
            raise RuntimeError("Preload SR before creating the MAGI expert pool")
        self.parked = self.int4.parked if self.int4 is not None else []
        self._int4_restore_pending = False
        self.mode = "loading"
        self.last = None
        self.restore_stats = {}
        self.offloaded = 0
        self.enable_overlap = os.getenv("MAGI2_SR_OVERLAP", "1") == "1"
        self.min_generate = float(os.getenv("MAGI2_RESTORE_FLOOR_GIB", "10.5"))
        if deferred:
            self.min_generate = max(self.min_generate, float(os.getenv("MAGI2_RR_RESERVE_GIB", "10.5")))
        self.ctrl = dist.new_group(backend="gloo", timeout=timedelta(minutes=30))
        self.flash_net = None
        self.flash_loads = 0
        self.flash_calls = 0
        self.hot = HotModels()
        start = time.perf_counter()
        if self.int4 is not None:
            # The RedRoman loader has already populated the device. Keep the
            # usual 33 GiB cold-start target, including SR weights and warmup.
            bundle = os.environ.get("MAGI2_SR_WARM_JOB")
            workspace = workspace_gib(read(Path(bundle) / SOURCE, "wan")[2]) if bundle else 12
            self._int4_workspace(max(33, workspace), required=workspace)
        old_threads = torch.get_num_threads()
        try:
            prepare_runtime()
            if self.ws > 1 and os.getenv("LTX_TP_CHECK") == "1":
                from test_tp_linear import real_layers, compare
                with torch.random.fork_rng(devices=[self.device.index], device_type="cuda"):
                    torch.manual_seed(42)
                    for layer in real_layers("auto", torch.bfloat16):
                        compare(*layer, self.device, torch.bfloat16, 129, dist.group.WORLD)
                del layer
                torch.cuda.empty_cache()
            self.mapper = ResidentMapper(self.device, self.ctrl)
            with tempfile.TemporaryDirectory(dir=ROOT / "logs") as tmp:
                if self.rank == 0:
                    bundle = os.environ.get("MAGI2_SR_WARM_JOB")
                    if bundle:
                        (Path(tmp) / SOURCE).symlink_to((Path(bundle) / SOURCE).resolve(strict=True))
                    else:
                        self.synthetic_warmup(Path(tmp))
                location = [tmp if self.rank == 0 else None]
                dist.broadcast_object_list(location, group=self.ctrl)
                self.render(Path(location[0]))
                os.environ.pop("LTX_SAVE_CHECK_LATENT", None)
        finally:
            torch.set_num_threads(old_threads)
        if deferred:
            from cuda_rr.streaming import materialize
            from int4_residency import Int4Residency
            self.release_cache()
            materialize(pipeline.model, self.device)
            self.int4 = Int4Residency(pipeline.model, self.device)
            self.parked = self.int4.parked
        if self.int4 is not None:
            self.before_generate()
        self.mode = "ready"
        self.startup = round(time.perf_counter()-start, 3)
        self.release_cache()
        if not self.rank:
            print(f"[SR{self.ws}] resident in {self.startup}s: {self.hot.stats()}", flush=True)

    @staticmethod
    def synthetic_warmup(job):
        geo = geometry("256p", 2)
        n = round(geo["frames"] / geo["fps"] * RATE)
        tensors = dict(video=torch.zeros(geo["wan"], dtype=torch.bfloat16),
                       ear=torch.zeros(((n+1023)//1024, 64)), waveform=torch.zeros(1,2,n))
        write(job / SOURCE, tensors,
              dict(format="magi2-ltx25-v1", space="wan", resolution="256p", seconds=2, prompt="Warmup",
                   seed=42, frames=geo["frames"], fps=geo["fps"], audio_rate=RATE))

    def release_cache(self):
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        return torch.cuda.mem_get_info(self.device)[0] / GIB

    def backends(self):
        from flash_backend import available
        return ["ltx", "wan21"] if available() else ["ltx"]

    def status(self):
        status = dict(mode="tp", tp_ranks=self.ws, status=self.mode,
                    wan21=dict(mode="grid", loads=self.flash_loads, calls=self.flash_calls),
                    devices=list(range(self.ws)), parked_heads=len(self.parked),
                    fixed_prompt_sha256=TAG, hot=self.hot.stats(), startup_s=self.startup, last=self.last,
                    row=os.getenv("LTX_TP_ROW","reduce"), norm=os.getenv("LTX_TP_NORM","reduce"))

        if self.int4 is not None:
            status["int4"] = self.int4.stats()
        return status

    def _int4_workspace(self, target, *, required=None):
        """Synchronize local offload failures before any rank enters the next stage."""
        try:
            free = self.lend_experts(target)
            error = None
        except Exception as exc:
            free, error = 0.0, f"rank {self.rank}: {type(exc).__name__}: {exc}"
        reports = [None] * self.ws
        with torch.inference_mode(False):
            dist.all_gather_object(reports, (free, error), group=self.ctrl)
        errors = [err for _, err in reports if err]
        if errors:
            raise RuntimeError("RedRoman workspace transfer failed: " + " | ".join(errors))
        minimum = min(gib for gib, _ in reports)
        # As in the W8A8 path, allow the existing 4 GiB estimate margin.
        # The optional cold-start headroom is a target, not a hard minimum.
        required = target if required is None else required
        if minimum < required - 4:
            raise RuntimeError(f"Insufficient SR workspace after INT4 offload: {minimum:.2f} GiB for {required:g} GiB")
        return minimum

    def lend_experts(self, target):
        if self.bf16:
            # Each BF16 head is staged for one forward only. No resident bank to park.
            return self.release_cache()
        if self.int4 is not None:
            self._int4_restore_pending = self.mode == "running"
            free = self.int4.lend(target, self.release_cache)
            self.offloaded = len(self.parked)
            if not self.rank:
                print(f"[SR{self.ws}] INT4 heads on CPU={self.offloaded} free={free:.2f} GiB", flush=True)
            return free
        pool = self.pipeline.model._expert_pool
        if not isinstance(pool, ExpertPool) or pool.pending:
            raise RuntimeError("Expected an idle MAGI W8A8 expert pool")
        modules = {id(b.mlp.moe_mlp): b.mlp.moe_mlp for b in self.pipeline.model.block.layers
                   if hasattr(b.mlp, "moe_mlp")}
        free = self.release_cache()
        before = free
        # Keep the host weights, pinned pages, prefetch streams and transfer slots.
        # Restage only the heads actually released for the requested resolution.
        while pool.resident and free < target:
            for _ in range(min(len(pool.resident), max(1, math.ceil((target-free)/0.745)))):
                key = next(reversed(pool.resident))
                layer = modules[key[0]]
                h = key[1]
                span = slice(h*layer.num_experts, (h+1)*layer.num_experts)
                self.parked.append((key, layer, span))
                del pool.resident[key]
            free = self.release_cache()
        if not self.rank:
            print(f"[SR{self.ws}] MAGI heads offloaded={len(self.parked)} free={before:.2f}->{free:.2f} GiB", flush=True)
        self.offloaded = len(self.parked)
        return free

    def before_generate(self, floor=None):
        if self.int4 is not None:
            # A larger generation can ask for its final floor up front, avoiding
            # an unnecessary host-to-device copy followed by another eviction.
            target = self.min_generate if floor is None else max(float(floor), self.min_generate)
            start = time.perf_counter()
            restored = self.int4.restore(target, self.release_cache)
            self._int4_restore_pending = False
            if not self.rank:
                print(f"[SR{self.ws}] INT4 restored {restored} heads in {time.perf_counter()-start:.3f}s, "
                      f"resident={len(self.int4.resident)}, streaming={len(self.parked)}", flush=True)
            return restored
        if not self.parked:
            return 0
        pool = self.pipeline.model._expert_pool
        start = time.perf_counter()
        free = self.release_cache()
        count = len(self.parked)
        # The CPU copy is retained for every head. Keep pinned prefetch queues
        # alive even if the runtime has grown since the last MAGI request.
        can_restore = min(count, max(0, int((free-self.min_generate)/0.755)))
        for _ in range(can_restore):
            key, layer, span = self.parked[-1]
            pool.restore_resident(key, layer, span)
            self.parked.pop()
        if self.parked:
            pool.demote_parked(self.pipeline.model, self.parked)
            self.parked.clear()
        torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - start
        if not self.rank:
            print(f"[SR{self.ws}] MAGI restored {can_restore} heads in {elapsed:.3f}s, "
                  f"stream additional={count-can_restore}", flush=True)
        return can_restore

    def overlap_mux(self, encode, *, completed_mux_s=0.0):
        # All GPU operations stay on this rank's original worker thread. RGB
        # frames and PCM are on CPU at this point. Only rank 0 runs FFmpeg.
        def timed_mux():
            start = time.perf_counter()
            encode()
            return time.perf_counter()-start

        start = time.perf_counter()
        error = None
        recovered = 0
        mux_s = completed_mux_s
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(timed_mux) if not self.rank and encode is not None else None
            try:
                recovered = self.before_generate()
            except Exception as exc:
                error = f"rank {self.rank}: {type(exc).__name__}: {exc}"
            restore_s = time.perf_counter()-start
            if future is not None:
                try:
                    mux_s = future.result()
                except Exception as exc:
                    error = f"mux: {type(exc).__name__}: {exc}"
        reports = [None]*self.ws
        with torch.inference_mode(False):
            dist.all_gather_object(reports, (error, restore_s, recovered), group=self.ctrl)
        if any(r[0] for r in reports):
            raise RuntimeError(f"SR handoff failed: {reports}")
        if not self.rank:
            elapsed = time.perf_counter()-start + completed_mux_s
            self.restore_stats = dict(restore_max_s=round(max(r[1] for r in reports),3),
                                      restore_rank0_s=round(restore_s,3),
                                      restored_heads=[r[2] for r in reports],
                                      restore_by_rank_s=[round(r[1],3) for r in reports],
                                      mux_and_restore_s=round(elapsed,3),
                                      after_mux_s=round(max(0.0,elapsed-mux_s),3))
            print(f"[SR{self.ws}] overlap {self.restore_stats}", flush=True)
        return mux_s

    def render(self, job, *, ltx_noise=None, ltx_steps=None):
        torch.cuda.reset_peak_memory_stats(self.device)
        start = time.perf_counter()
        self.mapper.run(job, int(os.getenv("UNI_MAX_WAN_TOKENS","7")))
        mapped = time.perf_counter()
        from ltx_tp import prefetch_stats
        prefetch_stats(reset=True)
        callback = self.overlap_mux if self.mode == "running" and self.enable_overlap else None
        result = run_job(job, self.device, CONTEXT, self.hot, during_mux=callback,
                         ltx_noise=ltx_noise, ltx_steps=ltx_steps)
        self.prefetch = prefetch_stats(reset=True)
        return start, mapped, result

    def run(self, job, *, backend="ltx", scale=2, ltx_noise=None, ltx_steps=None):
        start = time.perf_counter()
        self.mode = "running"
        self.restore_stats = {}
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(int(os.environ.get("SR_CPU_THREADS", "8")))
            if backend == "wan21":
                if ltx_noise is not None or ltx_steps is not None:
                    raise ValueError("LTX controls are unavailable for Wan2.1")
                from flash_backend import run_flash
                return run_flash(self, job, scale)
            if backend != "ltx" or scale != 2:
                raise ValueError("Expected LTX x2 or Wan2.1 x2/x4")
            validate(CONTEXT)
            geo = read(job / SOURCE, "wan")[2]
            # Additional workspace beyond the already-resident models and runtime.
            target = workspace_gib(geo)
            if self.int4 is not None:
                minimum = self._int4_workspace(target)
            else:
                free = self.lend_experts(target)
                minima = [None] * self.ws
                dist.all_gather_object(minima, free, group=self.ctrl)
                minimum = min(minima)
                if minimum < target - 4:
                    raise RuntimeError(f"Insufficient SR workspace after offload: {minimum:.2f} GiB")
            t0, t1, result = self.render(job, ltx_noise=ltx_noise, ltx_steps=ltx_steps)
            if self._int4_restore_pending:
                # Overlap can be explicitly disabled. Run the same cross-rank
                # error reporting after FFmpeg without encoding a second time.
                self.overlap_mux(None, completed_mux_s=result["mux_s"] if not self.rank else 0.0)
            self.release_cache()
            local = dict(rank=self.rank, peak_mib=round(torch.cuda.max_memory_allocated(self.device)/2**20),
                         parked=self.offloaded, **self.hot.stats())
            if self.int4 is not None:
                local["int4"] = self.int4.stats()
            metrics = [None]*self.ws
            dist.all_gather_object(metrics, local, group=self.ctrl)
            if any(s["loads"]["dit"] != 1 for s in metrics):
                raise RuntimeError("LTX weights were unexpectedly rebuilt")
            if not self.rank:
                self.last = dict(job=str(job), backend="ltx", scale=2, prefetch=self.prefetch, **self.restore_stats, wall_s=round(time.perf_counter()-start,3),
                                 ltx_noise=result["ltx_noise"], ltx_steps=result["ltx_steps"],
                                 ltx_sigmas=result["ltx_sigmas"], audio_forward=result["audio_forward"],
                                 audio_noise=result["audio_noise"], audio_update=result["audio_update"],
                                 handoff_s=round(t0-start,3), map_s=round(t1-t0,3),
                                 refine_s=result["total_refine_s"], mux_s=result["mux_s"],
                                 min_free_gib=round(minimum,2), max_peak_mib=max(s["peak_mib"] for s in metrics))
                print(f"[SR{self.ws}] {self.last}",flush=True)
                return dict(**self.last, hbm=metrics)
            return {}
        finally:
            # A failed mapper, workspace check or decoder may have skipped mux.
            # Restore locally, without entering a collective in an error path.
            if self._int4_restore_pending:
                try:
                    self.before_generate()
                except Exception as exc:
                    print(f"[SR{self.ws}] rank {self.rank} INT4 restore deferred: {exc}", flush=True)
            self.mode = "ready"
            torch.set_num_threads(threads)

    def close(self):
        self.hot.close()
