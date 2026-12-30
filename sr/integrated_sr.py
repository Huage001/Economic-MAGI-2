"""One shared 1/2/4/8-rank HCCL pool. Keep LTX packed and lend MAGI expert memory to SR."""
from __future__ import annotations

from datetime import timedelta
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import tempfile
import time

import torch
import torch.distributed as dist

from fixed_sr import CONTEXT, TAG, validate
from mxfp4_residency import MXFP4Residency
from w8a8_residency import W8A8Residency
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
            raise RuntimeError("Integrated SR requires TP1, TP2, TP4, or TP8")
        preflight(("map", "refine"), validate(CONTEXT))
        if not locate_temporal_upscaler():
            raise RuntimeError("A temporal x2 upscaler is required")
        model = pipeline.model
        if getattr(model, "_is_mxfp4_model", False) or getattr(model, "_rust_mxfp4_pool", None) is not None:
            self.quant = "mxfp4"
            self.residency = MXFP4Residency(model, self.device)
        else:
            # BF16 uses the no-pool (synchronous host streaming) case.
            self.quant = "bf16" if getattr(pipeline, "quant", None) == "bf16" else "w8a8"
            self.residency = W8A8Residency(model, engine=self.quant)
        self._restore_pending = False
        self.mode = "loading"
        self.last = None
        self.restore_stats = {}
        self.offloaded = 0
        self.enable_overlap = os.getenv("MAGI2_SR_OVERLAP", "1") == "1"
        self.min_generate = float(os.getenv("MAGI2_RESTORE_FLOOR_GIB", "10.5"))
        self.ctrl = dist.new_group(backend="gloo", timeout=timedelta(minutes=30))
        self.flash_net = None
        self.flash_loads = 0
        self.flash_calls = 0
        self.hot = HotModels()
        start = time.perf_counter()
        # W8A8 allocates its pool from the free HBM left after loading LTX.
        # MXFP4 is already resident and lends that space before the warmup.
        preloaded = self.quant == "mxfp4" or model._expert_pool is not None
        if preloaded:
            bundle = os.environ.get("MAGI2_SR_WARM_JOB")
            workspace = workspace_gib(read(Path(bundle) / SOURCE, "wan")[2]) if bundle else 12
            cold_target = {8: 24, 4: 36, 2: 44, 1: 54}[self.ws]
            self._workspace(max(cold_target, workspace), required=workspace)
        old_threads = torch.get_num_threads()
        try:
            prepare_runtime()
            if os.getenv("LTX_TP_CHECK") == "1":
                from test_tp_linear import real_layers, compare
                with torch.random.fork_rng(devices=[self.device.index], device_type="npu"):
                    torch.manual_seed(42)
                    for layer in real_layers("auto", torch.bfloat16):
                        compare(*layer, self.device, torch.bfloat16, 129, dist.group.WORLD)
                del layer
                torch.npu.empty_cache()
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
        if preloaded:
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
        torch.npu.synchronize(self.device)
        torch.npu.empty_cache()
        return torch.npu.mem_get_info(self.device)[0] / GIB

    def backends(self):
        from flash_backend import available
        return ["ltx", "wan21"] if available() else ["ltx"]

    def status(self):
        placement = self.residency.stats()
        return dict(mode="tp", tp_ranks=self.ws, status=self.mode,
                    wan21=dict(mode="grid", loads=self.flash_loads, calls=self.flash_calls),
                    devices=list(range(self.ws)), parked_heads=placement.get("parked_heads", placement["streamed_heads"]),
                    **{self.quant: placement},
                    fixed_prompt_sha256=TAG, hot=self.hot.stats(), startup_s=self.startup, last=self.last,
                    row=os.getenv("LTX_TP_ROW","reduce"), norm=os.getenv("LTX_TP_NORM","reduce"))

    def _workspace(self, target, *, required=None):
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
            raise RuntimeError("MAGI workspace transfer failed: " + " | ".join(errors))
        minimum = min(gib for gib, _ in reports)
        # Allow 4 GiB of tolerance for workspace estimates.
        # The optional cold-start headroom is a target, not a hard minimum.
        required = target if required is None else required
        if minimum < required - 4:
            raise RuntimeError(f"Insufficient SR workspace after MAGI offload: {minimum:.2f} GiB for {required:g} GiB")
        return minimum

    def lend_experts(self, target):
        self._restore_pending = self.mode == "running"
        free = self.residency.lend(target, self.release_cache)
        st = self.residency.stats()
        self.offloaded = st.get("parked_heads", st["streamed_heads"])
        if not self.rank:
            print(f"[SR{self.ws}] {self.quant.upper()} resident={st.get('resident_heads')} streamed={st['streamed_heads']} free={free:.2f} GiB", flush=True)
        return free

    def before_generate(self, floor=None):
        # A larger generation can ask for its final floor up front, avoiding
        # an unnecessary host-to-device copy followed by another eviction.
        target = self.min_generate if floor is None else max(float(floor), self.min_generate)
        start = time.perf_counter()
        restored = self.residency.restore(target, self.release_cache)
        self._restore_pending = False
        if not self.rank:
            st = self.residency.stats()
            print(f"[SR{self.ws}] {self.quant.upper()} restored {restored} heads in {time.perf_counter()-start:.3f}s, "
                  f"resident={st.get('resident_heads')}, streaming={st.get('streamed_heads')}", flush=True)
        return restored

    def overlap_mux(self, encode, *, completed_mux_s=0.0):
        # All NPU operations stay on this rank's original worker thread. RGB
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
        torch.npu.reset_peak_memory_stats(self.device)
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
            extra = {8: 0, 4: 4, 2: 8, 1: 14}[self.ws]
            target = workspace_gib(geo) + extra
            minimum = self._workspace(target)
            t0, t1, result = self.render(job, ltx_noise=ltx_noise, ltx_steps=ltx_steps)
            if self._restore_pending:
                # Overlap can be explicitly disabled. Run the same cross-rank
                # error reporting after FFmpeg without encoding a second time.
                self.overlap_mux(None, completed_mux_s=result["mux_s"] if not self.rank else 0.0)
            self.release_cache()
            local = dict(rank=self.rank, peak_mib=round(torch.npu.max_memory_allocated(self.device)/2**20),
                         parked=self.offloaded, **self.hot.stats())
            local[self.quant] = self.residency.stats()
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
            if self._restore_pending:
                try:
                    self.before_generate()
                except Exception as exc:
                    print(f"[SR{self.ws}] rank {self.rank} MAGI restore deferred: {exc}", flush=True)
            self.mode = "ready"
            torch.set_num_threads(threads)

    def close(self):
        self.hot.close()
