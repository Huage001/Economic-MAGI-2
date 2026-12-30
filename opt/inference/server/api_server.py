"""MAGI-2 persistent API for 1, 2, 4 or 8 Ascend 910B devices.

The service loads a BF16, W8A8 or RedRoman W4A16 DiT. A single rank can serve
without HCCL. Distributed ranks share a request queue on rank zero and
broadcast each job to peers. All layouts can export a Wan latent for
offline super-resolution. The integrated LTX service requires eight ranks.
"""
from __future__ import annotations

import argparse
import asyncio
import fcntl
import gc
import json
import math
import os
import queue
import threading
import time
import uuid
from contextlib import ExitStack, asynccontextmanager, contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import torch
import torch.distributed as dist
from aiohttp import web

from inference.common.magi2_config import load_config
from inference.infra import parallel
from inference.pipeline.pipeline import (
    ASPECT_RATIOS,
    FRAME_RATES,
    SIZES,
    Magi2Pipeline,
    Request,
    latent_lengths,
    tail_frames,
)
from inference.pipeline.sr_bundle import LTX_MAX_STEPS, ltx_schedule, resolve_size, sr_fraction
from inference.utils import print_rank_0

RESOLUTION_ALIASES = {"512p": "540p"}
API_SIZES = {**SIZES, **{alias: SIZES[name] for alias, name in RESOLUTION_ALIASES.items()}}
ATTN_MODES = ("auto", "hybrid", "full", "spark", "block")
CACHE_MODES = ("teacache", "none")
PROJECT = Path(__file__).resolve().parents[3]
SR_SOCKET = PROJECT / "logs" / "ltx_resident" / "api.sock"


@dataclass
class JobRecord:
    job_id: str
    status: str  # queued | running | completed | failed
    created_at: float
    request_params: dict[str, Any]
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    output_path: Optional[str] = None
    job_dir: Optional[str] = None
    wan_path: Optional[str] = None
    timings: Optional[dict[str, Any]] = None
    error: Optional[str] = None


class ResidentJob(JobRecord):
    """Private queue entry. Never replace the source generation's job.json."""


@contextmanager
def _reserve_sr_job(directory: str, output_dir: Path, *, backend='ltx', scale=2):
    """Validate on the dispatcher thread before asking any peers to enter collectives."""
    from inference.pipeline.sr_bundle import read
    from run_sr import SOURCE, MAPPED, OUTPUT, wan_outputs

    roots = (output_dir.resolve(), (PROJECT / "output").resolve())
    job = Path(directory).resolve(strict=True)
    if not job.is_dir() or not any(root in job.parents for root in roots):
        raise ValueError("Job must be a directory under the project output or API output directory")
    source = (job / SOURCE).resolve(strict=True)
    if not source.is_file() or not any(root in source.parents for root in roots):
        raise ValueError("Expected a Wan bundle under an output directory")
    fd = os.open(job / ".run.lock", os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    with os.fdopen(fd, "w") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        outputs = wan_outputs(scale) if backend == "wan21" else (MAPPED, OUTPUT, "result.json")
        for filename in outputs:
            if os.path.lexists(job / filename):
                raise FileExistsError(f"{filename} exists. Choose a fresh job directory.")
        # The LTX stage needs the seed on rank zero before broadcasting the prompt.
        # Reject an incomplete bundle here so peers never wait for that broadcast.
        seed = int(read(source, "wan")[1]["seed"])
        if not -(2**63) <= seed < 2**64:
            raise ValueError("Invalid Wan seed")
        yield job


@contextmanager
def _temp_env(overrides: dict[str, str]):
    saved = {}
    try:
        for k, v in overrides.items():
            saved[k] = os.environ.get(k)
            os.environ[k] = str(v)
        yield
    finally:
        for k, prev in saved.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def _build_env_overrides(params: dict[str, Any]) -> dict[str, str]:
    """Validate before enqueueing. Only the serialized worker installs these request settings."""
    for name in ("enable_sr", "sparse_attention", "teacache"):
        if name in params and not isinstance(params[name], bool):
            raise ValueError(f"{name} must be a JSON boolean")
    attn_mode = str(params.get("attn_mode") or "auto").strip().lower()
    if attn_mode not in ATTN_MODES:
        raise ValueError(f"attn_mode must be one of {ATTN_MODES}")
    if "sparse_attention" in params:
        # Explicit hybrid bypasses the auto token threshold, including on small video grids.
        attn_mode = "hybrid" if params["sparse_attention"] else "full"
    env = {"MAGI2_ATTN": attn_mode}
    if "enable_sr" in params:
        # All ranks apply and restore this setting within the serialized inference task.
        env["MAGI2_SR_CAPTURE"] = "1" if params["enable_sr"] else "0"
    if params.get("attn_sp"):
        if params["attn_sp"] not in ("kv", "ulysses"):
            raise ValueError("attn_sp must be kv or ulysses")
        env["MAGI2_ATTN_SP"] = str(params["attn_sp"])
    if params.get("spark_gqa_shared_kv") is not None:
        if not isinstance(params["spark_gqa_shared_kv"], bool):
            raise ValueError("spark_gqa_shared_kv must be a JSON boolean")
        env["MAGI2_SPARK_GQA_SHARED_KV"] = "1" if params["spark_gqa_shared_kv"] else "0"
    cache_mode = str(params.get("cache_mode") or "").strip().lower()
    if cache_mode and cache_mode not in CACHE_MODES:
        raise ValueError(f"cache_mode must be one of {CACHE_MODES}")
    if "teacache" in params:
        cache_mode = "teacache" if params["teacache"] else "none"
    if cache_mode == "none":
        env["MAGI2_TEACACHE_THRESHOLD"] = "0"
        return env
    threshold = params.get("teacache_threshold")
    max_skip = params.get("teacache_max_skip")
    if cache_mode == "teacache":
        threshold = 0.25 if threshold is None else threshold
        max_skip = 1 if max_skip is None else max_skip
    if threshold is not None:
        threshold = float(threshold)
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError("teacache_threshold must be finite and nonnegative")
        env["MAGI2_TEACACHE_THRESHOLD"] = str(threshold)
    if max_skip is not None:
        if isinstance(max_skip, bool) or int(max_skip) != float(max_skip) or int(max_skip) < 0:
            raise ValueError("teacache_max_skip must be a nonnegative integer")
        env["MAGI2_TEACACHE_MAX_SKIP"] = str(int(max_skip))
    return env


def _prepare_large_request(pipeline, req):
    """Re-budget streamed experts only if earlier jobs left too little device memory."""
    width, height = resolve_size(req.resolution, req.aspect_ratio)
    stride = pipeline.ec.vae_stride[0]
    latent_t, _ = latent_lengths(req.seconds, req.fps, stride)
    frames = 1 + stride * (latent_t - 1) + tail_frames(req.fps)
    scale = width * height * latent_t / (1280 * 720 * 32)
    sr = getattr(pipeline, "resident_sr", None)
    if getattr(sr, "int4", None) is not None:
        # Make a single residency decision to avoid restoring and immediately parking the same experts.
        sr.before_generate(max(sr.min_generate, 12.5 * scale))
        return
    if scale < 0.75:
        return
    from inference.model.expert_pool import ExpertPool

    device = pipeline.device
    model = pipeline.model
    if device.type != "npu" or not isinstance(model._expert_pool, ExpertPool):
        return

    def min_free():
        torch.npu.synchronize(device)
        torch.npu.empty_cache()
        free = torch.npu.mem_get_info(device)[0] / 2**30
        value = torch.tensor([free], dtype=torch.float32, device=device)
        if parallel.world_size() > 1:
            dist.all_reduce(value, op=dist.ReduceOp.MIN)
        return value.item()

    # Use real device free space. Runtime workspaces are not all visible to the
    # PyTorch allocator and cannot be subtracted as if they were cached blocks.
    free = min_free()
    # A 115k-token forward can use over 11 GiB on an individual rank,
    # particularly after switching between different input geometries.
    # Keep extra room for the runtime and incremental activation growth.
    floor = float(os.getenv("MAGI2_LARGE_MIN_FREE_GIB", "15.5")) + 10.5 * max(0.0, scale-1)
    print_rank_0(f"[magi2-api] large request min free HBM {free:.2f} GiB")
    if free >= floor:
        return
    sr = getattr(pipeline, "resident_sr", None)
    if sr is not None:
        # Relinquish only the resident copies needed for activations. No
        # re-creation of the model or host transfer pool between requests.
        pool = model._expert_pool
        sr.lend_experts(floor)
        n = pool.demote_parked(model, sr.parked)
        sr.parked.clear()
        free = min_free()
        print_rank_0(f"[magi2-api] retained DMA pool, switched {n} heads to streaming, "
                     f"min free HBM {free:.2f} GiB, target {floor:.2f} GiB")
        if free + 1e-3 < floor:
            raise RuntimeError(f"Insufficient HBM before forward ({free:.2f} GiB available, {floor:.2f} GiB requested)")
        return
    model._expert_pool.close()
    model._expert_pool = None
    gc.collect()
    torch.npu.empty_cache()
    model._expert_pool = ExpertPool.for_model(model, device)
    free = min_free()
    print_rank_0(f"[magi2-api] recalculated expert residency, min free HBM {free:.2f} GiB")
    if free < floor:
        raise RuntimeError(f"Insufficient free HBM for large request ({free:.2f} GiB after re-budgeting)")


def _execute_task(pipeline: Magi2Pipeline, task: dict[str, Any]) -> dict[str, Any]:
    cmd = task["cmd"]
    if cmd == "post":
        return {"timings": pipeline.resident_sr.run(
            Path(task["job"]), backend=task["backend"], scale=task["scale"],
            ltx_noise=task.get("ltx_noise"), ltx_steps=task.get("ltx_steps"))}
    if cmd == "clear_text_cache":
        if pipeline.pp_text_encoder is not None:
            pipeline.pp_text_encoder._cache.clear()
        return {"cleared": True}
    if cmd != "generate":
        raise ValueError(f"Unknown worker command: {cmd}")
    p = task["params"]
    out_path = task["output_path"]
    req = Request(
        prompt=p["prompt"],
        image=p.get("image"),
        reference_groups=p.get("reference_groups") or [],
        seconds=float(p.get("seconds", 10.0)),
        resolution=str(p.get("resolution", "540p")),
        aspect_ratio=str(p.get("aspect_ratio", "16:9")),
        fps=float(p.get("fps", 25.0)),
        seed=int(p.get("seed", 42)),
        enhance_prompt=bool(p.get("enhance_prompt", False)),
        sr_start=p.get("sr_start", 1.0),
    )
    overrides = _build_env_overrides(p)
    with _temp_env(overrides):
        sr = getattr(pipeline, "resident_sr", None)
        if sr is not None and getattr(sr, "int4", None) is None:
            sr.before_generate()
        _prepare_large_request(pipeline, req)
        pipeline.run(req, out_path)
        pool = getattr(pipeline.model, "_expert_pool", None)
        if hasattr(pool, "wait_stats"):
            waits = pool.wait_stats()
            if waits and parallel.is_main():
                pipeline.last_timings["moe_transfer_wait"] = waits
                print(f"[magi2-api] H2D wait {waits}", flush=True)
    if parallel.is_main() and p.get("enable_sr"):
        video = Path(out_path)
        for artifact in (video, video.with_suffix(".wan.safetensors")):
            if not artifact.is_file() or not artifact.stat().st_size:
                raise RuntimeError(f"Missing or empty output for enable_sr: {artifact}")
    return {
        "output_path": out_path,
        "timings": dict(pipeline.last_timings) if parallel.is_main() else None,
    }


def _worker_loop_non_main(pipeline: Magi2Pipeline) -> None:
    """Peer ranks wait passively on HCCL broadcast_object and execute each job in lockstep."""
    while True:
        task = parallel.broadcast_object(None)
        if task is None or task.get("cmd") == "shutdown":
            break
        try:
            _execute_task(pipeline, task)
        except Exception as exc:
            print(f"[magi2-api][rank{parallel.rank()}] task error: {exc}", flush=True)
            if torch.npu.is_available():
                torch.npu.empty_cache()
        finally:
            parallel.barrier()


class MasterDispatcher:
    """Rank-0 worker thread coordinating HTTP requests with the distributed NPU pool."""

    def __init__(self, pipeline: Magi2Pipeline, output_dir: Path, loop: asyncio.AbstractEventLoop):
        self.pipeline = pipeline
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.loop = loop
        self.q: queue.Queue[tuple[JobRecord, Optional[asyncio.Future]]] = queue.Queue()
        self.jobs: dict[str, JobRecord] = {}
        self.started_ts = time.time()
        self._stop = False
        self.needs_restart = False
        self.thread = threading.Thread(target=self._run, name="magi2_dispatcher", daemon=True)
        self.thread.start()

    def submit(self, params: dict[str, Any], wait_future: Optional[asyncio.Future] = None,
               *, post_dir: Optional[str] = None) -> JobRecord:
        # An explicit post-idle handoff holds the exclusive lock across the idle check and shutdown.
        with (self.output_dir / ".sr_handoff.lock").open("a") as guard:
            try:
                fcntl.flock(guard, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                raise web.HTTPServiceUnavailable(text="SR handoff in progress. Please retry later.")
            return self._enqueue(params, wait_future, post_dir)

    def _enqueue(self, params, wait_future, post_dir=None):
        if self.needs_restart:
            raise web.HTTPServiceUnavailable(text="Worker pool needs a restart after a device error")
        job_id = uuid.uuid4().hex[:12]
        if post_dir is not None:
            rec = ResidentJob(job_id, "queued", time.time(), params, job_dir=post_dir)
        else:
            out_path = self.output_dir / f"{job_id}.mp4"
            if params.get("enable_sr"):
                # Match sr/run_sr.sh post --job <job_dir> without moving or renaming outputs.
                out_path = self.output_dir / job_id / "sample_000.mp4"
                out_path.parent.mkdir(mode=0o700)
            rec = JobRecord(
                job_id=job_id,
                status="queued",
                created_at=time.time(),
                request_params=params,
                output_path=str(out_path),
                job_dir=str(out_path.parent) if params.get("enable_sr") else None,
                wan_path=str(out_path.with_suffix(".wan.safetensors")) if params.get("enable_sr") else None,
            )
        self.jobs[job_id] = rec
        # Keep history bounded
        if len(self.jobs) > 200:
            oldest = next(iter(self.jobs))
            if self.jobs[oldest].status in ("completed", "failed"):
                self.jobs.pop(oldest, None)
        self.q.put((rec, wait_future))
        return rec

    def lookup(self, job_id: str) -> Optional[JobRecord]:
        rec = self.jobs.get(job_id)
        if isinstance(rec, ResidentJob):
            return None
        if rec is not None:
            return rec
        # The API can be paused for postprocessing. Keep the original video URL usable afterwards.
        if len(job_id) != 12 or any(c not in "0123456789abcdef" for c in job_id):
            return None
        job = self.output_dir / job_id
        try:
            rec = JobRecord(**json.loads((job / "job.json").read_text()))
        except (OSError, ValueError, TypeError):
            return None
        if (rec.job_id != job_id or rec.status != "completed" or job.is_symlink()
                or rec.output_path != str(job / "sample_000.mp4") or Path(rec.output_path).is_symlink()):
            return None
        return rec

    def _run(self):
        torch.npu.set_device(self.pipeline.device)
        while not self._stop:
            rec, fut = self.q.get()
            if rec is None:
                parallel.broadcast_object({"cmd": "shutdown"})
                break
            rec.status = "running"
            rec.started_at = time.time()
            dispatched = False
            locks = ExitStack()
            try:
                if isinstance(rec, ResidentJob):
                    job = locks.enter_context(_reserve_sr_job(
                        rec.job_dir, self.output_dir, backend=rec.request_params["backend"],
                        scale=rec.request_params["scale"]))
                    task = {"cmd": "post", "job": str(job), **rec.request_params}
                else:
                    task = {"cmd": "generate", "params": rec.request_params, "output_path": rec.output_path}
                parallel.broadcast_object(task)
                dispatched = True
                res = _execute_task(self.pipeline, task)
                rec.timings = res["timings"]
                rec.finished_at = time.time()
                if rec.job_dir and not isinstance(rec, ResidentJob):
                    metadata = Path(rec.job_dir) / "job.json"
                    tmp = metadata.with_suffix(".tmp")
                    tmp.write_text(json.dumps({**asdict(rec), "status": "completed"}, ensure_ascii=False, indent=2))
                    tmp.replace(metadata)
            except Exception as exc:
                rec.error = f"{type(exc).__name__}: {exc}"
                rec.finished_at = time.time()
                print(f"[magi2-api][rank0] job {rec.job_id} failed: {rec.error}", flush=True)
                if dispatched and "out of memory" in str(exc).lower():
                    # Another rank may be waiting in a different collective. Do not
                    # leave the caller waiting for that barrier to time out.
                    self.needs_restart = True
                    rec.status = "failed"
                    if fut is not None and not fut.done():
                        self.loop.call_soon_threadsafe(fut.set_result, rec)
                        fut = None
                if dispatched:
                    gc.collect()
                    torch.npu.empty_cache()
            finally:
                try:
                    if dispatched:
                        parallel.barrier()
                finally:
                    locks.close()
                rec.status = "failed" if rec.error else "completed"
                if fut is not None and not fut.done():
                    self.loop.call_soon_threadsafe(fut.set_result, rec)


def _post_options(req, backends):
    backend, scale = req.get("backend", "ltx"), req.get("scale", 2)
    if backend not in backends:
        raise ValueError(f"Unavailable SR backend: {backend}")
    if type(scale) is not int or scale not in ((2, 4) if backend == "wan21" else (2,)):
        raise ValueError("Valid SR magnifications are LTX x2 or Wan2.1 x2/x4")
    options = dict(backend=backend, scale=scale)
    explicit = {key: req[key] for key in ("ltx_noise", "ltx_steps") if key in req}
    if explicit:
        if backend != "ltx" or None in explicit.values():
            raise ValueError("LTX controls require the ltx backend and numeric values")
        schedule = ltx_schedule(**explicit)
        options.update(ltx_noise=schedule["ltx_noise"], ltx_steps=schedule["ltx_steps"])
    return options


@asynccontextmanager
async def _resident_socket(dispatcher: MasterDispatcher):
    """Accept one private JSON request per connection. The existing queue owns all NPU work."""
    if getattr(dispatcher.pipeline, "resident_sr", None) is None:
        yield
        return

    async def handle(reader, writer):
        try:
            try:
                line = await asyncio.wait_for(reader.readline(), timeout=8)
                if not line.endswith(b"\n"):
                    raise ValueError("Expected a newline-terminated JSON request")
                req = json.loads(line)
                if (not isinstance(req, dict) or set(req) - {"action", "job", "backend", "scale", "ltx_noise", "ltx_steps"}
                        or req.get("action") != "post" or "job" not in req
                        or not isinstance(req["job"], str) or not req["job"].strip()):
                    raise ValueError("Expected action=post and a job directory")
                options = _post_options(req, dispatcher.pipeline.resident_sr.backends())
                done = dispatcher.loop.create_future()
                dispatcher.submit(options, done, post_dir=req["job"])
                rec = await done
                if rec.error:
                    raise RuntimeError(rec.error)
                payload = json.dumps({"ok": True, **rec.timings})
            except Exception as exc:
                payload = json.dumps({"ok": False, "error": str(exc) or type(exc).__name__})
            writer.write(payload.encode() + b"\n")
            await writer.drain()
        except OSError:
            pass  # Disconnecting the client never cancels work on the distributed ranks.
        finally:
            writer.close()

    SR_SOCKET.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    server = await asyncio.start_unix_server(handle, path=str(SR_SOCKET), start_serving=False)
    try:
        SR_SOCKET.chmod(0o600)
        await server.start_serving()
        print(f"[magi2-api] Resident SR ready at {SR_SOCKET}", flush=True)
        yield
    finally:
        server.close()
        await server.wait_closed()
        SR_SOCKET.unlink(missing_ok=True)


def _create_app(dispatcher: MasterDispatcher, pipeline: Magi2Pipeline, load_sec: float) -> web.Application:
    app = web.Application(client_max_size=16 * 1024 * 1024)

    loaded_mode = getattr(pipeline.model, "_loaded_layer_info", {}).get("quant_mode")
    quant = ("int4" if (hasattr(pipeline.model, "_rr_resident_heads")
                        or getattr(pipeline.model, "_is_rust_rr", False)
                        or getattr(pipeline.model, "_is_rr_fp16_nz", False)
                        or getattr(pipeline.model._expert_pool, "is_rr_pool", False)
                        or getattr(pipeline.model._expert_pool, "is_rust_rr_engine", False)) else
             "w4a8" if hasattr(pipeline.model._expert_pool, "hbm_count") else
             loaded_mode if loaded_mode in ("w8a8", "bf16") else
             "w8a8" if os.getenv("MAGI2_W8A8", "1") == "1" else "bf16")

    def sr_backends():
        sr = getattr(pipeline, "resident_sr", None)
        return sr.backends() if sr is not None else []

    def ltx_controls():
        if getattr(pipeline, "resident_sr", None) is None:
            return None
        return dict(defaults=ltx_schedule(), noise_range=[0, 1], steps_range=[0, LTX_MAX_STEPS],
                    zero_mode="upscale_only", scope="post")

    async def health(_req: web.Request) -> web.Response:
        alloc = torch.npu.memory_allocated(pipeline.device) / 2**30
        free, total = torch.npu.mem_get_info(pipeline.device)
        layer_info = getattr(pipeline.model, "_loaded_layer_info", {"total_layers": 40, "real_layers": 40, "partial": False})
        pool = getattr(pipeline.model, "_expert_pool", None)
        if quant == "bf16":
            heads = sum(getattr(m, "local_heads", 0) for m in pipeline.model.modules())
            pool_info = dict(type="BF16HostStream", resident_heads=0, streamed_heads=heads,
                             total_local_heads=heads, slots=0)
        elif pool is None or (pool is False and not hasattr(pipeline.model, "_rr_resident_heads")):
            pool_info = None
        elif pool is False and hasattr(pipeline.model, "_rr_resident_heads"):
            count = pipeline.model._rr_resident_heads
            total_heads = sum(len(m.rr_heads) for m in pipeline.model.modules() if hasattr(m, "rr_heads"))
            pool_info = dict(type="RedRomanW4A16", resident_heads=count,
                             streamed_heads=total_heads-count, total_local_heads=total_heads)
        elif getattr(pool, "is_rr_pool", False) or getattr(pool, "is_rust_rr_engine", False):
            pool_info = {
                "type": type(pool).__name__,
                "numa_node": getattr(pool, "numa_node", -1),
                "hbm_resident_heads": pool.hbm_count,
                "host_overflow_heads": pool.host_count,
                "total_local_heads": pool.total_heads,
                "unique_hbm_gib": round(getattr(pool, "unique_hbm_gib", 0.0), 2),
                "max_chunk_m": getattr(pool, "max_chunk_m", 0),
                "unpack_slots": len(getattr(pool, "slots", ())),
            }
        elif hasattr(pool, "hbm_count"):
            pool_info = {
                "type": "W4A8MoEPool",
                "hbm_resident_heads": pool.hbm_count,
                "host_overflow_heads": pool.host_count,
                "total_local_heads": len(pool.items),
                "unique_hbm_gib": round(getattr(pool, "unique_hbm_gib", 0.0), 2),
                "unpack_slots": len(pool.slots),
            }
        else:
            pool_info = {
                "type": "ExpertPool",
                "resident_heads": len(pool.resident),
                "streamed_heads": len(pool.items),
                "slots": len(pool.slots),
            }
        return web.json_response(
            {
                "status": "restart_required" if dispatcher.needs_restart else "ok",
                "chain_version": 1,
                "quant": quant,
                "sr_start": True,
                "sr_backends": sr_backends(),
                "ltx_controls": ltx_controls(),
                "model": "MAGI-2",
                "world_size": parallel.world_size(),
                "devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES", ""),
                "startup_seconds": round(load_sec, 2),
                "uptime_seconds": round(time.time() - dispatcher.started_ts, 1),
                "layers": layer_info,
                "expert_pool": pool_info,
                "resident_sr": pipeline.resident_sr.status() if getattr(pipeline, "resident_sr", None) is not None else None,
                "text_encoder": (
                    f"{pipeline.pp_text_encoder.mode} (PP{parallel.world_size()}, cached={len(pipeline.pp_text_encoder._cache)})"
                    if pipeline.pp_text_encoder is not None
                    else "stream"
                ),
                "rank0_hbm_gib": {
                    "allocated": round(alloc, 2),
                    "free": round(free / 2**30, 2),
                    "total": round(total / 2**30, 2),
                },
                "queued_jobs": sum(job.status == "queued" for job in dispatcher.jobs.values()),
                "running_jobs": sum(job.status == "running" for job in dispatcher.jobs.values()),
            }
        )

    async def models(_req: web.Request) -> web.Response:
        return web.json_response(
            {
                "object": "list",
                "data": [
                    {
                        "id": "magi-2",
                        "object": "model",
                        "owned_by": "SandAI/Ascend-Opt",
                        "resolutions": API_SIZES,
                        "resolution_aliases": RESOLUTION_ALIASES,
                        "custom_resolution": {"format": "WIDTHxHEIGHT", "multiple_of": 16},
                        "sr_backends": sr_backends(),
                        "ltx_controls": ltx_controls(),
                        "sr_capture": {
                            "sr_start": {"default": 1.0, "rounding": "ceil", "examples": [0.75, "75%"]},
                            "fps": list(FRAME_RATES),
                            "aspect_ratios": list(ASPECT_RATIOS),
                            "resolutions": list(API_SIZES),
                            "custom_resolution": True,
                        },
                        "aspect_ratios": list(ASPECT_RATIOS),
                        "frame_rates": list(FRAME_RATES),
                        "default_seconds": 10.0,
                        "default_fps": 25.0,
                        "supported_attn_modes": list(ATTN_MODES),
                        "supported_cache_modes": list(CACHE_MODES),
                        "quant": {"running": quant, "scope": "server startup", "request": "optional equality check"},
                        "sparse_attention": {"true": "hybrid", "false": "full", "default": "auto"},
                        "teacache": {"true": "teacache", "false": "none"},
                    }
                ],
            }
        )

    async def create_generation(req: web.Request) -> web.Response:
        try:
            body = await req.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON body"}, status=400)
        if not isinstance(body, dict) or not isinstance(body.get("prompt"), str):
            return web.json_response({"error": "Expected a JSON object with a string prompt"}, status=400)
        prompt = body["prompt"].strip()
        if not prompt:
            return web.json_response({"error": "Missing required field: prompt"}, status=400)
        resolution = str(body.get("resolution", "540p")).strip().lower()
        resolution = RESOLUTION_ALIASES.get(resolution, resolution)
        aspect_ratio = str(body.get("aspect_ratio", "16:9"))
        enable_sr = body.get("enable_sr", False)
        try:
            fps = float(body.get("fps", 25.0))
            seconds = float(body.get("seconds", 10.0))
            seed = int(body.get("seed", 42))
        except (TypeError, ValueError, OverflowError):
            return web.json_response({"error": "Invalid fps, seconds or seed"}, status=400)
        try:
            resolution_px = resolve_size(resolution, aspect_ratio)
            _build_env_overrides(body)
            fraction = sr_fraction(body.get("sr_start", 1.0))
            if fraction < 1 and not enable_sr:
                raise ValueError("sr_start below 100% requires enable_sr=true")
            if enable_sr and min(resolution_px) < 128:
                raise ValueError("UniLatent requires at least 128 pixels on each input axis")
        except (TypeError, ValueError, OverflowError, KeyError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        if fps not in FRAME_RATES:
            return web.json_response({"error": f"Unsupported fps {fps!r}, choices: {list(FRAME_RATES)}"}, status=400)
        if not (0.5 <= seconds <= 20.0):
            return web.json_response({"error": "seconds must be within [0.5, 20.0]"}, status=400)
        if enable_sr and not -(2**63) <= seed < 2**64:
            return web.json_response({"error": "Invalid Wan seed"}, status=400)

        if "quant" in body and body["quant"] != quant:
            return web.json_response({"error": f"Running model is {quant}. Select MAGI2_QUANT at startup."}, status=409)
        params = {
            "prompt": prompt,
            "resolution": resolution,
            "aspect_ratio": aspect_ratio,
            "fps": fps,
            "seconds": seconds,
            "seed": seed,
            "sr_start": fraction,
            **{key: body[key] for key in ("enable_sr", "sparse_attention", "teacache") if key in body},
            "image": body.get("image"),
            "reference_groups": body.get("reference_groups") or [],
            "enhance_prompt": bool(body.get("enhance_prompt", False)),
            "attn_mode": body.get("attn_mode"),
            "attn_sp": body.get("attn_sp"),
            "cache_mode": body.get("cache_mode"),
            "teacache_threshold": body.get("teacache_threshold"),
            "teacache_max_skip": body.get("teacache_max_skip"),
            "spark_gqa_shared_kv": body.get("spark_gqa_shared_kv"),
        }
        is_async = bool(body.get("async", False))
        if is_async:
            rec = dispatcher.submit(params, wait_future=None)
            return web.json_response(
                {
                    "job_id": rec.job_id,
                    "status": rec.status,
                    "status_url": f"/v1/jobs/{rec.job_id}",
                    "video_url": f"/v1/jobs/{rec.job_id}/video",
                    **({"job_dir": rec.job_dir, "wan_path": rec.wan_path} if enable_sr else {}),
                },
                status=202,
            )

        fut = dispatcher.loop.create_future()
        rec = dispatcher.submit(params, wait_future=fut)
        rec = await fut
        if rec.status == "failed":
            return web.json_response({"job_id": rec.job_id, "status": "failed", "error": rec.error}, status=500)
        return web.json_response(
            {
                "job_id": rec.job_id,
                "status": rec.status,
                "output_path": rec.output_path,
                **({"job_dir": rec.job_dir, "wan_path": rec.wan_path} if enable_sr else {}),
                "video_url": f"/v1/jobs/{rec.job_id}/video",
                "timings": rec.timings,
            }
        )

    async def get_job(req: web.Request) -> web.Response:
        rec = dispatcher.lookup(req.match_info["job_id"])
        if rec is None:
            return web.json_response({"error": "job not found"}, status=404)
        data = asdict(rec)
        data["video_url"] = f"/v1/jobs/{rec.job_id}/video"
        return web.json_response(data)

    async def list_jobs(_req: web.Request) -> web.Response:
        items = [asdict(r) for r in reversed(list(dispatcher.jobs.values())) if not isinstance(r, ResidentJob)][:50]
        return web.json_response({"jobs": items})

    async def download_video(req: web.Request) -> web.StreamResponse:
        rec = dispatcher.lookup(req.match_info["job_id"])
        if rec is None:
            return web.json_response({"error": "job not found"}, status=404)
        if rec.status != "completed" or not rec.output_path or not os.path.isfile(rec.output_path):
            return web.json_response({"error": f"video not ready (status={rec.status})"}, status=409)
        return web.FileResponse(rec.output_path, headers={"Content-Disposition": f"inline; filename={rec.job_id}.mp4"})

    app.router.add_get("/health", health)
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/videos/generations", create_generation)
    app.router.add_get("/v1/jobs", list_jobs)
    app.router.add_get("/v1/jobs/{job_id}", get_job)
    app.router.add_get("/v1/jobs/{job_id}/video", download_video)
    return app


def _init_api_pool(model, device):
    # The NZ/Rust pools are sized after Qwen offload, in the first DiT pass.
    # The generic factory returns False for them, disabling lazy allocation.
    from inference.model.expert_pool import ExpertPool
    from inference.model.w4a8_convrot import W4A8MoEPool

    if (model._expert_pool is None
            and not getattr(model, "_is_rr_fp16_nz", False)
            and not getattr(model, "_is_rust_rr", False)):
        model._expert_pool = (
            W4A8MoEPool.for_model(model, device)
            or ExpertPool.for_model(model, device)
        )


def main():
    parser = argparse.ArgumentParser(description="MAGI-2 Persistent Multi-Rank Ascend API Server")
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[2] / "configs/magi2.json"))
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--output-dir", default="output/api_videos")
    args = parser.parse_args()

    device = parallel.init_distributed()
    resident = os.getenv("MAGI2_RESIDENT_SR") == "1"
    if resident and parallel.world_size() != 8:
        raise RuntimeError("MAGI2_RESIDENT_SR=1 requires eight ranks")
    t0 = time.perf_counter()
    config = load_config(args.config)
    pipeline = Magi2Pipeline(config, device)
    if resident:
        from integrated_sr import IntegratedSR

        pipeline.resident_sr = IntegratedSR(pipeline)
    _init_api_pool(pipeline.model, device)
    parallel.barrier()
    load_sec = time.perf_counter() - t0
    print_rank_0(f"[magi2-api] READY on {parallel.world_size()} NPUs ({os.environ.get('ASCEND_RT_VISIBLE_DEVICES')}) in {load_sec:.1f}s -> http://{args.host}:{args.port}")

    try:
        if not parallel.is_main():
            _worker_loop_non_main(pipeline)
            return

        async def run_server():
            loop = asyncio.get_running_loop()
            dispatcher = MasterDispatcher(pipeline, Path(args.output_dir).resolve(), loop)
            app = _create_app(dispatcher, pipeline, load_sec)
            runner = web.AppRunner(app, access_log=None)
            await runner.setup()
            site = web.TCPSite(runner, args.host, args.port)
            try:
                async with _resident_socket(dispatcher):
                    await site.start()
                    print(f"[magi2-api] HTTP listening on http://{args.host}:{args.port} (endpoints: /health, /v1/models, /v1/videos/generations, /v1/jobs/{{id}}/video)", flush=True)
                    await asyncio.Event().wait()
            except (KeyboardInterrupt, asyncio.CancelledError):
                pass
            finally:
                dispatcher._stop = True
                dispatcher.q.put((None, None))
                await runner.cleanup()

        asyncio.run(run_server())
    finally:
        if resident and hasattr(pipeline.resident_sr, "close"):
            pipeline.resident_sr.close()
        pool = getattr(pipeline.model, "_expert_pool", None)
        if pool:
            pool.close()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
