"""All NCCL ranks persist across jobs. CPU Gloo handles control and mapping traffic."""
import fcntl
import os
from pathlib import Path
import socket
import sys
import tempfile
import time
from datetime import timedelta

import torch
import torch.distributed as dist

from fixed_sr import CONTEXT, TAG, validate
from inference.pipeline.sr_bundle import ltx_schedule, read
from ltx_hot import HotModels
from ltx_sp_cli import prepare_runtime, run_job
from resident import SOCKET, RUNTIME, publish, receive, send
from run_sr import SOURCE, MAPPED, OUTPUT
from uni_sp import ResidentMapper


def reply(client, payload):
    if client is not None:
        try:
            send(client, payload)
        except OSError:
            pass  # The client may disconnect. The worker still finishes the file.
        client.close()


def check_job(job):
    if not job.is_dir() or not (job / SOURCE).is_file():
        raise ValueError("Missing source Wan bundle")
    guard = (job / ".run.lock").open("a")
    try:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (job / OUTPUT).exists() or (job / "result.json").exists():
            raise FileExistsError("Output exists, choose another job")
        if (job / MAPPED).exists():
            raise FileExistsError("Mapped file already exists, use a fresh job directory")
        read(job / SOURCE, "wan")
        validate(CONTEXT)
    except Exception:
        guard.close()
        raise
    return guard


def work(device, ctrl, start):
    rank = dist.get_rank()
    hot = HotModels()
    devices = [int(x) if x.isdecimal() else x for x in os.environ["CUDA_VISIBLE_DEVICES"].split(",")]
    mode = os.environ["LTX_PARALLEL"].lower()
    config = dict(devices=devices, mode=mode, fixed_prompt_sha256=TAG, start=start)
    if not rank:
        publish(status="loading", **config)
    if len(devices) > 1 and os.environ.get("LTX_TP_CHECK") == "1" and mode == "tp":
        from test_tp_linear import real_layers, compare
        torch.manual_seed(42)
        for layer in real_layers("auto", torch.bfloat16):
            compare(*layer, device, torch.bfloat16, 129, dist.group.WORLD)
        del layer
        torch.cuda.empty_cache()
    mapper = ResidentMapper(device, ctrl)
    dist.barrier(group=ctrl)

    def run(job, ltx_noise=None, ltx_steps=None):
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        mapper.run(job, int(os.getenv("UNI_MAX_WAN_TOKENS", "7")))
        t1 = time.perf_counter()
        result = run_job(job, device, CONTEXT, hot, ltx_noise=ltx_noise, ltx_steps=ltx_steps)
        hbm = [None] * len(devices)
        torch.cuda.synchronize(device)
        dist.all_gather_object(hbm, dict(rank=rank, peak_mib=round(torch.cuda.max_memory_allocated(device)/2**20),
                                         **hot.stats()), group=ctrl)
        if rank == 0:
            metrics = dict(job=str(job), map_s=round(t1-t0, 3), wall_s=round(time.perf_counter()-t0, 3),
                           refine_s=result["total_refine_s"], mux_s=result["mux_s"], hbm=hbm)
            metrics.update({k: result[k] for k in ("ltx_noise", "ltx_steps", "ltx_sigmas")})
            print(f"[RESIDENT] {metrics}", flush=True)
            return metrics

    try:
        with tempfile.TemporaryDirectory(dir=RUNTIME) as tmp, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            if len(sys.argv) > 1:
                if not rank:
                    publish(status="warming", **config)
                    (Path(tmp) / SOURCE).symlink_to(Path(sys.argv[1]) / SOURCE)
                warm = [tmp if not rank else None]
                dist.broadcast_object_list(warm, group=ctrl)
                run(Path(warm[0]))
                os.environ.pop("LTX_SAVE_CHECK_LATENT", None)
            if not rank:
                SOCKET.unlink(missing_ok=True)
                listener.bind(str(SOCKET))
                os.chmod(SOCKET, 0o600)
                listener.listen(16)
                listener.settimeout(10)
                config["startup_s"] = round(time.time()-start, 2)
                publish(status="ready", hot=hot.stats(), **config)
                print("[RESIDENT] ready", config, flush=True)
            while True:
                message = [None]
                client = guard = None
                if rank == 0:
                    try:
                        client, _ = listener.accept()
                        client.settimeout(5)
                        req = receive(client)
                        if req["action"] == "stop":
                            message[0] = "stop"
                        elif req["action"] == "post":
                            if req.get("backend", "ltx") != "ltx" or req.get("scale", 2) != 2:
                                raise ValueError("Standalone resident workers support LTX x2 only")
                            noise, steps = req.get("ltx_noise"), req.get("ltx_steps")
                            ltx_schedule(noise, steps)
                            job = Path(req["job"]).resolve()
                            guard = check_job(job)
                            message[0] = (str(job), noise, steps)
                        else:
                            raise ValueError("Unknown request")
                    except Exception as exc:
                        reply(client, dict(ok=False, error=str(exc)))
                        client = None
                # Do not block peers in a collective for the whole idle period.
                dist.broadcast_object_list(message, group=ctrl)
                if message[0] is None:
                    continue
                if message[0] == "stop":
                    if not rank:
                        publish(status="stopping", **config)
                        reply(client, dict(ok=True, stopping=True))
                    break
                try:
                    job, noise, steps = message[0]
                    if not rank:
                        publish(status="running", job=job, hot=hot.stats(), **config)
                    metrics = run(Path(job), noise, steps)
                    if not rank:
                        publish(status="ready", hot=hot.stats(), last=metrics, **config)
                        reply(client, dict(ok=True, **metrics))
                except Exception as exc:
                    reply(client, dict(ok=False, error=str(exc)))
                    raise  # A failed collective requires a clean process group.
                finally:
                    if guard:
                        guard.close()
    finally:
        hot.close()


def main():
    start = time.time()
    idx = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(idx)
    device = torch.device(f"cuda:{idx}")
    dist.init_process_group("nccl", timeout=timedelta(minutes=30))
    try:
        ctrl = dist.new_group(backend="gloo", timeout=timedelta(minutes=30))
        prepare_runtime()
        work(device, ctrl, start)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
