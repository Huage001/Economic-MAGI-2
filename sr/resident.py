"""Launch and control a process-local UniLatent + LTX worker pool over a private Unix socket."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from contextlib import ExitStack

from fixed_sr import CONTEXT
from models import ROOT, BASE, locate_temporal_upscaler

RUNTIME = ROOT / "logs" / "ltx_resident"
SOCKET = RUNTIME / "post.sock"
API_SOCKET = RUNTIME / "api.sock"
# A portable client can reuse an already-running service on this host. An
# instance started in this tree takes precedence over the shared installation.
if (os.environ.get("MAGI2_QUANT") not in ("int4", "nvfp4") and os.environ.get("MAGI2_API_PORT", "8088") == "8088"
        and "MAGI2_ASSETS" in os.environ and not API_SOCKET.exists() and not SOCKET.exists()):
    shared = Path(os.environ["MAGI2_ASSETS"]) / "logs" / "ltx_resident" / "api.sock"
    if shared.is_socket():
        API_SOCKET = shared
STATUS = RUNTIME / "state.json"
LOG = RUNTIME / "worker.log"


def publish(**data):
    tmp = STATUS.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(pid=os.getpid(), updated=time.time(), **data), ensure_ascii=False) + "\n")
    tmp.replace(STATUS)


def get_state():
    if STATUS.exists():
        state = json.loads(STATUS.read_text())
        try:
            cmd = Path(f"/proc/{int(state['pid'])}/cmdline").read_bytes()
            if b"resident.py" in cmd or b"resident_worker.py" in cmd:
                return state
        except FileNotFoundError:
            pass
    return {"status": "stopped"}


def send(sock, payload):
    sock.sendall(json.dumps(payload).encode() + b"\n")


def receive(sock):
    with sock.makefile("rb") as stream:
        line = stream.readline(65536)
    if not line or not line.endswith(b"\n"):
        raise RuntimeError(f"Resident connection closed or invalid reply. Check {LOG}")
    return json.loads(line)


def submit(action, job=None, workers=None, *, backend="ltx", scale=2, ltx_noise=None, ltx_steps=None):
    options = {}
    if backend == "wan21":
        if scale not in (2, 4):
            raise ValueError("Wan2.1 requires x2 or x4")
        options.update(backend=backend, scale=scale)
    elif backend != "ltx" or scale != 2:
        raise ValueError("Expected LTX x2 or Wan2.1 x2/x4")
    if ltx_noise is not None or ltx_steps is not None:
        if action != "post" or backend != "ltx":
            raise ValueError("LTX settings require an LTX post request")
        from inference.pipeline.sr_bundle import ltx_schedule
        ltx_schedule(ltx_noise, ltx_steps)
        if ltx_noise is not None:
            options["ltx_noise"] = ltx_noise
        if ltx_steps is not None:
            options["ltx_steps"] = ltx_steps
    if backend != "ltx" and not API_SOCKET.exists():
        raise SystemExit("Wan2.1 requires the integrated service")
    if API_SOCKET.exists():
        if action != "post" or workers not in (None, 1, 2, 4, 8):
            raise SystemExit("Integrated SR accepts post with 1, 2, 4 or 8 workers matching the MAGI service.")
        if workers is not None:
            options["workers"] = workers
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(8)
            client.connect(str(API_SOCKET))
            send(client, dict(action="post", job=str(job), **options))
            client.settimeout(None)
            reply = receive(client)
        if not reply.get("ok"):
            raise SystemExit(reply.get("error", "Integrated SR request failed"))
        print(json.dumps(reply, ensure_ascii=False), flush=True)
        return
    current = get_state()
    if current["status"] not in ("ready", "running"):
        raise SystemExit(f"SR is {current['status']}. See {LOG}")
    if action == "stop" and current["status"] != "ready":
        raise SystemExit("Busy, retry stop after this job")
    if workers is not None and workers != len(current["devices"]):
        raise SystemExit(f"Resident service uses {current['devices']}. Omit --workers or set it to the pool size.")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(8)
        client.connect(str(SOCKET))
        send(client, dict(action=action, job=str(job) if job else None, **options))
        client.settimeout(None)
        reply = receive(client)
    if not reply.get("ok"):
        raise SystemExit(reply.get("error", "Resident request failed"))
    print(json.dumps(reply, ensure_ascii=False), flush=True)


def supervise(devices, warm):
    from run_sr import preflight, reserve_card
    with ExitStack() as stack:
        lock = stack.enter_context((RUNTIME / "service.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        publish(status="starting", devices=devices)
        try:
            preflight(("map", "refine"), CONTEXT)
            if not locate_temporal_upscaler():
                raise RuntimeError("A temporal x2 upscaler is required")
            for card in sorted(devices):
                stack.enter_context(reserve_card(card))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, devices)))
            cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                   f"--nproc_per_node={len(devices)}", str(BASE / "resident_worker.py")]
            if warm:
                cmd.append(str(warm))
            subprocess.run(cmd, cwd=ROOT, check=True, env=env)
        finally:
            SOCKET.unlink(missing_ok=True)
            publish(status="stopped")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["resident-start", "resident-status", "resident-stop", "supervise"])
    p.add_argument("--devices", default=os.getenv("CUDA_VISIBLE_DEVICES", os.getenv("MAGI2_DEVICES", "4,5,6,7")))
    p.add_argument("--warm-job", type=Path, help="Preload using a copy of this Wan bundle")
    args = p.parse_args()
    RUNTIME.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.action == "resident-status":
        if API_SOCKET.exists():
            import urllib.request
            port = int(os.getenv("MAGI2_API_PORT", "8088"))
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
                print(json.dumps(json.load(resp)["resident_sr"], ensure_ascii=False))
        else:
            print(json.dumps(get_state(), ensure_ascii=False))
        return
    if args.action == "resident-stop":
        submit("stop")
        return
    devices = [d.strip() for d in args.devices.split(",")]
    if len(devices) not in (1, 2, 4, 8) or len(set(devices)) != len(devices) or not all(devices):
        p.error("Specify 1, 2, 4 or 8 distinct visible GPUs")
    if args.warm_job:
        args.warm_job = args.warm_job.resolve()
        if not (args.warm_job / "sample_000.wan.safetensors").is_file():
            p.error("Warm-up needs a valid Wan input")
    if args.action == "supervise":
        supervise(devices, args.warm_job)
        return
    if API_SOCKET.exists() or get_state()["status"] != "stopped":
        p.error("Already running or starting, use resident-status")
    cmd = [sys.executable, "-u", __file__, "supervise", *sys.argv[2:]]
    with LOG.open("ab") as out:
        proc = subprocess.Popen(cmd, stdout=out, stderr=out, start_new_session=True, stdin=subprocess.DEVNULL)
    print(f"Starting resident SR pid={proc.pid}, see {LOG}", flush=True)
    time.sleep(1)
    if proc.poll() is not None:
        raise SystemExit(f"Startup failed, check {LOG}")


if __name__ == "__main__":
    main()
