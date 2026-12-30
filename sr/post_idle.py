"""Explicit GPU handoff for the local MAGI API. Never stop a busy service."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

import requests

from run_sr import ROOT, SOURCE, MAPPED, OUTPUT, add_ltx_options, check_ltx_options, ltx_flags, preflight


def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def health(url):
    r = requests.get(url + "/health", timeout=5)
    r.raise_for_status()
    return r.json()


def restore(env, url):
    for _ in range(8):
        rc = subprocess.call(["bash", "opt/serve_magi2.sh", "start"], cwd=ROOT, env=env)
        if not rc:
            break
        time.sleep(4)
    if rc:
        raise RuntimeError("Could not restart MAGI API. Check GPU occupancy and logs/magi2_api.log.")
    for _ in range(150):
        try:
            h = health(url)
            if h["status"] == "ok" and h["devices"] == env["MAGI2_DEVICES"]:
                print(f"Restored MAGI API on {h['devices']}", flush=True)
                return
        except requests.RequestException:
            pass
        time.sleep(3)
    raise RuntimeError("API readiness timed out. Check logs/magi2_api.log.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job", action="append", type=Path, required=True)
    p.add_argument("--workers", choices=(1, 2, 4, 8), type=int)
    add_ltx_options(p)
    args = p.parse_args()
    check_ltx_options(p, args)
    jobs = list(dict.fromkeys(j.resolve() for j in args.job))
    for j in jobs:
        if not (j / SOURCE).is_file() or (j / OUTPUT).exists():
            p.error(f"Need {SOURCE} and no existing {OUTPUT} in {j}")
    from resident import API_SOCKET, SOCKET
    if API_SOCKET.exists() or SOCKET.exists():
        p.error("Use post --job ... for the resident SR service")
    preflight(("map", "refine"), None)

    pid_file = ROOT / "logs/magi2_api.pid"
    pid = int(pid_file.read_text())
    proc = Path(f"/proc/{pid}")
    cmd = (proc / "cmdline").read_bytes().decode().split("\0")
    if (pid < 2 or proc.stat().st_uid != os.getuid() or (proc / "cwd").resolve() != ROOT
            or "torch.distributed.run" not in cmd or "inference.server.api_server" not in cmd):
        p.error("PID does not belong to the local MAGI service")
    config = dict(item.split("=", 1) for item in os.fsdecode((proc / "environ").read_bytes()).split("\0")
                  if item.startswith(("MAGI2_", "NCCL_", "PYTORCH_CUDA_", "CUDA_")) and "=" in item)
    url = f"http://127.0.0.1:{int(config['MAGI2_API_PORT'])}"
    if cmd[cmd.index("--port")+1] != config["MAGI2_API_PORT"]:
        p.error("Unexpected API port")
    root = Path(config["MAGI2_API_OUT"])
    with (root / ".sr_handoff.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        h = health(url)
        workers = args.workers or len(config["MAGI2_DEVICES"].split(","))
        if (workers not in (1, 2, 4, 8) or h.get("world_size") != workers or h.get("queued_jobs") != 0 or h.get("running_jobs") != 0 or h["status"] != "ok"
                or h["devices"] != config["MAGI2_DEVICES"] or int(pid_file.read_text()) != pid):
            p.error("MAGI API is busy or could not be identified. Retry when idle.")
        print("Pausing idle MAGI API", pid, flush=True)
        try:
            os.kill(pid, signal.SIGTERM)
            for _ in range(90):
                if not alive(pid):
                    break
                time.sleep(1)
            else:
                raise RuntimeError("MAGI API did not release the GPUs")
            if int(pid_file.read_text()) != pid:
                raise RuntimeError("API service owner changed during handoff")
            shutil.copy2(ROOT / "logs/magi2_api.log", ROOT / f"logs/magi2_api.{pid}.log")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=config["MAGI2_DEVICES"])
            for job in jobs:
                phase = "refine" if (job / MAPPED).exists() else "post"
                t0 = time.monotonic()
                print(f"Starting {phase} {job}", flush=True)
                subprocess.run(["bash", "sr/run_sr.sh", phase, "--job", str(job), "--workers", str(workers),
                                *ltx_flags(args)],
                               env=env, cwd=ROOT, check=True)
                print(f"Completed {job} in {time.monotonic()-t0:.2f}s", flush=True)
        finally:
            if not alive(pid) and int(pid_file.read_text()) == pid:
                # A defunct torchrun may still pass the service manager's kill -0 check.
                pid_file.replace(ROOT / f"logs/magi2_api.{pid}.pid")
                restore({**os.environ, **config}, url)


if __name__ == "__main__":
    main()
