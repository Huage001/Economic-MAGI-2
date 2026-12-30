"""Single-job entry point shared by the Ascend and CUDA branches."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import generate
from prepare_quant import supported

ROOT = Path(__file__).resolve().parent
PID = ROOT / "logs/magi2_api.pid"
SERVICE = ["bash", "opt/serve_magi2.sh"]
PROMPT = "A red fox walks through fresh snow among pine trees. Only soft footsteps and gentle forest wind, no music."
ENV = os.environ


def prepare(argv):
    cli = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    cli.add_argument("--devices")
    cli.add_argument("--source", choices=["auto", "local", "download", "quantize"])
    cli.add_argument("--config")
    if any(arg in ("--help", "-h") for arg in argv):
        print("bash example.sh [--devices 0,1,...] [--source auto|local|download|quantize] [--config FILE]")
        print("The example supplies a prompt and enables LTX by default. Override with the client options below.\n")
    opt, rest = cli.parse_known_args(argv)
    if opt.source:
        ENV["MAGI2_QUANT_SOURCE"] = opt.source
    if opt.config:
        ENV["MAGI2_SR_CONFIG"] = opt.config
    cuda = (ROOT / "opt/cuda_rr").is_dir()
    a5 = (ROOT / "opt/a5_env.sh").is_file()
    visible = "CUDA_VISIBLE_DEVICES" if cuda else "ASCEND_RT_VISIBLE_DEVICES"
    devices = opt.devices or ENV.get("MAGI2_DEVICES") or ENV.get(visible, "0,1,2,3" if a5 else "0,1,2,3,4,5,6,7")
    ids = [x.strip() for x in devices.split(",")]
    devices = ",".join(ids)
    if (len(ids) not in (1, 2, 4, 8) or not all(ids) or len(set(ids)) != len(ids)
            or any(not (x.isdecimal() or (cuda and x.startswith(("GPU-", "MIG-")))) for x in ids)):
        cli.error("Select 1, 2, 4 or 8 distinct devices")
    ENV["MAGI2_DEVICES"] = ENV[visible] = devices
    ENV.setdefault("MAGI2_QUANT", "mxfp4" if a5 else "int4")
    args = ["--prompt", PROMPT, *rest]
    if not any(s.split("=", 1)[0] in ("--sr", "--sr-backend", "--no-sr", "--export-latent") for s in rest):
        args.append("--sr")
    payload, expected, dry, controls = generate.arguments(args)
    quant = payload["quant"]
    if quant not in supported():
        cli.error(f"Unsupported precision for this branch: {quant}")
    if quant == "bf16" and opt.source in ("download", "quantize"):
        cli.error("BF16 uses the original weights. Run python prepare_base.py --all and omit --source.")
    if quant == "w8a8" and opt.source == "download":
        cli.error("INT8 is quantized during BF16 loading. Omit --source download.")
    ENV["MAGI2_QUANT"] = quant
    if cuda and quant == "int4":
        ENV.setdefault("MAGI2_RR_ACT_BITS", "4")
    if cuda and quant == "nvfp4":
        ENV.setdefault("MAGI2_NVFP4_BACKEND", "auto")
    backend = expected["sr_backend"]
    # Persistent Wan uses the same workers and LTX preloads as the joint service.
    # Default to standalone Wan so a Wan-only installation remains sufficient.
    default_resident = "1" if backend == "ltx" else "0"
    resident = bool(backend) and (a5 or len(ids) == 8) and ENV.get("MAGI2_RESIDENT_SR", default_resident) == "1"
    if resident and len(ids) == 8 and quant == "int4":
        if cuda:
            ENV.setdefault("MAGI2_RR_RESERVE_GIB", "15.5")
        else:
            ENV.setdefault("MAGI2_RR_CHUNK_MAX", "8192")
    ENV["MAGI2_RESIDENT_SR"] = str(int(resident))
    return payload, expected, controls, dry, resident, len(ids)


def alive(pid):
    if not pid.isdecimal() or int(pid) <= 1:
        return False
    try:
        return (Path("/proc", pid, "stat").read_text().rsplit(")", 1)[1].split()[0] not in ("Z", "X"))
    except (FileNotFoundError, ProcessLookupError):
        return False


def once(payload, expected, controls, resident, count):
    if PID.exists() and alive(PID.read_text().strip()):
        raise RuntimeError("An API already runs here. Use generate.py or a separate checkout.")
    backend, scale = expected["sr_backend"], expected["spatial_factor"]
    with socket.socket() as s:
        s.bind(("127.0.0.1", int(ENV.get("MAGI2_API_PORT", "0"))))
        ENV.update(MAGI2_API_PORT=str(s.getsockname()[1]), MAGI2_API_HOST="127.0.0.1")
    if backend:
        assets = "all" if resident and backend == "wan21" else backend
        check = ["--check"] if ENV.get("MAGI2_SR_SOURCE", "auto") == "local" else []
        subprocess.run([sys.executable, "sr/assets.py", "--backend", assets, *check], check=True)
    subprocess.run([*SERVICE, "start"], check=True)
    pid = PID.read_text().strip()
    try:
        deadline = time.monotonic() + int(ENV.get("MAGI2_START_TIMEOUT", "7200"))
        while True:
            if not alive(pid) or time.monotonic() > deadline:
                raise RuntimeError("Startup failed or timed out. See logs/magi2_api.log")
            try:
                health = generate.request("/health")
            except (OSError, generate.HTTPException):
                time.sleep(2)
                continue
            if health.get("world_size") != count:
                raise RuntimeError("Unexpected number of inference ranks")
            print("Ready", json.dumps({k: health.get(k) for k in ("quant","world_size","layers","sr_backends")}), flush=True)
            break
        result = generate.generate(payload, backend if resident else None, scale, **(controls if resident else {}))
    finally:
        if PID.is_file() and PID.read_text().strip() == pid and alive(pid):
            subprocess.run([*SERVICE, "stop"], check=True)
    if backend and not resident:
        ENV["SR_FORCE_COLD"] = "1"
        result["output_path"], result["post"] = generate.postprocess(
            result["generation"], backend, scale, workers=count, **controls)
    return result


def main():
    os.chdir(ROOT)
    payload, expected, controls, dry, resident, count = prepare(sys.argv[1:])
    plan = dict(request=payload, expected=expected, workers=count, resident_sr=resident)
    if payload["quant"] == "int4" and (ROOT / "opt/cuda_rr").is_dir():
        plan["moe_activation_bits"] = int(ENV["MAGI2_RR_ACT_BITS"])
    if dry:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    (ROOT / "logs").mkdir(exist_ok=True)
    with (ROOT / "logs/example.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = time.monotonic()
        result = once(payload, expected, controls, resident, count)
        result.update(plan=plan, cold_wall_s=round(time.monotonic()-start, 3))
        path = Path(result["output_path"]).parent / "example.json"
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print("Report", path)
        print("Video", result["output_path"])


if __name__ == "__main__":
    main()
