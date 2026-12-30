#!/usr/bin/env python3
"""Generate one video using the local MAGI-2 service and optional SR."""

import argparse
from contextlib import closing
from http.client import HTTPConnection, HTTPException
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
# Import only the standard-library helpers. The pipeline package loads torch.
sys.path.insert(0, str(ROOT / "opt/inference/pipeline"))
try:
    from sr_bundle import LTX_MAX_STEPS, geometry, ltx_schedule, sr_fraction
finally:
    sys.path.pop(0)


def sr_filename(backend, scale):
    return f"sample_000.wan21.x{scale}.mp4" if backend == "wan21" else "sample_000.x2.mp4"


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--prompt", required=True, help="Text describing the video and audio.")
    parser.add_argument("--quant", choices=("bf16", "int8", "w8a8", "int4", "nvfp4"), default=os.getenv("MAGI2_QUANT"),
                        help="Require this model on the running service. Select MAGI2_QUANT at startup.")
    parser.add_argument("--resolution", default="512p",
                        help="256p, 512p (default), 540p, 720p or WIDTHxHEIGHT, multiples of 16.")
    parser.add_argument("--fps", type=float, choices=(12.5, 25), default=12.5, help="Source fps (default 12.5).")
    parser.add_argument("--seconds", type=float, default=10.0, help="Requested duration, 0.5 to 20 seconds (default 10).")
    parser.add_argument("--seed", type=int, default=42, help="Generation seed (default 42).")
    parser.add_argument("--sparse", action=argparse.BooleanOptionalAction, default=None,
                        help="Override the service's automatic sparse attention choice.")
    parser.add_argument("--teacache", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable TeaCache for MAGI-2.")
    parser.add_argument("--sr", action="store_true", default=None,
                        help="Enable SR (off by default). LTX doubles both dimensions and outputs 25 fps.")
    parser.add_argument("--export-latent", action="store_true",
                        help="Save the Wan latent with the base video for later SR without submitting an SR job.")
    sr_mode = parser.add_mutually_exclusive_group()
    sr_mode.add_argument("--no-sr", dest="sr", action="store_false", default=None, help="Disable SR.")
    sr_mode.add_argument("--sr-backend", choices=("ltx", "wan21"),
                        help="Select and enable SR. LTX is the default. Wan2.1 FlashVSR keeps source fps and frames.")
    parser.add_argument("--sr-scale", type=int, choices=(2, 4), default=2,
                        help="Spatial factor for SR (default 2). Only wan21 supports 4.")
    parser.add_argument("--sr-start", default="100%",
                        help="Fraction of 16 base steps before SR, rounded up. 0.75, 75 and 75%% all mean 12 steps. "
                             "Values below the default 100%% require SR or --export-latent.")
    parser.add_argument("--ltx-noise", type=float,
                        help="LTX video noise strength from 0 to 1 (default 0.725). Set 0 for upsampling only.")
    parser.add_argument("--ltx-steps", type=int,
                        help=f"LTX video denoising steps from 0 to {LTX_MAX_STEPS} (default 2). "
                             "Set 0 for upsampling only.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview output offline. RGB8 bytes count raw frames, excluding audio and compression.")
    args = parser.parse_args(argv)
    if args.export_latent and (args.sr is not None or args.sr_backend is not None):
        parser.error("--export-latent cannot be combined with --sr, --no-sr or --sr-backend")
    backend = args.sr_backend or ("ltx" if args.sr else None)
    if args.sr_scale == 4 and backend != "wan21":
        parser.error("--sr-scale 4 requires --sr-backend wan21")
    # Keep explicit controls separate from the resolved defaults. In particular,
    # zero is a meaningful override and must reach the postprocessor by itself.
    controls = {k: v for k, v in (("ltx_noise", args.ltx_noise), ("ltx_steps", args.ltx_steps)) if v is not None}
    if controls and backend != "ltx":
        parser.error("--ltx-noise and --ltx-steps require --sr or --sr-backend ltx")
    try:
        schedule = ltx_schedule(**controls) if backend == "ltx" else {}
    except ValueError as exc:
        parser.error(f"--ltx-noise / --ltx-steps: {exc}")
    try:
        sr_start = sr_fraction(args.sr_start)
    except ValueError as exc:
        parser.error(f"--sr-start: {exc}")
    if sr_start < 1 and not (backend or args.export_latent):
        parser.error("--sr-start below 100% requires --sr, --sr-backend or --export-latent")
    if not args.prompt.strip():
        parser.error("--prompt cannot be blank")
    if not 0.5 <= args.seconds <= 20:
        parser.error("--seconds must be between 0.5 and 20")
    if not -(2**63) <= args.seed < 2**64:
        parser.error("--seed must be in the range [-2^63, 2^64-1]")
    resolution = args.resolution.strip().lower().replace("×", "x")
    try:
        geo = geometry(resolution, args.seconds, args.fps)
    except ValueError as exc:
        parser.error(f"--resolution: {exc}")
    if (backend or args.export_latent) and min(geo["size"]) < 128:
        parser.error("SR requires at least 128 pixels on each input axis")
    if "x" in resolution:
        resolution = "x".join(map(str, geo["size"]))
    payload = dict(prompt=args.prompt.strip(), resolution=resolution, fps=args.fps,
                   seconds=args.seconds, seed=args.seed, teacache=args.teacache, enable_sr=backend is not None or args.export_latent)
    if args.quant is not None:
        payload["quant"] = "w8a8" if args.quant == "int8" else args.quant
    if args.sparse is not None:
        payload["sparse_attention"] = args.sparse
    if sr_start < 1:
        payload["sr_start"] = sr_start
    scale = args.sr_scale if backend else 1
    output = [dimension * scale for dimension in geo["size"]]
    output_frames = geo["output_frames"] if backend == "ltx" else geo["frames"]
    output_fps = geo["output_fps"] if backend == "ltx" else args.fps
    total_pixels = output[0] * output[1] * output_frames
    expected = dict(size=geo["size"], frames=geo["frames"], fps=args.fps, sr_backend=backend,
                    sr_start=sr_start, base_steps=math.ceil(16 * sr_start),
                    output=output, output_name=sr_filename(backend, scale) if backend else "sample_000.mp4",
                    output_frames=output_frames, output_fps=output_fps,
                    output_video_seconds=output_frames / output_fps, audio_seconds=geo["frames"] / args.fps,
                    spatial_factor=scale, temporal_factor=geo["temporal_factor"] if backend == "ltx" else 1,
                    output_total_pixels=total_pixels, output_rgb8_bytes=total_pixels * 3)
    if args.export_latent:
        expected["export_latent"] = True
    expected.update(schedule)
    return payload, expected, args.dry_run, controls


def request(path, payload=None):
    # Connect directly to loopback. Never forward the prompt via a proxy or redirect.
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    with closing(HTTPConnection("127.0.0.1", int(os.getenv("MAGI2_API_PORT", "8088")), timeout=10 if body is None else 3600)) as conn:
        conn.request("GET" if body is None else "POST", path, body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = response.read()
    try:
        result = json.loads(data)
    except (ValueError, UnicodeError):
        raise RuntimeError(f"{path} HTTP {response.status}: {data[:400].decode('utf-8', 'replace')}") from None
    if not isinstance(result, dict):
        raise RuntimeError(f"{path} HTTP {response.status}: expected a JSON object")
    if not 200 <= response.status < 300 or result.get("error"):
        raise RuntimeError(f"{path} HTTP {response.status}: {result.get('error') or response.reason}")
    return result


def postprocess(generation, backend="ltx", scale=2, *, ltx_noise=None, ltx_steps=None, quant=None, workers=8):
    directory = generation.get("job_dir")
    if not isinstance(directory, str) or not directory:
        raise RuntimeError("Missing job_dir for super-resolution")
    job = Path(directory)
    if not job.is_absolute() or job.name != generation["job_id"] or Path(generation["output_path"]).parent != job:
        raise RuntimeError("Inconsistent job_dir, job_id or output_path")
    command = ["bash", "sr/run_sr.sh", "post", "--job", str(job), "--workers", str(workers)]
    if backend == "wan21":
        command.extend(["--backend", backend, "--scale", str(scale)])
    else:
        if ltx_noise is not None:
            command.extend(["--ltx-noise", str(ltx_noise)])
        if ltx_steps is not None:
            command.extend(["--ltx-steps", str(ltx_steps)])
    opts = {"env": dict(os.environ, MAGI2_QUANT=quant)} if quant in ("bf16", "int4", "mxfp4", "nvfp4") else {}
    run = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, text=True, **opts)
    if run.returncode:
        raise RuntimeError(f"SR exited with code {run.returncode} for {job}. {run.stdout[-600:]}")
    output = job / sr_filename(backend, scale)
    if not output.is_file() or not output.stat().st_size:
        raise RuntimeError(f"SR did not produce a video at {output}")
    # The resident worker prints one JSON reply. Other runners may print only logs.
    try:
        report = json.loads(run.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        report = None
    if isinstance(report, dict) and report.get("ok") is False:
        raise RuntimeError(f"SR failed for {job}: {report.get('error', 'unknown error')}")
    return str(output), report


def generate(payload, backend="ltx", scale=2, *, ltx_noise=None, ltx_steps=None):
    health = request("/health")
    version = health.get("chain_version")
    if type(version) is not int or version != 1:
        raise RuntimeError("Expected chain_version=1 at /health. No generation request sent.")
    if health.get("status", "ok") != "ok":
        raise RuntimeError(f"Service unavailable: {health['status']}")
    if "quant" in payload and payload["quant"] != health.get("quant"):
        raise RuntimeError(f"Requested {payload['quant']}, service reports {health.get('quant', 'unknown')}. "
                           "Set MAGI2_QUANT on the server at startup. No generation request sent.")
    workers = health.get("world_size", 8)  # Legacy services only supported eight ranks.
    if payload.get("enable_sr") and backend and (type(workers) is not int or workers not in (1, 2, 4, 8)):
        raise RuntimeError("Unexpected world_size in /health. No generation request sent.")
    if payload.get("enable_sr") and backend == "ltx" and "sr_backends" in health and not health["sr_backends"]:
        raise RuntimeError("Start the service with MAGI2_RESIDENT_SR=1 for SR.")
    if payload.get("sr_start", 1.0) < 1 and health.get("sr_start") is not True:
        raise RuntimeError("Expected sr_start=true at /health. No generation request sent.")
    if ltx_noise is not None or ltx_steps is not None:
        controls = health.get("ltx_controls")
        if not isinstance(controls, dict) or not controls:
            raise RuntimeError("Expected ltx_controls at /health. No generation request sent.")
    if payload["enable_sr"] and backend == "wan21":
        backends = health.get("sr_backends")
        if not isinstance(backends, (list, dict)) or "wan21" not in backends:
            raise RuntimeError("Expected wan21 in /health sr_backends. No generation request sent.")
    start = time.monotonic()
    generation = request("/v1/videos/generations", payload)
    if generation.get("status") != "completed":
        raise RuntimeError(f"Generation did not complete: {generation.get('status')}")
    for key in ("job_id", "output_path"):
        if not isinstance(generation.get(key), str) or not generation[key]:
            raise RuntimeError(f"Missing {key} in completed generation")
    result = dict(status="completed", job_id=generation["job_id"], generation=generation,
                  output_path=generation["output_path"])
    if payload["enable_sr"] and backend:
        result["output_path"], result["post"] = postprocess(
            generation, backend, scale, ltx_noise=ltx_noise, ltx_steps=ltx_steps, quant=health.get("quant"),
            workers=workers)
    result["wall_s"] = round(time.monotonic() - start, 3)
    return result


def main(argv=None):
    payload, expected, dry_run, controls = arguments(argv)
    try:
        if dry_run:
            result = {"request": payload, "expected": expected}
        else:
            result = generate(payload, expected["sr_backend"], expected["spatial_factor"], **controls)
    except (OSError, HTTPException, RuntimeError) as exc:
        print(f"generate.py: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
