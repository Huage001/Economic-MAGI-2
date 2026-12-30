"""MAGI-2 at 12.5 or 25 fps -> UniLatent -> LTX-2.5 x2 at 25 fps or Wan2.1 x2/x4 at source fps."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
from contextlib import contextmanager, ExitStack
from time import perf_counter

from fixed_sr import CONTEXT, PROMPT as SR_PROMPT, TAG, validate
from models import BASE, ROOT, LTX, locate, uni_args, ltx_args

SOURCE = "sample_000.wan.safetensors"
MAPPED = "sample_000.ltx.safetensors"
OUTPUT = "sample_000.x2.mp4"
PROMPT = "A red fox walks through fresh snow among pine trees. Only soft footsteps and wind, no music."


def wan_outputs(scale):
    if scale not in (2, 4):
        raise ValueError("Wan2.1 requires x2 or x4")
    return f"sample_000.wan21.x{scale}.mp4", f"result.wan21.x{scale}.json"


def workspace_gib(geo):
    """Estimate TP8 free space from the padded VAE grid and the full DiT token count."""
    t, h, w = geo["upscaled"][-3:]
    # Preserve the 12/19/26 GiB budgets at the three original 10s profiles.
    # Short clips still need the spatial decoder workspace. Long clips scale
    # with tokens beyond the 33 temporal cells of the 12.5 -> 25 fps profile.
    area = h * w * max(1.0, t / 33)
    small, medium, large = 16 * 28, 32 * 56, 46 * 80
    if area <= medium:
        return max(12, math.ceil(12 + 7 * (area - small) / (medium - small)))
    return math.ceil(19 + 7 * (area - medium) / (large - medium))


def add_ltx_options(parser):
    parser.add_argument("--ltx-noise", type=float, help="Initial LTX noise level (0 for upsampling only)")
    parser.add_argument("--ltx-steps", type=int, help="Number of LTX refinement steps (0 for upsampling only)")


def check_ltx_options(parser, args):
    if getattr(args, "backend", "ltx") == "wan21":
        if args.ltx_noise is not None or args.ltx_steps is not None:
            parser.error("--ltx-noise and --ltx-steps require the LTX backend")
        return {}
    from inference.pipeline.sr_bundle import ltx_schedule
    try:
        return ltx_schedule(args.ltx_noise, args.ltx_steps)
    except ValueError as exc:
        parser.error(str(exc))


def ltx_flags(args):
    """Only forward explicit settings so omitted options keep their normal defaults."""
    flags = []
    if args.ltx_noise is not None:
        flags.extend(["--ltx-noise", str(args.ltx_noise)])
    if args.ltx_steps is not None:
        flags.extend(["--ltx-steps", str(args.ltx_steps)])
    return flags


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "task", nargs="?", choices=("plan", "check", "all", "post", "magi", "map", "refine"), default="plan"
    )
    resolutions = {"896x512": "540p", "448x256": "256p", "1280x720": "720p"}
    p.add_argument("--size", default="896x512", help="MAGI source WIDTHxHEIGHT, both multiples of 16")
    p.add_argument("--fps", type=float, choices=(12.5, 25), default=12.5, help="MAGI input rate")
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--prompt", default=PROMPT)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--job", type=Path, default=Path("output/magi-ltx"))
    p.add_argument("--image", type=Path)
    p.add_argument("--context", type=Path, default=CONTEXT, help="Precomputed SoL-H3 conditioning for LTX-2.5")
    p.add_argument(
        "--npu", type=int, choices=range(8), help="Single-worker physical NPU (first visible card, otherwise 7)"
    )
    p.add_argument("--map-cpu", action="store_true", help="Use FP32 CPU for the VAE mapping")
    p.add_argument(
        "--workers",
        type=int,
        default=int(os.getenv("SR_WORKERS", "1")),
        choices=(1, 2, 4, 8),
        help="Number of NPUs for cold Wan grid or LTX mapping and refinement",
    )
    p.add_argument("--backend", choices=("ltx", "wan21"), default="ltx")
    p.add_argument("--scale", choices=(2, 4), type=int, default=2)
    add_ltx_options(p)
    args = p.parse_args()
    if args.workers not in (1, 2, 4, 8):
        p.error("SR_WORKERS must be 1, 2, 4 or 8")
    args.schedule = check_ltx_options(p, args)
    if args.backend == "ltx" and args.scale != 2:
        p.error("LTX supports x2 only")
    if args.backend == "wan21" and args.task not in ("post", "plan"):
        p.error("Use generate.py --sr-backend wan21 or run_sr.sh post --backend wan21")
    args.job = args.job.resolve()
    size = args.size.strip().lower().replace("×", "x")
    args.resolution = resolutions.get(size, size)
    if not args.prompt.strip():
        p.error("A prompt is required")
    return args


def preflight(phases, context):
    failed = []
    if "magi" in phases:
        # Use the same MXFP4 / BF16-to-INT8 inventory as the base launcher.
        if subprocess.run([sys.executable, "fetch.py", "--check"], cwd=ROOT).returncode:
            failed.append("MAGI-2 checkpoint")
    files = []
    if "map" in phases or "wan21" in phases:
        uni = uni_args()
        files.extend(uni[k] for k in ("wan_vae", "anchor_vae"))
        if "map" in phases:
            files.append(uni["ltx_vae"])
        for e in json.loads((BASE / "manifest.json").read_text()):
            if "map" not in phases and "ltx" in e["path"]:
                continue
            f = uni["weights"] / e["path"]
            if not f.is_file() or f.stat().st_size != e["size"]:
                failed.append(str(f))
    if "wan21" in phases:
        from flash_backend import WEIGHTS, available
        if not available():
            failed.append(f"Wan2.1 FlashVSR weights in {WEIGHTS}")
    if "refine" in phases:
        context = validate(context or CONTEXT)
        files.append(context)
        for name, e in LTX.items():
            if context and name == "text_encoder":
                continue
            f = locate(name)
            if not f.is_file():
                failed.append(str(f))
            elif "LTX_" + name.upper() not in os.environ and f.stat().st_size != e["size"]:
                failed.append("unexpected file size " + str(f))
    failed.extend(str(f) for f in files if not f.is_file() and not f.is_dir())
    if failed:
        print("Not ready:", *failed, sep="\n  ", file=sys.stderr)
        raise SystemExit(74)
    print("PASS required files for", ", ".join(phases), flush=True)


@contextmanager
def reserve_card(card):
    locks = []
    try:
        dirs = os.getenv("MAGI2_DEVICE_LOCK_DIRS", "").split(os.pathsep)
        dirs.append(os.getenv("MAGI2_LOCK_DIR"))
        for d in sorted({Path(p).expanduser().resolve() for p in dirs if p}):
            path = d / f"npu{card}.lock"
            if path.is_file():
                handle = path.open("rb")
                locks.append(handle)
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    print(f"NPU {card} is reserved", file=sys.stderr)
                    raise SystemExit(75)
        # The 950 driver reports idle devices on the summary page. Match
        # devices.sh and reject missing status or another physical card's row.
        status = subprocess.run(["npu-smi", "info"], text=True, capture_output=True,
                                env=dict(os.environ, LC_ALL="C"))
        if status.returncode or not re.search(rf"No running processes found in NPU {card}(?:\s|$)", status.stdout):
            print(f"Cannot verify NPU {card} is idle. Check npu-smi info.", file=sys.stderr)
            raise SystemExit(75)
        yield
    finally:
        for f in locks:
            f.close()


@contextmanager
def reserve(card):
    with reserve_card(card):
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(card)
        import torch
        import torch_npu  # noqa: F401

        if torch.npu.device_count() != 1:
            raise RuntimeError("Expected one visible NPU")
        torch.npu.set_device(0)
        yield torch.device("npu:0")


def map_video(job, device):
    import torch
    from inference.pipeline.sr_bundle import read, write
    from uni_route import convert

    tensors, meta, geo = read(job / SOURCE, "wan")
    torch.set_num_threads(int(os.getenv("SR_CPU_THREADS", "8")))
    z = convert(tensors["video"], **uni_args(), device=device,
                max_wan_tokens=int(os.getenv("UNI_MAX_WAN_TOKENS", "7"))).cpu()
    if list(z.shape) != geo["ltx"]:
        raise ValueError("Unexpected temporal or spatial compression")
    write(job / MAPPED, {"video": z, "waveform": tensors["waveform"]}, dict(meta, space="ltx"))
    print("Mapped", geo["wan"], "->", geo["ltx"], job / MAPPED)


def _decoded_view(frames, geo):
    """Trim VAE padding without copying the RGB clip. Report a repeated MAGI tail separately."""
    w, h = geo["output"]
    factor = geo["temporal_factor"]
    tail = int(geo["fps"] == 25)
    if geo["fps"] * factor != 25 or geo["output_fps"] != 25 or factor not in (1, 2):
        raise ValueError("Inconsistent SR frame rate")
    core = geo["output_frames"] - tail
    expected_work = (geo["working_frames"] - 1) * factor + 1
    if core != (geo["frames"] - tail - 1) * factor + 1 or not 0 < core <= expected_work:
        raise ValueError("Inconsistent SR frame count")
    decoded_h, decoded_w = (d * 32 for d in geo["upscaled"][-2:])
    expected_shape = [expected_work, decoded_h, decoded_w, 3]
    if list(frames.shape) != expected_shape or decoded_h < h or decoded_w < w:
        raise RuntimeError(f"Bad decoder size {list(frames.shape)}, expected {expected_shape} for {w}x{h}")
    # Even Wan token counts generate four extra decoder frames. At 25 fps
    # repeat the last *real* frame, never the first frame of that padded tail.
    return frames[:core, :h, :w, :], tail


def mux(job, frames, pcm, geo, *, streaming=False, output_name=OUTPUT):
    """Mux MAGI's original stereo samples and validate both streams before publishing."""
    import imageio_ffmpeg
    from fractions import Fraction
    from inference.pipeline.sr_bundle import RATE

    w, h = geo["output"]
    n, out_fps = geo["output_frames"], Fraction(geo["output_fps"])
    if streaming:
        tail = int(geo["fps"] == 25)
        if n != geo["frames"] or out_fps != geo["fps"]:
            raise ValueError("Wan2.1 must preserve source FPS and frame count")
    else:
        frames, tail = _decoded_view(frames, geo)
    samples = round(geo["frames"] * RATE / geo["fps"])
    if tuple(pcm.shape) != (1, 2, samples):
        raise ValueError(f"Expected stereo PCM with {samples} samples per channel")
    with tempfile.TemporaryDirectory(dir=job) as td:
        audio = Path(td) / "magiaudio.f32le"
        mp4 = Path(td) / "out.mp4"
        pcm[0].T.contiguous().numpy().astype("<f4", copy=False).tofile(audio)
        cmd = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-nostdin",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-framerate",
            str(out_fps),
            "-i",
            "pipe:0",
            "-f",
            "f32le",
            "-ar",
            str(RATE),
            "-ac",
            "2",
            "-i",
            str(audio),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-preset",
            os.getenv("SR_FFMPEG_PRESET", "fast"),
            "-threads",
            os.getenv("SR_FFMPEG_THREADS", "16"),
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-movflags",
            "+faststart",
            str(mp4),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            if streaming:
                count = 0
                for count, frame in enumerate(frames, start=1):
                    if frame.shape != (h, w, 3) or frame.dtype != "uint8":
                        raise ValueError("Invalid FlashVSR frame")
                    proc.stdin.write(frame.tobytes())
                if count != n - tail or count == 0:
                    raise ValueError(f"Expected {n-tail} core frames, got {count}")
                if tail:
                    proc.stdin.write(frame.tobytes())
            else:
                for part in frames.split(4):
                    proc.stdin.write(part.contiguous().numpy().tobytes())
                if tail:
                    proc.stdin.write(frames[-1].contiguous().numpy().tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("FFmpeg failed")
        import shutil
        if shutil.which("ffprobe"):
            probe = json.loads(
                subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(mp4)])
            )
        else:
            import av
            with av.open(str(mp4)) as container:
                streams = []
                for s in container.streams:
                    if s.type == "video":
                        r = s.average_rate or s.base_rate
                        streams.append({"codec_type": "video", "width": s.width, "height": s.height,
                                        "nb_frames": str(s.frames or 0), "avg_frame_rate": f"{r.numerator}/{r.denominator}"})
                    elif s.type == "audio":
                        dur = float(s.duration * s.time_base) if s.duration and s.time_base else (samples / RATE)
                        streams.append({"codec_type": "audio", "sample_rate": str(s.sample_rate),
                                        "channels": s.channels, "duration": str(dur)})
                probe = {"streams": streams}
        v, a = (next(s for s in probe["streams"] if s["codec_type"] == kind) for kind in ("video", "audio"))
        if (int(v["nb_frames"]), v["width"], v["height"], Fraction(v["avg_frame_rate"])) != (
            n,
            w,
            h,
            out_fps,
        ):
            raise RuntimeError(
                f"Final video verification failed: got {(int(v['nb_frames']), v['width'], v['height'], Fraction(v['avg_frame_rate']))}, "
                f"expected {(n, w, h, out_fps)}"
            )
        # AAC packets carry 1024 samples. The 12.5 -> 25 fps lattice naturally
        # ends one 25 fps frame earlier than the unmodified source waveform.
        if a["channels"] != 2 or int(a["sample_rate"]) != RATE or abs(float(a["duration"]) - samples / RATE) > 1024 / RATE:
            raise RuntimeError(f"Final audio verification failed: audio={a['duration']}s vs source={samples/RATE:.3f}s")
        os.link(mp4, job / output_name)
    print(f"PASS mux {job / output_name} {geo['output']} {n} frames, {float(out_fps):g} fps, original stereo audio")


def render(job, device, context, *, ltx_noise=None, ltx_steps=None):
    started = perf_counter()
    import torch
    from inference.pipeline.sr_bundle import ltx_schedule, read
    from ltx_stage import refine, enable_eager_compat

    schedule = ltx_schedule(ltx_noise, ltx_steps)
    enable_eager_compat()
    from ltx_core import devices

    # On Ascend rotary positions and scheduler calculations should use FP32.
    original = devices.supports_float64
    devices.supports_float64 = lambda dev: (
        False if devices.resolve_device(dev).type == "npu" else original(dev)
    )
    from ltx_int8 import make_stage

    # A single cold worker has no HCCL process group to shard the DiT.
    os.environ["LTX_PARALLEL"] = "sp"
    torch.set_num_threads(int(os.getenv("SR_CPU_THREADS", "8")))
    torch.npu.reset_peak_memory_stats(device)
    tensors, meta, geo = read(job / MAPPED, "ltx")
    paths = ltx_args()
    opts = {}
    if context:
        paths["text_encoder_path"] = None
    if "int8-convrot" in paths["transformer_path"]:
        opts.update(stage_factory=make_stage)
    pcm = tensors["waveform"]
    digest = lambda: hashlib.sha256(pcm.numpy().tobytes()).hexdigest()
    before = digest()
    frames = refine(
        tensors["video"],
        pcm,
        SR_PROMPT,
        fps=geo["fps"],
        seed=int(meta["seed"]),
        device=device,
        context_path=context,
        sigmas=schedule["ltx_sigmas"],
        **paths,
        **opts,
    )
    if digest() != before:
        raise RuntimeError("Source audio changed unexpectedly")
    mux_start = perf_counter()
    mux(job, frames, pcm, geo)
    end = perf_counter()
    result = dict(
        **geo,
        **schedule,
        video=OUTPUT, sr_prompt=SR_PROMPT, sr_prompt_sha256=TAG, sr_text_encoded=False,
        seed=int(meta["seed"]),
        pcm_sha256=before,
        audio_noise=0,
        audio_update=False,
        audio_forward=bool(schedule["ltx_steps"]),
        sp_ranks=1,
        tp_ranks=1,
        block_sparse_keep=float(os.getenv("LTX_BLOCK_KEEP", "0.20")) if os.getenv("LTX_BLOCK_SPARSE", "1") != "0" else 1.0,
        spatial_factor=2,
        mux_s=round(end - mux_start, 2),
        total_refine_s=round(end - started, 2),
        max_peak_mib=round(torch.npu.max_memory_allocated(device) / 2**20),
    )
    (job / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def worker_cards(args):
    visible = os.getenv("ASCEND_RT_VISIBLE_DEVICES", os.getenv("MAGI2_DEVICES"))
    if args.workers == 1 and args.npu is not None:
        return [args.npu]
    if visible is None:
        return [7] if args.workers == 1 else list(range(args.workers))
    try:
        cards = [int(i) for i in visible.split(",")][:args.workers]
    except ValueError as exc:
        raise SystemExit("Expected comma-separated physical NPU IDs") from exc
    if len(set(cards)) != args.workers or not set(cards).issubset(range(8)):
        raise SystemExit("Insufficient distinct visible NPUs for the requested worker count")
    return cards


def run_workers(args, phase):
    cards = worker_cards(args)
    env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=",".join(map(str, cards)))
    env.setdefault("HCCL_NPU_SOCKET_PORT_RANGE", "auto")
    env.setdefault("HCCL_HOST_SOCKET_PORT_RANGE", "auto")
    if phase == "refine" and "int8-convrot" in str(locate("transformer")):
        # Match opt/a5_env.sh on 950. The exchange/prefetch path stalled
        # during the first denoising step in a two-rank cold launch.
        env.setdefault("LTX_PARALLEL", "tp")
        env.setdefault("LTX_TP_ROW", "reduce")
        env.setdefault("LTX_TP_NORM", "reduce")
        env.setdefault("LTX_TP_PREFETCH", "0")
        env.setdefault("LTX_INT8_NZ", "0")
    scripts = {"wan21": "wan21_cli.py", "map": "uni_sp.py", "refine": "ltx_sp_cli.py"}
    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        "--standalone", f"--nproc_per_node={args.workers}",
        str(BASE / scripts[phase]), str(args.job),
    ]
    if phase == "refine":
        if args.context:
            cmd.append(str(args.context))
        cmd.extend(ltx_flags(args))
    if phase == "wan21":
        cmd.extend(["--scale", str(args.scale)])
    with ExitStack() as stack:
        for card in sorted(cards):
            stack.enter_context(reserve_card(card))
        rc = subprocess.run(cmd, cwd=ROOT, env=env).returncode
    if rc:
        raise SystemExit(rc)


def main():
    args = arguments()
    task = args.task
    job = args.job
    if task in ("all", "plan", "check", "magi"):
        from inference.pipeline.sr_bundle import geometry

        geo = geometry(args.resolution, args.seconds, fps=args.fps)
        if args.backend == "wan21":
            geo = dict(backend="wan21", size=geo["size"], wan=geo["wan"], scale=args.scale,
                       output=[s * args.scale for s in geo["size"]], output_fps=geo["fps"],
                       output_frames=geo["frames"], fps=geo["fps"], frames=geo["frames"])
        else:
            geo.update(args.schedule)
        print(json.dumps(geo), flush=True)
        if task == "plan":
            return
    phases = ("magi", "map", "refine") if task in ("all", "check") else (task,)
    if task == "post":
        phases = ("map", "refine")
    if task in ("post", "map", "refine"):
        initial = job / (MAPPED if task == "refine" else SOURCE)
        if not initial.is_file():
            raise SystemExit(f"Input missing: {initial}")
    if task == "post" and os.getenv("SR_FORCE_COLD", "0") != "1":
        from resident import API_SOCKET, SOCKET, submit
        if API_SOCKET.exists() or SOCKET.exists():
            if args.context.resolve() != CONTEXT or args.map_cpu:
                raise SystemExit("Resident SR requires its configured fixed context and mapper")
            explicit = any(a == "--workers" or a.startswith("--workers=") for a in sys.argv)
            submit("post", job, args.workers if explicit else None, backend=args.backend, scale=args.scale,
                   ltx_noise=args.ltx_noise, ltx_steps=args.ltx_steps)
            return
    if args.backend == "wan21":
        if args.map_cpu:
            raise SystemExit("The Wan2.1 grid uses an NPU mapper per worker")
        with (job / ".run.lock").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for name in wan_outputs(args.scale):
                if (job / name).exists():
                    raise FileExistsError(job / name)
            preflight(("wan21",), None)
            run_workers(args, "wan21")
        return
    preflight(phases, args.context)
    if task == "check":
        return
    job.mkdir(parents=True, exist_ok=True)
    for phase in phases:
        path = job / {"magi": SOURCE, "map": MAPPED, "refine": OUTPUT}[phase]
        if path.exists():
            raise FileExistsError(f"{path} exists. Choose another --job or run the next stage.")
    if task in ("all", "post"):
        for phase in phases:
            rc = subprocess.run(["bash", str(BASE / "run_sr.sh"), phase, *sys.argv[2:]], cwd=ROOT).returncode
            if rc:
                raise SystemExit(rc)
        return
    with (job / ".run.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if task == "magi":
            cmd = [
                "bash",
                "opt/run_fast.sh",
                "--resolution",
                args.resolution,
                "--fps",
                f"{args.fps:g}",
                "--seconds",
                str(args.seconds),
                "--output",
                str(job),
                "--seed",
                str(args.seed),
                "--prompt",
                args.prompt,
            ]
            if args.image:
                cmd.extend(["--image", str(args.image)])
            rc = subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, MAGI2_SR_EXPORT="1")).returncode
            if rc:
                raise SystemExit(rc)
            if not (job / SOURCE).is_file():
                raise RuntimeError("MAGI-2 did not export a latent")
        elif task == "map" and args.map_cpu:
            map_video(job, "cpu")
        elif args.workers > 1:
            run_workers(args, task)
        else:
            with reserve(worker_cards(args)[0]) as device:
                if task == "map":
                    map_video(job, device)
                else:
                    result = render(job, device, args.context, ltx_noise=args.ltx_noise, ltx_steps=args.ltx_steps)
                    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
