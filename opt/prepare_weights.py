"""Prepare MXFP4 once, before torchrun starts the inference group."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import check_assets
from inference.infra.mxfp4_manifest import MANIFEST, SMOOTH_GU
from prepare_quant import prepare as prepare_quant


def convert(dest):
    env = os.environ
    source = Path(env["MAGI2_BF16_DIR"])
    smooth = env["MAGI2_MXFP4_SMOOTH"]
    if smooth not in SMOOTH_GU:
        raise ValueError(f"Expected MAGI2_MXFP4_SMOOTH in {SMOOTH_GU}")
    if dest.exists() and any(dest.iterdir()) and not (dest / ".mxfp4-conversion.json").is_file():
        raise ValueError(f"Choose an empty directory for conversion. Existing files in {dest}")
    check_assets(Path(env["MAGI2_CKPT_ROOT"]), source)
    workers = len(env["MAGI2_DEVICES"].split(","))
    launch = [sys.executable, "-m", "torch.distributed.run", "--standalone",
              f"--nproc_per_node={workers}", "--module"]
    args = ["--source", str(source)]
    if smooth != "none":
        calib = Path(env["MAGI2_MXFP4_CALIB"])
        if not calib.is_file():
            print(f"[A5] Collecting W8A8 activation statistics in {calib}", flush=True)
            subprocess.run([*launch, "quant.collect_calib_amax", *args, "--output", str(calib)], check=True)
        args.extend(["--calib", str(calib)])
    print(f"[A5] Converting BF16 to MXFP4-H32 ({smooth}) in {dest}", flush=True)
    subprocess.run([*launch, "quant.quantize_mxfp4", *args, "--dest", str(dest), "--smooth-gu", smooth], check=True)


@contextmanager
def exclusive(dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.with_name(f".{dest.name}.prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def prepare():
    env = os.environ
    if env["MAGI2_QUANT"] in ("int8", "w8a8", "bf16"):
        return  # Both BF16 and dynamic INT8 read the original checkpoint.
    if env["MAGI2_QUANT"] != "mxfp4":
        raise ValueError("Expected bf16, mxfp4 or int8 (w8a8)")
    dest = Path(env["MAGI2_MXFP4_DIR"]).resolve()
    mode = env.get("MAGI2_QUANT_SOURCE") or env.get("MAGI2_MXFP4_SOURCE") or "auto"
    if mode not in ("auto", "local", "download", "quantize"):
        raise ValueError("MAGI2_MXFP4_SOURCE must be auto, local, download or quantize")
    if (dest / MANIFEST).is_file() or mode == "local":
        return  # Read-only installations work too. Preflight will check every shard.
    if mode == "download" or (mode == "auto" and not (dest / ".mxfp4-conversion.json").exists()):
        # Resolve HF subdirectories, pin one commit and audit the same shards
        # as the main launcher. Don't nest the download and converter locks.
        return prepare_quant("mxfp4", source="download")
    with exclusive(dest):
        if not (dest / MANIFEST).is_file():
            convert(dest)


if __name__ == "__main__":
    try:
        prepare()
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"A5 weight preparation failed: {exc}") from exc
