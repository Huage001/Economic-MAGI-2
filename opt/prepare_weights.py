"""Prepare MXFP4 once, before torchrun starts the inference group."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import check_assets, check_mx
from inference.infra.mxfp4_manifest import AUDIO, INDEX, MANIFEST, SMOOTH_GU


def repository(url):
    """Accept an HF model ID or repository link. Never run code from the repo."""
    parsed = urlparse(url)
    if parsed.scheme:
        if parsed.scheme != "https" or parsed.netloc != "huggingface.co" or parsed.query or parsed.fragment:
            raise ValueError("Expected a Hugging Face model repository URL without credentials")
        url = parsed.path.strip("/").removesuffix("/tree/main")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", url) or any(s in (".", "..") for s in url.split("/")):
        raise ValueError("Set MAGI2_MXFP4_URL to a model ID or https://huggingface.co/owner/model")
    return url


def download(url, dest):
    repo = repository(url)
    # Use the hub's own auth and resume support only in this preparation process.
    os.environ["HF_HUB_OFFLINE"] = "0"
    from huggingface_hub import snapshot_download

    revision = os.getenv("MAGI2_MXFP4_REVISION", "main")
    stage = dest.with_name(f".{dest.name}.download")
    if dest.exists() and any(dest.iterdir()):
        raise ValueError(f"Refusing to mix a download with existing files in {dest}")
    stage.mkdir(exist_ok=True)
    origin = stage / ".source"
    if origin.exists() and origin.read_text() != f"{repo}${revision}":
        raise ValueError("Choose another destination for a different repository or revision")
    origin.write_text(f"{repo}${revision}")
    snapshot_download(repo_id=repo, revision=revision, local_dir=stage,
                      allow_patterns=[MANIFEST, INDEX, AUDIO, "dense-*.safetensors", "experts-*.safetensors",
                                      "LICENSE", "NOTICE"],
                      max_workers=int(os.getenv("MAGI2_DOWNLOAD_WORKERS", "16")))
    check_mx(stage)
    stage.rename(dest)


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
    if env["MAGI2_QUANT"] in ("int8", "w8a8"):
        return  # Per-rank W8A8 packing happens in the loader, no intermediate model.
    if env["MAGI2_QUANT"] != "mxfp4":
        raise ValueError("Expected mxfp4 or int8 (w8a8)")
    dest = Path(env["MAGI2_MXFP4_DIR"]).resolve()
    mode = env["MAGI2_MXFP4_SOURCE"]
    if mode not in ("auto", "local", "download", "quantize"):
        raise ValueError("MAGI2_MXFP4_SOURCE must be auto, local, download or quantize")
    if (dest / MANIFEST).is_file() or mode == "local":
        return  # Read-only installations work too. Preflight will check every shard.
    with exclusive(dest):
        if (dest / MANIFEST).is_file():
            return
        url = env.get("MAGI2_MXFP4_URL", "").strip()
        if mode == "download" or (mode == "auto" and url):
            download(url, dest)
        else:
            convert(dest)


if __name__ == "__main__":
    try:
        prepare()
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"A5 weight preparation failed: {exc}") from exc
