"""Resolve an NVFP4 checkpoint before starting CUDA inference workers."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import urlparse

from safetensors import SafetensorError

from cuda_rr.nvfp4 import MANIFEST, audit, settings
from magi2_int4.convert import AUDIO, INDEX

HOME = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HOME))
from prepare_quant import HUB_MODEL, DOWNLOADS, prepare as prepare_quant, repository as hub_path

FILES = [MANIFEST, AUDIO, INDEX, "dense-*.safetensors", "experts-*.safetensors", "LICENSE", "NOTICE"]


def repository(value):
    url = urlparse(value)
    if url.scheme:
        if url.scheme != "https" or url.netloc != "huggingface.co" or url.query or url.fragment:
            raise ValueError("Use an HF model ID or an HTTPS huggingface.co repository URL")
        value = url.path.strip("/").removesuffix("/tree/main")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", value) or {".",".."} & set(value.split("/")):
        raise ValueError("Set MAGI2_NVFP4_URL to owner/model or https://huggingface.co/owner/model")
    return value


def _download(repo, dest):
    # This helper runs in a dedicated preparation process. Leave offline
    # inference, authentication and the user's cached tokens unchanged.
    os.environ["HF_HUB_OFFLINE"] = "0"
    from huggingface_hub import HfApi, snapshot_download

    revision = os.getenv("MAGI2_NVFP4_REVISION", "main")
    stage = dest.with_name(f".{dest.name}.download")
    if dest.exists() and any(dest.iterdir()):
        raise ValueError(f"Will not mix downloaded weights into {dest}. Choose an empty directory")
    stage.mkdir(exist_ok=True)
    marker = stage / ".origin.json"
    if marker.exists():
        saved = json.loads(marker.read_text())
        if (repo, revision) != (saved["repo"], saved["revision"]):
            raise ValueError("A different download is in progress. Choose another output directory")
        commit = saved["commit"]
    else:
        if any(stage.iterdir()):
            raise ValueError(f"Unrecognized partial download at {stage}")
        commit = HfApi().model_info(repo, revision=revision).sha
        if not commit:
            raise RuntimeError("HF did not return a snapshot commit")
        tmp = marker.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(repo=repo,revision=revision,commit=commit)))
        tmp.replace(marker)
    print(f"[NVFP4] Downloading {repo}@{commit} to {stage}", flush=True)
    snapshot_download(repo_id=repo, revision=commit, local_dir=stage, allow_patterns=FILES,
                      max_workers=int(os.getenv("MAGI2_DOWNLOAD_WORKERS", "16")))
    report = audit(stage)
    stage.rename(dest)
    return report


def _convert(dest):
    root = Path(os.environ["MAGI2_CKPT_ROOT"])
    source = Path(os.getenv("MAGI2_BF16_DIR", root/"base")).expanduser().resolve()
    if source == dest or not (source/INDEX).is_file():
        raise ValueError(f"Set MAGI2_BF16_DIR to an original MAGI-2 base directory distinct from {dest}")
    if dest.exists() and any(dest.iterdir()) and not (dest/".nvfp4-conversion.json").is_file():
        raise ValueError(f"Unexpected files at {dest}. Choose a new destination")
    gu,dn = settings()
    devices = os.environ.get("MAGI2_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES","0,1,2,3,4,5,6,7"))
    world = len(devices.split(","))
    if world not in (1,2,4,8) or not all(devices.split(",")) or len(set(devices.split(","))) != world:
        raise ValueError("Set MAGI2_DEVICES to 1, 2, 4 or 8 distinct GPUs")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices, MAGI2_DEVICES=devices)
    args = ["--source",str(source),"--dest",str(dest),"--smooth-gu",gu,"--smooth-dn",dn,
            "--device","cuda","--chunk-experts",os.getenv("MAGI2_NVFP4_CHUNK_EXPERTS","8")]
    if gu != "none" or dn != "none":
        calib = Path(os.getenv("MAGI2_NVFP4_CALIB", root/"magi2_redroman_calib_amax.safetensors")).expanduser().resolve()
        if calib.is_relative_to(dest):
            raise ValueError("Keep MAGI2_NVFP4_CALIB outside MAGI2_NVFP4_DIR")
        if not calib.is_file():
            print(f"[NVFP4] Collecting multi-step activation maxima at {calib}",flush=True)
            subprocess.run(["bash","opt/quant/calibrate.sh","--source",str(source),"--output",str(calib)],
                           cwd=HOME,env=env,check=True)
        if not calib.is_file():
            raise RuntimeError(f"Calibration did not produce {calib}")
        args.extend(["--calib",str(calib)])
    print(f"[NVFP4] Converting {source} to {dest}, smoothing {gu}/{dn}",flush=True)
    subprocess.run([sys.executable,"-m","torch.distributed.run","--standalone",
                    f"--nproc_per_node={world}","--module","quant.quantize_magi2_4bit",*args],
                   cwd=HOME,env=env,check=True)
    return audit(dest)


def prepare(*, for_inference=False):
    mode = os.getenv("MAGI2_QUANT_SOURCE") or os.getenv("MAGI2_NVFP4_SOURCE") or "auto"
    if mode not in ("auto","local","download","quantize"):
        raise ValueError("MAGI2_NVFP4_SOURCE must be auto, local, download or quantize")
    dest = Path(os.environ["MAGI2_NVFP4_DIR"]).expanduser().resolve()
    url = os.getenv("MAGI2_NVFP4_URL", "").strip() or DOWNLOADS["nvfp4"]
    legacy = dest.with_name(f".{dest.name}.download")
    fetch = mode == "download" or (mode == "auto" and not (dest/".nvfp4-conversion.json").exists())
    if fetch and not (dest/MANIFEST).is_file():
        repo, folder, _ = hub_path(url, os.getenv("MAGI2_NVFP4_REVISION") or None)
        if repo == HUB_MODEL or folder or url.startswith("hf://"):
            if legacy.exists():
                raise ValueError("Incomplete NVFP4 download. Restore the original MAGI2_NVFP4_URL to resume")
            # Resolve and verify the same pinned Hub subdirectory as the main launcher.
            # Keep the download and conversion locks separate, as in the MXFP4 launcher.
            prepare_quant("nvfp4", source="download", url=url)
            if not for_inference:
                return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.with_name(f".{dest.name}.prepare.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (dest/MANIFEST).is_file():
            # Do not silently replace a working deployment or change its recipe.
            try:
                report = audit(dest)
            except (OSError, ValueError, KeyError, RuntimeError, SafetensorError):
                if mode not in ("auto","quantize") or not (dest/".nvfp4-conversion.json").is_file():
                    raise
                report = _convert(dest)
            else:
                print(f"[NVFP4] Reusing {dest}: {report}", flush=True)
        elif mode == "local":
            raise FileNotFoundError(dest/MANIFEST)
        elif fetch:
            # Retain the existing layout for standalone checkpoints at a custom repo root.
            report = _download(repository(url), dest)
        else:
            if legacy.exists() or (dest.with_name(f".{dest.name}.quant-download") / ".origin.json").exists():
                raise ValueError("Incomplete NVFP4 download. Restore MAGI2_NVFP4_URL to resume or choose another destination")
            report = _convert(dest)
        if for_inference:
            # Reuse the 1152-shard metadata audit in the same process and lock.
            from cuda_rr.check import check
            check(dest, prepared=report)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--for-inference", action="store_true", help="Also check placement and auxiliary assets")
    prepare(for_inference=parser.parse_args().for_inference)
