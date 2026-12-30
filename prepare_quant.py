"""Resolve this branch's MAGI-2 weights before starting the inference workers."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
OPT = ROOT / "opt"
INDEX = "model.safetensors.index.json"
AUDIO = "audio_latent_stats.safetensors"
# Optional defaults for self-hosted Hugging Face checkpoints. Environment overrides win.
DOWNLOADS = {"int4": "", "nvfp4": "", "mxfp4": ""}
FORMATS = {
    "int4": ("MAGI2_RR_DIR", "int4-g64", "magi2_int4.json", "conversion.json"),
    "nvfp4": ("MAGI2_NVFP4_DIR", "nvfp4", "nvfp4_manifest.json", ".nvfp4-conversion.json"),
    "mxfp4": ("MAGI2_MXFP4_DIR", "mxfp4", "mxfp4_manifest.json", ".mxfp4-conversion.json"),
}
SOURCES = ("auto", "local", "download", "quantize")


def supported():
    if (OPT / "quant/quantize_mxfp4.py").is_file():
        return ("mxfp4", "w8a8", "int8")
    if (OPT / "quant/quantize_magi2_4bit.py").is_file():
        return ("int4", "nvfp4", "w8a8", "int8")
    return ("int4", "w8a8", "int8")


def destination(quant, assets, root, env):
    """Match the existing launchers, including legacy local G64 installations."""
    variable, name, manifest, _ = FORMATS[quant]
    if env.get(variable):
        return Path(env[variable]).expanduser().resolve()
    default = root / name
    if quant == "int4":
        for path in (default, assets.parent / "MAGI-2-INT4-G64-calibrated-20261230/base",
                     assets.parent / "MAGI-2-INT4-G64/base", root / "int4",
                     assets.parent / "MAGI-2-INT4-RedRoman/base"):
            if (path / manifest).is_file():
                return path.resolve()
    return default


def repository(value, revision=None):
    """Parse an HF model ID, hf:// path or an HTTPS tree URL, without credentials."""
    url = urlsplit(value.strip())
    if url.query or url.fragment:
        raise ValueError("Use a model ID or tree path. Supply access tokens via HF_TOKEN")
    if url.scheme == "hf":
        parts = [url.netloc, *url.path.strip("/").split("/")]
    elif url.scheme == "https" and url.netloc == "huggingface.co":
        parts = url.path.strip("/").split("/")
        if len(parts) > 2:
            if len(parts) < 4 or parts[2] != "tree":
                raise ValueError("Expected https://huggingface.co/owner/model/tree/revision/path")
            if revision and revision != parts[3]:
                raise ValueError("Conflicting Hugging Face revisions")
            revision = parts[3]
            del parts[2:4]
    elif not url.scheme and not url.netloc:
        parts = url.path.rstrip("/").split("/")
    else:
        raise ValueError("Use owner/model, hf://owner/model/path or an HTTPS Hugging Face URL")
    if len(parts) < 2 or any(p in (".", "..") or not re.fullmatch(r"[\w.-]+", p) for p in parts):
        raise ValueError("Expected a Hugging Face model ID and optional subdirectory")
    return "/".join(parts[:2]), "/".join(parts[2:]), revision or "main"


def validate_download(quant, path):
    """Audit all downloaded headers before publishing a new model."""
    sys.path.insert(0, str(OPT))
    if quant == "mxfp4":
        from fetch import check_mx
        check_mx(path)
    elif quant == "nvfp4":
        from cuda_rr.nvfp4 import audit
        audit(path)
    else:
        sys.path.insert(0, str(ROOT / "tools/redroman"))
        from download import verify
        verify(path)


def download(quant, dest, url, revision):
    repo, folder, revision = repository(url, revision)
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"Select an empty output directory, found {dest}")
    # Only this preparation process accesses the Hub. Inference remains offline.
    os.environ["HF_HUB_OFFLINE"] = "0"
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    stage = dest.with_name(f".{dest.name}.quant-download")
    if stage.is_symlink():
        raise ValueError(f"Unexpected symlink at {stage}")
    stage.mkdir(exist_ok=True)
    origin = stage / ".origin.json"
    identity = dict(repo=repo, folder=folder, revision=revision, quant=quant)
    if origin.exists():
        saved = json.loads(origin.read_text())
        if saved["origin"] != identity:
            raise ValueError(f"Different download already in progress at {stage}")
        commit = saved["commit"]
    else:
        if any(stage.iterdir()):
            raise ValueError(f"Unknown download at {stage}")
        commit = HfApi().model_info(repo, revision=revision).sha
        if not commit:
            raise ValueError(f"Missing revision for {repo}")
        tmp = origin.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(origin=identity, commit=commit)))
        tmp.replace(origin)
    opts = dict(repo_id=repo, revision=commit, local_dir=str(stage))
    prefix = folder + "/" if folder else ""
    manifest = FORMATS[quant][2]
    def read(name):
        return json.loads(Path(hf_hub_download(filename=prefix + name, **opts)).read_text())
    desc = read(manifest)
    formats = {"int4": "magi2-int4.s4-g64-v1", "nvfp4": "magi2-nvfp4-h32-g16-v1",
               "mxfp4": "magi2-mxfp4-h32-g32-v1"}
    if desc.get("format") != formats[quant]:
        raise ValueError(f"Expected a {formats[quant]} checkpoint")
    if quant == "int4" and (desc.get("smooth") is not True or desc.get("mse_fit") is not True
                            or desc.get("smooth_alpha") != 0.5 or desc.get("rank") != 0):
        raise ValueError("Downloaded G64 model must use calibrated, rank-0 MSE weights")
    banks = desc["banks"]
    if len(banks) != 72:
        raise ValueError("Expected two expert banks for each of 36 MoE layers")
    names = set(read(INDEX)["weight_map"].values())
    names.update(part[2] for bank in banks.values() for part in bank["parts"])
    if any(not re.fullmatch(r"[\w.-]+\.safetensors", name) for name in names):
        raise ValueError("Expected flat safetensors filenames in checkpoint indexes")
    names.update((AUDIO, "SHA256.json", "LICENSE", "NOTICE", "MODIFICATIONS.md"))
    workers = int(os.getenv("MAGI2_DOWNLOAD_WORKERS", "16"))
    if workers < 1:
        raise ValueError("MAGI2_DOWNLOAD_WORKERS must be positive")
    snapshot_download(**opts, allow_patterns=[prefix + name for name in sorted(names)], max_workers=workers)
    path = stage / folder
    if not path.resolve().is_relative_to(stage) or not (path / AUDIO).is_file():
        raise ValueError("Expected a self-contained checkpoint with audio latent statistics")
    validate_download(quant, path)
    path.rename(dest)


def convert(quant, dest, env):
    root = Path(env["MAGI2_CKPT_ROOT"])
    base = Path(env["MAGI2_BF16_DIR"])
    if not (base / INDEX).is_file():
        raise FileNotFoundError(f"Set MAGI2_BF16_DIR to the BF16 base directory. Missing {base / INDEX}")
    if dest.is_relative_to(base) or base.is_relative_to(dest):
        raise ValueError("Use separate non-nested BF16 and quantized weight directories")
    if dest.exists() and any(dest.iterdir()) and not (dest / FORMATS[quant][3]).is_file():
        raise ValueError(f"Unrecognized contents at {dest}. Choose another destination")
    if quant == "int4":
        calib = Path(env.get("RR_CALIBRATION") or ROOT / "output/magi2_redroman_calib_amax.safetensors")
        calib = calib.expanduser().resolve()
        if calib.is_relative_to(dest):
            raise ValueError("RR_CALIBRATION must be outside the G64 output directory")
        env["RR_CALIBRATION"] = str(calib)
        if not calib.is_file():
            subprocess.run(["bash", "opt/quant/calibrate.sh", "--source", str(base), "--output", str(calib)],
                           cwd=ROOT, env=env, check=True)
        command = ["bash", "convert_int4.sh", "--calibrated"]
    elif quant == "nvfp4":
        env["MAGI2_NVFP4_SOURCE"] = "quantize"
        command = [sys.executable, "-m", "quant.prepare"]
    else:
        env["MAGI2_MXFP4_SOURCE"] = "quantize"
        env.setdefault("MAGI2_MXFP4_CALIB", str(root / "calib_amax.safetensors"))
        env.setdefault("MAGI2_MXFP4_SMOOTH", "head025")
        command = ["bash", "-ec", 'source devices.sh; check_devices; exec "$1" opt/prepare_weights.py',
                   "prepare-mxfp4", sys.executable]
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def prepare(quant, *, source=None, url=None, revision=None):
    if quant not in supported():
        raise ValueError(f"Unsupported precision {quant}. Choose from {supported()}")
    if quant in ("w8a8", "int8"):
        if source == "download" or url:
            raise ValueError("Dynamic INT8 loads and quantizes BF16 directly. No INT8 download is needed")
        print("Dynamic INT8 will be packed per rank by the BF16 loader")
        return
    env = os.environ.copy()
    prefix = f"MAGI2_{quant.upper()}"
    mode = source or env.get("MAGI2_QUANT_SOURCE") or env.get(prefix + "_SOURCE") or "auto"
    url = (url or env.get(prefix + "_URL") or DOWNLOADS[quant]).strip()
    revision = revision or env.get(prefix + "_REVISION")
    if mode not in SOURCES:
        raise ValueError(f"Expected one of {SOURCES} for {prefix}_SOURCE")
    assets = Path(env.get("MAGI2_ASSETS") or ROOT).expanduser().resolve()
    root = Path(env.get("MAGI2_CKPT_ROOT") or assets / "ckpt").expanduser().resolve()
    dest = destination(quant, assets, root, env)
    variable, _, manifest, partial = FORMATS[quant]
    env.update(MAGI2_QUANT=quant, MAGI2_CKPT_ROOT=str(root), MAGI2_ASSETS=str(assets),
               MAGI2_BF16_DIR=str(Path(env.get("MAGI2_BF16_DIR") or root / "base").expanduser().resolve()),
               PYTHONPATH=os.pathsep.join(filter(None, [str(OPT), env.get("PYTHONPATH")])))
    env[variable] = str(dest)
    if (dest / manifest).is_file():
        # Existing deployments can be read-only. The normal preflight checks their headers.
        print(f"Using {quant} from {dest}")
        return dest
    if mode == "local":
        raise FileNotFoundError(dest / manifest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.with_name(f".{dest.name}.quant.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (dest / manifest).is_file():
            return dest
        if mode == "download" or (mode == "auto" and url and not (dest / partial).exists()):
            if not url:
                raise ValueError(f"Set {prefix}_URL to a Hugging Face model directory")
            download(quant, dest, url, revision)
        else:
            if dest.with_name(f".{dest.name}.quant-download").exists():
                raise ValueError(f"Resume with {prefix}_URL or select another {variable}")
            convert(quant, dest, env)
        if not (dest / manifest).is_file():
            raise FileNotFoundError(dest / manifest)
    print(f"Ready at {dest}")
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quant", choices=supported(), default=os.getenv("MAGI2_QUANT") or supported()[0])
    parser.add_argument("--source", choices=SOURCES, help="prefer installed weights; otherwise auto, local, download or quantize")
    parser.add_argument("--url", help="Hugging Face owner/model or path under a model")
    parser.add_argument("--revision", help="Hugging Face tag, branch or commit")
    try:
        prepare(**vars(parser.parse_args()))
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Weight preparation failed: {exc}") from exc


if __name__ == "__main__":
    main()
