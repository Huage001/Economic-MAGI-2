"""Resolve this branch's MAGI-2 weights before starting the inference workers."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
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
# Each precision has its own manifest and incompatible shard format.
HUB_MODEL = "Huage001/Economic-MAGI-2"
HUB_FOLDERS = {"int4": "INT4-G64", "mxfp4": "MXFP4", "nvfp4": "NVFP4"}
DOWNLOADS = {key: f"hf://{HUB_MODEL}/{folder}" for key, folder in HUB_FOLDERS.items()}
SCHEMES = {
    "int4": "magi2-int4.s4-g64-v1",
    "mxfp4": "magi2-mxfp4-h32-g32-v1",
    "nvfp4": "magi2-nvfp4-h32-g16-v1",
}
FORMATS = {
    "int4": ("MAGI2_RR_DIR", "int4-g64", "magi2_int4.json", "conversion.json"),
    "nvfp4": ("MAGI2_NVFP4_DIR", "nvfp4", "nvfp4_manifest.json", ".nvfp4-conversion.json"),
    "mxfp4": ("MAGI2_MXFP4_DIR", "mxfp4", "mxfp4_manifest.json", ".mxfp4-conversion.json"),
}
SOURCES = ("auto", "local", "download", "quantize")


def supported():
    if (OPT / "quant/quantize_mxfp4.py").is_file():
        return ("mxfp4", "w8a8", "int8", "bf16")
    if (OPT / "quant/quantize_magi2_4bit.py").is_file():
        return ("int4", "nvfp4", "w8a8", "int8", "bf16")
    return ("int4", "w8a8", "int8", "bf16")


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


def checkpoint_shards(quant, desc, index):
    """Reject incompatible metadata before scheduling hundreds of GiB of transfers."""
    if desc.get("format") != SCHEMES[quant]:
        raise ValueError(f"Expected a {SCHEMES[quant]} checkpoint")
    if quant == "int4":
        if (desc.get("smooth") is not True or desc.get("mse_fit") is not True
                or desc.get("smooth_alpha") != 0.5 or desc.get("rank") != 0 or desc.get("input_matrices")):
            raise ValueError("Downloaded G64 model must use calibrated, rank-0 MSE weights")
    else:
        block = 32 if quant == "mxfp4" else 16
        modes = {"none", "head025", "head050"}
        if quant == "nvfp4":
            modes.update(("expert025", "expert050"))
        if (desc.get("hadamard") != 32 or desc.get("block_size") != block
                or desc.get("smooth_gu") not in modes
                or desc.get("smooth_dn") not in ({"none"} if quant == "mxfp4" else modes)):
            raise ValueError(f"Incompatible {quant} rotation, group size or smoothing")
    expected = {
        f"block.layers.{layer}.mlp.moe_mlp.{name}": [4096, out_dim, in_dim]
        for layer in range(2, 38)
        for name, out_dim, in_dim in (("W_gate_up", 4096, 512), ("W_down", 512, 2048))
    }
    banks = desc.get("banks")
    dense = index.get("weight_map")
    if not isinstance(banks, dict) or banks.keys() != expected.keys():
        raise ValueError("Expected both expert banks for layers 2 through 37")
    if not isinstance(dense, dict) or len(dense) != 784 or set(dense).intersection(banks):
        raise ValueError("Expected 784 non-expert tensors in the dense index")
    names = set(dense.values())
    for key, shape in expected.items():
        bank = banks[key]
        if bank.get("shape") != shape:
            raise ValueError(f"Incorrect expert bank shape for {key}")
        if quant != "int4" and bank.get("smooth") != desc["smooth_gu" if key.endswith("gate_up") else "smooth_dn"]:
            raise ValueError(f"Inconsistent smoothing for {key}")
        cursor = 0
        for start, end, name in bank["parts"]:
            if (start != cursor or not start < end <= shape[0] or (quant != "int4" and end - start != 256)
                    or name in names):
                raise ValueError(f"Invalid interval or repeated expert shard in {key}")
            cursor = end
            names.add(name)
        if cursor != shape[0]:
            raise ValueError(f"Incomplete expert bank {key}")
    if AUDIO in names or any(not re.fullmatch(r"[\w.-]+\.safetensors", name) for name in names):
        raise ValueError("Expected flat safetensors filenames in checkpoint indexes")
    return names | {AUDIO}


def verify_ledger(root, required, *, full):
    """Check every ledger entry and hash small metadata, or all files on request."""
    ledger = root / "SHA256.json"
    if ledger.is_symlink():
        raise ValueError("Unexpected symlink in SHA256.json")
    if not ledger.exists():
        if full:
            raise FileNotFoundError(ledger)
        return
    data = json.loads(ledger.read_text())
    entries = data.get("files", data)
    if not isinstance(entries, dict) or not required.issubset(entries):
        raise ValueError("Missing checkpoint digests in SHA256.json")
    for name in sorted(required):
        record = entries[name]
        item = root / name
        if isinstance(record, dict):
            if item.stat().st_size != record.get("bytes"):
                raise ValueError(f"Incorrect file size for {name}")
            record = record.get("sha256")
        if not isinstance(record, str) or not re.fullmatch("[0-9a-fA-F]{64}", record):
            raise ValueError(f"Invalid SHA-256 in ledger for {name}")
        if full or name == AUDIO or name.endswith(".json"):
            digest = hashlib.sha256()
            with item.open("rb") as f:
                for block in iter(lambda: f.read(8 << 20), b""):
                    digest.update(block)
            if digest.hexdigest() != record.lower():
                raise ValueError(f"SHA-256 mismatch for {name}")


def download(quant, dest, url, revision):
    """Enable the Hub only during a requested download, including legacy Python callers."""
    previous = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "0"
    try:
        _download(quant, dest, url, revision)
    finally:
        if previous is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = previous


def _download(quant, dest, url, revision):
    repo, folder, revision = repository(url, revision)
    if repo == HUB_MODEL and not folder:
        folder = HUB_FOLDERS.get(quant, "")
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"Select an empty output directory, found {dest}")
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    stage = dest.with_name(f".{dest.name}.quant-download")
    if stage.is_symlink():
        raise ValueError(f"Unexpected symlink at {stage}")
    stage.mkdir(exist_ok=True)
    origin = stage / ".origin.json"
    identity = dict(repo=repo, folder=folder, revision=revision, quant=quant)
    if origin.is_symlink():
        raise ValueError(f"Unexpected symlink at {origin}")
    if origin.exists():
        saved = json.loads(origin.read_text())
        if saved["origin"] != identity:
            raise ValueError(f"Different download already in progress at {stage}")
        commit = saved["commit"]
    else:
        if any(p.name != ".cache" or p.is_symlink() for p in stage.iterdir()):
            raise ValueError(f"Unknown download at {stage}")
        info = HfApi().model_info(repo, revision=revision)
        commit = info.sha
        if not commit:
            raise ValueError(f"Missing revision for {repo}")
        # Reject incomplete uploads before pinning the revision for resume.
        if repo == HUB_MODEL and getattr(info, "siblings", None) is not None:
            listed = {row.rfilename for row in info.siblings}
            for name in (FORMATS[quant][2], INDEX, "SHA256.json", AUDIO):
                if f"{folder}/{name}" not in listed:
                    raise ValueError(f"Missing {folder}/{name} in {repo}@{commit}. "
                                     "Choose a complete revision or use --source quantize with BF16 weights.")
            # The shared catalog was added after the first checkpoint releases.
            # Check it once before pinning. Resumes reuse that commit and skip this step.
            if "config.json" in listed:
                config = hf_hub_download(repo_id=repo, filename="config.json", revision=commit)
                catalog = json.loads(Path(config).read_text())
                expected = {"folder": folder, "manifest": FORMATS[quant][2], "format": SCHEMES[quant]}
                try:
                    entry = catalog["checkpoints"][quant]
                    matches = all(entry[key] == value for key, value in expected.items())
                except (KeyError, TypeError):
                    matches = False
                if not matches:
                    raise ValueError(f"Incompatible {quant} checkpoint in {repo}@{commit}/config.json")
        tmp = origin.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(origin=identity, commit=commit)))
        tmp.replace(origin)
    opts = dict(repo_id=repo, revision=commit, local_dir=str(stage))
    prefix = folder + "/" if folder else ""
    manifest = FORMATS[quant][2]

    def read(name):
        target = Path(hf_hub_download(filename=prefix + name, **opts))
        if target.is_symlink() or not target.resolve().is_relative_to(stage):
            raise ValueError(f"Unexpected Hub metadata path for {name}")
        return json.loads(target.read_text())

    required = checkpoint_shards(quant, read(manifest), read(INDEX))
    names = required | {"SHA256.json", "LICENSE", "NOTICE", "MODIFICATIONS.md"}
    workers = int(os.getenv("MAGI2_DOWNLOAD_WORKERS", "16"))
    if workers < 1:
        raise ValueError("MAGI2_DOWNLOAD_WORKERS must be positive")
    snapshot_download(**opts, allow_patterns=[prefix + name for name in sorted(names)], max_workers=workers)
    path = stage / folder
    if not path.resolve().is_relative_to(stage):
        raise ValueError("Invalid checkpoint path")
    for name in sorted(required | {manifest, INDEX}):
        item = path / name
        if item.is_symlink() or not item.is_file() or not item.stat().st_size:
            raise ValueError(f"Missing or empty file in {repo}@{commit}: {prefix}{name}")
    if repo == HUB_MODEL:
        if not (path / "SHA256.json").is_file():
            raise ValueError(f"Missing SHA256.json in {repo}@{commit}")
        # The public conversions copy this small BF16 sidecar byte for byte.
        row = next(r for r in json.loads((ROOT / "manifest.json").read_text())
                   if r["folder"] == "base" and r["path"] == AUDIO)
        audio = path / AUDIO
        if audio.stat().st_size != row["size"] or hashlib.sha256(audio.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Incorrect audio latent statistics in {repo}@{commit}")
    # The legacy G64 audit already hashes the full model on RR_VERIFY_HASHES=1.
    full = os.getenv("MAGI2_VERIFY_HASHES") == "1" and not (
        quant == "int4" and os.getenv("RR_VERIFY_HASHES") == "1")
    verify_ledger(path, required | {manifest, INDEX}, full=full)
    validate_download(quant, path)
    if folder:
        # The Hub cache stays beside the destination, but retain provenance
        # with the installed checkpoint as well as during a resumable download.
        receipt = path / ".origin.json"
        if receipt.is_symlink():
            raise ValueError(f"Unexpected symlink at {receipt}")
        receipt.write_bytes(origin.read_bytes())
    path.rename(dest)
    if folder:
        origin.unlink(missing_ok=True)
        for parent in path.parents:
            if parent == stage:
                break
            try:
                parent.rmdir()  # Clear only empty intermediate Hub folders.
            except OSError:
                break


def convert(quant, dest, env):
    env["MAGI2_QUANT_SOURCE"] = "quantize"
    root = Path(env["MAGI2_CKPT_ROOT"])
    base = Path(env["MAGI2_BF16_DIR"])
    if not (base / INDEX).is_file():
        raise FileNotFoundError(f"Run python prepare_base.py --all or set MAGI2_BF16_DIR. Missing {base / INDEX}")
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
    if quant == "bf16":
        if source not in (None, "auto", "local") or url or revision:
            raise ValueError("BF16 uses the original weights. Run python prepare_base.py --all to download them.")
        print("BF16 uses the original MAGI-2 checkpoint without quantization.")
        return
    if quant in ("w8a8", "int8"):
        if source == "download" or url:
            raise ValueError("Dynamic INT8 loads and quantizes BF16 directly. No INT8 download is needed")
        print("Dynamic INT8 will be packed per rank by the BF16 loader")
        return
    env = os.environ.copy()
    prefix = f"MAGI2_{quant.upper()}"
    mode = source or env.get("MAGI2_QUANT_SOURCE") or env.get(prefix + "_SOURCE") or "auto"
    # Only nonempty environment overrides replace the built-in Hub locations.
    url = (url or "").strip() or env.get(prefix + "_URL", "").strip() or DOWNLOADS[quant]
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
        if mode == "download" or (mode == "auto" and not (dest / partial).exists()):
            download(quant, dest, url, revision)
        else:
            if (dest.with_name(f".{dest.name}.quant-download") / ".origin.json").exists():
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
