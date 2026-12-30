"""Prepare only the files used by Wan grid / LTX, outside the inference process."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from urllib.parse import quote, unquote, urlsplit
from urllib.request import urlopen

if __package__:
    from .vendor.flash.paths import FLASH_PAIR, LEGACY_PAIR, flash_pair
else:
    from vendor.flash.paths import FLASH_PAIR, LEGACY_PAIR, flash_pair

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
TEMPORAL = "ltx-2.5-latent-temporal-upscaler-x2-bf16-1.0.safetensors"
LEGACY_TEMPORAL = "ltx-2.3-temporal-upscaler-x2-1.0.safetensors"
CONTEXT = "bf81da719e4f3a043d3a3a3a.safetensors"
FLASH_SIZES = {
    "TCDecoder.ckpt": 189018333,
    "diffusion_pytorch_model_streaming_dmd.safetensors": 5676070392,
    "posi_prompt.pth": 4195504,
}


@dataclass(frozen=True)
class Asset:
    key: str
    dest: Path
    size: int | None
    sha256: str
    source: str = ""


def path(env, default):
    return Path(os.getenv(env) or default).expanduser()


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8"))


def manifest_file(item, dest):
    url = f"https://huggingface.co/{item['repo']}/resolve/{item['revision']}/{item['path']}"
    return Asset(Path(item["path"]).name, dest, item["size"], item["sha256"], url)


def upsampler(dest):
    bundle = read_json(BASE / "upsamplers.json")
    info = bundle["files"][dest.name]
    return manifest_file(dict(repo=bundle["repo"], revision=bundle["revision"], **info), dest)


def uni_path(root, rel, overrides=()):
    """Prefer a local safetensors file, then a compatible legacy checkpoint."""
    old = root / rel
    if old.suffix != ".pt":
        return old
    current = root / old.with_suffix(".safetensors").name
    for candidate in (current, root / "Upsampler_LTX25" / current.name, old.with_suffix(".safetensors"),
                      old, old.with_suffix(".pth"), root / old.name, root / old.with_suffix(".pth").name):
        if candidate.is_file():
            return candidate
    return old if old.name in overrides else current


def uni_inventory(root, need_ltx, overrides=()):
    for item in read_json(BASE / "manifest.json"):
        if not need_ltx and "ltx" in item["path"]:
            continue
        dest = uni_path(root, item["path"], overrides)
        yield upsampler(dest) if dest.suffix == ".safetensors" else manifest_file(item, dest)


def inventory(backend, *, gemma=False, overrides=()):
    """Keep destinations aligned with env.sh, models.py and flash_backend.py."""
    assets = path("MAGI2_ASSETS", ROOT)
    ckpt = path("MAGI2_CKPT_ROOT", assets / "ckpt")
    sr = path("MAGI2_SR_CKPT_ROOT", assets / "sr/ckpt")
    uni = path("UNI_ROOT", sr / "UniLatent")
    ltx = path("LTX_ROOT", sr / "LTX-2.5")
    flash = path("WAN21_FLASH_WEIGHTS", sr / "FlashVSR/weights")
    # Older integrated-only workers load the LTX endpoint even for Wan.
    need_ltx = backend != "wan21" or not (BASE / "wan21_cli.py").is_file()
    yield from uni_inventory(uni, need_ltx, overrides)
    wan22 = next(x for x in read_json(ROOT / "manifest.json") if x["path"] == "Wan2.2_VAE.pth")
    yield manifest_file(wan22, path("WAN22_VAE", ckpt / "vae/Wan2.2_VAE.pth"))
    yield Asset("Wan2.1_VAE.pth", path("WAN21_VAE", sr / "vae/Wan2.1_VAE.pth"), 507609880,
                "38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981")
    if need_ltx:
        for name, item in read_json(BASE / "ltx_manifest.json").items():
            if name != "text_encoder" or gemma:
                yield manifest_file(item, path("LTX_" + name.upper(), ltx / item["path"]))
        folder = ltx / "latent_upscale_models"
        # The two temporal files have the same upstream SHA-256.
        temporal = folder / TEMPORAL
        if not temporal.is_file() and (folder / LEGACY_TEMPORAL).is_file():
            temporal = folder / LEGACY_TEMPORAL
        yield Asset(TEMPORAL, path("LTX_TEMPORAL_UPSCALER", temporal), 261944000,
                    "2bc3300f2b3c3c1834d72164fbf13a3b9fd73e5a741e8a2c3f4035f89a75c3fe")
        if not gemma:
            fixed = BASE / "context_cache" / CONTEXT
            yield Asset(CONTEXT, path("LTX_FIXED_CONTEXT", fixed), 12583408,
                        "0c8da49613879cf96b284aa3ce78b3f9c7220a2c09b18b71f4fddcea8e5563ad",
                        str(fixed) if fixed.exists() else "")
    if backend != "ltx":
        pair = dict(zip(LEGACY_PAIR, flash_pair(flash, overrides)))
        for line in (BASE / "vendor/flash/weights.sha256").read_text().splitlines():
            sha256, rel = line.split()
            key = Path(rel).name
            dest = pair.get(key, flash / key)
            if dest.name in FLASH_PAIR:
                yield upsampler(dest)
            else:
                yield Asset(key, dest, FLASH_SIZES.get(key), sha256)


def override_file(config):
    """Sources are keyed by canonical basename, independent of destination overrides."""
    data = read_json(config)
    known = {item.key for item in inventory("all")}
    known.update(read_json(BASE / "upsamplers.json")["files"])
    known.update(Path(item["path"]).name for item in read_json(BASE / "manifest.json"))
    known.update(LEGACY_PAIR)
    known.add(Path(read_json(BASE / "ltx_manifest.json")["text_encoder"]["path"]).name)
    if not isinstance(data, dict) or any(not isinstance(value, str) for value in data.values()):
        raise ValueError("Expected a JSON object mapping filenames to source strings")
    # A few local mirrors named the same legacy .pt bytes with a .pth suffix.
    for alias in list(data):
        if alias.endswith(".pth") and alias[:-1] in known:
            if alias[:-1] in data:
                raise ValueError(f"Duplicate SR keys: {alias} and {alias[:-1]}")
            data[alias[:-1]] = data.pop(alias)
    if unknown := set(data) - known:
        raise ValueError(f"Unknown SR asset keys in {config}: {sorted(unknown)}")
    for key, source in data.items():
        if source.startswith(("./", "../")):
            data[key] = str((config.parent / source).resolve())
    return data


def parse_source(source, key):
    """Paths use /, ~/ or ./ prefixes. A Hub repo alone uses the canonical filename."""
    if source.startswith(("/", "~/", "./", "../")):
        p = Path(source).expanduser()
        return p / key if p.is_dir() else p
    if not source:
        raise ValueError("set a local path or Hugging Face source in --config")
    url = urlsplit(source)
    if url.query or url.fragment or url.username or url.password:
        raise ValueError("use a clean HF URL and authenticate via HF_TOKEN")
    if url.scheme == "https" and url.netloc == "huggingface.co":
        rel = url.path.lstrip("/")
    elif url.scheme == "hf":
        rel = url.netloc + url.path
    elif not url.scheme and not url.netloc:
        rel = source
    else:
        raise ValueError("expected an absolute path, ./path, hf:// or https://huggingface.co/")
    parts = unquote(rel).rstrip("/").split("/")
    if len(parts) < 2 or any(p in ("", ".", "..") or "\\" in p for p in parts):
        raise ValueError("invalid Hugging Face file path")
    org, repo, *files = parts
    repo, _, revision = repo.partition("@")
    if files and files[0] in ("resolve", "blob", "tree"):
        if len(files) < 2:
            raise ValueError("missing Hugging Face revision")
        if files[0] == "tree":
            files.append(key)
        _, revision, *files = files
    return f"{org}/{repo}", revision or "main", "/".join(files) or key


def validate(asset, filename, *, full):
    if not filename.is_file():
        raise ValueError(f"not a regular file: {filename}")
    size = filename.stat().st_size
    if size == 0 or (asset.size is not None and size != asset.size):
        raise ValueError(f"wrong size ({size}, expected {asset.size}) at {filename}")
    if full or asset.size is None:
        h = hashlib.sha256()
        with filename.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != asset.sha256:
            raise ValueError(f"SHA-256 mismatch at {filename}")


def mirrored_profile(asset, repo, revision, name):
    """Some Hub mirrors omit x-repo-commit for small, non-LFS support profiles."""
    endpoint = os.getenv("HF_ENDPOINT", "").rstrip("/")
    if not (endpoint.startswith("https://") and repo == "RedRoman/UniLatent"
            and name == "support_profiles/" + asset.key and name.endswith(".npz")
            and asset.size and 0 < asset.size < 65536):
        return False
    # These profiles are public. Do not attach any Hub credentials to this fallback.
    link = f"{endpoint}/{repo}/resolve/{quote(revision, safe='')}/{quote(name)}"
    with urlopen(link, timeout=20) as response:
        data = response.read(asset.size + 1)
    if len(data) != asset.size or hashlib.sha256(data).hexdigest() != asset.sha256:
        raise ValueError(f"bad support profile from mirror: {asset.key}")
    with tempfile.NamedTemporaryFile(dir=asset.dest.parent) as temp:
        temp.write(data)
        temp.flush()
        os.link(temp.name, asset.dest)
    return True


def fetch(asset, repo, revision, name):
    """Use the Hub's resumable local staging, no extra cache copy or implicit uploads."""
    from huggingface_hub import hf_hub_download

    suffix = hashlib.sha256(f"{repo}@{revision}/{name}".encode()).hexdigest()[:16]
    stage = asset.dest.parent / ".sr-download" / suffix
    try:
        downloaded = Path(hf_hub_download(repo_id=repo, filename=name, revision=revision, local_dir=stage))
    except Exception as exc:
        if mirrored_profile(asset, repo, revision, name):
            return
        # Avoid logging signed redirect URLs or auth headers from transport exceptions.
        status = getattr(getattr(exc, "response", None), "status_code", None)
        raise RuntimeError(f"{repo}@{revision}/{name} failed ({type(exc).__name__}, HTTP {status}), "
                           "check access, HF_TOKEN, network and available space") from None
    validate(asset, downloaded, full=True)
    # A concurrent process cannot replace a verified or user-provided destination.
    os.link(downloaded, asset.dest)
    downloaded.unlink()


def prepare(asset, source, *, check, verify):
    dest = asset.dest
    if dest.exists() or dest.is_symlink():
        validate(asset, dest, full=verify)
        return "OK"
    if check:
        raise ValueError(f"missing {dest}")
    src = parse_source(source, asset.key)
    dest.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    if isinstance(src, Path):
        validate(asset, src, full=True)
        dest.symlink_to(src.resolve(strict=True))
        return "Linked"
    fetch(asset, *src)
    return "Downloaded"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("wan21", "ltx", "all"), default="ltx")
    parser.add_argument("--config", type=Path, default=os.getenv("MAGI2_SR_CONFIG") or None,
                        help="JSON overrides keyed by canonical filename")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Only check the inference destinations, offline")
    mode.add_argument("--list", action="store_true", help="List required filenames and destinations offline")
    parser.add_argument("--verify", action="store_true", help="Rehash existing files as well")
    parser.add_argument("--gemma", action="store_true",
                        help="Prepare Gemma instead of the bundled LTX context for prepare-fixed")
    parser.add_argument("--workers", type=int, default=os.getenv("MAGI2_DOWNLOAD_WORKERS", "8"))
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.gemma and args.backend == "wan21":
        parser.error("--gemma requires ltx or all")
    try:
        sources = override_file(BASE / "assets.json")
        if args.config:
            sources.update(override_file(args.config.expanduser()))
        enabled = {key for key, source in sources.items() if source}
        if enabled.intersection(LEGACY_PAIR) and enabled.intersection(FLASH_PAIR):
            raise ValueError("configure either a legacy or a safetensors projector/decoder pair")
        files = list(inventory(args.backend, gemma=args.gemma, overrides=enabled))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    if args.list:
        for asset in files:
            print(f"{asset.key} -> {asset.dest}")
        print(f"{len(files)} files")
        return 0

    # env.sh keeps inference offline. Only this explicit CLI may download missing files.
    if not args.check:
        os.environ["HF_HUB_OFFLINE"] = "0"

    def ensure(asset):
        try:
            action = prepare(asset, sources.get(asset.key, asset.source), check=args.check, verify=args.verify)
        except Exception as exc:
            print(f"ERROR {asset.key}: {exc}", file=sys.stderr, flush=True)
            return False
        if action != "OK":
            print(f"{action} {asset.key}", flush=True)
        return True

    with ThreadPoolExecutor(max_workers=min(len(files), args.workers)) as pool:
        ready = sum(pool.map(ensure, files))
    print(f"SR {args.backend}: {ready}/{len(files)} files ready")
    return 0 if ready == len(files) else 1


if __name__ == "__main__":
    raise SystemExit(main())
