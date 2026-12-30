"""Fetch MAGI-2's pinned auxiliary models or full BF16 source, independently of inference."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "manifest.json"


def inventory(aux):
    assets = Path(os.environ.get("MAGI2_ASSETS") or ROOT).expanduser()
    root = Path(os.environ.get("MAGI2_CKPT_ROOT") or assets / "ckpt").expanduser()
    for item in json.loads(MANIFEST.read_text(encoding="utf-8")):
        folder, name = item["folder"], item["path"]
        if aux and folder == "base":
            continue
        if (folder not in {"base", "vae", "text_encoder", "ear_vae", "turbo_vae"}
                or not name or Path(name).is_absolute() or ".." in Path(name).parts):
            raise ValueError(f"Unexpected file in {MANIFEST}: {folder}/{name}")
        dest = root / folder / name
        if folder == "base" and os.getenv("MAGI2_BF16_DIR"):
            dest = Path(os.environ["MAGI2_BF16_DIR"]).expanduser() / name
        if folder == "vae" and os.getenv("WAN22_VAE"):
            dest = Path(os.environ["WAN22_VAE"]).expanduser()
        yield item, dest


def verify_file(item, path, *, full):
    if not path.is_file() or path.stat().st_size != item["size"]:
        raise ValueError(f"expected {item['size']} bytes")
    if not full:
        return
    # The Hub manifest stores SHA-256 for LFS and a Git blob ID for plain files.
    if item["sha256"]:
        h = hashlib.sha256()
        expected = item["sha256"]
    else:
        h = hashlib.sha1(f"blob {item['size']}\0".encode(), usedforsecurity=False)
        expected = item["git_blob"]
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError(f"manifest digest mismatch ({h.name})")


def mirror_metadata(item, dest):
    """Public non-LFS files on some mirrors don't have the Hub commit header."""
    endpoint = os.getenv("HF_ENDPOINT", "").rstrip("/")
    if not endpoint.startswith("https://") or item["sha256"] or item["size"] > (8 << 20):
        return False
    url = f"{endpoint}/{item['repo']}/resolve/{item['revision']}/{item['path']}"
    # No tokens in this compatibility path. Verify against the pinned local manifest.
    with urlopen(url, timeout=30) as response, tempfile.NamedTemporaryFile(dir=dest.parent) as tmp:
        tmp.write(response.read(item["size"] + 1))
        tmp.flush()
        verify_file(item, Path(tmp.name), full=True)
        os.link(tmp.name, dest)
    return True


def prepare(item, dest, *, check, verify):
    if dest.exists() or dest.is_symlink():
        verify_file(item, dest, full=verify)
        return "existing"
    if check:
        raise FileNotFoundError("missing")
    from huggingface_hub import hf_hub_download

    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = dest.parent / ".magi2-download" / item["revision"]
    if stage.parent.is_symlink() or stage.is_symlink():
        raise ValueError("unexpected symlink in download staging directory")
    try:
        output = Path(hf_hub_download(repo_id=item["repo"], revision=item["revision"],
                                      filename=item["path"], local_dir=stage))
    except Exception as exc:
        if mirror_metadata(item, dest):
            return "downloaded"
        status = getattr(getattr(exc, "response", None), "status_code", None)
        # Do not print signed redirects or request headers.
        raise RuntimeError(f"{item['repo']} {type(exc).__name__} (HTTP {status}). "
                           "Check HF_TOKEN, access, connectivity and free disk space") from None
    if output.is_symlink() or not output.resolve().is_relative_to(stage.resolve()):
        raise ValueError("unexpected Hub download output")
    verify_file(item, output, full=True)
    # Same-filesystem publication cannot overwrite a user's file or duplicate a 25 GiB shard.
    os.link(output, dest)
    output.unlink()
    return "downloaded"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--aux", action="store_true", help="Qwen and VAEs for a prequantized model")
    source.add_argument("--all", action="store_true", help="Include BF16 source for INT8 or 4-bit conversion")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check only local files without network access")
    mode.add_argument("--list", action="store_true", help="List destinations and total bytes offline")
    parser.add_argument("--verify", action="store_true", help="Also hash existing files (reads all bytes)")
    parser.add_argument("--workers", type=int, default=os.getenv("MAGI2_DOWNLOAD_WORKERS", "8"))
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    files = list(inventory(args.aux))
    total = sum(row["size"] for row, _ in files)
    print(f"MAGI-2: {len(files)} files, {total / 2**30:.2f} GiB total", flush=True)
    if args.list:
        for row, dest in files:
            print(f"{row['repo']}@{row['revision']}/{row['path']} -> {dest}")
        return 0
    if not args.check:
        os.environ["HF_HUB_OFFLINE"] = "0"

    def run(entry):
        item, dest = entry
        try:
            action = prepare(item, dest, check=args.check, verify=args.verify)
        except Exception as exc:
            print(f"ERROR {dest}: {exc}", file=sys.stderr, flush=True)
            return False
        if action == "downloaded":
            print(f"Verified and installed {dest}", flush=True)
        return True

    with ThreadPoolExecutor(max_workers=min(len(files), args.workers)) as pool:
        ready = sum(pool.map(run, files))
    print(f"MAGI-2: {ready}/{len(files)} files ready")
    return 0 if ready == len(files) else 1


if __name__ == "__main__":
    raise SystemExit(main())
