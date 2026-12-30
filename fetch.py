"""Check BF16 (INT8 startup) or MXFP4 and auxiliary models without downloading files."""
import argparse
import json
import os
from pathlib import Path
import sys
import struct

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME / "opt"))
from inference.infra.mxfp4_manifest import AUDIO, INDEX, read_manifest


def check_safetensors(path):
    """Detect truncated downloads from the header without reading model payloads."""
    with path.open("rb") as file:
        raw = file.read(8)
        if len(raw) != 8:
            raise ValueError(f"Missing header: {path}")
        size, = struct.unpack("<Q", raw)
        if not 2 <= size <= 100_000_000:
            raise ValueError(f"Invalid safetensors header size in {path}")
        data = json.loads(file.read(size))
    data.pop("__metadata__", None)
    if not data or path.stat().st_size != 8 + size + max(v["data_offsets"][1] for v in data.values()):
        raise ValueError(f"Wrong-sized shard: {path}")
    return data


def check_mx(mx):
    manifest = read_manifest(mx)
    dense = json.loads((mx / INDEX).read_text())["weight_map"]
    if not dense or not all(any(k.startswith(f"block.layers.{i}.") for k in dense) for i in range(40)):
        raise ValueError("Expected dense weights for all 40 MAGI-2 layers")
    names = set(dense.values())
    experts = [name for bank in manifest["banks"].values() for _, _, name in bank["parts"]]
    if len(set(experts)) != len(experts):
        raise ValueError("Repeated MXFP4 shard in manifest")
    expected = {file: bank["smooth"] != "none" for bank in manifest["banks"].values()
                for _, _, file in bank["parts"]}
    for name in [*names, *experts]:
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"Invalid shard name {name}")
        path = mx / name
        data = check_safetensors(path)
        if name in expected and (not {"qw", "sw"}.issubset(data) or ("inv" in data) != expected[name]):
            raise ValueError(f"MXFP4 tensors disagree with the smoothing recipe: {path}")
    print(f'MXFP4-H32 {manifest["smooth_gu"]}: 40 layers, {len(names)} dense files, '
          f'{len(experts)} expert shards.')


def check_assets(root, bf16, mx=None):
    missing = []
    for row in json.loads((HOME / "manifest.json").read_text()):
        if row["path"] in {".gitattributes", "LICENSE", "NOTICE", "README.md"}:
            continue
        if row["folder"] == "vae" and os.getenv("MAGI2_RESIDENT_SR") != "1":
            continue
        path = root / row["folder"] / row["path"]
        if row["folder"] == "vae":
            path = Path(os.getenv("WAN22_VAE", path))
        if row["folder"] == "base":
            if mx is not None and row["path"] != AUDIO:
                continue
            path = bf16 / row["path"]
            if mx is not None and (mx / AUDIO).is_file():
                path = mx / AUDIO
        if not path.is_file() or path.stat().st_size != row["size"]:
            missing.append(str(path))
    if missing:
        raise ValueError(f"Missing or wrong-sized checkpoint files ({len(missing)}): {', '.join(missing[:5])}")
    print("Auxiliary files OK." if mx is not None else "BF16 base and auxiliary files OK.")


def check_env():
    root = Path(os.getenv("MAGI2_CKPT_ROOT", HOME / "ckpt"))
    bf16 = Path(os.getenv("MAGI2_BF16_DIR") or root / "base").expanduser()
    quant = os.getenv("MAGI2_QUANT", "mxfp4")
    if quant in ("int8", "w8a8", "bf16"):
        check_assets(root, bf16)
    elif quant == "mxfp4":
        mx = Path(os.getenv("MAGI2_MXFP4_DIR", root / "mxfp4"))
        check_mx(mx)
        check_assets(root, bf16, mx)
    else:
        raise ValueError("Expected MAGI2_QUANT=bf16, mxfp4 or int8 (w8a8)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", required=True)
    parser.parse_args()
    try:
        check_env()
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(str(error)) from error
