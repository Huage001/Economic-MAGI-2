"""Inspect a 950 allocation plan or validate weights and runtime before torchrun."""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys

HOME = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOME))
sys.path.insert(0, str(HOME / "opt/inference/pipeline"))
from sr_bundle import geometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--complete", action="store_true")
    mode.add_argument("--plan", action="store_true")
    parser.add_argument("--resolution", default="540p")
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--fps", type=float, choices=(12.5, 25), default=12.5)
    args = parser.parse_args()
    env = os.environ
    ranks = env.get("MAGI2_DEVICES", "0,1,2,3").split(",")
    quant = env.get("MAGI2_QUANT", "mxfp4")
    if args.plan:
        geo = geometry(args.resolution, args.seconds, args.fps)
        tokens = math.prod(geo["wan"][2:])
        print(json.dumps(dict(quant=quant, devices=ranks, world_size=len(ranks),
                              rust=quant == "mxfp4" and env.get("MAGI2_RUST_MXFP4", "1") == "1",
                              text_mode=env.get("MAGI2_TEXT_MODE"),
                              chunk=int(env["MAGI2_RUST_MXFP4_CHUNK"]) if quant == "mxfp4" else None,
                              load_reserve_gib=float(env["MAGI2_RUST_LOAD_RESERVE_GIB"]) if quant == "mxfp4" else float(env["MAGI2_HBM_RESERVE_GIB"]),
                              resolution=geo["size"], fps=args.fps, frames=geo["frames"],
                              video_tokens=tokens, attention=env["MAGI2_ATTN"]), indent=2))
        return
    from fetch import check_env
    check_env()
    for name in ("torch", "torch_npu", "transformers", "safetensors", "aiohttp", "triton"):
        if importlib.util.find_spec(name) is None:
            raise ValueError(f"Missing Python package: {name}")
    if not shutil.which("ffmpeg"):
        raise ValueError("Add ffmpeg to PATH")
    if quant == "mxfp4" and env.get("MAGI2_RUST_MXFP4", "1") == "1":
        for name in ("libmagi2_mxfp4_c.so", "libmagi2_rust_mxfp4.so"):
            if not (HOME / "libexec" / name).is_file():
                raise ValueError("Run bash opt/native/build_950.sh mxfp4")
    if env.get("MAGI2_RESIDENT_SR") == "1":
        sys.path.insert(0, str(HOME / "sr"))
        from models import locate_temporal_upscaler
        from run_sr import preflight
        preflight(("map", "refine"), None)
        temporal = locate_temporal_upscaler()
        if not temporal or not Path(temporal).is_file():
            raise ValueError("Set LTX_TEMPORAL_UPSCALER to the temporal x2 model")
    print(f"A5 runtime inventory OK. NPUs={','.join(ranks)}, resident SR={env.get('MAGI2_RESIDENT_SR', '0')}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"A5 preflight: {exc}") from exc
