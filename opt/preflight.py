"""Offline CPU-only launch checks, including full checkpoint inventories and MP4 muxing."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from inference.common.magi2_config import load_config
from inference.infra.checkpoint import _checkpoint_index
from inference.model.magi2 import Magi2Transformer, GroupedLinear
from inference.model.text_encoder import JointTextEncoder, TRANSFORMERS_VERSION
from inference.pipeline import pipeline
from importlib.metadata import version

OPT = Path(__file__).resolve().parent
HOME = OPT.parent


def inventory(path, model, prefix, complete):
    root = Path(path)
    index = _checkpoint_index(path)
    tensors = {prefix + name: t for name, t in model.state_dict().items()}
    missing = tensors.keys() - index.keys()
    if missing:
        raise RuntimeError(f"Missing {len(missing)} names in {path}, including {sorted(missing)[:4]}")
    shards = defaultdict(list)
    for name in tensors:
        shards[index[name]].append(name)
    count = 0
    for path, names in sorted(shards.items()):
        if not Path(path).is_file() and not complete:
            continue
        with safe_open(path, framework="pt", device="cpu") as f:
            for name in names:
                part = f.get_slice(name)
                expected = tensors[name]
                if tuple(part.get_shape()) != tuple(expected.shape):
                    raise ValueError(f"Shape mismatch in {name} of {path}")
                if not prefix:
                    dtype = {torch.float32: "F32", torch.bfloat16: "BF16"}[expected.dtype]
                    if part.get_dtype() != dtype:
                        raise ValueError(f"Dtype mismatch in {name} of {path}")
        count += 1
    print(
        f"PASS {root.name}: {len(tensors)} expected names in index, {count}/{len(shards)} available shard headers checked"
    )


def check_mux():
    # Temporary numerical test signal, never used as model input or as evidence of generation.
    with tempfile.TemporaryDirectory(dir=HOME / "tmp") as td:
        out = Path(td) / "diagnostic.mp4"
        moving_ramp = (np.arange(896)[None, :] + np.arange(25)[:, None] * 4).astype("uint8")
        frames = np.broadcast_to(moving_ramp[:, None, :, None], (25, 512, 896, 3)).copy()
        audio = np.random.default_rng(9).normal(0, 0.02, (88200, 2)).astype("float32")
        pipeline.save_video(str(out), frames, 12.5, audio)
        res = json.loads(subprocess.check_output([sys.executable, str(HOME / "verify_video.py"), str(out)]))
        print("PASS FFmpeg diagnostic round trip", res["video"], res["frames"], res["audio"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--complete", action="store_true")
    args = parser.parse_args()
    if os.getenv("MAGI2_QUANT") in ("int4", "nvfp4"):
        from cuda_rr.check import check
        from inference.common.magi2_config import ckpt_root

        if os.getenv("MAGI2_QUANT") == "nvfp4":
            check(Path(os.getenv("MAGI2_NVFP4_DIR", Path(ckpt_root()) / "nvfp4")))
            return
        base = Path(ckpt_root())
        parent = Path(os.getenv("MAGI2_ASSETS", HOME)).parent
        choices = (base / "int4-g64", parent / "MAGI-2-INT4-G64-calibrated-20261230/base",
                   parent / "MAGI-2-INT4-G64/base", base / "int4", parent / "MAGI-2-INT4-RedRoman/base")
        root = Path(os.getenv("MAGI2_RR_DIR") or next(
            (p for p in choices if (p / "magi2_int4.json").is_file()), choices[0]))
        check(root)
        return

    from transformers import AutoProcessor, Qwen3_5Config, Qwen3_5Model
    if args.complete:
        subprocess.run([sys.executable, str(HOME / "fetch.py"), "--check"], check=True)
    cfg = load_config(OPT / "configs/magi2.json")
    arch, ec = cfg.arch_config, cfg.evaluation_config
    assert Path(pipeline.__file__).resolve().parents[2] == OPT
    devices = (os.getenv("MAGI2_DEVICES") or os.getenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")).split(",")
    world = len(devices)
    if world not in (1, 2, 4, 8) or len(set(devices)) != world or not all(devices):
        raise ValueError("Expected 1, 2, 4 or 8 distinct GPUs")
    assert arch.num_heads_kv % world == arch.num_heads_q % world == arch.moe_config.num_heads % world == 0
    assert arch.num_layers == 40 and ec.num_inference_steps == 16
    assert pipeline.latent_lengths(2.0, 12.5, ec.vae_stride[0]) == (7, 87)
    assert version("transformers") == TRANSFORMERS_VERSION
    if not torch.version.cuda or not torch.distributed.is_nccl_available():
        raise RuntimeError("Install CUDA PyTorch with NCCL support")
    print("PASS offline stack", torch.__version__, torch.version.cuda, TRANSFORMERS_VERSION)
    with torch.device("meta"):
        model = Magi2Transformer(arch)
    bf16 = os.getenv("MAGI2_QUANT") == "bf16"
    base = os.getenv("MAGI2_BF16_DIR") if bf16 else None
    inventory(str(Path(base).expanduser()) if base else ec.model_path, model, "", args.complete)
    dense = host = 0
    for name, x in model.state_dict().items():
        if name.endswith((".moe_mlp.W_gate_up", ".moe_mlp.W_down")):
            host += x.nbytes if bf16 else x.numel() + 4 * x.shape[0] * x.shape[1]
        elif (
            not bf16 and isinstance(model.get_submodule(name.rpartition(".")[0]), GroupedLinear)
            and x.dtype == torch.bfloat16
        ):
            dense += x.numel() + 2 * x.size(0)
        else:
            dense += x.nbytes
    print(
        f"{'BF16' if bf16 else 'W8A8'} parameter estimate per rank: {dense / 2**30:.2f} GiB device, {host / world / 2**30:.2f} GiB host experts, excludes workspaces and auxiliary models"
    )
    txt = Qwen3_5Config.from_pretrained(ec.txt_model_path, local_files_only=True)
    assert txt.text_config.hidden_size == arch.text_in_channels and txt.text_config.num_hidden_layers == 64
    with torch.device("meta"):
        qwen = Qwen3_5Model(txt)
    inventory(ec.txt_model_path, qwen, "model.", args.complete)
    enc = object.__new__(JointTextEncoder)
    enc.processor = AutoProcessor.from_pretrained(ec.txt_model_path, local_files_only=True)
    batch, n = enc._inputs("A red fox walks through fresh snow.", [])
    assert batch["input_ids"].size(-1) > n
    print("PASS Qwen prompt processor")
    check_mux()
    print(
        "PASS complete input checks" if args.complete else "PASS offline preflight (pending shards excluded)"
    )


if __name__ == "__main__":
    main()
