"""Check RedRoman shard metadata and MAGI-2 rank layout on the meta device."""

import argparse
import json
import os
from pathlib import Path
import re
from unittest.mock import patch

import torch
from safetensors import safe_open

from inference.common.magi2_config import load_config
from magi2_int4.audit import audit
from .loader import layout, manifest, settings
from .streaming import stream_settings


def check_assets(ec):
    """Check the files needed by the default pipeline without requiring the BF16 DiT."""
    directories = {
        "text_encoder": Path(ec.txt_model_path),
        "ear_vae": Path(ec.audio_vae_model_path),
        "turbo_vae": Path(ec.turbo_vae_model_path),
    }
    manifest_path = Path(__file__).resolve().parents[2] / "manifest.json"
    invalid = []
    for item in json.loads(manifest_path.read_text()):
        directory = directories.get(item["folder"])
        if directory is None or item["path"] in {".gitattributes", "LICENSE", "NOTICE", "README.md"}:
            continue
        path = directory / item["path"]
        if not path.is_file() or path.stat().st_size != item["size"]:
            invalid.append(str(path))
    if invalid:
        raise ValueError("Missing or wrong-sized auxiliary model files: " + ", ".join(invalid))


def launch_settings():
    """Check the same rank layout for CPU plans and real torchrun launches."""
    visible = os.getenv("MAGI2_DEVICES") or os.getenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    ids = visible.split(",")
    engine = os.getenv("MAGI2_RR_ENGINE", "cuda_stream").strip().lower()
    allowed = (8,) if engine == "w4a16" else (1, 2, 4, 8)
    if (len(ids) not in allowed or len(set(ids)) != len(ids)
            or any(not re.fullmatch(r"0|[1-9][0-9]*|(?:GPU|MIG)-[a-zA-Z0-9/-]+", i) for i in ids)):
        raise ValueError(f"{engine} requires distinct GPU IDs or UUIDs, supported counts {allowed}")
    ws = len(ids)
    text = os.getenv("MAGI2_TEXT_MODE", "stream" if ws <= 2 else "pp_w8a8")
    if text not in ("stream", "cpu", "pp_w8a8", "pp_bf16"):
        raise ValueError("Unknown MAGI2_TEXT_MODE")
    return ws, engine, text


def check(root, plan=False, hashes=False, *, prepared=None):
    from inference.infra import parallel
    from inference.model.magi2 import GroupedLinear, Magi2Transformer, MultiHeadMoE

    ws, engine, text = launch_settings()
    if engine == "cuda_stream":
        reserve, depth, threads, pin = stream_settings(ws)
    cfg = load_config(str(Path(__file__).resolve().parents[1] / "configs/magi2.json"))
    dtype, dense8 = settings()
    nv = os.getenv("MAGI2_QUANT") == "nvfp4"
    desc = {}
    if engine == "cuda_stream":
        from .reader import native_reader
        native_reader()
    if nv:
        from . import nvfp4
        gu, dn = nvfp4.settings()
        desc = dict(smooth_gu=gu, smooth_dn=dn)
        if not plan:
            if hashes:
                raise ValueError("NVFP4 supports the metadata audit only")
            desc = nvfp4.manifest(root)
            print("audit", prepared if prepared is not None else nvfp4.audit(root))
    elif plan:
        # Include the two FP32 inverse arrays in G64 memory estimates.
        desc = manifest(root) if root and (Path(root) / "magi2_int4.json").is_file() else {"smooth": True}
    else:
        desc = manifest(root)
        print("audit", audit(root, verify_hashes=hashes))
    with (
        patch.object(parallel, "world_size", return_value=ws),
        patch.object(parallel, "rank", return_value=ws - 1),
    ):
        if plan:
            with torch.device("meta"):
                model = Magi2Transformer(cfg.arch_config)
            owners = [(n, m) for n, m in model.named_modules() if isinstance(m, MultiHeadMoE)]
            for _, m in owners:
                m.W_gate_up = m.W_down = None
        else:
            model, owners, files = layout(cfg.arch_config, root, desc)
            targets = model.state_dict()
            for path, names in files.items():
                with safe_open(str(path), framework="pt") as f:
                    for name in names:
                        data = f.get_slice(name)
                        if (data.get_shape() != list(targets[name].shape)
                                or data[:0].dtype != targets[name].dtype):
                            raise ValueError(f"dense metadata: {name}")
            check_assets(cfg.evaluation_config)
    dense = sum(t.nbytes for t in model.state_dict().values())
    savings = sum(
        m.weight.numel() - 2 * m.weight.shape[0]
        for m in model.modules()
        if isinstance(m, GroupedLinear) and m.weight.dtype == torch.bfloat16
    )
    local_heads = cfg.arch_config.moe_config.num_heads // ws
    used = 0
    for name, m in owners:
        if m.head_start != (ws - 1) * local_heads or m.local_heads != local_heads:
            raise ValueError(f"unexpected MAGI-2 EP{ws} layout for {name}")
        e, d, k = m.local_heads * m.num_experts, m.d_expert, m.d_head
        if nv:
            used += m.local_heads * nvfp4.layout_for(m.num_experts, d, k, desc).nbytes
            continue
        used += 3 * e * d * k // 64 * 34
        if desc.get("smooth"):
            used += 4 * e * (k + d)  # inverse scales in FP32
        transforms = desc.get("input_matrices", {}).get(name + ".W_gate_up", {})
        used += sum(2 * k * k for h in range(m.head_start, m.head_start + m.local_heads)
                    if str(h) in transforms)
    selected = dense - (savings if dense8 else 0)
    from cuda_rr.kernels import activation_bits
    label = "NVFP4 W4A4 H32 G16" if nv else f"W4A{activation_bits()}"
    print(f"SP{ws} EP{ws} {len(owners)} MoE layers {label} {dtype} engine={engine} text={text}")
    if nv:
        print(f"GU={desc['smooth_gu']} Down={desc['smooth_dn']} backend={os.getenv('MAGI2_NVFP4_BACKEND', 'auto')} "
              f"source={os.getenv('MAGI2_NVFP4_SOURCE', 'auto')}")
    else:
        print(f"RedRoman G64 smooth={desc['smooth']} inv={'gate_up+down' if desc['smooth'] else 'none'}")
    print(f"dense original={dense / 2**30:.3f} GiB, dense8={(dense - savings) / 2**30:.3f} GiB")
    print(f"per rank local experts={used / 2**30:.3f} GiB ({len(owners)*local_heads} heads), "
          f"static dense={selected / 2**30:.3f} GiB")
    if engine == "cuda_stream":
        print(f"GPU reserve={reserve:g} GiB, host prefetch={depth} slots, "
              f"load threads={threads}, pin={int(pin)}")
    else:
        print(f"All experts resident at load, static weights={(used + selected) / 2**30:.3f} GiB")
    print("Excludes activations, NCCL, workspace, text and VAEs.")
    if not plan:
        print(f"PASS metadata and EP{ws} model layout")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.getenv("MAGI2_NVFP4_DIR" if os.getenv("MAGI2_QUANT")=="nvfp4" else "MAGI2_RR_DIR"))
    parser.add_argument("--plan", action="store_true", help="Estimate weights without a checkpoint")
    parser.add_argument("--hashes", action="store_true", help="Verify SHA256.json if provided with the weights")
    args = parser.parse_args()
    if not args.plan and args.root is None:
        parser.error("Pass --root or set the checkpoint directory with MAGI2_NVFP4_DIR or MAGI2_RR_DIR")
    if args.plan and args.hashes:
        parser.error("--hashes requires a checkpoint, omit --plan")
    check(args.root, args.plan, args.hashes)


if __name__ == "__main__":
    main()
