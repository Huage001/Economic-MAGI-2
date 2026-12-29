"""Check RedRoman shard metadata and an EP8 MAGI-2 model on the meta device."""

import argparse
import json
import os
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

import torch
from safetensors import safe_open

from inference.common.magi2_config import load_config
from magi2_int4.audit import audit
from .loader import layout, manifest, settings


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


def check(root, plan=False, hashes=False):
    from inference.infra import parallel
    from inference.model.magi2 import GroupedLinear, Magi2Transformer, MultiHeadMoE

    cfg = load_config(str(Path(__file__).resolve().parents[1] / "configs/magi2.json"))
    dtype, dense8 = settings()
    desc = {}
    if not plan:
        desc = manifest(root)
        print("audit", audit(root, verify_hashes=hashes))
    with (
        patch.object(parallel, "world_size", return_value=8),
        patch.object(parallel, "rank", return_value=7),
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
    used = 0
    for name, m in owners:
        if m.head_start != 14 or m.local_heads != 2:
            raise ValueError(f"unexpected MAGI-2 EP8 layout for {name}")
        e, d, k = m.local_heads * m.num_experts, m.d_expert, m.d_head
        used += 3 * e * d * k // 64 * 34
        if desc.get("smooth"):
            used += 4 * e * (k + d)  # inverse scales in FP32
        transforms = desc.get("input_matrices", {}).get(name + ".W_gate_up", {})
        used += sum(2 * k * k for h in range(m.head_start, m.head_start + m.local_heads)
                    if str(h) in transforms)
    selected = dense - (savings if dense8 else 0)
    print(f"EP8 {len(owners)} MoE layers W4A16 {dtype} resident")
    print(f"dense original={dense / 2**30:.3f} GiB, dense8={(dense - savings) / 2**30:.3f} GiB")
    print(f"per rank resident experts={used / 2**30:.3f} GiB, static weights={(used + selected) / 2**30:.3f} GiB")
    print("Excludes activations, HCCL, workspace, text and VAEs.")
    if not plan:
        print("PASS metadata and EP8 model layout")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.getenv("MAGI2_RR_DIR"))
    parser.add_argument("--plan", action="store_true", help="Estimate weights without a checkpoint")
    parser.add_argument("--hashes", action="store_true", help="Verify SHA256.json if provided with the weights")
    args = parser.parse_args()
    if not args.plan and args.root is None:
        parser.error("Set MAGI2_RR_DIR or pass --root pointing to the RedRoman base directory")
    if args.plan and args.hashes:
        parser.error("--hashes requires a checkpoint, omit --plan")
    # The model imports torch_npu, but no device kernels run during metadata checks.
    with patch.dict(sys.modules, {"torch_npu": sys.modules.get("torch_npu", ModuleType("torch_npu"))}):
        check(args.root, args.plan, args.hashes)


if __name__ == "__main__":
    main()
