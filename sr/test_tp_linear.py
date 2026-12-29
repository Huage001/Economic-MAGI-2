"""Compare TP projections against a complete layer on identical inputs.

From MAGI-2 after sourcing env.sh and sr/ltx_env.sh:
  torchrun --standalone --nproc_per_node=8 test_tp_linear.py --device npu --checkpoint auto
From the local workspace:
  torchrun --standalone --nproc_per_node=2 work/test_tp_linear.py --device cpu
"""

import argparse
import json
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist
from torch import nn

HERE = Path(__file__).resolve().parent
for sr in (HERE, HERE / "live30207/sr", HERE / "sr"):
    if (sr / "ltx_tp_linear.py").is_file():
        sys.path.insert(0, str(sr))
    core = sr / "vendor/ltx/packages/ltx-core/src"
    if (core / "ltx_core/__init__.py").is_file():
        sys.path.append(str(core))
if (HERE / "encoder-deps/einops").is_dir():
    sys.path.append(str(HERE / "encoder-deps"))
if not hasattr(torch.compiler, "nested_compile_region"):
    torch.compiler.nested_compile_region = lambda fn: fn

from ltx_int8 import Int8ConvRotLinear
from ltx_tp_linear import column, row


def random_layers(ws, dtype):
    # Include output-gate widths, with and without quantization, bias and rotation.
    for kind, rot, local_n, bias, direction in (
        ("float", 0, 4, True, column),
        ("float", 0, 64, True, row),
        ("int8", 256, 4, True, column),
        ("int8", 256, 8, False, column),
        ("int8", 256, 64, True, column),
        ("int8", 256, 64, True, row),
        ("int8", 0, 64, False, row),
    ):
        n, k = local_n * ws, 256 * ws
        state = {}
        cfg = None
        if kind == "int8":
            cfg = {"format": "int8_tensorwise", "convrot": bool(rot), "convrot_groupsize": rot}
            state["weight"] = torch.randint(-127, 128, (n, k), dtype=torch.int8)
            state["weight_scale"] = torch.rand(n) / 2048
        else:
            state["weight"] = (torch.randn(n, k) / k**0.5).to(dtype)
        if bias:
            state["bias"] = torch.randn(n).to(dtype)
        yield f"{kind}-{rot}-{n}x{k}", state, cfg, direction


def real_layers(checkpoint, dtype):
    from safetensors import safe_open

    if checkpoint == "auto":
        from models import locate
        checkpoint = str(locate("transformer"))
    with safe_open(checkpoint, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for suffix, direction in (
            ("attn1.to_q", column), ("attn1.to_gate_logits", column), ("attn1.to_out.0", row),
            ("ff.net.0.proj", column), ("ff.net.2", row), ("audio_attn1.to_out.0", row),
        ):
            candidates = [key for key in keys if key.endswith("transformer_blocks.0." + suffix + ".weight")]
            if len(candidates) != 1:
                raise ValueError(f"Expected one layer 0 {suffix} weight, got {candidates}")
            prefix = candidates[0][:-len("weight")]
            weight = f.get_tensor(prefix + "weight")
            state = {"weight": weight}
            cfg = None
            if weight.dtype == torch.int8:
                state["weight_scale"] = f.get_tensor(prefix + "weight_scale").float().reshape(-1)
                cfg = json.loads(bytes(f.get_tensor(prefix + "comfy_quant").tolist()))
            else:
                state["weight"] = weight.to(dtype)
            if prefix + "bias" in keys:
                state["bias"] = f.get_tensor(prefix + "bias").to(dtype)
            yield suffix, state, cfg, direction


@torch.inference_mode()
def compare(name, state, cfg, direction, device, dtype, tokens, group):
    ws, rank = dist.get_world_size(group), dist.get_rank(group)
    n, k = state["weight"].shape
    full = nn.Linear(k, n, bias="bias" in state, device="meta", dtype=dtype).requires_grad_(False).eval()
    if cfg is not None:
        full = Int8ConvRotLinear(full, cfg).eval()
    shard = direction(full, group)
    assert set(shard.state_dict()) == set(full.state_dict()) == set(state)
    assert shard.weight.is_meta
    local = {}
    for key, value in state.items():
        if direction is column:
            value = value.chunk(ws, 0)[rank]
        elif key == "weight":
            value = value.chunk(ws, 1)[rank]
        local[key] = value.contiguous().to(device)
    shard.load_state_dict(local, assign=True)
    full.load_state_dict({key: value.to(device) for key, value in state.items()}, assign=True)
    if cfg is not None and device.type == "npu" and os.getenv("LTX_INT8_PREPACK", "1") == "1":
        for layer in (shard, full):
            layer.pack_npu_(use_nz=os.getenv("LTX_INT8_NZ", "1") == "1")
    x = torch.randn(1, tokens, k)
    x[:, 0] = 0
    # Different shards own the largest activations in different rows.
    for r, part in enumerate(x.chunk(ws, -1)):
        part[:, 1 + r::ws] *= 4
    x = x.to(device=device, dtype=dtype)
    expected = full(x)
    if direction is column:
        expected = expected.chunk(ws, -1)[rank]
    else:
        x = x.chunk(ws, -1)[rank]
    actual = shard(x)
    diff = actual.float() - expected.float()
    metrics = torch.stack((
        diff.norm() / expected.float().norm().clamp_min(1e-20),
        diff.abs().amax(),
        diff[:, 0].abs().amax(),
    ))
    dist.all_reduce(metrics, op=dist.ReduceOp.MAX, group=group)
    rel, peak, zero = metrics.cpu().tolist()
    if rank == 0:
        print(f"{name} {direction.__name__} TP{ws} rel_L2={rel:.7g} max_abs={peak:.7g} zero_row={zero:.7g}", flush=True)
    if not rel < (0.02 if device.type == "npu" else 2e-6) or zero != 0:
        raise AssertionError(f"{name} {direction.__name__} parity failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "npu"), default="cpu")
    parser.add_argument("--tokens", type=int, default=35)
    parser.add_argument("--checkpoint", help="Comfy LTX-2.5 INT8 safetensors path, or auto for sr/models.py")
    args = parser.parse_args()
    if args.tokens < 2 or int(os.getenv("WORLD_SIZE", "1")) < 2:
        parser.error("Use torchrun with at least two ranks and two tokens")
    torch.set_num_threads(1)
    if args.device == "npu":
        import torch_npu  # noqa: F401
        index = int(os.environ["LOCAL_RANK"])
        torch.npu.set_device(index)
        device, dtype = torch.device("npu", index), torch.bfloat16
    else:
        device, dtype = torch.device("cpu"), torch.float32
    torch.manual_seed(42)
    dist.init_process_group("hccl" if args.device == "npu" else "gloo")
    try:
        group = dist.group.WORLD
        for layer in random_layers(dist.get_world_size(), dtype):
            compare(*layer, device, dtype, args.tokens, group)
        if args.checkpoint:
            for layer in real_layers(args.checkpoint, dtype):
                compare(*layer, device, dtype, args.tokens, group)
        if dist.get_rank() == 0:
            print("PASS TP linear parity", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
