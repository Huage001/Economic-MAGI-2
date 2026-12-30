# Copyright (c) 2026 SandAI. All Rights Reserved.
# Modified for Ascend 950 MXFP4-H32 experts and dense W8A8 projections.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""Load original BF16, dynamic W8A8, or MXFP4-H32 weights on Ascend 950."""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict

import torch
from safetensors import safe_open

from inference.common.magi2_config import ModelConfig
from inference.model.magi2 import GroupedLinear, Magi2Transformer
from inference.infra.mxfp4_manifest import INDEX, read_manifest
from inference.infra import parallel
from inference.utils import print_rank_0


def _checkpoint_index(ckpt_dir: str) -> dict[str, str]:
    path = os.path.join(ckpt_dir, INDEX)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no {INDEX} under {ckpt_dir}")
    with open(path) as f:
        weight_map = json.load(f)["weight_map"]
    if any(os.path.basename(s) != s or not s.endswith(".safetensors") for s in weight_map.values()):
        raise ValueError(f"invalid shard path in {path}")
    return {name: os.path.join(ckpt_dir, shard) for name, shard in weight_map.items()}


@torch.no_grad()
def _load_dense(model: Magi2Transformer, index: dict[str, str], device: torch.device, *, quant: str) -> int:
    dense8 = quant != "bf16" and os.getenv("MAGI2_W8A8_DENSE", "1") == "1"
    if dense8:
        from inference.model.w8a8_dense import prepare_dense
        print_rank_0("[magi2] packing BF16 dense attention/MLP projections to W8A8")
    targets = {
        name: tensor for name, tensor in model.state_dict(keep_vars=True).items()
        if not name.endswith((".moe_mlp.W_gate_up", ".moe_mlp.W_down"))
    }
    missing = sorted(set(targets) - set(index))
    if missing:
        raise KeyError(f"{len(missing)} dense tensors missing, e.g. {missing[:5]}")
    by_file = defaultdict(list)
    for name in targets:
        by_file[index[name]].append(name)
    from concurrent.futures import ThreadPoolExecutor

    def _read_shard(item):
        path, names = item
        out = []
        with safe_open(path, framework="pt", device="cpu") as f:
            for name in names:
                tensor = f.get_tensor(name)
                target = targets[name]
                if tensor.shape != target.shape or tensor.dtype != target.dtype:
                    raise ValueError(
                        f"{name} in {path}: expected {tuple(target.shape)} {target.dtype}, "
                        f"got {tuple(tensor.shape)} {tensor.dtype}"
                    )
                out.append((name, tensor))
        return out

    resident_bytes = 0
    shards = sorted(by_file.items())
    workers = min(8, max(1, int(os.getenv("MAGI2_DENSE_LOAD_THREADS", "8"))))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_read_shard, item) for item in shards]
        for fut in futs:
            for name, tensor in fut.result():
                target = targets[name]
                prefix, _, attr = name.rpartition(".")
                module = model.get_submodule(prefix)
                size = tensor.numel() * tensor.element_size()
                tensor = tensor.to(device, non_blocking=True)
                resident_bytes += size
                if isinstance(target, torch.nn.Parameter):
                    tensor = torch.nn.Parameter(tensor, requires_grad=False)
                setattr(module, attr, tensor)
                if dense8 and isinstance(module, GroupedLinear) and tensor.dtype == torch.bfloat16:
                    prepare_dense(module, vllm_recipe=quant == "w8a8")
                    resident_bytes += module.packed_weight.nbytes + module.output_scale.nbytes - size
                    del tensor
    if device.type == "npu":
        torch.npu.synchronize()
    return resident_bytes


def canonical_quant(value: str) -> str:
    mode = str(value).strip().lower()
    if mode not in ("int8", "w8a8", "mxfp4", "bf16"):
        raise ValueError("MAGI2_QUANT must be mxfp4, w8a8, int8 or bf16")
    return "w8a8" if mode == "int8" else mode


@torch.no_grad()
def _load_base(model, config, ckpt_dir, device, quant):
    """Keep each rank's BF16 expert slices on the host or pack them for dynamic INT8."""
    if quant == "w8a8":
        from inference.model.w8a8_moe import pack_experts
    else:
        # Both the service and the first forward can request eager INT8 prefetch.
        model._expert_pool = False

    index = _checkpoint_index(ckpt_dir)
    by_file = defaultdict(list)
    for layer_idx in config.moe_config.moe_layers:
        moe = model.block.layers[layer_idx].mlp.moe_mlp
        for attr in ("W_gate_up", "W_down"):
            name = f"block.layers.{layer_idx}.mlp.moe_mlp.{attr}"
            if name not in index:
                raise KeyError(f"Missing {name} in {ckpt_dir}. {quant.upper()} requires the original BF16 weights")
            by_file[index[name]].append((moe, attr, name))

    dense_bytes = _load_dense(model, index, device, quant=quant)
    host_bytes = 0
    for n, (path, entries) in enumerate(sorted(by_file.items()), 1):
        with safe_open(path, framework="pt", device="cpu") as shard:
            for moe, attr, name in entries:
                start = moe.head_start * moe.num_experts
                stop = start + moe.local_heads * moe.num_experts
                target = getattr(moe, attr)
                bank = shard.get_slice(name)
                expected = (moe.num_heads * moe.num_experts, *target.shape[1:])
                if tuple(bank.get_shape()) != expected:
                    raise ValueError(f"Expected {expected} in {name}, got {bank.get_shape()}")
                weight = bank[start:stop]
                if weight.shape != target.shape or weight.dtype != torch.bfloat16:
                    raise ValueError(f"Expected BF16 {tuple(target.shape)} in {name}, got {weight.shape} {weight.dtype}")
                if quant == "bf16":
                    setattr(moe, attr, torch.nn.Parameter(weight, requires_grad=False))
                    host_bytes += weight.nbytes
                    continue
                packed = pack_experts(
                    weight, device, source=(path, name, moe.head_start),
                    full_bank=(moe.num_heads, moe.num_experts),
                )
                setattr(moe, attr, torch.nn.Parameter(packed.q.transpose(1, 2), requires_grad=False))
                moe.register_buffer(attr + "_scale", packed.scale)
                host_bytes += packed.q.nbytes + packed.scale.nbytes
                del weight, packed
        if n % 5 == 0 or n == len(by_file):
            print_rank_0(
                f"[magi2][{quant.upper()}] MoE shard {n}/{len(by_file)}, dense={dense_bytes/2**30:.2f} GiB, "
                f"host experts={host_bytes/2**30:.2f} GiB/rank", flush=True,
            )
    model._loaded_layer_info = {
        "total_layers": config.num_layers, "real_layers": config.num_layers,
        "partial": False, "reused_layers": [], "quant_mode": quant,
    }
    if quant == "w8a8":
        model._loaded_layer_info.update(
            weight_granularity="channel", activation_granularity="token", symmetric=True, dynamic_activations=True
        )
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise RuntimeError(f"Unmaterialized tensor after {quant.upper()} load")
    return model.eval()


@torch.no_grad()
def load_model(config: ModelConfig, ckpt_dir: str, device: torch.device) -> Magi2Transformer:
    """Build model metadata before materializing rank-local expert weights."""
    t0 = time.perf_counter()
    if parallel.world_size() not in (1, 2, 4, 8):
        raise ValueError("MAGI-2 requires 1, 2, 4 or 8 ranks")
    quant = canonical_quant(os.getenv("MAGI2_QUANT", "mxfp4"))
    with torch.device("meta"):
        model = Magi2Transformer(config)
    model.pre_adapter.rope.to_empty(device=device)
    model.reset_buffers()
    if quant in ("bf16", "w8a8"):
        return _load_base(model, config, ckpt_dir, device, quant)
    manifest = read_manifest(ckpt_dir)
    model._expert_pool = False
    moe_layers = list(config.moe_config.moe_layers)
    for layer_idx in moe_layers:
        moe = model.block.layers[layer_idx].mlp.moe_mlp
        moe.register_parameter("W_gate_up", None)
        moe.register_parameter("W_down", None)
        moe._is_mxfp4 = True
        moe._layer_idx = layer_idx
    print_rank_0(
        f"[magi2][MXFP4-H32] loading {ckpt_dir} (format={manifest.get('format')}, "
        f"smooth_gu={manifest.get('smooth_gu')}, smooth_dn={manifest.get('smooth_dn')})",
        flush=True,
    )
    t_d0 = time.perf_counter()
    resident_bytes = _load_dense(model, _checkpoint_index(ckpt_dir), device, quant=quant)
    t_dense = time.perf_counter() - t_d0
    print_rank_0(
        f"[magi2][MXFP4-H32] dense loaded ({resident_bytes/2**30:.2f} GiB) in {t_dense:.2f}s",
        flush=True,
    )
    model._is_mxfp4_model = True

    use_rust = os.getenv("MAGI2_RUST_MXFP4", "1") == "1" and device.type == "npu"
    if use_rust:
        from inference.model.rust_mxfp4 import RustMXFP4Pool

        first_moe = model.block.layers[moe_layers[0]].mlp.moe_mlp
        max_chunk_tc = int(os.getenv("MAGI2_RUST_MXFP4_CHUNK", "24576"))
        load_threads = int(os.getenv("MAGI2_RUST_LOAD_THREADS", "16"))
        hbm_budget_mib = int(os.getenv("MAGI2_RUST_MXFP4_BUDGET_MIB", "0"))
        pool = RustMXFP4Pool(
            ckpt_dir,
            device,
            first_moe.head_start,
            first_moe.local_heads,
            hbm_budget_mib=hbm_budget_mib,
            max_chunk_tc=max_chunk_tc,
            load_threads=load_threads,
        )
        model._rust_mxfp4_pool = pool
        model._is_rust_mxfp4 = True
        for layer_idx in moe_layers:
            moe = model.block.layers[layer_idx].mlp.moe_mlp
            moe._rust_mxfp4_pool = pool
        model._loaded_layer_info = {
            "total_layers": config.num_layers,
            "real_layers": config.num_layers,
            "reused_layers": [],
            "partial": False,
            "quant_mode": "mxfp4_h32_rust",
        }
        if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
            raise RuntimeError("unmaterialized tensor after Rust MXFP4-H32 load")
        stats = pool.residency_stats()
        print_rank_0(
            f"[magi2][MXFP4-H32-RUST] {stats['resident_heads']}/{pool.total_heads()} heads resident on NPU: "
            f"dense={resident_bytes/2**30:.2f} GiB ({t_dense:.2f}s) + "
            f"MoE={stats['resident_gib']:.2f} GiB ({stats['load_s']:.2f}s) = "
            f"{resident_bytes/2**30 + stats['resident_gib']:.2f} GiB in {time.perf_counter()-t0:.2f}s",
            flush=True,
        )
        return model.eval()

    # Python fallback. A head is the smallest unit of residency and staging.
    # Keep complete gate/up and down projections together even on 1/2 cards.
    reserve = float(os.getenv("MAGI2_RUST_LOAD_RESERVE_GIB", "16" if parallel.world_size() < 4 else "12"))
    free = torch.npu.mem_get_info(device)[0] if device.type == "npu" else 0
    budget = max(0, free - reserve * 2**30)
    moe_bytes = resident_heads = total_heads = 0
    for layer_idx in moe_layers:
        moe = model.block.layers[layer_idx].mlp.moe_mlp
        moe._mx_gu, moe._mx_dn = [], []
        for h in range(moe.head_start, moe.head_start + moe.local_heads):
            weights = []
            for attr in ("W_gate_up", "W_down"):
                bank = manifest["banks"][f"block.layers.{layer_idx}.mlp.moe_mlp.{attr}"]
                _, _, filename = bank["parts"][h]
                with safe_open(os.path.join(ckpt_dir, filename), framework="pt", device="cpu") as f:
                    qw, sw = f.get_tensor("qw"), f.get_tensor("sw")
                    inv = f.get_tensor("inv") if "inv" in f.keys() else None
                if (inv is None) != (bank["smooth"] == "none") or (inv is not None and inv.shape != (1, 512)):
                    raise ValueError(f"Incorrect smoothing vector in {filename}")
                weights.extend((qw, sw, inv))
            size = sum(t.nbytes for t in weights if t is not None)
            if moe_bytes + size <= budget:
                weights = [t.to(device, non_blocking=True) if t is not None else None for t in weights]
                moe_bytes += size
                resident_heads += 1
            moe._mx_gu.append(tuple(weights[:3]))
            moe._mx_dn.append(tuple(weights[3:]))
            total_heads += 1
    if device.type == "npu":
        torch.npu.synchronize()
    model._loaded_layer_info = {
        "total_layers": config.num_layers,
        "real_layers": config.num_layers,
        "reused_layers": [],
        "partial": False,
        "quant_mode": "mxfp4_h32",
    }
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise RuntimeError("unmaterialized tensor after MXFP4-H32 load")
    print_rank_0(
        f"[magi2][MXFP4-H32] {resident_heads}/{total_heads} local heads resident on NPU: "
        f"dense={resident_bytes/2**30:.2f} GiB + MoE={moe_bytes/2**30:.2f} GiB in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return model.eval()
