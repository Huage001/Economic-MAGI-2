# Copyright (c) 2026 SandAI. All Rights Reserved.
# Modified for Ascend: stream expert slices from the host, dynamic W8A8, and native W4A8-ConvRot HBM residency.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""Building a MAGI-2 model from a released BF16 or W4A8-ConvRot checkpoint."""

from __future__ import annotations

import copy
import json
import os
import re
from collections import defaultdict

import torch
from safetensors import safe_open

from inference.common.magi2_config import ModelConfig
from inference.infra.precision import bf16_requested, int8_enabled
from inference.model.magi2 import GroupedLinear, Magi2Transformer, MultiHeadMoE
from inference.utils import print_rank_0

INDEX_FILE = "model.safetensors.index.json"
_EXPERT_WEIGHTS = ("W_gate_up", "W_down")
_ROUTER_ROWS = ("router.weight", "router.expert_bias")
_W4A8_SUFFIXES = ("weight", "weight_s_rel", "weight_s_channel", "weight_codebook", "comfy_quant")


def _checkpoint_index(ckpt_dir: str) -> dict[str, str]:
    path = os.path.join(ckpt_dir, INDEX_FILE)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no {INDEX_FILE} under {ckpt_dir}")
    with open(path) as f:
        weight_map = json.load(f)["weight_map"]
    if any(os.path.basename(s) != s or not s.endswith(".safetensors") for s in weight_map.values()):
        raise ValueError(f"invalid shard path in {path}")
    return {name: os.path.join(ckpt_dir, shard) for name, shard in weight_map.items()}


def _moe_owner(model: Magi2Transformer, name: str) -> tuple[MultiHeadMoE, str] | None:
    """The MoE a parameter name belongs to and its name inside it, if any."""
    prefix, sep, local = name.partition(".moe_mlp.")
    if not sep:
        return None
    return model.get_submodule(prefix + ".moe_mlp"), local


def _slice_moe_rows(f, key: str, moe: MultiHeadMoE, local: str, target_rows: int) -> torch.Tensor:
    E = moe.num_experts
    if local in _ROUTER_ROWS:
        first, last = 0, moe.num_heads
    else:
        first, last = moe.head_start, min(moe.head_start + moe.local_heads, moe.num_heads)
    rows = f.get_slice(key)[first * E : max(first, last) * E]
    if rows.shape[0] < target_rows:
        rows = torch.cat([rows, rows.new_zeros(target_rows - rows.shape[0], *rows.shape[1:])])
    return rows


def _read(f, model: Magi2Transformer, name: str, target: torch.Tensor) -> torch.Tensor:
    owner = _moe_owner(model, name)
    if owner is None or not (owner[1] in _EXPERT_WEIGHTS or owner[1] in _ROUTER_ROWS):
        return f.get_tensor(name)
    moe, local = owner
    # Validate the *global* tensor before EP slicing. Padding is only allowed
    # for virtual heads, never for experts missing from a source checkpoint.
    expected = (moe.num_heads * moe.num_experts, *target.shape[1:])
    actual = tuple(f.get_slice(name).get_shape())
    if actual != expected:
        raise ValueError(f"{name}: expected full source tensor {expected}, found {actual}")
    return _slice_moe_rows(f, name, moe, local, target.shape[0])


def _resolve_partial_layers(config: ModelConfig, index: dict[str, str], targets: dict[str, torch.Tensor]):
    partial_mode = os.getenv("MAGI2_PARTIAL_LAYERS", "off").strip().lower()
    reused_layers: dict[int, int] = {}
    if partial_mode != "cycle40" or bf16_requested():
        return targets, reused_layers
    by_layer = defaultdict(set)
    for name, shard_path in index.items():
        m_l = re.match(r"block\.layers\.(\d+)\.", name)
        by_layer[int(m_l.group(1)) if m_l else -1].add(shard_path)
    ready_set = {
        li for li, paths in by_layer.items()
        if li >= 0 and all(os.path.isfile(sp) for sp in paths)
    }
    missing_layers = [li for li in range(config.num_layers) if li not in ready_set]
    if missing_layers:
        moe_set = set(config.moe_config.moe_layers)
        ready_moe = sorted(li for li in ready_set if li in moe_set)
        ready_dense = sorted(li for li in ready_set if li not in moe_set)
        for idx_m, li in enumerate(missing_layers):
            pool = ready_moe if li in moe_set else ready_dense
            if not pool:
                raise FileNotFoundError(f"No ready real layer available to stand in for layer {li}")
            reused_layers[li] = pool[idx_m % len(pool)]
        print_rank_0(
            f"[magi2] partial cycle40 mode: {len(ready_set)}/{config.num_layers} unique real layers loaded, "
            f"{len(missing_layers)} pending layers {missing_layers} sharing weights from ready real layers",
            flush=True,
        )
        skip_prefixes = tuple(f"block.layers.{li}." for li in reused_layers)
        targets = {k: v for k, v in targets.items() if not k.startswith(skip_prefixes)}
    return targets, reused_layers


def _apply_reused_layers(model: Magi2Transformer, reused_layers: dict[int, int]) -> None:
    for dst_i, src_i in reused_layers.items():
        src_layer = model.block.layers[src_i]
        dst_layer = copy.copy(src_layer)
        dst_layer._modules = dict(src_layer._modules)
        if hasattr(src_layer.mlp, "moe_mlp"):
            dst_mlp = copy.copy(src_layer.mlp)
            dst_mlp._modules = dict(src_layer.mlp._modules)
            dst_moe = copy.copy(src_layer.mlp.moe_mlp)
            dst_moe._parameters = dict(src_layer.mlp.moe_mlp._parameters)
            dst_moe._buffers = dict(src_layer.mlp.moe_mlp._buffers)
            dst_moe._modules = dict(src_layer.mlp.moe_mlp._modules)
            dst_mlp._modules["moe_mlp"] = dst_moe
            dst_layer._modules["mlp"] = dst_mlp
        model.block.layers[dst_i] = dst_layer


def _load_w4a8_convrot(
    model: Magi2Transformer,
    config: ModelConfig,
    ckpt_dir: str,
    index: dict[str, str],
    device: torch.device,
) -> Magi2Transformer:
    from inference.model.w4a8_convrot import pack_from_raw

    targets = model.state_dict(keep_vars=True)
    # Map each model target name to either (kind="w4a8", prefix) or (kind="raw", name)
    quant_prefixes = {k.removesuffix(".comfy_quant") for k in index if k.endswith(".comfy_quant")}
    plan: dict[str, tuple[str, str]] = {}
    missing = []
    for name in targets:
        if name in quant_prefixes:
            # 3D MoE bank: block.layers.X.mlp.moe_mlp.W_gate_up -> <name>.weight, ...
            plan[name] = ("w4a8_moe", name)
        elif name.endswith(".weight") and name.removesuffix(".weight") in quant_prefixes:
            # 2D GroupedLinear: block.layers.X...linear_qkv.weight -> <prefix>.weight, ...
            plan[name] = ("w4a8_dense", name.removesuffix(".weight"))
        elif name in index:
            plan[name] = ("raw", name)
        else:
            missing.append(name)
    if missing:
        raise KeyError(f"{len(missing)} tensors missing from W4A8 checkpoint {ckpt_dir}, e.g. {missing[:5]}")

    targets, reused_layers = _resolve_partial_layers(config, index, targets)

    by_file = defaultdict(list)
    for name in targets:
        kind, key_or_prefix = plan[name]
        shard_key = key_or_prefix + ".weight" if kind.startswith("w4a8") else key_or_prefix
        by_file[index[shard_key]].append((name, kind, key_or_prefix))

    print_rank_0(
        f"[magi2] detected native W4A8-ConvRot checkpoint ({len(quant_prefixes)} quantized projections) in {ckpt_dir}",
        flush=True,
    )
    resident_bytes = moe_bytes = 0
    for number, (path, entries) in enumerate(sorted(by_file.items()), start=1):
        with safe_open(path, framework="pt", device="cpu") as f:
            for name, kind, key_or_prefix in entries:
                target = targets[name]
                prefix, _, attr = name.rpartition(".")
                module = model.get_submodule(prefix)
                if kind == "w4a8_dense":
                    cfg = json.loads(bytes(f.get_tensor(key_or_prefix + ".comfy_quant").tolist()))
                    if cfg.get("format") != "asym_w4a8_int8" or not cfg.get("convrot") or cfg.get("convrot_groupsize") != 256:
                        raise ValueError(f"{key_or_prefix}: unsupported comfy_quant config {cfg}")
                    if not isinstance(module, GroupedLinear):
                        raise TypeError(f"{key_or_prefix}: expected GroupedLinear, got {type(module)}")
                    m_mod = module.num_modality
                    out_f, in_f = module.out_features, module.in_features
                    q = f.get_tensor(key_or_prefix + ".weight").view(m_mod, out_f, in_f // 2)
                    s_rel = f.get_tensor(key_or_prefix + ".weight_s_rel").view(m_mod, out_f, in_f // 16)
                    s_ch = f.get_tensor(key_or_prefix + ".weight_s_channel").view(m_mod, out_f)
                    cb = f.get_tensor(key_or_prefix + ".weight_codebook")
                    packed = pack_from_raw(q, s_rel, s_ch, cb, device)
                    module.w4a8_weight = packed
                    module._parameters.pop("weight", None)
                    resident_bytes += (
                        packed.q.nbytes + packed.s_rel.nbytes + packed.s_channel.nbytes
                        + packed.codebook.nbytes + packed.pair_lut.nbytes
                    )
                elif kind == "w4a8_moe":
                    cfg = json.loads(bytes(f.get_tensor(key_or_prefix + ".comfy_quant").tolist()))
                    if cfg.get("format") != "asym_w4a8_int8" or not cfg.get("convrot") or cfg.get("convrot_groupsize") != 256:
                        raise ValueError(f"{key_or_prefix}: unsupported comfy_quant config {cfg}")
                    if not isinstance(module, MultiHeadMoE):
                        raise TypeError(f"{key_or_prefix}: expected MultiHeadMoE, got {type(module)}")
                    t_rows = target.shape[0]
                    q = _slice_moe_rows(f, key_or_prefix + ".weight", module, attr, t_rows)
                    s_rel = _slice_moe_rows(f, key_or_prefix + ".weight_s_rel", module, attr, t_rows)
                    s_ch = _slice_moe_rows(f, key_or_prefix + ".weight_s_channel", module, attr, t_rows)
                    cb = f.get_tensor(key_or_prefix + ".weight_codebook")
                    # Keep staged on CPU until W4A8MoEPool moves 100% of heads to HBM (after Qwen+VAE load)
                    packed = pack_from_raw(q, s_rel, s_ch, cb, torch.device("cpu"))
                    setattr(module, attr + "_w4a8", packed)
                    module._is_w4a8 = True
                    module._parameters.pop(attr, None)
                    moe_bytes += packed.q.nbytes + packed.s_rel.nbytes + packed.s_channel.nbytes
                else:
                    tensor = _read(f, model, name, target)
                    if tensor.shape != target.shape or tensor.dtype != target.dtype:
                        raise ValueError(
                            f"{name}: checkpoint {tuple(tensor.shape)} {tensor.dtype}, model {tuple(target.shape)} {target.dtype}"
                        )
                    size = tensor.numel() * tensor.element_size()
                    tensor = tensor.to(device)
                    resident_bytes += size
                    if isinstance(target, torch.nn.Parameter):
                        tensor = torch.nn.Parameter(tensor, requires_grad=False)
                    setattr(module, attr, tensor)
        if number % 5 == 0 or number == len(by_file):
            print_rank_0(
                f"[magi2][W4A8] shard {number}/{len(by_file)}, dense={resident_bytes / 2**30:.2f} GiB on {device}, "
                f"moe_packed={moe_bytes / 2**30:.2f} GiB/rank",
                flush=True,
            )

    if reused_layers:
        _apply_reused_layers(model, reused_layers)

    model._loaded_layer_info = {
        "total_layers": config.num_layers,
        "real_layers": config.num_layers - len(reused_layers),
        "reused_layers": sorted(reused_layers.keys()),
        "partial": bool(reused_layers),
        "quant_mode": "w4a8_convrot",
    }
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise RuntimeError("unmaterialized tensor after W4A8 checkpoint load")
    print_rank_0(f"[magi2][W4A8] loaded {len(targets)} logical weights from {ckpt_dir}")
    return model.eval()



@torch.no_grad()
def _load_dummy_model(config: ModelConfig, device: torch.device) -> Magi2Transformer:
    """Fast exact-shape 40-layer dummy initializer for rapid W8A8/W4A8 performance iteration (~5s load)."""
    w8 = os.getenv("MAGI2_W8A8", "0") == "1"
    dense8 = os.getenv("MAGI2_W8A8_DENSE", "0") == "1"
    with torch.device("meta"):
        model = Magi2Transformer(config)
    model.pre_adapter.rope.to_empty(device=device)
    model.reset_buffers()

    # Reuse one shared random INT8 bank on CPU per unique expert shape if MAGI2_DUMMY_SHARE_HOST=1 (saves host RAM/init time),
    # while still keeping unique id(moe_mlp) so ExpertPool allocates full 36x2=72 distinct HBM/streamed slots!
    share_host = os.getenv("MAGI2_DUMMY_SHARE_HOST", "1") == "1"
    shared_cpu_int8: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
    g = torch.Generator(device="cpu").manual_seed(2026)

    def _dummy_int8_expert(shape, is_gate_up: bool):
        # shape is [lE, out, in] -> stored on module as q [lE, in, out].transpose(1,2) -> [lE, out, in] view of contiguous [lE, in, out]
        le, out_d, in_d = shape
        key = (le, out_d, in_d)
        if share_host and key in shared_cpu_int8:
            q_kn, sc = shared_cpu_int8[key]
            return q_kn.transpose(1, 2), sc
        # Build realistic non-zero int8 weights (uniform [-40, 40]) + small scale so activations stay bounded
        q_kn = torch.randint(-40, 41, (le, in_d, out_d), dtype=torch.int8, device="cpu", generator=g)
        sc = torch.full((le, out_d), 0.001, dtype=torch.float32, device="cpu")
        if share_host:
            shared_cpu_int8[key] = (q_kn, sc)
        return q_kn.transpose(1, 2), sc

    targets = model.state_dict(keep_vars=True)
    resident_bytes = mapped_bytes = 0
    for name, target in targets.items():
        prefix, _, attr = name.rpartition(".")
        module = model.get_submodule(prefix)
        if isinstance(module, MultiHeadMoE) and attr in _EXPERT_WEIGHTS:
            if w8:
                q_t, sc = _dummy_int8_expert(tuple(target.shape), attr == "W_gate_up")
                setattr(module, attr, torch.nn.Parameter(q_t, requires_grad=False))
                module.register_buffer(attr + "_scale", sc)
                mapped_bytes += q_t.numel() + sc.nbytes
            else:
                t = torch.empty(target.shape, dtype=target.dtype, device="cpu").uniform_(-0.02, 0.02)
                setattr(module, attr, torch.nn.Parameter(t, requires_grad=False))
                mapped_bytes += t.numel() * t.element_size()
        elif dense8 and isinstance(module, GroupedLinear) and attr == "weight" and target.dtype == torch.bfloat16:
            # Build W8A8 packed GroupedLinear directly on NPU (exact ND layout, zero BF16 transient!)
            m_mod, out_f, in_f = module.num_modality, module.out_features, module.in_features
            q_shape = (in_f, out_f) if m_mod == 1 else (m_mod, in_f, out_f)
            qt = torch.randint(-30, 31, q_shape, dtype=torch.int8, device=device)
            sc = torch.full((m_mod, out_f), 0.001, dtype=torch.bfloat16, device=device)
            module._parameters.pop("weight", None)
            module.register_buffer("packed_weight", qt)
            module.register_buffer("output_scale", sc)
            module._nz_per_mod = False
            resident_bytes += qt.nbytes + sc.nbytes
        else:
            if attr == "weight" and "norm" in prefix:
                t = torch.ones(target.shape, dtype=target.dtype, device=device)
            elif attr == "expert_bias":
                t = torch.zeros(target.shape, dtype=target.dtype, device=device)
            elif attr == "sinks":
                t = torch.zeros(target.shape, dtype=target.dtype, device=device)
            elif "router" in prefix and attr == "weight":
                # Balanced Gaussian router weights so Top-8 routes evenly across all 256 experts!
                t = torch.randn(target.shape, dtype=target.dtype, device="cpu", generator=g).mul_(0.05).to(device)
            elif attr == "bias":
                t = torch.zeros(target.shape, dtype=target.dtype, device=device)
            else:
                t = torch.empty(target.shape, dtype=target.dtype, device=device).uniform_(-0.02, 0.02)
            if isinstance(target, torch.nn.Parameter):
                t = torch.nn.Parameter(t, requires_grad=False)
            setattr(module, attr, t)
            resident_bytes += t.numel() * t.element_size()

    model._loaded_layer_info = {
        "total_layers": config.num_layers,
        "real_layers": 0,
        "reused_layers": [],
        "partial": True,
        "dummy": True,
        "quant_mode": "w8a8" if (w8 or dense8) else "bf16",
    }
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise RuntimeError("unmaterialized tensor after dummy model init")
    print_rank_0(
        f"[magi2][DUMMY] exact 40-layer model built in RAM/HBM: {resident_bytes / 2**30:.2f} GiB on {device}, "
        f"{mapped_bytes / 2**30:.2f} GiB host experts/rank",
        flush=True,
    )
    return model.eval()


@torch.no_grad()
def load_model(config: ModelConfig, ckpt_dir: str, device: torch.device) -> Magi2Transformer:
    """Build from metadata. Auto-detects BF16/W8A8 or native W4A8-ConvRot checkpoints."""
    if not bf16_requested() and os.getenv("MAGI2_DUMMY_WEIGHTS", "0") == "1":
        return _load_dummy_model(config, device)
    if bf16_requested():
        for manifest in ("magi2_int4.json", "nvfp4_manifest.json", "mxfp4_manifest.json"):
            if os.path.isfile(os.path.join(ckpt_dir, manifest)):
                raise ValueError(f"BF16 requires the original MAGI-2 weights, found {manifest} in {ckpt_dir}")
    with torch.device("meta"):
        model = Magi2Transformer(config)
    model.pre_adapter.rope.to_empty(device=device)
    model.reset_buffers()

    index = _checkpoint_index(ckpt_dir)
    if any(k.endswith(".comfy_quant") for k in index):
        if os.getenv("MAGI2_QUANT") in ("bf16", "w8a8"):
            mode = os.environ["MAGI2_QUANT"].upper()
            raise ValueError(f"{mode} requires the original BF16 MAGI-2 weights, found W4A8-ConvRot in {ckpt_dir}")
        return _load_w4a8_convrot(model, config, ckpt_dir, index, device)

    targets = model.state_dict(keep_vars=True)
    missing = sorted(set(targets) - set(index))
    if missing:
        raise KeyError(f"{len(missing)} tensors missing from {ckpt_dir}, e.g. {missing[:5]}")

    targets, reused_layers = _resolve_partial_layers(config, index, targets)

    by_file = defaultdict(list)
    for name in targets:
        by_file[index[name]].append(name)
    w8 = int8_enabled("MAGI2_W8A8")
    dense8 = int8_enabled("MAGI2_W8A8_DENSE")
    if dense8:
        from inference.model.w8a8_dense import prepare_dense
        print_rank_0("[magi2] packing BF16 attention and MLP projections as each weight loads")
    if w8:
        from inference.model.w8a8_moe import pack_experts
        from inference.model.w8a8_recipe import recipe_info
        absent = [path for path in by_file if not os.path.isfile(path)]
        if absent:
            raise FileNotFoundError(f"Missing {len(absent)} BF16 shard(s), first: {absent[0]}")
        mode = "disk cache" if os.getenv("MAGI2_W8A8_CACHE") else "host memory"
        print_rank_0(f"[magi2] INT8 symmetric per-channel weights, dynamic per-token activations, {mode}, fp32 routing")
    mapped_bytes = resident_bytes = 0
    for number, (path, names) in enumerate(sorted(by_file.items()), start=1):
        with safe_open(path, framework="pt", device="cpu") as f:
            for name in names:
                target = targets[name]
                tensor = _read(f, model, name, target)
                if tensor.shape != target.shape or tensor.dtype != target.dtype:
                    raise ValueError(
                        f"{name}: checkpoint {tuple(tensor.shape)} {tensor.dtype}, model {tuple(target.shape)} {target.dtype}"
                    )
                prefix, _, attr = name.rpartition(".")
                module = model.get_submodule(prefix)
                size = tensor.numel() * tensor.element_size()
                if isinstance(module, MultiHeadMoE) and attr in _EXPERT_WEIGHTS:
                    if w8:
                        packed = pack_experts(
                            tensor, device, source=(path, name, module.head_start),
                            full_bank=(module.num_heads, module.num_experts),
                        )
                        tensor = packed.q.transpose(1, 2)
                        module.register_buffer(attr + "_scale", packed.scale)
                        size = tensor.numel() + packed.scale.nbytes
                    mapped_bytes += size
                else:
                    tensor = tensor.to(device)
                    resident_bytes += size
                if isinstance(target, torch.nn.Parameter):
                    tensor = torch.nn.Parameter(tensor, requires_grad=False)
                setattr(module, attr, tensor)
                if dense8 and isinstance(module, GroupedLinear) and tensor.dtype == torch.bfloat16:
                    prepare_dense(module, vllm_recipe=w8)
                    resident_bytes += module.packed_weight.nbytes + module.output_scale.nbytes - size
                    del tensor
        if number % 5 == 0 or number == len(by_file):
            print_rank_0(
                f"[magi2] shard {number}/{len(by_file)}, {resident_bytes / 2**30:.2f} GiB on {device}, "
                f"{mapped_bytes / 2**30:.2f} GiB host experts per rank", flush=True
            )
    if reused_layers:
        _apply_reused_layers(model, reused_layers)
    model._loaded_layer_info = {
        "total_layers": config.num_layers,
        "real_layers": config.num_layers - len(reused_layers),
        "reused_layers": sorted(reused_layers.keys()),
        "partial": bool(reused_layers),
        "quant_mode": "w8a8" if (w8 or dense8) else "bf16",
        **(recipe_info() if w8 else {}),
    }
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise RuntimeError("unmaterialized tensor after checkpoint load")
    unused = len(set(index) - set(targets))
    print_rank_0(f"[magi2] loaded {len(targets)} tensors from {ckpt_dir} ({unused} unused)")
    return model.eval()
