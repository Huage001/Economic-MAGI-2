"""RedRoman s4-g64 loader adapted for the MAGI-2 chain.

The eight ranks each own two full MoE heads per layer. Register all expert
tensors as buffers to support moving individual heads off device for SR.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from types import MethodType

import torch
from safetensors import safe_open
from torch import nn

from magi2_int4.convert import INDEX, MANIFEST, confined
from magi2_int4.quant import FORMAT, Bank

from .kernels import clipped_swiglu_fast, repack_to_int4pack


def manifest(root):
    path = confined(root, MANIFEST)
    if not path.is_file():
        raise FileNotFoundError(f"INT4 checkpoint incomplete, missing {path}")
    desc = json.loads(path.read_text())
    if (
        desc["format"] != FORMAT
        or desc["rank"] != 0
        or type(desc["smooth"]) is not bool
    ):
        raise ValueError("expected rank-0 RedRoman s4-g64-v1")
    return desc


def _slice(root, desc, key, shape, first, count, device):
    meta = desc["banks"][key]
    total, n, k = shape
    if meta["shape"] != list(shape) or first < 0 or first + count > total:
        raise ValueError(f"{key}: bad head geometry")
    bank = Bank(count, n, k, 0, desc["smooth"], device=device)
    fields = dict(bank.named_buffers())
    cursor = 0
    for a, b, filename in meta["parts"]:
        if cursor != a or not a < b <= total:
            raise ValueError(f"{key}: invalid expert intervals")
        cursor = b
        lo, hi = max(a, first), min(b, first + count)
        if lo >= hi:
            continue
        with safe_open(
            str(confined(root, filename)), framework="pt", device="cpu"
        ) as f:
            if set(f.keys()) != set(fields):
                raise ValueError(f"{filename}: invalid fields")
            for field, dest in fields.items():
                view = f.get_slice(field)
                if view.get_shape() != [b - a, *dest.shape[1:]]:
                    raise ValueError(f"{filename}: invalid {field} shape")
                part = view[lo - a : hi - a]
                if part.dtype != dest.dtype:
                    raise ValueError(f"{filename}: invalid {field} dtype")
                dest[lo - first : hi - first].copy_(part)
    if cursor != total:
        raise ValueError(f"{key}: incomplete bank")
    return bank


class PackedInt4Bank(nn.Module):
    """Resident CANN int4pack weight [E, K, N//8] int32 + per-64-group scale [E, K//64, N]."""

    def __init__(self, w_i32: torch.Tensor, scale: torch.Tensor, inv: torch.Tensor | None = None):
        super().__init__()
        self.register_buffer("w", w_i32)
        self.register_buffer("scale", scale)
        self.register_buffer("inv", inv)

    def staged(self, device):
        """Create only the device view for this call. Never mutate the host bank."""
        return PackedInt4Bank(
            self.w.to(device=device, non_blocking=True),
            self.scale.to(device=device, non_blocking=True),
            self.inv.to(device=device, non_blocking=True) if self.inv is not None else None,
        )


def _slice_int4pack(root, desc, key, shape, first, count, device, compute_dtype):
    bank_cpu = _slice(root, desc, key, shape, first, count, torch.device("cpu"))
    w_i32 = repack_to_int4pack(bank_cpu.q).to(device, non_blocking=False)
    scale = bank_cpu.scale.to(device=device, dtype=compute_dtype).contiguous()
    inv = bank_cpu.inv.to(device=device, dtype=torch.float32).contiguous() if bank_cpu.smooth else None
    del bank_cpu
    return PackedInt4Bank(w_i32, scale, inv)


class PackedHead(nn.Module):
    def __init__(self, root, desc, name, moe, head, device, *, compute_dtype=torch.float16):
        super().__init__()
        self.e, self.k, self.d = moe.num_experts, moe.d_head, moe.d_expert
        self.total, self.first = self.e * moe.num_heads, self.e * head
        self.compute_dtype = compute_dtype
        key = name + ".W_gate_up"
        matrix = desc.get("input_matrices", {}).get(key, {}).get(str(head))
        if matrix is not None:
            with safe_open(str(confined(root, matrix)), framework="pt") as f:
                t = f.get_tensor("transform")
                if (
                    t.shape != (self.k, self.k)
                    or t.dtype != torch.bfloat16
                    or not torch.isfinite(t).all()
                ):
                    raise ValueError(f"invalid transform for {key}, head {head}")
                self.register_buffer("transform", t.to(device))
        else:
            self.register_buffer("transform", None)

        def read(leaf, n, k):
            return _slice_int4pack(
                root, desc, name + "." + leaf,
                (self.total, n, k), self.first, self.e, device, compute_dtype,
            )

        self.gate = read("W_gate_up", 2 * self.d, self.k)
        self.down = read("W_down", self.k, self.d)

    def for_device(self, device):
        if self.gate.w.device == device:
            return self.gate, self.down, self.transform
        if self.gate.w.device.type != "cpu":
            raise RuntimeError(f"Unexpected RedRoman head placement on {self.gate.w.device}")
        # Stream already packed host buffers once per head, outside the token
        # chunk loop. These references die with _run_head; no D2H or repacking.
        transform = self.transform
        if transform is not None:
            transform = transform.to(device=device, non_blocking=True)
        return self.gate.staged(device), self.down.staged(device), transform


def _step_chunk(self, n_tok):
    if self.chunk > 0:
        return self.chunk
    # Balance the chunks to bound the expanded top-k workspace at 720p.
    cap = int(os.getenv("MAGI2_RR_CHUNK_MAX", "32768") if n_tok <= 65536
              else os.getenv("MAGI2_RR_CHUNK_MAX_720P", "20480"))
    if cap < 1:
        raise ValueError("RedRoman chunk limit must be positive")
    n_chunks = max(1, (n_tok + cap - 1) // cap)
    return max(1, (n_tok + n_chunks - 1) // n_chunks)


def _run_w4a16_chunk(xp, pp, idp, gate, down, num_experts, dt, out_dtype):
    import torch_npu
    from inference.model.moe_route import combine, dispatch

    # Cast the local slice once before expansion when no per-expert inverse is needed.
    rows = xp if gate.inv is not None else xp.to(dt)
    inputs, counts, inverse = dispatch(rows.contiguous(), idp, num_experts)
    del rows
    gl = counts.to(device=xp.device, dtype=torch.int64)
    scale = None
    if gate.inv is not None or down.inv is not None:
        # Dispatch produces consecutive runs in expert order. The Ascend C
        # implementation reads each run's inverse vector directly from its
        # bank without expanding [top_k * tokens, K] FP32 intermediates.
        if os.getenv("MAGI2_RR_INV", "torch") == "ascendc":
            if dt != torch.float16:
                raise ValueError("MAGI2_RR_INV=ascendc requires MAGI2_RR_DTYPE=fp16")
            from g64_invop import scale_counts as scale
        else:
            e_ids = torch.repeat_interleave(
                torch.arange(num_experts, device=xp.device, dtype=torch.int64),
                gl, output_size=pp.numel(),
            )
    if gate.inv is not None:
        inputs = (scale(inputs, gate.inv, gl) if scale else
                  (inputs.float() * gate.inv.index_select(0, e_ids)).to(dt))
    gu = torch_npu.npu_grouped_matmul(
        [inputs], [gate.w], antiquant_scale=[gate.scale],
        group_list=gl, group_type=0, split_item=3, group_list_type=1,
    )[0]
    del inputs
    hid = clipped_swiglu_fast(gu)
    del gu
    if down.inv is not None:
        hid = (scale(hid, down.inv, gl) if scale else
               (hid.float() * down.inv.index_select(0, e_ids)).to(dt))
    res = torch_npu.npu_grouped_matmul(
        [hid], [down.w], antiquant_scale=[down.scale],
        group_list=gl, group_type=0, split_item=3, group_list_type=1,
    )[0]
    del hid, gl, counts
    merged = combine(res, pp, inverse)
    del res, inverse
    return merged.to(out_dtype)


@torch.no_grad()
def _run_head(self, x, probs, ids, h, pool=None):
    if pool is not None:
        raise RuntimeError("INT4 requires the BF16/W8 expert pool to be disabled")
    if not len(x):
        return torch.empty_like(x)
    head = self.rr_heads[h]
    gate, down, transform = head.for_device(x.device)
    if transform is not None:
        x = x @ transform
    args = gate, down, self.num_experts, head.compute_dtype, x.dtype
    step = _step_chunk(self, len(x))
    if step >= len(x):
        return _run_w4a16_chunk(x, probs, ids, *args)
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    for start in range(0, len(x), step):
        part = slice(start, start + step)
        out[part] = _run_w4a16_chunk(x[part], probs[part], ids[part], *args)
    return out


@torch.no_grad()
def _experts_rr(self, x, probs, ids, pool=None):
    if x.device.type == "npu" and os.getenv("MAGI2_MOE_ROUTE", "auto") == "cpu":
        ids = ids.cpu().long()
    out = torch.empty_like(x)
    for h in range(self.local_heads):
        if self.head_start + h >= self.num_heads:
            out[:, h].zero_()
        else:
            out[:, h] = self._run_head(x[:, h], probs[h], ids[h], h, pool)
    return out


def rr_engine_mode() -> str:
    return os.getenv("MAGI2_RR_ENGINE", "w4a16").strip().lower()


def _validate_nz_checkpoint(desc):
    if desc.get("input_matrices"):
        raise ValueError("w4a16_nz does not implement input_matrices")
    if desc["smooth"]:
        if os.getenv("MAGI2_RR_INV") != "ascendc":
            raise ValueError("w4a16_nz with smooth=true requires MAGI2_RR_INV=ascendc")
        from g64_invop import load
        load()  # Fail early, before loading the large weight banks.


def settings():
    engine = rr_engine_mode()
    if engine not in ("w4a16", "w4a16_nz", "rust_w4a16_nz"):
        raise ValueError(f"MAGI2_RR_ENGINE must be w4a16, w4a16_nz, or rust_w4a16_nz, got {engine!r}")
    for key, expected in (("MAGI2_RR_MODE", "resident"), ("MAGI2_RR_BITS", "16")):
        if os.getenv(key, expected).strip().lower() != expected:
            raise ValueError(f"This INT4 backend requires {key}={expected}")
    dtype = os.getenv("MAGI2_RR_DTYPE", "fp16").strip().lower()
    if dtype not in ("fp16", "bf16"):
        raise ValueError("MAGI2_RR_DTYPE must be fp16 or bf16")
    if engine in ("w4a16_nz", "rust_w4a16_nz") and dtype != "fp16":
        raise ValueError(f"MAGI2_RR_ENGINE={engine} requires MAGI2_RR_DTYPE=fp16")
    dense8 = os.getenv("MAGI2_W8A8_DENSE", "1")
    if dense8 not in ("0", "1"):
        raise ValueError("MAGI2_W8A8_DENSE must be 0 or 1")
    return (torch.float16 if dtype == "fp16" else torch.bfloat16), dense8 == "1"


@torch.no_grad()
def _run_head_fp16_nz(self, x, probs, ids, h, pool=None):
    if pool is None:
        raise RuntimeError("MAGI2_RR_ENGINE=w4a16_nz requires RedRomanFP16NZPool")
    if not len(x):
        return torch.empty_like(x)
    import torch_npu
    from inference.model.moe_route import combine, dispatch

    smooth = getattr(self, "_rr_smooth", False)
    if smooth != getattr(pool, "smooth", False):
        raise RuntimeError("w4a16_nz head and pool disagree about inverse scaling")
    if smooth:
        from g64_invop import scale_counts
        gate_inv, down_inv = pool.inverse_for(self, h)
    gu_nz, dn_nz = pool.take(self, h)
    out = torch.empty_like(x)
    step = _step_chunk(self, len(x))
    for start in range(0, len(x), max(1, step)):
        part = slice(start, start + step)
        # Preserve the original BF16 input until the FP32 inverse multiply.
        rows = x[part] if smooth else x[part].to(torch.float16)
        inputs, counts, inverse = dispatch(rows.contiguous(), ids[part], self.num_experts)
        del rows
        gl = counts.to(device=x.device, dtype=torch.int64)
        if smooth:
            gl = gl.contiguous()
            inputs = scale_counts(inputs.contiguous(), gate_inv, gl)
        gu = torch_npu.npu_grouped_matmul(
            [inputs], [gu_nz], group_list=gl, group_type=0, split_item=3, group_list_type=1,
        )[0]
        del inputs
        hid = clipped_swiglu_fast(gu)
        del gu
        if smooth:
            hid = scale_counts(hid.contiguous(), down_inv, gl)
        res = torch_npu.npu_grouped_matmul(
            [hid], [dn_nz], group_list=gl, group_type=0, split_item=3, group_list_type=1,
        )[0]
        del hid, gl, counts
        out[part] = combine(res, probs[part], inverse).to(x.dtype)
        del res, inverse
    pool.release(self, h)
    return out


@torch.no_grad()
def _run_head_rust_rr(self, x, probs, ids, h, pool=None):
    if pool is None or not getattr(pool, "is_rust_rr_engine", False):
        raise RuntimeError("MAGI2_RR_ENGINE=rust_w4a16_nz requires RustRedRomanW4A16Pool")
    if not len(x):
        return torch.empty_like(x)
    from inference.model.moe_route import combine, dispatch

    stream_ptr = 0 if getattr(pool, "use_opcmd", False) else torch.npu.current_stream(x.device).npu_stream
    head_idx = pool.acquire(self, h, stream_ptr)
    out = torch.empty_like(x)
    top_k = max(1, int(ids.shape[1]))
    max_tok = max(1, pool.max_chunk_m // top_k)
    step = min(_step_chunk(self, len(x)), max_tok)
    for start in range(0, len(x), max(1, step)):
        part = slice(start, start + step)
        inputs, counts, inverse = dispatch(x[part].to(torch.float16).contiguous(), ids[part], self.num_experts)
        gl = counts.to(device=x.device, dtype=torch.int64).contiguous()
        res = torch.empty_like(inputs)
        pool.exec_chunk_f16(head_idx, stream_ptr, inputs.contiguous(), gl, res, group_list_type=1)
        out[part] = combine(res, probs[part], inverse).to(x.dtype)
    pool.release(head_idx, stream_ptr)
    return out


def bind_moe(moe, name, root, desc, device, *, compute_dtype):
    moe.rr_dtype = compute_dtype
    valid = range(moe.head_start, min(moe.head_start + moe.local_heads, moe.num_heads))
    moe.rr_heads = nn.ModuleList(
        PackedHead(root, desc, name, moe, h, device, compute_dtype=compute_dtype) for h in valid
    )
    moe._run_head = MethodType(_run_head, moe)
    moe._experts = MethodType(_experts_rr, moe)


def layout(config, root, desc):
    from inference.model.magi2 import Magi2Transformer, MultiHeadMoE

    with torch.device("meta"):
        model = Magi2Transformer(config)
    owners = [(n, m) for n, m in model.named_modules() if isinstance(m, MultiHeadMoE)]
    keys = {name + "." + w for name, _ in owners for w in ("W_gate_up", "W_down")}
    if not owners or set(desc["banks"]) != keys:
        raise ValueError("MoE bank list disagrees with model")
    for _, m in owners:
        m.register_parameter("W_gate_up", None)
        m.register_parameter("W_down", None)
    # None triggers lazy initialization of the BF16 or W8 offload pool.
    model._expert_pool = False
    index = json.loads(confined(root, INDEX).read_text())["weight_map"]
    if set(index) != set(model.state_dict()):
        raise ValueError("dense state keys disagree with model")
    by_file = defaultdict(list)
    for key, file in index.items():
        by_file[confined(root, file)].append(key)
    return model, owners, by_file


@torch.no_grad()
def load_dense(model, by_file, device, dense8):
    from inference.infra.checkpoint import _read
    from inference.model.magi2 import GroupedLinear
    from inference.model.w8a8_dense import prepare_dense

    targets = model.state_dict(keep_vars=True)
    for path, names in sorted(by_file.items()):
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for key in names:
                expected = targets[key]
                t = _read(f, model, key, expected)
                if t.shape != expected.shape or t.dtype != expected.dtype:
                    raise ValueError(f"dense shape or type mismatch: {key}")
                parent, _, attr = key.rpartition(".")
                module = model.get_submodule(parent)
                t = t.to(device)
                if isinstance(expected, nn.Parameter):
                    t = nn.Parameter(t, requires_grad=False)
                setattr(module, attr, t)
                if (
                    dense8
                    and isinstance(module, GroupedLinear)
                    and t.dtype == torch.bfloat16
                ):
                    prepare_dense(module)
                del t


@torch.no_grad()
def load_model(config, ckpt_dir, device):
    from inference.infra import parallel
    from inference.utils import print_rank_0

    root, device = Path(ckpt_dir).resolve(), torch.device(device)
    engine = rr_engine_mode()
    ws = parallel.world_size()
    if engine in ("rust_w4a16_nz", "w4a16_nz"):
        if device.type != "npu" or ws not in (1, 2, 4, 8):
            raise ValueError(f"RedRoman {engine} requires 1, 2, 4, or 8 NPU ranks, got {ws}")
    elif device.type != "npu" or ws != 8:
        raise ValueError("RedRoman W4A16 resident backend requires 8 NPU ranks (or set MAGI2_RR_ENGINE=w4a16_nz)")
    dt, dense8 = settings()
    desc = manifest(root)
    if engine == "w4a16" and desc.get("smooth"):
        backend = os.getenv("MAGI2_RR_INV", "torch")
        if backend not in ("torch", "ascendc"):
            raise ValueError("MAGI2_RR_INV must be torch or ascendc")
        if backend == "ascendc":
            if dt != torch.float16:
                raise ValueError("MAGI2_RR_INV=ascendc requires MAGI2_RR_DTYPE=fp16")
            from g64_invop import load
            load()
        print_rank_0(f"[RedRoman] G64 inverse scaling={backend}")
    if engine == "rust_w4a16_nz" and (desc.get("smooth") or desc.get("input_matrices")):
        raise ValueError(f"MAGI2_RR_ENGINE={engine} requires rank-0 smooth=False RedRoman weights without input_matrices")
    if engine == "w4a16_nz":
        _validate_nz_checkpoint(desc)
    model, owners, by_file = layout(config, root, desc)
    model.pre_adapter.rope.to_empty(device=device)
    model.reset_buffers()
    load_dense(model, by_file, device, dense8)
    torch.npu.empty_cache()
    dense = sum(t.nbytes for t in (*model.parameters(), *model.buffers()))
    # Include NZ slices stored in lists, skipping slices already registered as buffers.
    registered = {id(t) for t in model.buffers()}
    dense += sum(t.nbytes for m in model.modules() for t in (getattr(m, "_nz_weights", None) or ())
                 if id(t) not in registered)
    if engine in ("rust_w4a16_nz", "w4a16_nz"):
        run_fn = _run_head_rust_rr if engine == "rust_w4a16_nz" else _run_head_fp16_nz
        for _, m in owners:
            if engine == "w4a16_nz":
                m._rr_smooth = desc["smooth"]
            m._run_head = MethodType(run_fn, m)
            m._experts = MethodType(_experts_rr, m)
        model._is_rust_rr = (engine == "rust_w4a16_nz")
        model._is_rr_fp16_nz = (engine == "w4a16_nz")
        model._rr_ckpt_dir = str(root)
        # Defer MoE pool allocation until AFTER Qwen + VAE offload!
        model._expert_pool = None
        if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
            raise RuntimeError("unmaterialized tensors after loading RedRoman dense weights")
        model._loaded_layer_info = dict(
            total_layers=config.num_layers, real_layers=config.num_layers, reused_layers=[],
            partial=False, quant_mode="int4_redroman", expert_dtype=str(dt), dense8=dense8,
            engine=engine, rust_moe=(engine == "rust_w4a16_nz"),
        )
        print_rank_0(
            f"[RedRoman-{engine}] EP{ws} dense8={dense8}, dense={dense / 2**30:.3f} GiB, "
            f"W4A16->FP16-NZ exact (MoE pool deferred until after Qwen/VAE offload)"
        )
        return model.eval().requires_grad_(False)

    print_rank_0(
        f"[RedRoman] dense8={dense8}, dense={dense / 2**30:.3f} GiB, W4A16 {dt}, resident"
    )
    used = heads = 0
    for i, (name, m) in enumerate(owners, 1):
        bind_moe(m, name, root, desc, device, compute_dtype=dt)
        used += sum(t.nbytes for t in m.rr_heads.buffers())
        heads += len(m.rr_heads)
        if i % 6 == 0 or i == len(owners):
            print_rank_0(
                f"[RedRoman] {i}/{len(owners)} MoE layers, {heads} heads, {used / 2**30:.3f} GiB/rank"
            )
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise RuntimeError("unmaterialized tensors after loading RedRoman weights")
    model._rr_resident_heads = heads
    model._loaded_layer_info = dict(
        total_layers=config.num_layers, real_layers=config.num_layers, reused_layers=[],
        partial=False, quant_mode="int4_redroman", expert_dtype=str(dt), dense8=dense8,
    )
    return model.eval().requires_grad_(False)
