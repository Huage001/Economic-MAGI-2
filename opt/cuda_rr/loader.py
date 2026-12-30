"""RedRoman s4-g64 loader adapted for CUDA and the MAGI-2 chain.

Each rank owns complete MoE heads. cuda_stream defers staging until the
non-expert models have established their memory budgets.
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

from .kernels import activation_bits, grouped_ffn


def manifest(root):
    path = confined(root, MANIFEST)
    if not path.is_file():
        raise FileNotFoundError(f"INT4 checkpoint incomplete, missing {path}")
    desc = json.loads(path.read_text())
    if (
        desc["format"] != FORMAT
        or type(desc["rank"]) is not int
        or desc["rank"] != 0
        or type(desc["smooth"]) is not bool
    ):
        raise ValueError("expected rank-0 RedRoman s4-g64-v1")
    return desc


def _slice(root, desc, key, shape, first, count, device):
    meta = desc["banks"][key]
    total, n, k = shape
    if meta["shape"] != list(shape) or first < 0 or count <= 0 or first + count > total:
        raise ValueError(f"{key}: bad head geometry")
    bank = Bank(count, n, k, 0, desc["smooth"], device=device)
    _fill_bank(root, desc, key, shape, first, count, dict(bank.named_buffers()))
    return bank


def _fill_bank(root, desc, key, shape, first, count, fields, *, reader=None):
    meta = desc["banks"][key]
    total, n, k = shape
    if meta["shape"] != list(shape) or first < 0 or count <= 0 or first + count > total:
        raise ValueError(f"{key}: bad head geometry")
    cursor = 0
    for a, b, filename in meta["parts"]:
        if cursor != a or not a < b <= total:
            raise ValueError(f"{key}: invalid expert intervals")
        cursor = b
        lo, hi = max(a, first), min(b, first + count)
        if lo >= hi:
            continue
        path = confined(root, filename)
        with safe_open(str(path), framework="pt", device="cpu") as f:
            if set(f.keys()) != set(fields):
                raise ValueError(f"{filename}: invalid fields")
            for field, dest in fields.items():
                view = f.get_slice(field)
                if view.get_shape() != [b - a, *dest.shape[1:]]:
                    raise ValueError(f"{filename}: invalid {field} shape")
                src_dtype = torch.uint8 if field == "q" else torch.bfloat16
                if view.get_dtype() != ("U8" if field == "q" else "BF16"):
                    raise ValueError(f"{filename}: invalid {field} dtype")
                target = dest[lo - first : hi - first]
                if reader is not None and field == "q":
                    reader(path, target, lo-a, b-a)
                else:
                    part = view[lo - a : hi - a]
                    if part.dtype != src_dtype:
                        raise ValueError(f"{filename}: invalid {field} dtype")
                    if field == "inv" and (not torch.isfinite(part).all() or (part <= 0).any()):
                        raise ValueError(f"{filename}: invalid inverse smoothing factors for {key}")
                    target.copy_(part)
    if cursor != total:
        raise ValueError(f"{key}: incomplete bank")


class PackedInt4Bank(nn.Module):
    """Native uint8 [E, K//64, N, 32] and one scale per 64 input channels."""

    def __init__(self, packed: torch.Tensor, scale: torch.Tensor, inv: torch.Tensor | None = None):
        super().__init__()
        self.register_buffer("w", packed)
        self.register_buffer("scale", scale)
        self.register_buffer("inv", inv)

    def staged(self, device):
        """Create only the device view for this call. Never mutate the host bank."""
        return PackedInt4Bank(
            self.w.to(device=device, non_blocking=True),
            self.scale.to(device=device, non_blocking=True),
            self.inv.to(device=device, non_blocking=True) if self.inv is not None else None,
        )


def _read_bank(root, desc, key, shape, first, count, device, compute_dtype):
    # Copy the selected intervals directly into final device storage. No host
    # repack and no FP16 expert expansion during model loading or SR restore.
    bank = _slice(root, desc, key, shape, first, count, device)
    inv = bank.inv.float() if bank.smooth else None
    return PackedInt4Bank(bank.q, bank.scale.to(compute_dtype), inv)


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
            return _read_bank(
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
    from inference.model.moe_route import combine, dispatch

    # SmoothQuant inverse scales are expert-specific. Preserve the original
    # activation precision until scaling in this case.
    rows = xp if gate.inv is not None else xp.to(dt)
    inputs, counts, inverse = dispatch(rows.contiguous(), idp, num_experts)
    del rows
    res = grouped_ffn(inputs, counts, gate, down)
    del inputs, counts
    return combine(res, pp, inverse).to(out_dtype)


@torch.no_grad()
def _run_head(self, x, probs, ids, h, pool=None):
    if pool is not None and not getattr(pool, "is_rr_pool", False):
        raise RuntimeError("INT4 requires the BF16/W8 expert pool to be disabled")
    head = self.rr_heads[h]
    gate, down, transform = pool.take(head) if pool is not None else head.for_device(x.device)
    if not len(x):
        if pool is not None:
            pool.release(head)
        return torch.empty_like(x)
    if transform is not None:
        x = x @ transform.to(dtype=x.dtype)
    args = gate, down, self.num_experts, head.compute_dtype, x.dtype
    step = _step_chunk(self, len(x))
    run = _run_w4a16_chunk
    if getattr(head, "nvfp4", False):
        from .nvfp4 import run_chunk as run
    if step >= len(x):
        out = run(x, probs, ids, *args)
    else:
        out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        for start in range(0, len(x), step):
            part = slice(start, start + step)
            out[part] = run(x[part], probs[part], ids[part], *args)
    if pool is not None:
        pool.release(head)
    return out


@torch.no_grad()
def _experts_rr(self, x, probs, ids, pool=None):
    if x.device.type == "cuda" and os.getenv("MAGI2_MOE_ROUTE", "auto") == "cpu":
        ids = ids.cpu().long()
    out = torch.empty_like(x)
    for h in range(self.local_heads):
        if self.head_start + h >= self.num_heads:
            out[:, h].zero_()
        else:
            out[:, h] = self._run_head(x[:, h], probs[h], ids[h], h, pool)
    return out


def settings():
    if activation_bits() == 4 and (os.getenv("MAGI2_QUANT") == "nvfp4" or
            os.getenv("MAGI2_RR_ENGINE", "cuda_stream").strip().lower() != "cuda_stream"):
        raise ValueError("G64 W4A4 requires the int4 cuda_stream engine")
    if os.getenv("MAGI2_RR_ENGINE", "cuda_stream").strip().lower() not in ("cuda_stream", "w4a16"):
        raise ValueError("MAGI2_RR_ENGINE must be cuda_stream or w4a16")
    for key, expected in (("MAGI2_RR_MODE", "resident"), ("MAGI2_RR_BITS", "16")):
        if os.getenv(key, expected).strip().lower() != expected:
            raise ValueError(f"This INT4 backend requires {key}={expected}")
    dtype = os.getenv("MAGI2_RR_DTYPE", "fp16").strip().lower()
    if dtype not in ("fp16", "bf16"):
        raise ValueError("MAGI2_RR_DTYPE must be fp16 or bf16")
    dense8 = os.getenv("MAGI2_W8A8_DENSE", "1")
    if dense8 not in ("0", "1"):
        raise ValueError("MAGI2_W8A8_DENSE must be 0 or 1")
    if os.getenv("MAGI2_QUANT") == "nvfp4":
        from .nvfp4 import settings as nv_settings
        nv_settings()
        if os.getenv("MAGI2_RR_ENGINE", "cuda_stream").strip().lower() != "cuda_stream":
            raise ValueError("NVFP4 requires the cuda_stream engine")
        return torch.bfloat16, dense8 == "1"
    return (torch.float16 if dtype == "fp16" else torch.bfloat16), dense8 == "1"


def bind_moe(moe, name, root, desc, device, *, compute_dtype):
    if compute_dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("W4A16 requires FP16 or BF16 activations")
    bind_methods(moe, compute_dtype)
    valid = range(moe.head_start, min(moe.head_start + moe.local_heads, moe.num_heads))
    moe.rr_heads = nn.ModuleList(
        PackedHead(root, desc, name, moe, h, device, compute_dtype=compute_dtype) for h in valid
    )


def bind_methods(moe, compute_dtype):
    moe.rr_dtype = compute_dtype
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
    engine = os.getenv("MAGI2_RR_ENGINE", "cuda_stream").strip().lower()
    supported = (8,) if engine == "w4a16" else (1, 2, 4, 8)
    if device.type != "cuda" or parallel.world_size() not in supported:
        raise ValueError(f"RedRoman {engine} requires CUDA ranks in {supported}")
    dt, dense8 = settings()
    nvfp4 = os.getenv("MAGI2_QUANT") == "nvfp4"
    if nvfp4:
        from .nvfp4 import manifest as nv_manifest
        desc = nv_manifest(root)
    else:
        desc = manifest(root)
    if not nvfp4 and activation_bits() == 4:
        from ._s4 import prepare
        prepare(device)
    model, owners, by_file = layout(config, root, desc)
    model._is_nvfp4 = nvfp4
    model.pre_adapter.rope.to_empty(device=device)
    model.reset_buffers()
    load_dense(model, by_file, device, dense8)
    torch.cuda.empty_cache()
    dense = sum(t.nbytes for t in (*model.parameters(), *model.buffers()))
    label = "NVFP4-H32 W4A4" if nvfp4 else f"RedRoman W4A{activation_bits()}"
    print_rank_0(f"[{label}] dense8={dense8}, dense={dense / 2**30:.3f} GiB, output={dt}, {engine}")
    if engine == "cuda_stream":
        model._rr_pending = (root, desc, owners, dt)
    else:
        for name, m in owners:
            bind_moe(m, name, root, desc, device, compute_dtype=dt)
        model._rr_resident_heads = sum(len(m.rr_heads) for _, m in owners)
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise RuntimeError("unmaterialized tensors after loading RedRoman weights")
    model._loaded_layer_info = dict(
        total_layers=config.num_layers, real_layers=config.num_layers, reused_layers=[],
        partial=False, moe_format="nvfp4" if nvfp4 else f"s4-g64-w4a{activation_bits()}",
        quant_mode="nvfp4" if nvfp4 else "int4_redroman", engine=engine, expert_dtype=str(dt), dense8=dense8,
    )
    if not nvfp4:
        model._loaded_layer_info.update(smooth=desc["smooth"], smooth_alpha=desc.get("smooth_alpha"),
                                        mse_fit=bool(desc.get("mse_fit", False)))
    return model.eval().requires_grad_(False)
