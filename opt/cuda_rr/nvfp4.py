"""NVFP4-H32 expert layout, streaming loader and routed W4A4 projections."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import NamedTuple
import warnings

import torch
from safetensors import safe_open

from magi2_int4.convert import AUDIO, INDEX, confined
from quant.nvfp4 import FORMAT, MANIFEST, dequantize_fp4, quantize_fp4, rotate_h32
from .streaming import Layout, SlabHead, _storage

MODES = ("none", "head025", "head050", "expert025", "expert050")
_DEFAULTS = ("head025", "none")


def settings():
    gu = os.getenv("MAGI2_NVFP4_SMOOTH_GU", _DEFAULTS[0])
    dn = os.getenv("MAGI2_NVFP4_SMOOTH_DN", _DEFAULTS[1])
    if gu not in MODES or dn not in MODES:
        raise ValueError(f"Unknown NVFP4 smoothing mode, expected one of {MODES}")
    if os.getenv("MAGI2_NVFP4_BACKEND", "auto") not in ("auto", "native", "reference"):
        raise ValueError("MAGI2_NVFP4_BACKEND must be auto, native or reference")
    return gu, dn


def manifest(root):
    doc = json.loads(confined(root, MANIFEST).read_text())
    if (doc.get("format") != FORMAT or doc.get("hadamard") != 32 or doc.get("block_size") != 16
            or doc.get("smooth_gu") not in MODES or doc.get("smooth_dn") not in MODES):
        raise ValueError(f"Expected {FORMAT} with valid smoothing modes")
    return doc


def layout_for(e, d, k, desc):
    fields, offset = [], 0
    for key, out, width, mode in (("W_gate_up", 2*d, k, desc["smooth_gu"]),
                                  ("W_down", k, d, desc["smooth_dn"])):
        tensors = [("q", (e, out, width//2), torch.uint8),
                   ("scale", (e, out, width//16), torch.uint8),
                   ("global_scale", (e,), torch.float32)]
        if mode != "none":
            tensors.append(("inv", (1 if mode.startswith("head") else e, width), torch.bfloat16))
        for name, shape, dtype in tensors:
            length = torch.Size(shape).numel() * dtype.itemsize
            offset = (offset+15)//16*16
            fields.append((key, name, shape, dtype, dtype, offset, length))
            offset += length
    return Layout(tuple(fields), offset)


class NVBank(NamedTuple):
    q: torch.Tensor
    scale: torch.Tensor
    global_scale: torch.Tensor
    inv: torch.Tensor | None = None


class NVHead(SlabHead):
    nvfp4 = True

    def unpack_views(self, slab):
        data = self.layout.views(slab)
        return NVBank(**data["W_gate_up"]), NVBank(**data["W_down"]), None


def _visit(root, filename, tensors, *, check_only=False, reader=None):
    path = confined(root, filename)
    with safe_open(str(path), framework="pt", device="cpu") as f:
        if set(f.keys()) != tensors.keys():
            raise ValueError(f"NVFP4 field mismatch in {filename}")
        for field, target in tensors.items():
            view = f.get_slice(field)
            if list(target.shape) != view.get_shape() or view.get_dtype() != {
                    torch.uint8:"U8", torch.bfloat16:"BF16", torch.float32:"F32"}[target.dtype]:
                raise ValueError(f"NVFP4 shape/dtype mismatch in {filename}/{field}")
            if check_only:
                continue
            if reader and field == "q":
                reader(path, target, 0, len(target))
            else:
                target.copy_(f.get_tensor(field))
            if field == "global_scale" and (not torch.isfinite(target).all() or (target < 0).any()):
                raise ValueError(f"Invalid global scales in {filename}")
            if field == "inv" and (not torch.isfinite(target).all() or (target <= 0).any()):
                raise ValueError(f"Invalid inverse scales in {filename}")


def _file(desc, key, e, n, k, head, num_heads):
    bank = desc["banks"][key]
    if bank["shape"] != [num_heads*e,n,k] or len(bank["parts"]) != num_heads:
        raise ValueError(f"Invalid head geometry for {key}")
    a, b, name = bank["parts"][head]
    if a != e*head or b != a+e:
        raise ValueError(f"Invalid head boundaries for {key}")
    return name


def audit(root):
    """Check the complete production checkpoint without moving weights to CUDA."""
    root = Path(root).resolve()
    doc = manifest(root)
    expected = {f"block.layers.{layer}.mlp.moe_mlp.W_{suffix}"
                for layer in range(2,38) for suffix in ("gate_up","down")}
    if set(doc["banks"]) != expected:
        raise ValueError("NVFP4 needs all 72 expert banks")
    layout = layout_for(256,2048,512,doc)
    views = layout.views(torch.empty(layout.nbytes, device="meta", dtype=torch.uint8))
    files = set()
    for key in sorted(expected):
        suffix = key.rsplit(".", 1)[1]
        n,k = (4096,512) if suffix=="W_gate_up" else (512,2048)
        for h in range(16):
            filename = _file(doc,key,256,n,k,h,16)
            if filename in files:
                raise ValueError(f"Repeated NVFP4 shard {filename}")
            files.add(filename)
            _visit(root,filename,views[suffix],check_only=True)
    dense = json.loads(confined(root,INDEX).read_text())["weight_map"]
    if len(dense) != 784 or expected.intersection(dense):
        raise ValueError("Invalid NVFP4 dense index")
    for name in sorted(set(dense.values())):
        with safe_open(str(confined(root,name)), framework="pt") as f:
            if set(f.keys()) != {k for k,v in dense.items() if v==name}:
                raise ValueError(f"Incorrect dense keys in {name}")
    with safe_open(str(confined(root,AUDIO)), framework="pt") as f:
        if not f.keys():
            raise ValueError("Empty audio latent statistics")
    return dict(format=FORMAT, expert_shards=len(files), smooth_gu=doc["smooth_gu"], smooth_dn=doc["smooth_dn"])


def read_head(root, desc, name, moe, head, dtype, *, pin=False, reader=None):
    e,d,k = moe.num_experts, moe.d_expert, moe.d_head
    layout = layout_for(e,d,k,desc)
    slab = _storage(layout.nbytes, pin)
    views = layout.views(slab)
    for key,n,width in (("W_gate_up",2*d,k), ("W_down",k,d)):
        filename = _file(desc,name+"."+key,e,n,width,head,moe.num_heads)
        _visit(root,filename,views[key],reader=reader)
    return NVHead(layout,slab,torch.bfloat16)


def _reference_pack(x, inv, experts):
    if len(x) > 2048:
        # Bound FP32 and unpacked intermediates even for the expanded Down input.
        parts = [_reference_pack(x[i:i+2048], inv, None if experts is None else experts[i:i+2048])
                 for i in range(0, len(x), 2048)]
        return tuple(torch.cat(fields) for fields in zip(*parts))
    if inv is not None:
        x = x * (inv if len(inv)==1 else inv.index_select(0, experts))
    q, scale, gain = quantize_fp4(rotate_h32(x.to(torch.bfloat16))[:, None, :])
    return q[:,0], scale[:,0], gain


def _reference_mm(a, bank, counts):
    """Decode one active expert at a time. Keep FP4 activation rounding on all GPUs."""
    q, scale, gain = a
    out = torch.empty((len(q), bank.q.shape[1]), device=q.device, dtype=torch.bfloat16)
    offset = 0
    for e, rows in enumerate(counts.tolist()):
        if rows:
            i = slice(e,e+1)
            w = dequantize_fp4(bank.q[i],bank.scale[i],bank.global_scale[i])[0]
            for start in range(offset, offset+rows, 2048):
                sl = slice(start, min(offset+rows,start+2048))
                x = dequantize_fp4(q[sl,None],scale[sl,None],gain[sl])[:,0]
                out[sl] = x @ w.T
            offset += rows
    if offset != len(q):
        raise ValueError("NVFP4 expert routing count mismatch")
    return out


_disabled = set()


def _project(x, bank, counts, tokens=None):
    # Head-shared smoothing can quantize each input token once, before top-k expansion.
    experts = None
    if bank.inv is not None and len(bank.inv) != 1:
        if tokens is not None:
            x = x.index_select(0,tokens)
            tokens = None
        experts = torch.repeat_interleave(torch.arange(len(counts), device=x.device),
                                          counts.to(x.device), output_size=len(x))
    mode = os.getenv("MAGI2_NVFP4_BACKEND", "auto")
    if mode not in ("auto", "native", "reference"):
        raise ValueError("Unknown NVFP4 backend")
    native = mode != "reference" and (mode=="native" or x.device not in _disabled)
    if native:
        try:
            if (not x.is_cuda or torch.cuda.get_device_capability(x.device) not in ((10,0),(12,0))
                    or torch.version.hip):
                raise RuntimeError("Native NVFP4 requires NVIDIA SM100 or SM120")
            from ._nvfp4_pack import pack_rows
            from ._nvfp4_triton import grouped_mm
            a = pack_rows(x.to(torch.bfloat16).contiguous(), bank.inv, experts)
            if tokens is not None:
                a = tuple(t.index_select(0,tokens) for t in a)
            return grouped_mm(*a,bank.q,bank.scale,bank.global_scale,counts)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            if mode=="native" or "CUDA error" in str(exc):
                raise
            warnings.warn(f"NVFP4 native path unavailable on {x.device}, using slow W4A4 reference: {exc}",
                          stacklevel=2)
            _disabled.add(x.device)
    a = _reference_pack(x, bank.inv, experts)
    if tokens is not None:
        a = tuple(t.index_select(0,tokens) for t in a)
    return _reference_mm(a,bank,counts)


def run_chunk(x, probs, ids, gate, down, num_experts, dt, out_dtype):
    from inference.model.cuda_fusions import swiglu7_bf16
    from inference.model.moe_route import _route, combine
    tokens, counts, inverse = _route(x, ids, num_experts)
    gu = _project(x,gate,counts,tokens)
    hidden = swiglu7_bf16(gu)
    del gu
    result = _project(hidden,down,counts)
    del hidden
    return combine(result,probs,inverse).to(out_dtype)
