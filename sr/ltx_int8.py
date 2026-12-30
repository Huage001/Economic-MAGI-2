"""LTX 1.6.3 stage and prompt adapters for Comfy INT8 ConvRot checkpoints."""

from __future__ import annotations

import json
import os
import warnings
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn

from ltx_core.loader.attention_ops import set_attention_module_op
from ltx_core.loader.checkpoint import CheckpointReader
from ltx_core.loader.helpers import assign_state_dict
from ltx_core.loader.shell import create_shell, materialize_nonpersistent_buffers, validate_bound_model
from ltx_core.loader.simple_builder import SimpleBuilder
from ltx_core.model.transformer import LTXV_MODEL_COMFY_RENAMING_MAP, LTXModelConfigurator


@lru_cache(maxsize=8)
def _rotation(size, device, dtype):
    # Comfy ConvRot uses this particular order and sign convention.
    base = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        device="cpu", dtype=torch.float32,
    )
    h = base
    while h.shape[0] < size:
        h = torch.kron(h, base)
    return (h / size**0.5).to(device=device, dtype=dtype)


def _dynamic_quant(x, peak=None):
    """One symmetric activation scale per token, including all TP channels."""
    if peak is None:
        peak = x.abs().amax(-1, keepdim=True)
    scale = peak.float().clamp_min(1e-20).div_(127.0)
    # Do not mutate the caller's tensor when it is already FP32.
    q = (x.float() / scale).round_().clamp_(-127, 127).to(torch.int8)
    return q.contiguous(), scale


_FAILED_FUSIONS = set()


def _convrot_mode():
    mode = os.getenv("LTX_CONVROT_FUSED", "auto").lower()
    if mode not in ("0", "1", "auto"):
        raise ValueError("LTX_CONVROT_FUSED must be 0, 1 or auto")
    return mode


def _fused_convrot256(x, group_size, *, quantize):
    if (group_size != 256 or not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16)
            or not 0 < x.size(1) <= 16384 or x.size(1) % 256):
        return None
    mode = _convrot_mode()
    key = (x.device, x.dtype, x.size(1), quantize)
    if mode == "0" or (mode == "auto" and key in _FAILED_FUSIONS):
        return None
    try:
        if torch.cuda.get_device_capability(x.device)[0] < 8:
            raise RuntimeError("The LTX ConvRot Triton kernel requires SM80 or newer")
        from ltx_convrot import convrot256

        return convrot256(x, quantize=quantize)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        if mode == "1" or "CUDA error" in str(exc):
            raise
        _FAILED_FUSIONS.add(key)
        warnings.warn(f"LTX ConvRot fusion unavailable for {key}, using PyTorch: {exc}",
                      RuntimeWarning, stacklevel=2)
        return None


# Keep the lifetime to a single attention call, including nested/failed forwards.
# Threads handling distinct requests must never see another call's activations.
_QUANT_SCOPES = ContextVar("ltx_attention_quantization", default=())


def _enter_quant_scope(module, args):
    budget = int(os.getenv("LTX_SHARED_QUANT_MIB", "512")) * 2**20
    if os.getenv("LTX_SHARED_QUANT", "1") == "0":
        budget = 0
    _QUANT_SCOPES.set(_QUANT_SCOPES.get() + ((module, budget, {}),))


def _exit_quant_scope(module, args, output):
    stack = _QUANT_SCOPES.get()
    if stack and stack[-1][0] is module:
        _QUANT_SCOPES.set(stack[:-1])
        stack[-1][2].clear()


def _attach_attention_quant_cache(model):
    count = 0
    for module in model.modules():
        if hasattr(module, "_ltx_shared_projections"):
            continue
        # Only these full-input (column-parallel) projections can share. A
        # row-parallel output has its own collective and quantization rules.
        projections = (getattr(module, name, None) for name in ("to_q", "to_k", "to_v", "to_gate_logits"))
        shared = frozenset(p for p in projections if type(p) is Int8ConvRotLinear)
        if len(shared) < 2:
            continue
        module._ltx_shared_projections = shared
        module.register_forward_pre_hook(_enter_quant_scope, prepend=True)
        module.register_forward_hook(_exit_quant_scope, prepend=True, always_call=True)
        count += 1
    return count


def _chunked_int_mm(q, w):
    # Each slice has an exact integer sum below 2**24. INT32 accumulation
    # between slices keeps long FFN reductions exact, even above this bound.
    acc = torch.zeros((len(q), w.size(1)), device=q.device, dtype=torch.int32)
    with torch.autocast(q.device.type, enabled=False):
        for a, b in zip(q.split(512, dim=1), w.split(512, dim=0)):
            acc.add_((a.float() @ b.float()).int())
    return acc


def _int_mm(q, w):
    """INT8 [M,K] @ [K,N] -> INT32. Small gates and tail rows are padded locally."""
    if q.device.type == "cpu":
        return q.int() @ w.int()
    if q.device.type != "cuda":
        raise ValueError(f"Unsupported W8A8 device {q.device}")
    if hasattr(torch, "_int_mm") and os.getenv("LTX_INT8_MM", "1") != "0":
        m, k = q.shape
        n = w.shape[1]
        # Align to tensor-core dimensions and handle M<=16 on older builds.
        pm, pk, pn = max(32, (m+15)//16*16)-m, (-k)%16, (-n)%16
        a = torch.nn.functional.pad(q, (0, pk, 0, pm)) if pm or pk else q
        b = torch.nn.functional.pad(w, (0, pn, 0, pk)) if pn or pk else w
        try:
            return torch._int_mm(a, b)[:m, :n].contiguous()
        except torch.cuda.OutOfMemoryError:
            raise
        except (NotImplementedError, RuntimeError) as exc:
            if not any(word in str(exc).lower() for word in ("support", "cublas_status_invalid_value", "not implemented")):
                raise
            warnings.warn("CUDA INT8 GEMM unavailable, using chunked FP32 products with INT32 accumulation",
                          RuntimeWarning, stacklevel=2)
    return _chunked_int_mm(q, w)


class Int8ConvRotLinear(nn.Module):
    """INT8 weights in checkpoint order and one FP32 scale per output channel."""

    def __init__(self, linear, settings):
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        if settings.get("format") != "int8_tensorwise":
            raise ValueError(f"Unsupported Comfy quantization {settings}")
        self.group_size = 0
        if settings.get("convrot", False):
            size = settings.get("convrot_groupsize", settings.get("group_size", 256))
            if (type(size) is not int or size < 4 or size & (size - 1)
                    or size.bit_length() % 2 != 1 or self.in_features % size):
                raise ValueError(f"Invalid ConvRot group {size} for input width {self.in_features}")
            self.group_size = size
        self.register_buffer("weight", torch.empty_like(linear.weight, device="meta", dtype=torch.int8))
        self.register_buffer("weight_scale", torch.empty(self.out_features, device="meta", dtype=torch.float32))
        self.bias = linear.bias
        self._weight_kn_packed = False

    def pack_cuda_(self):
        """Keep a single contiguous [K,N] INT8 copy for GEMM and NCCL."""
        if self.weight.is_cuda and not self._weight_kn_packed:
            self._buffers["weight"] = self.weight.t().contiguous()
            self._weight_kn_packed = True

    def pack_npu_(self, *, use_nz=False):
        """Compatibility for older callers. CUDA always uses a dense matrix."""
        self.pack_cuda_()

    def _weight_kn(self):
        return self.weight if self._weight_kn_packed else self.weight.t()

    def _rotate(self, x):
        if not self.group_size:
            return x
        h = _rotation(self.group_size, x.device, x.dtype)
        return (x.reshape(-1, self.group_size) @ h).reshape(-1, self.in_features)

    def _dequant(self, acc, scale, dtype):
        y = acc.float().mul_(scale).mul_(self.weight_scale).to(dtype)
        return y if self.bias is None else y + self.bias

    def _quantize(self, x):
        fused = _fused_convrot256(x, self.group_size, quantize=True)
        return fused if fused is not None else _dynamic_quant(self._rotate(x))

    def _matmul(self, q, scale, dtype):
        return self._dequant(_int_mm(q, self._weight_kn()), scale, dtype)

    def _project(self, x):
        return self._matmul(*self._quantize(x), x.dtype)

    def _shared_chunks(self, x, chunk):
        stack = _QUANT_SCOPES.get()
        if not stack or not x.numel():
            return None
        module, budget, cache = stack[-1]
        if budget <= 0 or self not in module._ltx_shared_projections:
            return None
        version = None if x.is_inference() else x._version
        key = (id(x), x.data_ptr(), x.shape, x.stride(), x.dtype, x.device, version, self.group_size, chunk)
        if key not in cache:
            # One INT8 value per element plus one FP32 scale per row. Skip
            # caching oversized sequences so the streaming chunk limit holds.
            size = x.numel() + 4 * (x.numel() // self.in_features)
            if size + sum(entry[2] for entry in cache.values()) > budget:
                return None
            rows = x.reshape(-1, self.in_features)
            chunks = [self._quantize(part) for part in rows.split(chunk)]
            cache[key] = (x, chunks, size)  # Prevent pointer reuse within the forward.
        return cache[key][1]

    def forward(self, x):
        if x.shape[-1] != self.in_features:
            raise ValueError(f"Expected input width {self.in_features}, got {x.shape[-1]}")
        chunk = int(os.getenv("LTX_INT8_CHUNK", "4096" if x.is_cuda else "8192"))
        if chunk < 1:
            raise ValueError("LTX_INT8_CHUNK must be positive")
        chunks = self._shared_chunks(x, chunk)
        if chunks is not None:
            if len(chunks) == 1:
                y = self._matmul(*chunks[0], x.dtype)
            else:
                y = x.new_empty((x.numel() // self.in_features, self.out_features))
                for i, (q, scale) in enumerate(chunks):
                    y[i*chunk:(i+1)*chunk] = self._matmul(q, scale, x.dtype)
            return y.reshape(*x.shape[:-1], self.out_features)
        rows = x.reshape(-1, self.in_features)
        # Bound the rotated BF16 and dynamic INT8 temporaries for large video FFNs.
        if 0 < len(rows) <= chunk:
            y = self._project(rows)
        else:
            y = x.new_empty((len(rows), self.out_features))
            for start in range(0, len(rows), chunk):
                y[start:start + chunk] = self._project(rows[start:start + chunk])
        return y.reshape(*x.shape[:-1], self.out_features)


def _mapped_keys(raw_keys, operations):
    names = {}
    for raw in raw_keys:
        key = raw
        for op in operations:
            key = op.apply_to_key(key)
            if key is None:
                break
        if key is not None:
            if key in names:
                raise ValueError(f"Duplicate checkpoint destination {key}")
            names[key] = raw
    return names


def _install_linears(model, names, info, read):
    count = rotated = 0
    for key, value in model.state_dict().items():
        if key not in names:
            raise ValueError(f"Missing LTX tensor {key}")
        shape, stored = info[names[key]]
        if shape != value.shape:
            raise ValueError(f"LTX shape mismatch for {key}, expected {value.shape}, found {shape}")
        if stored != torch.int8:
            if stored.is_floating_point != value.is_floating_point():
                raise ValueError(f"Unexpected dtype {stored} for {key}")
            continue
        name, _, leaf = key.rpartition(".")
        linear = model.get_submodule(name)
        if leaf != "weight" or not isinstance(linear, nn.Linear):
            raise ValueError(f"Unexpected INT8 tensor {key}")
        for suffix in (".weight_scale", ".comfy_quant"):
            if name + suffix not in names:
                raise ValueError(f"Missing {name + suffix} for INT8 weight")
        scale_shape, scale_type = info[names[name + ".weight_scale"]]
        if not scale_type.is_floating_point or scale_shape.numel() != linear.out_features:
            raise ValueError(f"Expected one scale per output channel for {name}")
        payload = read(name + ".comfy_quant")
        if payload.dtype != torch.uint8 or payload.ndim != 1:
            raise ValueError(f"Malformed Comfy settings for {name}")
        quant = Int8ConvRotLinear(linear, json.loads(bytes(payload.tolist())))
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent), child, quant)
        count += 1
        rotated += bool(quant.group_size)
    if not count:
        raise ValueError("No INT8 linear weights in the selected LTX component")
    return count, rotated


@dataclass(frozen=True, slots=True)
class ConvRotBuilder(SimpleBuilder):
    # DiffusionStage 1.6.3 supplies device but omits dtype in _build_transformer.
    compute_dtype: torch.dtype = torch.bfloat16
    tensor_parallel: bool = False

    def build(self, device=None, dtype=None, dst=None, **kwargs):
        if self.loras or dst is not None:
            raise ValueError("Use distilled ConvRot weights without extra LoRAs or shared storage")
        device = torch.device(device or "cpu")
        dtype = dtype or self.compute_dtype
        if device.type == "cuda" and dtype != torch.bfloat16:
            raise ValueError("The CUDA LTX W8A8 stage expects torch.bfloat16")
        with CheckpointReader.open(self.paths) as reader:
            meta = reader.read_checkpoint_metadata()
            model = create_shell(self.configurator, meta, self.module_ops).shell.requires_grad_(False)
            sources, info = reader.scan()
            offsets = reader.source_offsets()
            names = _mapped_keys(sources, self.sd_ops)

            def read(key):
                raw = names[key]
                return reader.read(sources[raw], raw)

            count, rotated = _install_linears(model, names, info, read)
            slices = {}
            if self.tensor_parallel:
                import torch.distributed as dist
                from ltx_tp import shard_model
                from ltx_tp_linear import column, row

                if not dist.is_initialized() or dist.get_world_size() < 2:
                    raise ValueError("TP needs a multi-rank process group")
                slices = shard_model(model, dist.group.WORLD, column, row)
                if not slices:
                    raise RuntimeError("No TP weights were sharded")
            state = {}
            # Read in file order. Only the current tensor needs a temporary CPU allocation.
            for key in sorted(model.state_dict(), key=lambda k: (sources[names[k]], offsets[names[k]])):
                value = read(key)
                if key.endswith(".weight_scale"):
                    value = value.float().reshape(-1)
                    if not torch.isfinite(value).all() or (value < 0).any():
                        raise ValueError(f"Invalid INT8 scale for {key}")
                elif value.is_floating_point():
                    value = value.to(dtype)
                if key in slices:
                    value = value.narrow(*slices[key]).contiguous()
                state[key] = value.to(device)
                del value
            if self.tensor_parallel:
                size = sum(v.numel() * v.element_size() for v in state.values())
                print(f"[LTX-TP rank={dist.get_rank()}] tensors sharded={len(slices)} "
                      f"local_weights={size/2**30:.4f} GiB", flush=True)
        assign_state_dict(model, state)
        del state  # Let prepack release the unpacked weights one linear at a time.
        materialize_nonpersistent_buffers(model, device)
        validate_bound_model(model)
        prepack = device.type == "cuda" and os.getenv("LTX_INT8_PREPACK", "1") == "1"
        if prepack:
            for mod in model.modules():
                if isinstance(mod, Int8ConvRotLinear):
                    mod.pack_cuda_()
            torch.cuda.empty_cache()
        shared = _attach_attention_quant_cache(model)
        print(
            f"[LTX] {type(model).__name__} on {device}, {count} W8A8 linears, {rotated} ConvRot"
            f" (prepack={prepack}, convrot_mode={_convrot_mode()}, shared_attention_hooks={shared})",
            flush=True,
        )
        return model.eval()


def make_stage(transformer_path, dtype, device):
    """Pass as ltx_stage.refine(stage_factory=make_stage)."""
    from ltx_pipelines.utils.blocks import DiffusionStage

    builder = ConvRotBuilder(
        LTXModelConfigurator, (Path(transformer_path),), (LTXV_MODEL_COMFY_RENAMING_MAP,),
        compute_dtype=dtype, tensor_parallel=(os.getenv("LTX_PARALLEL", "sp").lower() == "tp"
                         and torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1),
    )
    return DiffusionStage(builder, dtype, torch.device(device))


def prepare_prompt_encoder(encoder, attention=None):
    """Use W8A8 for both Comfy connectors while preserving Gemma's own builder."""
    base = encoder._embeddings_processor_builder
    operations = base.module_ops
    if attention is not None:
        operations += (set_attention_module_op(attention, masked_attention=attention),)
    encoder._embeddings_processor_builder = ConvRotBuilder(
        base.configurator, base.paths, base.sd_ops, operations, registry=base.registry,
    )
    return encoder
