"""LTX 1.6.3 stage and prompt adapters for Comfy INT8 ConvRot checkpoints."""

from __future__ import annotations

import json
import os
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


_CONVROT_QUANT_OP = None


def _get_convrot_quant_op():
    """Lazily load the Ascend C fused ConvRot-256 + DynamicRowQuant op."""
    global _CONVROT_QUANT_OP
    if _CONVROT_QUANT_OP is not None:
        return _CONVROT_QUANT_OP
    lib = Path(__file__).resolve().parent.parent / "libexec" / "libltx_convrot256_quant_910b3.so"
    if not lib.is_file():
        _CONVROT_QUANT_OP = False
        return False
    try:
        torch.ops.load_library(str(lib))
        op = getattr(getattr(torch.ops, "magi2_ltx", None), "convrot256_quant", None)
        _CONVROT_QUANT_OP = op if op is not None else False
    except Exception:
        _CONVROT_QUANT_OP = False
    return _CONVROT_QUANT_OP


def _fused_convrot256_quant(x, group_size, in_features):
    """Run fused Ascend C MIX ConvRot-256 + DynamicRowQuant when eligible, else None."""
    if (
        group_size != 256
        or in_features > 16384
        or in_features % 256
        or x.device.type != "npu"
        or x.dtype not in (torch.bfloat16, torch.float16)
        or os.getenv("LTX_CONVROT_FUSED", "1") != "1"
    ):
        return None
    op = _get_convrot_quant_op()
    if not op:
        return None
    return op(x.contiguous())


# Per-Attention-forward cache so to_v / to_q / to_k / to_gate_logits sharing the
# exact same input tensor reuse a single ConvRot-256 + DynamicRowQuant result.
_QUANT_CACHE_STACK: list[dict] = []


def _enter_quant_cache(module, args):
    if os.getenv("LTX_SHARED_QUANT", "1") == "1":
        _QUANT_CACHE_STACK.append({})


def _exit_quant_cache(module, args, output):
    if _QUANT_CACHE_STACK:
        _QUANT_CACHE_STACK.pop().clear()


def _attach_attention_quant_cache(model) -> int:
    """Attach scoped ConvRot+Quant input-sharing hooks on Attention modules."""
    attached = 0
    for mod in model.modules():
        if getattr(mod, "_ltx_quant_cache_attached", False):
            continue
        projs = [
            getattr(mod, name, None)
            for name in ("to_q", "to_k", "to_v", "to_gate_logits")
        ]
        if sum(isinstance(p, Int8ConvRotLinear) for p in projs) >= 2:
            to_out = getattr(mod, "to_out", None)
            if isinstance(to_out, nn.Sequential) and len(to_out) > 0 and isinstance(to_out[0], Int8ConvRotLinear):
                to_out[0]._can_share_quant = False
            mod.register_forward_pre_hook(_enter_quant_cache)
            mod.register_forward_hook(_exit_quant_cache, always_call=True)
            mod._ltx_quant_cache_attached = True
            attached += 1
    return attached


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
        # NPU pre-packed [K, N] contiguous / FRACTAL_NZ weight & BF16 scale cache (zero extra HBM when built via ConvRotBuilder).
        self._weight_kn_packed = False
        self._scale_bf16 = None
        self._lazy_w_kn = None

    def pack_npu_(self, *, use_nz: bool = True) -> None:
        """Convert NPU weight [N, K] -> contiguous [K, N] (optionally FRACTAL_NZ) in-place & cache BF16 scale."""
        if self.weight.device.type != "npu":
            return
        if not self._weight_kn_packed:
            w_kn = self.weight.t().contiguous()
            if use_nz and self.in_features % 32 == 0 and self.out_features % 16 == 0:
                import torch_npu
                w_kn = torch_npu.npu_format_cast(w_kn, 29)
            self._buffers["weight"] = w_kn
            self._weight_kn_packed = True
            self._lazy_w_kn = None
        if self.weight_scale.device.type == "npu":
            self._scale_bf16 = self.weight_scale.to(torch.bfloat16).contiguous()

    def _quantize_npu(self, x):
        import torch_npu

        fused = _fused_convrot256_quant(x, self.group_size, self.in_features)
        if fused is not None:
            return fused
        if self.group_size:
            h = _rotation(self.group_size, x.device, x.dtype)
            x = (x.reshape(-1, self.group_size) @ h).reshape(-1, self.in_features)
        return torch_npu.npu_dynamic_quant(x.contiguous(), dst_type=torch.int8)

    def _matmul_npu(self, q, scale, out_dtype):
        import torch_npu

        if self._weight_kn_packed:
            w_kn = self.weight
        else:
            if self._lazy_w_kn is None or self._lazy_w_kn.device != q.device:
                self._lazy_w_kn = self.weight.t().contiguous()
            w_kn = self._lazy_w_kn
        w_scale = (
            self._scale_bf16
            if (self._scale_bf16 is not None and out_dtype == torch.bfloat16 and self._scale_bf16.device == q.device)
            else (self.weight_scale.to(torch.bfloat16) if out_dtype == torch.bfloat16 else self.weight_scale)
        )
        y = torch_npu.npu_quant_matmul(
            q, w_kn, w_scale,
            pertoken_scale=scale.reshape(-1), output_dtype=out_dtype,
        )
        return y if self.bias is None else y + self.bias

    def _project(self, x):
        if x.device.type == "npu":
            q, scale = self._quantize_npu(x)
            return self._matmul_npu(q, scale, x.dtype)
        elif x.device.type == "cpu":
            if self.group_size:
                h = _rotation(self.group_size, x.device, x.dtype)
                x = (x.reshape(-1, self.group_size) @ h).reshape(-1, self.in_features)
            # Small reference models and parity tests only.
            scale = x.float().abs().amax(1, keepdim=True).clamp_min(1e-20) / 127
            q = (x.float() / scale).round().clamp_(-127, 127).int()
            w_t = self.weight.int() if self._weight_kn_packed else self.weight.int().t()
            y = ((q @ w_t).float() * scale * self.weight_scale).to(x.dtype)
            return y if self.bias is None else y + self.bias
        else:
            raise ValueError(f"Unsupported W8A8 device {x.device}")

    _can_share_quant = True

    def forward(self, x):
        if x.shape[-1] != self.in_features:
            raise ValueError(f"Expected input width {self.in_features}, got {x.shape[-1]}")
        rows = x.reshape(-1, self.in_features)
        chunk = int(os.getenv("LTX_INT8_CHUNK", "32768" if x.device.type == "npu" else "8192"))
        if _QUANT_CACHE_STACK and self._can_share_quant and x.device.type == "npu" and len(rows) > 0:
            cache = _QUANT_CACHE_STACK[-1]
            ver = -1 if x.is_inference() else x._version
            key = (id(x), x.data_ptr(), tuple(x.shape), tuple(x.stride()), x.dtype, x.device, ver, self.group_size, chunk)
            entry = cache.get(key)
            if entry is None:
                chunks_qs = [
                    self._quantize_npu(rows[start:start + chunk])
                    for start in range(0, len(rows), chunk)
                ]
                # Keep a reference to x so id(x)/data_ptr() cannot be recycled within this scope.
                cache[key] = (x, chunks_qs)
            else:
                chunks_qs = entry[1]
            if len(chunks_qs) == 1:
                y = self._matmul_npu(chunks_qs[0][0], chunks_qs[0][1], x.dtype)
            else:
                y = x.new_empty((len(rows), self.out_features))
                pos = 0
                for q_c, s_c in chunks_qs:
                    n = len(q_c)
                    y[pos:pos + n] = self._matmul_npu(q_c, s_c, x.dtype)
                    pos += n
            return y.reshape(*x.shape[:-1], self.out_features)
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


class _VideoFFN(nn.Sequential):
    """Run both pointwise linears and GELU before advancing to the next token slice."""

    def forward(self, x):
        n = x.shape[-2]
        limit = int(os.getenv("LTX_FFN_CHUNK", "32768" if n > 65536 else "0"))
        if not 0 < limit < n:
            return super().forward(x)
        out = torch.empty_like(x)
        for start in range(0, n, limit):
            part = slice(start, start + limit)
            out[..., part, :] = super().forward(x[..., part, :])
        return out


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
        if device.type == "npu" and dtype != torch.bfloat16:
            raise ValueError("The Ascend LTX W8A8 stage expects torch.bfloat16")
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
        prepack = device.type == "npu" and os.getenv("LTX_INT8_PREPACK", "1") == "1"
        use_nz = prepack and os.getenv("LTX_INT8_NZ", "1") == "1"
        if prepack:
            for mod in model.modules():
                if isinstance(mod, Int8ConvRotLinear):
                    mod.pack_npu_(use_nz=use_nz)
            torch.npu.empty_cache()
        shared_attn = _attach_attention_quant_cache(model) if device.type == "npu" else 0
        if device.type == "npu" and not self.tensor_parallel:
            # A 720p single-rank FFN otherwise holds two full 3.71 GiB
            # intermediate tensors at once. TP already shards those channels.
            for block in getattr(model, "transformer_blocks", ()):
                ff = getattr(block, "ff", None)
                if ff is not None and isinstance(ff.net, nn.Sequential):
                    ff.net = _VideoFFN(*ff.net)
        fused_convrot = (
            device.type == "npu"
            and os.getenv("LTX_CONVROT_FUSED", "1") == "1"
            and bool(_get_convrot_quant_op())
        )
        print(
            f"[LTX] {type(model).__name__} on {device}, {count} W8A8 linears, {rotated} ConvRot"
            f" (prepack={prepack}, nz={use_nz}, fused_convrot={fused_convrot}, shared_attn={shared_attn})",
            flush=True,
        )
        return model.eval()


def make_stage(transformer_path, dtype, device):
    """Pass as ltx_stage.refine(stage_factory=make_stage)."""
    from ltx_pipelines.utils.blocks import DiffusionStage

    builder = ConvRotBuilder(
        LTXModelConfigurator, (Path(transformer_path),), (LTXV_MODEL_COMFY_RENAMING_MAP,),
        compute_dtype=dtype, tensor_parallel=os.getenv("LTX_PARALLEL", "sp").lower() == "tp",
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
