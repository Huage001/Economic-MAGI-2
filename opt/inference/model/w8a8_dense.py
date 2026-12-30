"""INT8 packing of MAGI-2 BF16 GroupedLinear weights with optional Ascend FRACTAL_NZ layout.

Keep FP32 gates, adapters and norms intact. Set MAGI2_W8A8_NZ=0 to keep ND layout.
"""

import os
import torch


def quantize_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """2D inputs, dynamic symmetric rowwise INT8 and FP32 dequantization multipliers."""
    if x.ndim != 2 or not x.is_floating_point():
        raise ValueError("W8A8 needs a floating point matrix")
    if x.device.type == "npu" and x.numel():
        import torch_npu

        if x.dtype not in (torch.float16, torch.bfloat16):
            x = x.bfloat16()
        q, s = torch_npu.npu_dynamic_quant(x.contiguous(), dst_type=torch.int8)
        return q, s.float().view(-1)
    rows = x.float()
    scale = rows.abs().amax(-1) / 127.0
    scale = torch.where(scale == 0, 1.0, scale)
    return (rows / scale[:, None]).round().clamp_(-127, 127).to(torch.int8), scale


@torch.no_grad()
def prepare_dense(model, *, vllm_recipe=False):
    from .magi2 import GroupedLinear
    from .w8a8_recipe import quantize_channels

    # Preserve MXFP4 mixed-mode projections when only the W8A8 recipe changes.
    pack_rows = quantize_channels if vllm_recipe else quantize_rows

    use_nz = os.getenv("MAGI2_W8A8_NZ", "0") == "1"
    count = 0
    for layer in model.modules():
        if (
            not isinstance(layer, GroupedLinear)
            or hasattr(layer, "output_scale")
            or layer.weight.dtype != torch.bfloat16
        ):
            continue
        w = layer.weight
        groups = layer.num_modality
        qt = torch.empty((groups, layer.in_features, layer.out_features), device=w.device, dtype=torch.int8)
        scales = torch.empty(groups, layer.out_features, dtype=torch.bfloat16, device=w.device)
        for i, part in enumerate(w.view(groups, layer.out_features, -1).unbind()):
            for j in range(0, layer.out_features, 1024):
                q, s = pack_rows(part[j : j + 1024])
                qt[i, :, j : j + 1024].copy_(q.T)
                scales[i, j : j + 1024].copy_(s)
        layer.register_parameter("weight", None)
        if use_nz and w.device.type == "npu":
            import torch_npu

            # Store per-modality 2D FRACTAL_NZ buffers for faster Cube-core npu_quant_matmul (exact 0-diff).
            if groups == 1:
                layer.register_buffer("packed_weight", torch_npu.npu_format_cast(qt[0].contiguous(), 29))
                layer._nz_per_mod = False
            else:
                # Keep packed_weight attribute for compatibility checks; store 2D NZ slices alongside.
                layer.register_buffer("packed_weight", qt)
                layer._nz_weights = [torch_npu.npu_format_cast(qt[i].contiguous(), 29) for i in range(groups)]
                layer._nz_per_mod = True
        else:
            layer.register_buffer("packed_weight", qt)
            layer._nz_per_mod = False
        layer.register_buffer("output_scale", scales)
        count += 1
    return count


def dense_forward(layer, x, sizes):
    weights = layer.packed_weight
    nz_list = getattr(layer, "_nz_weights", None)
    splits = x.split(sizes) if layer.num_modality > 1 else (x,)
    active = [(i, rows) for i, rows in enumerate(splits) if rows.shape[0]]
    if not active:
        return x.new_empty((0, layer.out_features))
    if len(active) == 1:
        i, rows = active[0]
        q, s = quantize_rows(rows)
        if rows.device.type == "npu":
            import torch_npu

            w_i = nz_list[i] if nz_list is not None else (weights if weights.ndim == 2 else weights[i])
            y = torch_npu.npu_quant_matmul(
                q, w_i, layer.output_scale[i], pertoken_scale=s, output_dtype=torch.bfloat16
            )
        else:
            w_i = weights if weights.ndim == 2 else weights[i]
            y = (q.int() @ w_i.int()).float() * s[:, None] * layer.output_scale[i].float()
        return y.to(x.dtype)
    out = x.new_empty((x.shape[0], layer.out_features))
    off = 0
    for i, rows in active:
        n = rows.shape[0]
        q, s = quantize_rows(rows)
        if rows.device.type == "npu":
            import torch_npu

            w_i = nz_list[i] if nz_list is not None else (weights if weights.ndim == 2 else weights[i])
            y = torch_npu.npu_quant_matmul(
                q, w_i, layer.output_scale[i], pertoken_scale=s, output_dtype=torch.bfloat16
            )
        else:
            w_i = weights if weights.ndim == 2 else weights[i]
            y = (q.int() @ w_i.int()).float() * s[:, None] * layer.output_scale[i].float()
        out[off : off + n].copy_(y.to(x.dtype))
        off += n
    return out


def dense_forward_q(layer, q_all, s_all, sizes, out_dtype=torch.bfloat16):
    """Bit-exact dense W8A8 forward reusing already dynamically quantized (q_all, s_all)."""
    weights = layer.packed_weight
    nz_list = getattr(layer, "_nz_weights", None)
    if layer.num_modality == 1:
        if not q_all.shape[0]:
            return q_all.new_empty((0, layer.out_features), dtype=out_dtype)
        if q_all.device.type == "npu":
            import torch_npu
            w_i = nz_list[0] if nz_list is not None else (weights if weights.ndim == 2 else weights[0])
            return torch_npu.npu_quant_matmul(
                q_all, w_i, layer.output_scale[0], pertoken_scale=s_all, output_dtype=out_dtype
            )
        w_i = weights if weights.ndim == 2 else weights[0]
        return ((q_all.int() @ w_i.int()).float() * s_all[:, None] * layer.output_scale[0].float()).to(out_dtype)
    q_splits = q_all.split(sizes)
    s_splits = s_all.split(sizes)
    active = [(i, q, s) for i, (q, s) in enumerate(zip(q_splits, s_splits)) if q.shape[0]]
    if not active:
        return q_all.new_empty((0, layer.out_features), dtype=out_dtype)
    if len(active) == 1:
        i, q, s = active[0]
        if q.device.type == "npu":
            import torch_npu
            w_i = nz_list[i] if nz_list is not None else weights[i]
            return torch_npu.npu_quant_matmul(
                q, w_i, layer.output_scale[i], pertoken_scale=s, output_dtype=out_dtype
            )
        w_i = weights[i]
        return ((q.int() @ w_i.int()).float() * s[:, None] * layer.output_scale[i].float()).to(out_dtype)
    out = q_all.new_empty((q_all.shape[0], layer.out_features), dtype=out_dtype)
    off = 0
    for i, q, s in active:
        n = q.shape[0]
        if q.device.type == "npu":
            import torch_npu
            w_i = nz_list[i] if nz_list is not None else weights[i]
            y = torch_npu.npu_quant_matmul(
                q, w_i, layer.output_scale[i], pertoken_scale=s, output_dtype=out_dtype
            )
        else:
            w_i = weights[i]
            y = ((q.int() @ w_i.int()).float() * s[:, None] * layer.output_scale[i].float()).to(out_dtype)
        out[off : off + n].copy_(y)
        off += n
    return out
