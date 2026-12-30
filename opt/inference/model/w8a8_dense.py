"""INT8 packing of MAGI-2 BF16 GroupedLinear weights with optional Ascend FRACTAL_NZ layout.

Keep FP32 gates, adapters and norms intact. Set MAGI2_W8A8_NZ=0 to keep ND layout.
"""

import os
import torch
from .w8a8_moe import quantize_rows
from .w8a8_recipe import quantize_channels


@torch.no_grad()
def prepare_dense(model, *, vllm_recipe=False):
    from .magi2 import GroupedLinear

    int4 = os.environ.get("MAGI2_QUANT") == "int4"
    use_nz = os.getenv("MAGI2_W8A8_NZ", "1" if int4 else "0") == "1"
    # Keep mixed INT4/NVFP4 dense branches on their original quantizer.
    pack_rows = quantize_channels if vllm_recipe else quantize_rows
    count = 0
    for layer in model.modules():
        if (
            not isinstance(layer, GroupedLinear)
            or hasattr(layer, "output_scale")
            or (int4 and layer.weight is None)
            or layer.weight.dtype != torch.bfloat16
        ):
            continue
        w = layer.weight
        groups = layer.num_modality
        compact_nz = int4 and use_nz and w.device.type == "npu"
        if compact_nz:
            import torch_npu

            # Keep only 2D NZ buffers; a second 3D ND copy costs several GiB.
            nz_list = []
        else:
            qt = torch.empty((groups, layer.in_features, layer.out_features), device=w.device, dtype=torch.int8)
        scales = torch.empty(groups, layer.out_features, dtype=torch.bfloat16, device=w.device)
        for i, part in enumerate(w.view(groups, layer.out_features, -1).unbind()):
            if compact_nz:
                qi = torch.empty((layer.in_features, layer.out_features), device=w.device, dtype=torch.int8)
            else:
                qi = qt[i]
            for j in range(0, layer.out_features, 1024):
                q, s = pack_rows(part[j : j + 1024])
                qi[:, j : j + 1024].copy_(q.T)
                scales[i, j : j + 1024].copy_(s)
            if compact_nz:
                torch_npu.npu_format_cast_(qi, 29)
                nz_list.append(qi)
        layer.register_parameter("weight", None)
        if compact_nz:
            layer.register_buffer("packed_weight", nz_list[0])
            layer._nz_weights = nz_list if groups > 1 else None
            layer._nz_per_mod = groups > 1
        elif use_nz and w.device.type == "npu":
            import torch_npu

            # Store per-modality 2D FRACTAL_NZ buffers for faster Cube-core npu_quant_matmul (exact 0-diff).
            if groups == 1:
                layer.register_buffer("packed_weight", torch_npu.npu_format_cast(qt[0].clone(), 29))
                layer._nz_per_mod = False
            else:
                # Keep packed_weight attribute for compatibility checks; store 2D NZ slices alongside.
                layer.register_buffer("packed_weight", qt)
                layer._nz_weights = [torch_npu.npu_format_cast(qt[i].clone(), 29) for i in range(groups)]
                layer._nz_per_mod = True
        else:
            layer.register_buffer("packed_weight", qt)
            layer._nz_per_mod = False
        layer.register_buffer("output_scale", scales)
        count += 1
    return count


def _matmul(layer, i, q, s, out_dtype):
    weights = layer.packed_weight
    nz_list = getattr(layer, "_nz_weights", None)
    w_i = nz_list[i] if nz_list is not None else (weights if weights.ndim == 2 else weights[i])
    if q.device.type == "npu":
        import torch_npu

        y = torch_npu.npu_quant_matmul(
            q, w_i, layer.output_scale[i], pertoken_scale=s, output_dtype=torch.bfloat16
        )
    else:
        y = (q.int() @ w_i.int()).float() * s[:, None] * layer.output_scale[i].float()
    return y.to(out_dtype)


def dense_forward_quantized(layer, q_all, s_all, sizes, out_dtype=torch.bfloat16):
    """Apply a grouped W8A8 projection to already quantized input rows."""
    if not q_all.shape[0]:
        return q_all.new_empty((0, layer.out_features), dtype=out_dtype)
    if layer.num_modality == 1:
        return _matmul(layer, 0, q_all, s_all, out_dtype)
    splits = zip(q_all.split(sizes), s_all.split(sizes))
    outputs = [_matmul(layer, i, q, s, out_dtype) for i, (q, s) in enumerate(splits) if q.shape[0]]
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs)


def dense_forward(layer, x, sizes):
    if not x.shape[0]:
        return x.new_empty((0, layer.out_features))
    if os.environ.get("MAGI2_QUANT") == "int4":
        q_all, s_all = quantize_rows(x)
        return dense_forward_quantized(layer, q_all, s_all, sizes, out_dtype=x.dtype)
    splits = x.split(sizes) if layer.num_modality > 1 else (x,)
    outputs = []
    for i, rows in enumerate(splits):
        if rows.shape[0]:
            q, s = quantize_rows(rows)
            outputs.append(_matmul(layer, i, q, s, x.dtype))
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs)
