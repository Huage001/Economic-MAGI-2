"""Rowwise INT8 packing of MAGI-2 GroupedLinear weights on CUDA and CPU."""

import torch
from .cuda_quant import int8_linear
from .w8a8_moe import quantize_rows
from .w8a8_recipe import quantize_channels


@torch.no_grad()
def prepare_dense(model, *, vllm_recipe=False):
    from .magi2 import GroupedLinear

    # Keep mixed INT4/NVFP4 dense branches on their original quantizer.
    pack_rows = quantize_channels if vllm_recipe else quantize_rows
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
        layer.register_buffer("packed_weight", qt)
        layer._nz_per_mod = False
        layer.register_buffer("output_scale", scales)
        count += 1
    return count


def dense_forward_quantized(layer, q, scales, sizes=None, out_dtype=torch.bfloat16):
    """Apply a W8A8 projection to rows shared by several RedRoman dense branches."""
    if not len(q):
        return q.new_empty((0, layer.out_features), dtype=out_dtype)
    weights = layer.packed_weight
    sections = zip(q.split(sizes), scales.split(sizes)) if layer.num_modality > 1 else ((q, scales),)
    outputs = []
    for i, (rows, sx) in enumerate(sections):
        if len(rows):
            w_i = weights if weights.ndim == 2 else weights[i]
            outputs.append(int8_linear(rows, w_i, sx, layer.output_scale[i], out_dtype))
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs)


def dense_forward(layer, x, sizes):
    weights = layer.packed_weight
    splits = x.split(sizes) if layer.num_modality > 1 else (x,)
    outputs = []
    for i, rows in enumerate(splits):
        if not rows.shape[0]:
            continue
        q, s = quantize_rows(rows)
        w_i = weights if weights.ndim == 2 else weights[i]
        outputs.append(int8_linear(q, w_i, s, layer.output_scale[i], x.dtype))
    if not outputs:
        return x.new_empty((0, layer.out_features))
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs)
