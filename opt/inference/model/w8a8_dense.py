"""INT8 packing of MAGI-2 BF16 GroupedLinear weights with optional Ascend FRACTAL_NZ layout.

Keep FP32 gates, adapters and norms intact. Set MAGI2_W8A8_NZ=0 to keep ND layout.
"""

import os
import torch
from .w8a8_moe import quantize_rows


@torch.no_grad()
def prepare_dense(model):
    from .magi2 import GroupedLinear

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
                q, s = quantize_rows(part[j : j + 1024])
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
    outputs = []
    for i, rows in enumerate(splits):
        if not rows.shape[0]:
            continue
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
        outputs.append(y.to(x.dtype))
    if not outputs:
        return x.new_empty((0, layer.out_features))
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs)
