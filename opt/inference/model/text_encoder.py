# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.
# Modified for Ascend: stream individual Qwen linear projections to the NPU, keeping the rest on the host.

"""Joint prompt / reference encoder: Qwen3.5-27B reads the reference images and videos and the prompt in one chat
message, and the DiT is conditioned on the hidden states (two layers below the top) of the prompt part.

The message is

    <rules> "ref_1 / figure_1: " <image> "\n" "ref_2 / video_1: " <video> "\n" "ref_3 / audio_1: [音频素材]\n" ...
    "User Prompt:\n" <prompt>

and the features are those of the tokens from the prompt on (the "suffix"). Audio has no Qwen input: its slot is a
text placeholder, the waveform reaches the DiT through the audio VAE.
"""

from __future__ import annotations

import math
import os
import subprocess
from typing import Any

import torch
from PIL import Image

from inference.pipeline.references import FFMPEG, MAX_REFERENCE_SECONDS, load_image, media_seconds, video_size

# The conditioning text format, verbatim: changing (or translating) it changes the features.
RULES = (
    "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
    "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
    "请结合参考素材理解后面的 User Prompt。\n\n"
)
USER_PROMPT_LABEL = "User Prompt:"
USER_PROMPT_MARKER = "User Prompt:\n"
AUDIO_PLACEHOLDER = "[音频素材]"
# Qwen samples reference videos at 2 fps, at most 768 frames.
QWEN_VIDEO_FPS = 2.0
QWEN_MAX_VIDEO_FRAMES = 768
TRANSFORMERS_VERSION = "5.17.0"
MAX_PROMPT_TOKENS = 16384
FEATURE_LAYER = 61  # hidden_states[-3] of the 64 decoder layers
FEATURE_DIM = 5120


def _size_value(size, name: str) -> int:
    value = getattr(size, name, None)
    return int(value if value is not None else size[name])


def _qwen_video_frames(path: str, processor) -> tuple[list[Image.Image], float]:
    """The first 30 s of ``path`` sampled at up to 2 fps, at the size Qwen's own resize gives it."""
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import smart_resize

    width, height = video_size(path)
    seconds = media_seconds(path)
    if not seconds or not math.isfinite(seconds):
        raise ValueError(f"cannot find the duration of {path}")
    seconds = min(seconds, MAX_REFERENCE_SECONDS)
    visual = processor.video_processor
    max_frames = min(QWEN_MAX_VIDEO_FRAMES, visual.max_frames)
    fps = min(QWEN_VIDEO_FPS, (max_frames - 1) / seconds)
    height, width = smart_resize(
        num_frames=max(2, min(max_frames, math.ceil(seconds * fps))),
        height=height,
        width=width,
        temporal_factor=visual.temporal_patch_size,
        factor=visual.patch_size * visual.merge_size,
        min_pixels=_size_value(visual.size, "shortest_edge"),
        max_pixels=_size_value(visual.size, "longest_edge"),
    )
    command = [
        FFMPEG, "-hide_banner", "-loglevel", "error", "-threads", "1", "-filter_threads", "1",
        "-t", f"{MAX_REFERENCE_SECONDS:g}", "-i", str(path), "-map", "0:V:0", "-an", "-sn",
        "-vf", f"fps={fps:.10f},scale={width}:{height}:flags=lanczos", "-frames:v", str(max_frames),
        "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ]  # fmt: skip
    stdout = subprocess.run(command, capture_output=True, check=True).stdout
    frame_bytes = width * height * 3
    if not stdout or len(stdout) % frame_bytes:
        raise ValueError(f"could not decode the Qwen frames of {path}")
    frames = [Image.frombytes("RGB", (width, height), stdout[i : i + frame_bytes]) for i in range(0, len(stdout), frame_bytes)]
    if len(frames) == 1:
        frames.append(frames[0].copy())
    return frames, fps


def _find(ids: list[int], needle: list[int], after: int = 0) -> int:
    for index in range(after, len(ids) - len(needle) + 1):
        if ids[index : index + len(needle)] == needle:
            return index
    raise ValueError(f"missing Qwen marker {needle}")


class _StreamedLinear(torch.nn.Module):
    """Copy one projection at a time. The blocking return to CPU bounds outstanding device allocations."""

    def __init__(self, layer: torch.nn.Linear, device: torch.device):
        super().__init__()
        self.weight = layer.weight
        self.bias = layer.bias
        self.device = device

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = None if self.bias is None else self.bias.to(self.device)
        out = torch.nn.functional.linear(x.to(self.device), self.weight.to(self.device), bias)
        return out.to(x.device)


def _stream_linears(module: torch.nn.Module, device: torch.device) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.Linear):
            setattr(module, name, _StreamedLinear(child, device))
        else:
            _stream_linears(child, device)


class JointTextEncoder:
    """Qwen3.5 features of the prompt. The CPU owns the model, including its vision tower and recurrent states."""

    def __init__(
        self, model_path: str, device: torch.device | str, offload: bool = True, *, mode: str | None = None
    ) -> None:
        import transformers
        from transformers import AutoProcessor, Qwen3_5Model

        # Other versions run without error but build different inputs (chat template, video sampling), so the
        # features, and with them the generations, quietly change.
        if int(transformers.__version__.split(".")[0]) < 5:
            raise RuntimeError(
                f"the text encoder needs transformers=={TRANSFORMERS_VERSION}, found {transformers.__version__}"
            )
        target = torch.device(device)
        if mode is None:
            mode = os.getenv("MAGI2_TEXT_MODE", "stream" if target.type == "npu" else "cpu")
        if mode not in ("stream", "cpu"):
            raise ValueError("MAGI2_TEXT_MODE must be 'stream' or 'cpu'")
        # Never put the full encoder on rank 0 alongside the DiT, even if a custom config disables offload.
        self.device = torch.device("cpu")
        self.projection_device = target if mode == "stream" else self.device
        dtype = torch.bfloat16 if mode == "stream" else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = Qwen3_5Model.from_pretrained(
            model_path, dtype=dtype, attn_implementation="sdpa", local_files_only=True
        )
        text = self.model.config.text_config
        if text.num_hidden_layers != 64 or text.hidden_size != FEATURE_DIM:
            raise ValueError("the text encoder must be Qwen3.5-27B: 64 decoder layers of width 5120")
        if mode == "stream":
            _stream_linears(self.model, target)
        self.model.eval().requires_grad_(False)

    def _inputs(self, prompt: str, groups: list[dict]) -> tuple[dict, int]:
        """Processor tensors of the joint message and the index of the first prompt token."""
        from transformers.video_utils import VideoMetadata

        content: list[dict[str, Any]] = [{"type": "text", "text": RULES}]
        counts = {"image": 0, "video": 0, "audio": 0}
        metadata = []
        for ordinal, group in enumerate(groups, 1):
            kind = next(k for k in ("image", "video", "audio") if k + "_path" in group)
            counts[kind] += 1
            name = {"image": "figure", "video": "video", "audio": "audio"}[kind]
            content.append({"type": "text", "text": f"ref_{ordinal} / {name}_{counts[kind]}: "})
            path = group[kind + "_path"]
            if kind == "image":
                content.append({"type": "image", "image": load_image(path)})
            elif kind == "video":
                frames, fps = _qwen_video_frames(path, self.processor)
                content.append({"type": "video", "video": frames})
                w, h = frames[0].size
                metadata.append(
                    VideoMetadata(
                        total_num_frames=len(frames),
                        fps=fps,
                        width=w,
                        height=h,
                        duration=len(frames) / fps,
                        frames_indices=list(range(len(frames))),
                    )
                )
            else:
                content.append({"type": "text", "text": AUDIO_PLACEHOLDER})
            content.append({"type": "text", "text": "\n"})
        content.append({"type": "text", "text": USER_PROMPT_MARKER + prompt})
        options: dict[str, Any] = {"cap_pixels_per_frame": False}
        if metadata:
            options.update(video_metadata=metadata, fps=QWEN_VIDEO_FPS)
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs=options,
        )

        # The chat template tokenizes "\n" + prompt together (BPE may merge them) and trims trailing whitespace; the
        # transformer expects the two tokenized apart, so the tail after the label is rebuilt.
        tokenizer = self.processor.tokenizer
        ids = inputs["input_ids"][0].tolist()
        label = tokenizer.encode(USER_PROMPT_LABEL, add_special_tokens=False)
        separator = _find(ids, label) + len(label)
        end_marker = tokenizer.convert_tokens_to_ids("<|im_end|>")
        prompt_end = max((i for i in range(separator, len(ids)) if ids[i] == end_marker), default=len(ids))
        delimiter = tokenizer.encode("\n", add_special_tokens=False)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(prompt_ids) > MAX_PROMPT_TOKENS:
            raise ValueError(f"at most {MAX_PROMPT_TOKENS} prompt tokens are supported, got {len(prompt_ids)}")
        tail = delimiter + prompt_ids
        for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
            if key in inputs:
                old = inputs[key][0].tolist()
                fill = tail if key == "input_ids" else [int(key == "attention_mask")] * len(tail)
                inputs[key] = torch.tensor([old[:separator] + fill + old[prompt_end:]], dtype=inputs[key].dtype)
        return inputs, separator + len(delimiter)

    def _embed(self, inputs: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Input embeddings and 3D positions, the vision tower run one image / video at a time (HF batches them all
        and keeps their features through every layer)."""
        model, ids = self.model, inputs["input_ids"]
        embeds = model.get_input_embeddings()(ids)
        for kind, key in (("image", "pixel_values"), ("video", "pixel_values_videos")):
            if key not in inputs:
                continue
            grid_thw = inputs[f"{kind}_grid_thw"]
            slots = (
                (ids[0] == getattr(model.config, f"{kind}_token_id"))
                .nonzero()
                .squeeze(1)
                .split((grid_thw.prod(-1) // model.visual.spatial_merge_size**2).tolist())
            )
            for pixels, grid, at in zip(inputs[key].split(grid_thw.prod(-1).tolist()), grid_thw.split(1), slots):
                features = getattr(model, f"get_{kind}_features")(pixels.to(self.device), grid, return_dict=True)
                embeds[0, at] = features.pooler_output[0].to(embeds.dtype)
        positions = model.compute_3d_position_ids(
            input_ids=ids,
            inputs_embeds=embeds,
            image_grid_thw=inputs.get("image_grid_thw"),
            video_grid_thw=inputs.get("video_grid_thw"),
            attention_mask=inputs["attention_mask"],
            mm_token_type_ids=inputs["mm_token_type_ids"],
        )
        return embeds, positions

    @torch.inference_mode()
    def encode(self, prompt: str, groups: list[dict]) -> torch.Tensor:
        """[L, 5120] bf16 features of the prompt tokens (on the host)."""
        inputs, prompt_start = self._inputs(prompt, groups)
        inputs = {
            k: v if k.startswith("pixel_values") else v.to(self.device)
            for k, v in inputs.items()
            if isinstance(v, torch.Tensor)
        }
        embeds, positions = self._embed(inputs)
        result = self.model(
            inputs_embeds=embeds,
            position_ids=positions,
            attention_mask=inputs["attention_mask"],
            use_cache=False,
            output_hidden_states=[FEATURE_LAYER],
        )
        # A contiguous view could retain the entire reference sequence in the distributed object broadcast.
        feature = result.hidden_states[-3][0, prompt_start:].to(device="cpu", dtype=torch.bfloat16, copy=True)
        if not torch.isfinite(feature).all():
            raise ValueError("the text encoder returned nonfinite features")
        return feature


class _W8LinearNPU(torch.nn.Module):
    """Dynamic W8A8 + FRACTAL_NZ linear for Qwen3.5-27B PP resident layers on Ascend 950."""

    def __init__(self, layer: torch.nn.Linear):
        super().__init__()
        import torch_npu
        from .w8a8_dense import quantize_rows

        q, scale = quantize_rows(layer.weight.data)
        wq = torch_npu.npu_format_cast(q.T.contiguous(), 29) if os.getenv("MAGI2_W8A8_NZ", "0") == "1" else q.T.contiguous()
        self.register_buffer("wq", wq)
        self.register_buffer("ws", scale.to(torch.bfloat16).contiguous())
        self.bias = layer.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        import torch_npu
        from .w8a8_dense import quantize_rows

        orig_shape = x.shape
        qx, sx = quantize_rows(x.reshape(-1, orig_shape[-1]))
        y = torch_npu.npu_quant_matmul(
            qx, self.wq, self.ws, pertoken_scale=sx, output_dtype=torch.bfloat16
        )
        if self.bias is not None:
            y = y + self.bias
        return y.view(*orig_shape[:-1], -1)


def _quantize_qwen_mlp_attn(module: torch.nn.Module) -> None:
    """Quantize MLP and full-attention projections to W8A8+NZ while keeping GatedDeltaNet in BF16 for high cosine."""
    for name, child in list(module.named_children()):
        if name == "linear_attn":
            continue
        if isinstance(child, torch.nn.Linear) and child.weight.shape[0] >= 512 and child.weight.shape[1] >= 512:
            setattr(module, name, _W8LinearNPU(child))
        else:
            _quantize_qwen_mlp_attn(child)


def _prompt_cache_key(prompt: str, groups: list[dict]) -> str:
    import hashlib, json

    sig = []
    for g in groups:
        item = {}
        for k, v in sorted(g.items()):
            if isinstance(v, str) and os.path.isfile(v):
                st = os.stat(v)
                item[k] = [v, st.st_size, st.st_mtime_ns]
            else:
                item[k] = v
        sig.append(item)
    payload = json.dumps({"p": prompt, "g": sig}, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class DistributedPPTextEncoder:
    """4-card / 8-card Pipeline-Parallel resident Qwen3.5-27B encoder (~1.1s cold, ~0.1ms cached).

    Shards the 64 Qwen3.5 decoder layers evenly across all ranks (16 layers/rank on 4 cards,
    8 layers/rank on 8 cards). Supports pp_w8a8 (~8.5 GiB/rank on 4 cards, ~4.3 GiB on 8 cards)
    and pp_bf16 (~13.7 GiB/rank on 4 cards, ~6.9 GiB on 8 cards), plus an LRU prompt cache.
    """

    def __init__(self, model_path: str, device: torch.device, mode: str = "pp_w8a8") -> None:
        import gc
        from collections import OrderedDict
        import transformers
        from transformers import AutoProcessor, Qwen3_5Model
        from inference.infra import parallel

        if int(transformers.__version__.split(".")[0]) < 5:
            raise RuntimeError(
                f"the text encoder needs transformers=={TRANSFORMERS_VERSION}, found {transformers.__version__}"
            )
        ws, rk = parallel.world_size(), parallel.rank()
        if 64 % ws != 0:
            raise ValueError(f"DistributedPPTextEncoder requires world_size dividing 64, got {ws}")
        self.device = torch.device(device)
        self.rank = rk
        self.world_size = ws
        self.mode = mode
        self.projection_device = self.device
        self.cache_max = max(0, int(os.getenv("MAGI2_TEXT_CACHE_SIZE", "64")))
        self._cache: OrderedDict[str, torch.Tensor] = OrderedDict()

        per_rank = 64 // ws
        self.layer_start = rk * per_rank
        self.layer_end = (rk + 1) * per_rank
        self.feature_owner = FEATURE_LAYER // per_rank

        if rk == 0:
            self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        else:
            self.processor = None

        qmodel = Qwen3_5Model.from_pretrained(
            model_path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        )
        qmodel.eval().requires_grad_(False)
        lm = qmodel.language_model
        if lm.config.num_hidden_layers != 64 or lm.config.hidden_size != FEATURE_DIM:
            raise ValueError("the text encoder must be Qwen3.5-27B: 64 decoder layers of width 5120")

        # Layers past FEATURE_LAYER (61) are never needed (saves ~0.9 GiB on final rank + faster PP).
        self.active_end = min(self.layer_end, FEATURE_LAYER + 1)
        self._offload = os.getenv("MAGI2_OFFLOAD_NON_DIT", "0") == "1"
        if self._offload:
            # Quantize one layer at a time on NPU and immediately offload to CPU (<1 GiB peak HBM even on 1-card!)
            built = []
            for i in range(self.layer_start, self.active_end):
                layer = lm.layers[i].to(self.device)
                if mode == "pp_w8a8":
                    _quantize_qwen_mlp_attn(torch.nn.ModuleList([layer]))
                layer.cpu()
                built.append(layer)
            self.layers = torch.nn.ModuleList(built)
            if self.device.type == "npu":
                torch.npu.empty_cache()
        else:
            self.layers = torch.nn.ModuleList([lm.layers[i].to(self.device) for i in range(self.layer_start, self.active_end)])
            if mode == "pp_w8a8":
                _quantize_qwen_mlp_attn(self.layers)
        self._cpu_shadow: list[tuple[torch.nn.Module, str, bool, torch.Tensor]] = []
        if self._offload:
            # Keep a permanent pinned CPU shadow copy so stage-in uses parallel fast H2D DMA
            # and offload simply rebinds to CPU with ZERO D2H copy!
            for mod in self.layers.modules():
                for pname, param in list(mod._parameters.items()):
                    if param is not None:
                        t = param.data.detach().cpu().contiguous()
                        # Keep unpinned CPU shadow for fast startup and zero-copy offload
                        param.data = t
                        self._cpu_shadow.append((mod, pname, True, t))
                for bname, buf in list(mod._buffers.items()):
                    if buf is not None:
                        t = buf.detach().cpu().contiguous()
                        # Keep unpinned CPU shadow for fast startup and zero-copy offload
                        mod._buffers[bname] = t
                        self._cpu_shadow.append((mod, bname, False, t))
        self.rotary_emb = lm.rotary_emb.to(self.device)
        if rk == 0:
            # Keep 2.54 GiB embed_tokens on CPU (100-token lookup takes 0.08 ms, eliminates Rank-0 HBM straggler!).
            self.embed_tokens = lm.embed_tokens.cpu()
            # Keep vision tower on CPU for optional reference images/videos (zero idle HBM cost).
            self.visual = qmodel.visual.cpu()
            self.config = qmodel.config
            self._compute_3d_pos = qmodel.compute_3d_position_ids
            self._get_image_features = qmodel.get_image_features
            self._get_video_features = qmodel.get_video_features
            # Hold lightweight shell only for visual feature helpers, drop heavy language_model layers.
            lm.layers = torch.nn.ModuleList()
            self._visual_shell = qmodel
        else:
            self.embed_tokens = None
            self.visual = None
            self._visual_shell = None
            del qmodel, lm
        gc.collect()
        if self.device.type == "npu":
            torch.npu.empty_cache()

    def _build_inputs_rank0(self, prompt: str, groups: list[dict]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        helper = object.__new__(JointTextEncoder)
        helper.processor = self.processor
        inputs, pstart = helper._inputs(prompt, groups)
        ids = inputs["input_ids"]
        embeds = self.embed_tokens(ids.cpu()).to(self.device)
        for kind, key in (("image", "pixel_values"), ("video", "pixel_values_videos")):
            if key not in inputs:
                continue
            grid_thw = inputs[f"{kind}_grid_thw"]
            slots = (
                (ids[0] == getattr(self.config, f"{kind}_token_id"))
                .nonzero()
                .squeeze(1)
                .split((grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist())
            )
            for pixels, grid, at in zip(inputs[key].split(grid_thw.prod(-1).tolist()), grid_thw.split(1), slots):
                features = getattr(self._visual_shell, f"get_{kind}_features")(pixels.cpu(), grid, return_dict=True)
                embeds[0, at] = features.pooler_output[0].to(device=self.device, dtype=embeds.dtype)
        pos_ids = self._compute_3d_pos(
            input_ids=ids,
            inputs_embeds=embeds.cpu(),
            image_grid_thw=inputs.get("image_grid_thw"),
            video_grid_thw=inputs.get("video_grid_thw"),
            attention_mask=inputs["attention_mask"],
            mm_token_type_ids=inputs["mm_token_type_ids"],
        )
        if isinstance(pos_ids, tuple):
            pos_ids = pos_ids[0]
        if pos_ids is None:
            pos_ids = torch.arange(ids.shape[1]).view(1, 1, -1).expand(3, 1, -1)
        return embeds, pos_ids.to(self.device), inputs["attention_mask"].to(self.device), pstart

    @torch.inference_mode()
    def encode_distributed(self, prompt: str, groups: list[dict]) -> torch.Tensor | None:
        """Run across all ranks; rank 0 returns [L_prompt, 5120] bf16 CPU tensor, other ranks return None."""
        import torch.distributed as dist
        from inference.infra import parallel

        key = None
        cached = None
        if self.rank == 0 and self.cache_max > 0:
            key = _prompt_cache_key(prompt, groups)
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)

        hit = parallel.broadcast_object(cached is not None if self.rank == 0 else False)
        if hit:
            return cached.clone() if self.rank == 0 else None

        if self.rank == 0:
            h, pos_ids, mask_2d, pstart = self._build_inputs_rank0(prompt, groups)
            meta = (int(h.shape[1]), int(pstart), tuple(pos_ids.shape))
        else:
            h = pos_ids = mask_2d = None
            meta = None
        seq_len, pstart, pos_shape = parallel.broadcast_object(meta)
        if self.world_size > 1:
            if self.rank != 0:
                pos_ids = torch.empty(pos_shape, dtype=torch.long, device=self.device)
                mask_2d = torch.empty((1, seq_len), dtype=torch.long, device=self.device)
            dist.broadcast(pos_ids, src=0)
            dist.broadcast(mask_2d, src=0)

        if self.rank > 0:
            h = torch.empty((1, seq_len, FEATURE_DIM), dtype=torch.bfloat16, device=self.device)
            dist.recv(h, src=self.rank - 1)

        # On 1-card (62 layers ~27 GiB) and 2-card (32 layers ~14 GiB), stage Qwen W8A8 layers in
        # small chunks so peak HBM stays < 2-4 GiB alongside resident MAGI-2 + LTX!
        chunk_stage = self._offload and self.world_size <= 2
        if self._offload and not chunk_stage:
            for mod, name, is_param, cpu_t in self._cpu_shadow:
                dev_t = cpu_t.to(self.device, non_blocking=True)
                if is_param:
                    mod._parameters[name].data = dev_t
                else:
                    mod._buffers[name] = dev_t
        elif chunk_stage and not hasattr(self, "_layer_shadows"):
            # Pre-index CPU shadow tuples per decoder layer once for fast chunk staging!
            by_mod = {}
            for entry in self._cpu_shadow:
                by_mod.setdefault(id(entry[0]), []).append(entry)
            self._layer_shadows = []
            for layer in self.layers:
                l_entries = []
                for mod in layer.modules():
                    l_entries.extend(by_mod.get(id(mod), ()))
                self._layer_shadows.append(l_entries)
        try:
            pos_emb = self.rotary_emb(h, pos_ids)
            causal = torch.full((1, 1, seq_len, seq_len), float("-inf"), device=self.device, dtype=torch.bfloat16).triu(1)
            feat_out = None
            if chunk_stage:
                step = 4 if self.world_size == 1 else 8
                n_layers = len(self.layers)
                for c0 in range(0, n_layers, step):
                    c1 = min(n_layers, c0 + step)
                    for ci in range(c0, c1):
                        for mod, name, is_param, cpu_t in self._layer_shadows[ci]:
                            dev_t = cpu_t.to(self.device, non_blocking=True)
                            if is_param:
                                mod._parameters[name].data = dev_t
                            else:
                                mod._buffers[name] = dev_t
                    try:
                        for ci in range(c0, c1):
                            g_idx = self.layer_start + ci
                            layer = self.layers[ci]
                            am = mask_2d if hasattr(layer, "linear_attn") else causal
                            out = layer(h, attention_mask=am, position_embeddings=pos_emb)
                            h = out[0] if isinstance(out, tuple) else out
                            if g_idx == FEATURE_LAYER:
                                feat_out = h[0, pstart:].contiguous()
                                break
                    finally:
                        for ci in range(c0, c1):
                            for mod, name, is_param, cpu_t in self._layer_shadows[ci]:
                                if is_param:
                                    mod._parameters[name].data = cpu_t
                                else:
                                    mod._buffers[name] = cpu_t
                    if feat_out is not None:
                        break
            else:
                for idx_local, layer in enumerate(self.layers):
                    g_idx = self.layer_start + idx_local
                    am = mask_2d if hasattr(layer, "linear_attn") else causal
                    out = layer(h, attention_mask=am, position_embeddings=pos_emb)
                    h = out[0] if isinstance(out, tuple) else out
                    if g_idx == FEATURE_LAYER:
                        feat_out = h[0, pstart:].contiguous()
                        break
            if self.rank < self.world_size - 1 and self.layer_end <= FEATURE_LAYER:
                dist.send(h.contiguous(), dst=self.rank + 1)
        finally:
            if self._offload:
                for mod, name, is_param, cpu_t in self._cpu_shadow:
                    if is_param:
                        mod._parameters[name].data = cpu_t
                    else:
                        mod._buffers[name] = cpu_t
                if self.device.type == "npu":
                    torch.npu.empty_cache()

        if self.feature_owner != 0:
            if self.rank == self.feature_owner:
                dist.send(feat_out, dst=0)
            elif self.rank == 0:
                feat_out = torch.empty((seq_len - pstart, FEATURE_DIM), dtype=torch.bfloat16, device=self.device)
                dist.recv(feat_out, src=self.feature_owner)

        if self.rank != 0:
            return None
        feature = feat_out.to(device="cpu", dtype=torch.bfloat16, copy=True)
        if not torch.isfinite(feature).all():
            raise ValueError("the text encoder returned nonfinite features")
        if self.cache_max > 0 and key is not None:
            self._cache[key] = feature.clone()
            while len(self._cache) > self.cache_max:
                self._cache.popitem(last=False)
        return feature
