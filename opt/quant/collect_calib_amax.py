"""Collect RedRoman SmoothQuant activation maxima on MAGI's W8A8 path.

Each EP worker records the inputs of the gate/up and down projections of
its own heads. Only a run-specific directory name crosses the network.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import json
import math
import os
from pathlib import Path
import tempfile
import time

import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import save_file

from inference.infra import parallel
from inference.model.magi2 import MultiHeadMoE, TEXT

ROOT = Path(__file__).resolve().parents[2]
CALIB_PROMPTS = (
    ("fox_snow",
     "A red fox walks through fresh snow among pine trees in golden winter sunlight. "
     "Only soft footsteps in snow and gentle forest wind, no music.", 42),
    ("tokyo_neon",
     "A cyberpunk street in Tokyo at night during rain, glowing neon reflections on wet asphalt, "
     "pedestrians with umbrellas walking past. Steady rain and city ambience.", 202),
    ("cafe_portrait",
     "Close-up portrait of a woman in a warm sunlit cafe speaking expressively while holding a ceramic coffee cup. "
     "Natural conversational voice and soft cafe murmur.", 303),
)
SAMPLE_STEPS = (0, 5, 10, 15)
SCHEMA = {
    f"block.layers.{layer}.mlp.moe_mlp.{name}": (4096, width)
    for layer in range(2, 38)
    for name, width in (("W_gate_up", 512), ("W_down", 2048))
}


def configure():
    # Override any settings inherited from an inference service. In particular,
    # a reused block stack would silently omit observations at a requested step.
    for key in tuple(os.environ):
        if key.startswith(("MAGI2_RR_", "MAGI2_NVFP4_", "MAGI2_W4A8_", "MAGI2_MXFP4_",
                           "MAGI2_TEACACHE_", "MAGI2_EXPERT_RESIDENT_")):
            del os.environ[key]
    os.environ.update(
        MAGI2_QUANT="w8a8", MAGI2_W8A8="1", MAGI2_W8A8_DENSE="1", MAGI2_W8A8_NZ="0",
        MAGI2_DUMMY_WEIGHTS="0", MAGI2_PARTIAL_LAYERS="off",
        MAGI2_TEACACHE_THRESHOLD="0", MAGI2_TEACACHE_MAX_SKIP="0",
        MAGI2_GMM_MAX_GROUPS="256", MAGI2_MOE_ROUTE="auto", MAGI2_MOE_CHUNK="auto",
        MAGI2_OFFLOAD_NON_DIT="1", MAGI2_PARALLEL_VAE="0",
        MAGI2_RESIDENT_SR="0", MAGI2_SR_EXPORT="0", MAGI2_SR_CAPTURE="0",
        MAGI2_ATTN="full", MAGI2_ATTN_SP="kv", MAGI2_KV_COMM_INT8="0",
        MAGI2_MHC="eager", MAGI2_MHC_PROJ_BF16="1", MAGI2_WARMUP="0",
        MAGI2_PARALLEL="overlap", MAGI2_PREFETCH="1", MAGI2_PREFETCH_SLOTS="2",
        MAGI2_EXPERT_RESIDENT_GIB="auto", MAGI2_PIN_EXPERTS="auto",
        MAGI2_HBM_RESERVE_GIB=os.getenv("MAGI2_HBM_RESERVE_GIB") or "auto", MAGI2_TEXT_MODE="pp_w8a8",
    )


def _accumulate(dst, rows, counts, padding):
    if rows.ndim != 2 or rows.size(1) != dst.size(1) or counts.shape != (len(dst),):
        raise ValueError(f"Activation or expert shape mismatch {rows.shape}, {counts.shape}, {dst.shape}")
    if rows.device.type == "npu":
        # Keep this offline observer independent of segment_reduce support
        # on CPU, leaving the original activations and NPU matmuls unchanged.
        rows, counts, padding = rows.cpu(), counts.cpu(), padding.cpu()
    magnitudes = rows.abs()
    if padding.numel():
        magnitudes.index_fill_(0, padding, 0)
    # dispatch() supplies a complete histogram. CUDA avoids a per-head host
    # readback of counts. The CPU path also validates the segment lengths.
    peaks = torch.segment_reduce(magnitudes, "max", lengths=counts, initial=0, unsafe=rows.is_cuda)
    torch.maximum(dst, peaks.float(), out=dst)


class Collector:
    """Observe real routed rows. Validate each head and step independently."""

    def __init__(self, model, steps, device):
        if torch.device(device).type == "npu":
            device = "cpu"
        self.model = model
        self.steps = set(steps)
        self.keys = {}
        self.tensors = {}
        self.heads = set()
        for prefix, m in model.named_modules():
            if not isinstance(m, MultiHeadMoE):
                continue
            if any(getattr(m, key, None) is None or getattr(m, key).dtype != torch.int8
                   for key in ("W_gate_up", "W_down")):
                raise ValueError(f"Expected W8A8 for {prefix}")
            if m.num_heads != m.local_heads * parallel.world_size() or m.head_start != parallel.rank() * m.local_heads:
                raise ValueError(f"Unexpected EP layout for {prefix}")
            names = prefix + ".W_gate_up", prefix + ".W_down"
            self.keys[m] = names
            self.heads.update((m, h) for h in range(m.local_heads))
            for key, width in zip(names, (m.d_head, m.d_expert)):
                self.tensors[key] = torch.zeros(m.local_heads * m.num_experts, width,
                                                device=device, dtype=torch.float32)
        if not self.keys or not self.steps:
            raise ValueError("Expected MoE layers and selected sampling steps")

    def _finish_step(self):
        if self.active and (self.completed.keys() != self.heads or any(
                rows != self.total for rows in self.completed.values())):
            raise RuntimeError(f"Incomplete W8A8 observations at step {self.step}")

    def _before(self, model, args, kwargs):
        self._finish_step()
        if getattr(kwargs.get("tea"), "enabled", False):
            raise RuntimeError("Disable TeaCache during calibration")
        self.step = kwargs["step"]
        self.active = self.step in self.steps
        for m in self.keys:
            m._calibrate_w8a8 = self.observe if self.active else None
        if not self.active:
            return
        if self.step in self.seen:
            raise RuntimeError(f"Duplicate calibration step {self.step}")
        self.seen.add(self.step)
        self.completed = {}
        modality, self.valid = args[3], args[5]
        self.total = len(modality)
        # Sequence pads only the tail with TEXT (the last stable sort key).
        # Local modality sorting followed by EP exchange preserves that tail.
        if not 0 < self.valid <= self.total or (self.valid < self.total and
                not torch.all(modality[self.valid:] == TEXT)):
            raise ValueError("Unexpected MAGI sequence padding")

    def observe(self, module, h, start, inputs, counts, inverse):
        # This callback runs directly after the regular, expert-sorted dispatch.
        key = module, h
        if start != self.completed.get(key, 0):
            raise RuntimeError("Missing or repeated MoE chunk")
        n, extra = divmod(len(inputs), module.top_k)
        if extra or not n or inverse.numel() != len(inputs):
            raise ValueError("Unexpected top-k dispatch")
        valid_rows = max(0, self.valid - start) * module.top_k
        padding = inverse[valid_rows:].to(device=inputs.device, dtype=torch.long)
        counts = counts.to(inputs.device)
        span = slice(h * module.num_experts, (h + 1) * module.num_experts)
        gate, down = self.keys[module]
        _accumulate(self.tensors[gate][span], inputs, counts, padding)

        def before_down(hidden):
            if len(hidden) != n * module.top_k:
                raise RuntimeError("Calibration requires an unsplit per-head GMM")
            _accumulate(self.tensors[down][span], hidden, counts, padding)
            self.completed[key] = start + n
            return hidden

        return before_down

    @contextmanager
    def prompt(self):
        self.seen, self.active = set(), False
        hook = self.model.register_forward_pre_hook(self._before, with_kwargs=True)
        try:
            yield
            self._finish_step()
            if self.steps != self.seen:
                raise RuntimeError(f"Missing calibration steps {sorted(self.steps - self.seen)}")
        finally:
            hook.remove()
            for m in self.keys:
                if hasattr(m, "_calibrate_w8a8"):
                    del m._calibrate_w8a8


def _save_atomic(tensors, path, metadata):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        save_file(tensors, str(temp), metadata=metadata)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def save_rank(tensors, directory, rank, world):
    data = {k: t.detach().cpu().float().contiguous() for k, t in tensors.items()}
    _save_atomic(data, directory / f"rank-{rank}.safetensors", {"rank": str(rank), "world": str(world)})


def merge(directory, world, output, metadata, schema=SCHEMA):
    """Validate rank identity, completeness, layout and values before replacing the destination."""
    merged = {}
    coverage = {"W_gate_up": [], "W_down": []}
    with ExitStack() as stack:
        readers = []
        for rank in range(world):
            path = directory / f"rank-{rank}.safetensors"
            reader = stack.enter_context(safe_open(str(path), framework="pt", device="cpu"))
            if reader.metadata() != {"rank": str(rank), "world": str(world)} or set(reader.keys()) != set(schema):
                raise ValueError(f"Incorrect rank or key set in {path}")
            readers.append(reader)
        for key, (experts, width) in schema.items():
            parts = [reader.get_tensor(key) for reader in readers]
            if experts % world or any(t.shape != (experts // world, width) or t.dtype != torch.float32
                                      for t in parts):
                raise ValueError(f"Bad shard shape or dtype for {key}")
            tensor = torch.cat(parts)
            if not torch.isfinite(tensor).all() or tensor.min() < 0 or tensor.max() == 0:
                raise ValueError(f"Missing or invalid calibration for {key}")
            coverage[key.rsplit(".", 1)[1]].append((tensor.amax(1) > 0).float().mean().item())
            merged[key] = tensor
    _save_atomic(merged, output, metadata)
    return coverage


def read_prompts(path):
    if path is None:
        return CALIB_PROMPTS
    items = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(items, list) or not items:
        raise ValueError("Expected a nonempty prompt list")
    rows = []
    for i, item in enumerate(items):
        if (not isinstance(item, dict) or not isinstance(item.get("prompt"), str)
                or not item["prompt"].strip() or type(item.get("seed")) is not int):
            raise ValueError(f"Expected prompt and integer seed for sample {i}")
        rows.append((item.get("name", str(i)), item["prompt"], item["seed"]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/magi2_redroman_calib_amax.safetensors")
    parser.add_argument("--source", type=Path, default=os.getenv("MAGI2_BF16_DIR") or None,
                        help="BF16 weights (defaults to MAGI2_BF16_DIR, then the config's MAGI2_CKPT_ROOT/base)")
    parser.add_argument("--config", type=Path, default=ROOT / "opt/configs/magi2.json")
    parser.add_argument("--prompts", type=Path, help="JSON list of {prompt, seed, name?}")
    parser.add_argument("--steps", default=",".join(map(str, SAMPLE_STEPS)),
                        help="Comma-separated, zero-based denoise steps")
    parser.add_argument("--resolution", default="448x256")
    parser.add_argument("--seconds", type=float, default=10.)
    parser.add_argument("--fps", type=float, choices=(12.5, 25.), default=12.5)
    args = parser.parse_args()
    configure()
    from inference.common.magi2_config import load_config
    from inference.pipeline.pipeline import Magi2Pipeline, Request, resolve_size

    cfg = load_config(args.config)
    if args.source is not None:
        source = args.source.expanduser().resolve(strict=True)
        cfg.evaluation_config.model_path = str(source)
        cfg.evaluation_config.audio_latent_stats_path = str(source / "audio_latent_stats.safetensors")
    steps = tuple(int(i) for i in args.steps.split(","))
    if len(set(steps)) != len(steps) or not all(0 <= i < cfg.evaluation_config.num_inference_steps for i in steps):
        parser.error("Expected distinct steps inside the schedule")
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("Expected a positive duration")
    resolve_size(args.resolution, "16:9")
    prompts = read_prompts(args.prompts)
    device = parallel.init_distributed()
    rank, world = parallel.rank(), parallel.world_size()
    output = args.output.expanduser().resolve()
    try:
        if world not in (1, 2, 4, 8):
            raise ValueError("W8A8 calibration requires 1, 2, 4 or 8 ranks")
        if world < 4:
            os.environ["MAGI2_TEXT_MODE"] = "stream"
        output.parent.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        pipeline = Magi2Pipeline(cfg, device, calibration=True)
        collector = Collector(pipeline.model, steps, device)
        if set(collector.tensors) != set(SCHEMA):
            raise RuntimeError("Expected all 36 MAGI-2 MoE layers")
        for i, (name, prompt, seed) in enumerate(prompts, 1):
            req = Request(prompt=prompt, resolution=args.resolution, fps=args.fps, seconds=args.seconds,
                          seed=seed, enhance_prompt=False)
            with collector.prompt():
                pipeline.generate(req)
            if rank == 0:
                print(f"[calib] {i}/{len(prompts)} {name}, steps={sorted(collector.seen)}", flush=True)
        directory = Path(parallel.broadcast_object(
            tempfile.mkdtemp(prefix=".amax-", dir=output.parent) if rank == 0 else None))
        save_rank(collector.tensors, directory, rank, world)
        parallel.barrier()
        if rank == 0:
            metadata = dict(source=f"MAGI-2 {device.type.upper()} W8A8", steps=args.steps, prompts=str(len(prompts)),
                            fps=str(args.fps), seconds=str(args.seconds), resolution=args.resolution)
            coverage = merge(directory, world, output, metadata)
            for i in range(world):
                (directory / f"rank-{i}.safetensors").unlink()
            directory.rmdir()
            print(f"[calib] {len(SCHEMA)} tensors written to {output} in {time.perf_counter()-start:.1f}s")
            for key, values in coverage.items():
                print(f"[calib] {key} expert coverage {min(values):.2%} to {max(values):.2%}")
        parallel.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
