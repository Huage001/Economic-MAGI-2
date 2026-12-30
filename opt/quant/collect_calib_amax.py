"""Collect the gate/up input maxima used by 950DT MXFP4-H32 from real W8A8 denoising runs."""
from __future__ import annotations

import argparse
import os
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import save_file

from inference.infra.mxfp4_manifest import BANK_SHAPES, EXPERTS_PER_HEAD, HEADS
from quant.quantize_mxfp4 import validate_calibration

PROMPTS = (
    (
        "A red fox walks through fresh snow among pine trees in golden winter sunlight. "
        "Only soft footsteps in snow and gentle forest wind, no music.",
        42,
    ),
    (
        "A cyberpunk street in Tokyo at night during rain, glowing neon reflections on wet asphalt, "
        "pedestrians with umbrellas walking past. Steady rain and city ambience.",
        202,
    ),
    (
        "Close-up portrait of a woman in a warm sunlit cafe speaking expressively while holding a ceramic coffee cup. "
        "Natural conversational voice and soft cafe murmur.",
        303,
    ),
)
SAMPLE_STEPS = (0, 5, 10, 15)
KEYS = tuple(k for k in BANK_SHAPES if k.endswith("W_gate_up"))


def update_amax(buffer, x, ids):
    """Accumulate exactly the rows selected for each expert, without a second NPU dispatch."""
    # x is [tokens, local_heads, width], ids is [local_heads, tokens, top_k].
    # Keep only one copy of each input token on the CPU, not top_k expanded activations.
    rows = x.detach().transpose(0, 1).contiguous().to("cpu", dtype=torch.float32).abs()
    selected = ids.detach().to("cpu", dtype=torch.int64)
    for head, data in enumerate(rows):
        for column in selected[head].unbind(1):
            index = column[:, None].expand_as(data)
            buffer[head].scatter_reduce_(0, index, data, reduce="amax", include_self=True)


@contextmanager
def sample_routes(model, rank, world_size):
    """Observe the normal routing result without replacing any expert computation."""
    active = False
    hits = {key: 0 for key in KEYS}
    buffers = {}

    def before_denoise_step(module, args, kwargs):
        nonlocal active
        active = kwargs["step"] in SAMPLE_STEPS

    def observe(key, original):
        def route(x, *args, **kwargs):
            probs, ids = original(x, *args, **kwargs)
            if active:
                update_amax(buffers[key], x, ids)
                hits[key] += 1
            return probs, ids
        return route

    with ExitStack() as stack:
        hook = model.register_forward_pre_hook(before_denoise_step, with_kwargs=True)
        stack.callback(hook.remove)
        for key in KEYS:
            layer = int(key.split(".")[2])
            moe = model.block.layers[layer].mlp.moe_mlp
            if (moe.head_start != rank * moe.local_heads or moe.local_heads * world_size != HEADS
                    or moe.num_experts != EXPERTS_PER_HEAD or moe.d_head != BANK_SHAPES[key][2]):
                raise ValueError(f"Unexpected head partition for {key}")
            buffers[key] = torch.zeros(moe.local_heads, moe.num_experts, moe.d_head, dtype=torch.float32)
            moe._route = observe(key, moe._route)
            stack.callback(delattr, moe, "_route")
        yield buffers, hits


def publish(buffers, output, parallel):
    """Write disjoint rank contributions and publish only after validating the complete file."""
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = TemporaryDirectory(dir=output.parent, prefix=".calib-") if parallel.is_main() else nullcontext()
    with temp as directory:
        stage = Path(parallel.broadcast_object(directory))
        local = {key: values.flatten(0, 1) for key, values in buffers.items()}
        save_file(local, str(stage / f"rank-{parallel.rank()}.safetensors"))
        parallel.barrier()
        if parallel.is_main():
            tmp = stage / "calib.safetensors"
            with ExitStack() as stack:
                readers = [
                    stack.enter_context(safe_open(stage / f"rank-{rank}.safetensors", framework="pt"))
                    for rank in range(parallel.world_size())
                ]
                tensors = {key: torch.cat([r.get_tensor(key) for r in readers]) for key in KEYS}
                save_file(tensors, str(tmp))
            validate_calibration(tmp)
            coverage = [float((v.amax(dim=1) > 0).float().mean()) for v in tensors.values()]
            os.replace(tmp, output)
            print(f"[calib] {output}, {len(tensors)} tensors, per-layer expert coverage "
                  f"{min(coverage):.2%} to {max(coverage):.2%}", flush=True)
        parallel.barrier()


def main():
    ckpt = Path(os.getenv("MAGI2_CKPT_ROOT", "ckpt"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(os.getenv("MAGI2_BF16_DIR", ckpt / "base")))
    parser.add_argument("--output", type=Path,
                        default=Path(os.getenv("MAGI2_MXFP4_CALIB", ckpt / "calib_amax.safetensors")))
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/magi2.json")
    args = parser.parse_args()
    if args.output.exists():
        validate_calibration(args.output)
        print(f"[calib] reusing {args.output}", flush=True)
        return
    if int(os.environ.get("WORLD_SIZE", "1")) not in (1, 2, 4, 8):
        parser.error("Use 1, 2, 4 or 8 ranks")
    os.environ.update(MAGI2_QUANT="w8a8", MAGI2_BF16_DIR=str(args.source.resolve(strict=True)),
                      MAGI2_RUST_MXFP4="0", MAGI2_TEACACHE_THRESHOLD="0", MAGI2_ATTN="full",
                      MAGI2_PARALLEL_VAE="0", MAGI2_SR_EXPORT="0", MAGI2_RESIDENT_SR="0")

    # Standalone use also benefits from the service's INT8 head residency and prefetch.
    os.environ.setdefault("MAGI2_EXPERT_RESIDENT_GIB", "auto")
    os.environ.setdefault("MAGI2_PREFETCH", "1")
    os.environ.setdefault("MAGI2_MOE_RESIDENT_NZ", "0")

    from inference.common.magi2_config import load_config
    from inference.infra import parallel
    from inference.pipeline.pipeline import Magi2Pipeline, Request

    device = parallel.init_distributed()
    try:
        config = load_config(str(args.config))
        pipeline = Magi2Pipeline(config, device, calibration=True)
        with sample_routes(pipeline.model, parallel.rank(), parallel.world_size()) as (buffers, hits):
            for i, (prompt, seed) in enumerate(PROMPTS, 1):
                pipeline.generate(Request(prompt=prompt, seed=seed, seconds=4.0, resolution="448x256",
                                          fps=12.5, enhance_prompt=False))
                for key, count in hits.items():
                    if count != i * len(SAMPLE_STEPS):
                        raise RuntimeError(f"Missing calibration steps for {key}, observed {count} route calls")
                if parallel.is_main():
                    print(f"[calib] sampled {i}/{len(PROMPTS)} prompts", flush=True)
        publish(buffers, args.output, parallel)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
