"""Exercise the actual LTX upscaler, audio/video VAEs and first W8A8 block only, with synthetic contexts."""

from dataclasses import replace
from copy import deepcopy
from pathlib import Path
import tempfile

import torch
from safetensors.torch import save_file

from smoke_sr import device
from ltx_stage import enable_eager_compat, refine
from models import ltx_args
from run_sr import mux


@torch.inference_mode()
def main():
    torch.manual_seed(98)
    torch.set_num_threads(6)
    dev = device()
    enable_eager_compat()
    from ltx_core import devices
    from ltx_int8 import make_stage, LTXModelConfigurator

    class FirstBlock:
        @classmethod
        def from_metadata(cls, metadata):
            meta = deepcopy(metadata)
            cfg = meta["config"]["transformer"]
            assert cfg["num_layers"] == 48
            cfg["num_layers"] = 1
            return LTXModelConfigurator.from_metadata(meta)

    def first_block(path, dtype, target):
        stage = make_stage(path, dtype, target)
        return stage.with_builder(replace(stage._transformer_builder, configurator=FirstBlock))

    original = devices.supports_float64
    devices.supports_float64 = lambda d: False if devices.resolve_device(d).type == "npu" else original(d)
    paths = ltx_args()
    paths["text_encoder_path"] = None
    with tempfile.TemporaryDirectory() as td:
        context = Path(td) / "test.safetensors"
        save_file(
            {"video_encoding": torch.randn(1, 16, 4096), "audio_encoding": torch.randn(1, 16, 2048)},
            str(context),
        )
        pcm = torch.randn(1, 2, 17640) * 0.001
        before = pcm.clone()
        x = torch.randn(1, 128, 2, 2, 3)
        frames = refine(
            x,
            pcm,
            "test",
            fps=25,
            seed=42,
            device=dev,
            **paths,
            context_path=context,
            stage_factory=first_block,
        )
        assert torch.equal(before, pcm)
        assert list(frames.shape) == [9, 128, 192, 3] and frames.float().std() > 0
        mux(Path(td), frames, pcm, dict(frames=10, working_frames=9, output=[192, 128],
            fps=25, temporal_factor=1, output_fps=25, output_frames=10, upscaled=[1, 128, 2, 4, 6]))
        print("PASS LTX real first W8A8 block, upscaler, audio VAE, joint Euler, decoder and mux")
        print("peak MiB", torch.npu.max_memory_allocated() / 2**20)


if __name__ == "__main__":
    main()
