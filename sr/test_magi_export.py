"""Verify the live MAGI sampler handoff on both presets with small synthetic stand-ins for DiT and encoders."""

from pathlib import Path
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
import torch
from inference.common.magi2_config import load_config
from inference.pipeline import pipeline as magi
from inference.pipeline.sr_bundle import read
from models import ROOT


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    pipe = object.__new__(magi.Magi2Pipeline)
    pipe.ec = load_config(ROOT / "opt/configs/magi2.json").evaluation_config
    pipe.model = object()
    pipe.sr_export = True
    pipe._calibration = False
    pipe.pp_text_encoder = None
    pipe._offload_non_dit = False
    pipe.device = torch.device("cpu")
    pipe._encode_conditions = lambda req, w, h, *, pre_text=None: dict(
        text=torch.randn(7, 5120),
        ref_images=[],
        ref_videos=[],
        ref_audios=[],
        audio_parents=[],
        first_frame=None,
    )
    pipe._decode_audio = lambda audio: torch.ones(len(audio) * 1024, 2).numpy()

    def standin(model, seq, **opts):
        assert opts["steps"] == 16 and opts["first_frame"] is None
        assert opts["video"].shape == (48, *seq.grid)
        seq.handoff = dict(sr_start=opts["sr_start"], base_steps=16, scheduled_steps=16, x0_predicted=False)
        seq.teacache_enabled = False
        return opts["video"], opts["audio"]

    with TemporaryDirectory(dir=Path(__file__).parent) as td, patch.object(magi, "denoise", standin):
        for res in ("256p", "540p"):
            for seconds in (2, 10):
                req = magi.Request(
                    prompt="A red fox", resolution=res, fps=12.5, seconds=seconds, enhance_prompt=False
                )
                output = Path(td) / f"case-{res}-{seconds}.mp4"
                pipe.run(req, str(output))
                assert not output.exists()
                data, meta, geo = read(output.with_suffix(".wan.safetensors"), "wan")
                assert data["waveform"].min() == 1 and meta["prompt"] == req.prompt
                print("PASS sampler to raw bundle", res, seconds, geo)
        pipe.sr_export = False
        pipe.audio_vae = type("Audio", (), dict(sample_rate=44100))()
        pipe._decode_video = lambda video, tail: torch.zeros(1, 1, 1, 3)
        with patch.object(magi, "save_video") as write:
            pipe.run(req, str(output))
            write.assert_called_once()
            assert write.call_args[0][0] == str(output)
        print("PASS default MAGI output path unchanged")
        with patch.object(magi, "save_video") as write, patch.dict("os.environ", {"MAGI2_SR_CAPTURE": "1"}):
            capture = Path(td) / "capture.mp4"
            pipe.run(req, str(capture))
            write.assert_called_once()
            data, meta, geo = read(capture.with_suffix(".wan.safetensors"), "wan")
            assert data["waveform"].shape[-1] == 441000
            print("PASS automatic sample retains Wan latent and MP4")


class ExportTests(unittest.TestCase):
    def test_sampler_export(self):
        run()


if __name__ == "__main__":
    run()
