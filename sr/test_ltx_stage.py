"""Run python test_ltx_stage.py. Tests with installed ltx-pipelines use the real Euler loop."""

from __future__ import annotations

from collections import namedtuple
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path
import os
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

import ltx_stage as ltx
import ltx_sp
from ltx_hot import HotModels


Pair = namedtuple("Pair", "video audio")
HAS_LTX = all(find_spec(dep) is not None for dep in ("ltx_pipelines", "torchaudio"))
SIGMAS = [0.725, 0.421875, 0.0]
KW = dict(
    fps=12.5,
    seed=42,
    device="cpu",
    transformer_path="model",
    video_vae_path="video",
    audio_vae_path="audio",
    text_encoder_path="gemma",
    upscaler_path="x2",
    temporal_upscaler_path="time-x2",
)


class Stub:
    """Small deterministic stand-ins for checkpoint-backed models."""

    def __init__(self):
        self.draws = []
        self.forwards = []
        self.sigmas = []
        self.samples = []
        self.prompts = []
        self.upsamplers = []
        self.api = NS(
            ModelPaths=NS(
                from_split=lambda **kw: NS(
                    transformer=lambda: kw["transformer_path"],
                    video_vae=lambda: kw["video_vae_path"],
                    audio_vae=lambda: kw["audio_vae_path"],
                )
            ),
            PromptEncoder=lambda *args: self.encode_prompt,
            Audio=NS,
            AudioLatentShape=NS(from_duration=lambda duration, **kw: NS(frames=round(duration * 25))),
            AudioConditioner=lambda *args: lambda fn: fn(None),
            encode_audio=self.encode_audio,
            VideoUpsampler=self.upsample,
            ModalitySpec=NS,
            VideoAudio=Pair,
            sigmas=torch.tensor(SIGMAS),
            GaussianNoiser=lambda generator: self.noise,
            SimpleDenoiser=lambda: self.joint,
            DiffusionStage=NS(from_checkpoint=lambda *args: self.stage),
            TileSizeConfig=NS(default=lambda: None),
            VideoDecoder=lambda *args, **kw: self.decode,
        )

    def upsample(self, checkpoint, path, dtype, device):
        self.upsamplers.append(path)
        if path == "time-x2":
            return lambda z: z.repeat_interleave(2, 2)[:, :, :-1]
        return lambda z: z.repeat_interleave(2, -2).repeat_interleave(2, -1)

    def encode_prompt(self, prompts, enhance_first_prompt):
        assert not enhance_first_prompt
        self.prompts.extend(prompts)
        return [NS(video_encoding=torch.randn(1, 5, 12), audio_encoding=torch.randn(1, 5, 8))]

    def encode_audio(self, audio, encoder, processor):
        assert audio.sampling_rate == 44100
        self.samples.append(audio.waveform.clone())
        return audio.waveform.mean().expand(1, 8, round(audio.waveform.size(-1) / 44100 * 25) + 1, 16).clone()

    def noise(self, state, scale):
        assert not state.frozen and scale > 0
        self.draws.append(scale)
        return NS(latent=state.latent * (1 - scale), frozen=False)

    def joint(self, transformer, video, audio, sigmas, i, vc, ac):
        assert audio.frozen and not video.frozen
        assert vc.size(-1) == 12 and ac.size(-1) == 8
        self.forwards.append(audio.latent.clone())
        self.sigmas.append(sigmas[i].item())
        return Pair(video.latent + audio.latent.mean(), audio.latent + 1)

    @staticmethod
    def stage(*, denoiser, sigmas, noiser, modalities):
        v, a = modalities
        assert v.conditioning_fps == a.conditioning_fps == 25
        assert a.noise_scale == 0 and a.frozen
        vs = noiser(v, v.noise_scale)
        aud = noiser(a, a.noise_scale)
        for i in range(len(sigmas) - 1):
            new_v, new_a = denoiser(None, vs, aud, sigmas, i, v.context, a.context)
            assert new_a is None, "Audio must never be stepped"
            vs = NS(latent=new_v, frozen=False)
        return Pair(vs, aud)

    @staticmethod
    def decode(latent, **kwargs):
        _, _, t, h, w = latent.shape
        frames = 8 * (t - 1) + 1
        rgb = latent.mean().expand(frames, h * 32, w * 32, 3)
        yield from rgb.split(7)


class StageTests(unittest.TestCase):
    def setUp(self):
        self.stub = Stub()
        torch.set_num_threads(1)

    def test_joint_with_cache(self):
        pcm = torch.full((1, 2, 89088), 0.125)
        orig = pcm.clone()
        z = torch.zeros(1, 128, 4, 2, 3)
        with TemporaryDirectory() as tmp, patch.object(ltx, "_api", return_value=self.stub.api):
            cache = Path(tmp) / "ctx.safetensors"
            y = ltx.refine(z, pcm, "snow", save_context_path=cache, **KW)
            self.assertEqual(y.dtype, torch.uint8)
            self.assertEqual(y.shape, (49, 128, 192, 3))
            self.assertEqual(self.stub.upsamplers, ["time-x2", "x2"])
            self.assertEqual(y[0, 0, 0, 0].item(), 64)
            self.assertEqual(len(self.stub.draws), 1)
            self.assertEqual(len(self.stub.forwards), 2)
            for audio in self.stub.forwards:
                self.assertEqual(audio.shape, (1, 8, 49, 16))
                self.assertTrue(audio.eq(0.125).all())
            self.assertTrue(torch.equal(pcm, orig))
            self.assertTrue(torch.equal(self.stub.samples[0], pcm[:, :, :86436]))
            result = ltx.refine(z, pcm * 0, "snow", context_path=cache, **(KW | {"text_encoder_path": None}))
            self.assertFalse(torch.equal(result, y), "Audio has to condition the video")
            self.assertEqual(self.stub.prompts, ["snow"])
            with self.assertRaisesRegex(ValueError, "another prompt"):
                ltx.refine(z, pcm, "rain", context_path=cache, **KW)

    def test_25fps_source_bypasses_temporal_and_keeps_full_audio(self):
        z = torch.zeros(1, 128, 4, 2, 3)
        for n, path in ((26, "time-x2"), (22, None)):
            with self.subTest(n=n), patch.object(ltx, "_api", return_value=self.stub.api):
                pcm = torch.randn(1, 2, n * 1764) * 0.01
                before = pcm.clone()
                self.stub.upsamplers.clear()
                y = ltx.refine(z, pcm, "snow", **(KW | dict(fps=25, temporal_upscaler_path=path)))
                self.assertEqual(y.shape, (25, 128, 192, 3))
                self.assertEqual(self.stub.upsamplers, ["x2"])
                self.assertTrue(torch.equal(self.stub.samples[-1], before))
                self.assertTrue(torch.equal(pcm, before))
                self.assertTrue(all(a.shape[2] == n for a in self.stub.forwards[-2:]))
                self.assertTrue(all(torch.equal(self.stub.forwards[-1], a) for a in self.stub.forwards[-2:]))
        self.assertEqual(len(self.stub.draws), 2)
        self.assertEqual(len(self.stub.forwards), 4)

    def test_request_schedules(self):
        pcm = torch.full((1, 2, 44100), 0.125)
        original = pcm.clone()
        z = torch.full((1, 128, 2, 1, 1), 0.25)
        with patch.object(ltx, "_api", return_value=self.stub.api):
            for schedule in (None, [0.25, 0], [0.7, 0.6, 0.4, 0.2, 0], None):
                self.stub.draws.clear()
                self.stub.forwards.clear()
                self.stub.sigmas.clear()
                ltx.refine(z, pcm, "snow", sigmas=schedule, **KW)
                expected = torch.tensor(SIGMAS if schedule is None else schedule).tolist()
                self.assertEqual(self.stub.draws, expected[:1])
                self.assertEqual(self.stub.sigmas, expected[:-1])
                self.assertEqual(len(self.stub.forwards), len(expected) - 1)
                self.assertTrue(all(a.eq(0.125).all() for a in self.stub.forwards))
                self.assertTrue(torch.equal(pcm, original))
        self.assertTrue(torch.equal(self.stub.api.sigmas, torch.tensor(SIGMAS)))

    def test_decode_only(self):
        pcm = torch.randn(1, 2, 44100)
        original = pcm.clone()
        z = torch.full((1, 128, 2, 1, 1), 0.25)
        with patch.object(ltx, "_api", return_value=self.stub.api):
            for fps, frames in ((12.5, 17), (25, 9)):
                opts = KW | dict(fps=fps, text_encoder_path=None, stage_factory=lambda *args: self.fail("built DiT"))
                y = ltx.refine(z, pcm, "ignored", sigmas=[0.0], **opts)
                self.assertEqual(y.shape, (frames, 64, 64, 3))
                self.assertTrue(y.eq(64).all())
        self.assertEqual(self.stub.upsamplers, ["time-x2", "x2", "x2"])
        self.assertFalse(self.stub.prompts or self.stub.samples or self.stub.draws or self.stub.forwards)
        self.assertTrue(torch.equal(pcm, original))

    def test_distributed_hot_schedule_switch(self):
        for ws in (1, 2, 4, 8):
            with self.subTest(world_size=ws):
                self._hot_schedule(ws)

    def _hot_schedule(self, ws):
        # Run the primary and peer paths in sequence using the same broadcast payloads.
        peers = [[] for _ in range(ws)]
        stub = Stub()

        class Cache(HotModels):
            def prepare(self, api, *args):
                return api

            def stage(self, build, grid):
                self._grid = grid
                return self.get("dit", lambda: stub.stage)

        pcm = torch.full((1, 2, 44100), 0.125)
        original = pcm.clone()
        z = torch.full((1, 128, 2, 1, 1), 0.25)
        opts = KW | dict(device=torch.device("cpu"), stage_factory=stub.stage)
        for rank in range(ws):
            hot = Cache()
            hot.get("video_decoder", lambda: NS(decode_video=stub.decode))

            def broadcast(buf, src):
                self.assertEqual(src, 0)
                if not rank:
                    for packets in peers[1:]:
                        packets.append(buf.clone() if torch.is_tensor(buf) else list(buf))
                else:
                    buf[:] = peers[rank].pop(0)

            group = NS(get_rank=lambda: rank, get_world_size=lambda: ws, barrier=lambda: None,
                       broadcast=broadcast, broadcast_object_list=broadcast)
            with (
                patch.object(ltx_sp, "dist", group),
                patch.object(ltx_sp, "_api", return_value=stub.api),
                patch.dict(os.environ, {"LTX_PARALLEL": "tp", "LTX_SAVE_CHECK_LATENT": ""}),
            ):
                for schedule in (None, [0.0], [0.909375, 0.725, 0.421875, 0], None):
                    stub.sigmas.clear()
                    stub.draws.clear()
                    skip = schedule == [0.0]
                    result = ltx_sp.refine_distributed(
                        z if not rank else None, pcm if not rank else None, "other" if skip else "snow",
                        hot=hot, sigmas=schedule, **(opts | dict(fps=25 if skip else 12.5)),
                    )
                    expected = torch.tensor(SIGMAS if schedule is None else schedule).tolist()[:-1]
                    self.assertEqual(stub.sigmas, expected)
                    self.assertEqual(stub.draws, expected[:1])
                    self.assertEqual(hot.stats()["grid"], (3, 2, 2))
                    if rank:
                        self.assertIsNone(result)
                    elif skip:
                        self.assertEqual(result.shape, (9, 64, 64, 3))
                        self.assertTrue(result.eq(64).all())
            self.assertEqual(hot.stats()["loads"], {"video_decoder": 1, "context": 1, "dit": 1})
            self.assertEqual(hot.stats()["hits"]["dit"], 2)
        self.assertFalse(any(peers))
        self.assertEqual(stub.prompts, ["snow"])
        self.assertEqual(len(stub.samples), 3)
        self.assertEqual(len(stub.forwards), (2 + 0 + 3 + 2) * ws)
        self.assertTrue(all(a.eq(0.125).all() for a in stub.forwards))
        self.assertTrue(torch.equal(pcm, original))

    def test_shortened_loop_rejected(self):
        def truncated(**kwargs):
            kwargs["sigmas"] = kwargs["sigmas"][:-1]
            return self.stub.stage(**kwargs)

        z = torch.zeros(1, 128, 2, 1, 1)
        with patch.object(ltx, "_api", return_value=self.stub.api), self.assertRaisesRegex(RuntimeError, r"1 joint forwards, expected 2"):
            ltx.refine(z, torch.zeros(1, 2, 44100), "snow", stage_factory=lambda *args: truncated, **KW)

    def test_cached_video_alone_rejected(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.safetensors"
            save_file({"video_context": torch.randn(1, 5, 8)}, str(path))
            with self.assertRaisesRegex(ValueError, "both"):
                ltx._contexts(None, None, "test", None, None, path, None)

    def test_audio_timing(self):
        z = ltx._audio(self.stub.api, "audio", torch.ones(1, 2, 87654), 2.0)
        self.assertEqual(z.size(2), 50)
        self.assertEqual(self.stub.samples[0].size(-1), 88200)
        self.assertFalse(self.stub.samples[0][..., 87654:].count_nonzero())

    def test_cuda_mask(self):
        mask = torch.tensor([[[[0.0, 0.0, -torch.inf]]]])
        self.assertIs(ltx._cuda_mask(mask, 2, 4, 3), mask)
        q = torch.randn(2, 4, 16)
        k, v = torch.randn(2, 2, 3, 16)
        expected = ltx._cuda_attention(q, k[:, :2], v[:, :2], 2)
        for bias in (mask, mask == 0, mask.view(1, 3), mask.view(1, 1, 3)):
            torch.testing.assert_close(ltx._cuda_attention(q, k, v, 2, bias), expected)
        with self.assertRaises(ValueError):
            ltx._cuda_mask(mask, 2, 4, 7)

    def test_prompt_adapter(self):
        calls = []

        def adapt(encoder, attention):
            calls.append(attention)
            return encoder

        with TemporaryDirectory() as tmp:
            cache = Path(tmp) / "ctx.safetensors"
            args = (self.stub.api, None, "test", torch.device("cpu"), torch.bfloat16)
            ltx._contexts(*args, None, cache, adapt)
            ltx._contexts(*args, cache, None, adapt)
        self.assertEqual(calls, [None])

    def test_validation(self):
        with self.assertRaisesRegex(ValueError, "normalized LTX video"):
            ltx.refine(torch.zeros(1, 48, 7, 8, 8), torch.ones(1, 2, 8000), "snow", **KW)
        with self.assertRaisesRegex(ValueError, "stereo waveform"):
            ltx.refine(torch.zeros(1, 128, 4, 4, 4), torch.ones(1, 8000), "snow", **KW)
        for s in ([], [0, 0], [float("nan"), 0], [1.0, 0.7, 0.8, 0.0], [1.0], [-1.0, 0.0], [1.0, 0.1]):
            with self.assertRaisesRegex(ValueError, "sigmas"):
                ltx._joint_refine(None, None, None, None, None, 12.5, s, None)

    @unittest.skipUnless(HAS_LTX, "optional LTX 1.6.3 and torchaudio integration")
    def test_real_ltx_euler_loop(self):
        # Real state creation, patchification, noise, SimpleDenoiser, Euler and unpatchification.
        # Only checkpoint construction and the transformer itself are substituted.
        api = ltx._api()
        device = torch.device("cpu")
        stage = api.DiffusionStage.from_checkpoint("unused.safetensors", torch.bfloat16, device)
        calls = []

        class TinyAV(torch.nn.Module):
            def forward(self, video, audio, perturbations):
                assert audio.enabled and video.enabled
                assert not audio.sigma.count_nonzero() and not audio.timesteps.per_token().count_nonzero()
                assert video.sigma.min() > 0 and video.timesteps.per_token().min() > 0
                calls.append(audio.latent.clone())
                return torch.full_like(video.latent, audio.latent.mean()), audio.latent + 1

        video = torch.zeros(1, 128, 4, 4, 6, dtype=torch.bfloat16)
        audio = torch.randn(1, 8, 50, 16, dtype=torch.bfloat16)
        ctx = (torch.ones(1, 8, 12), torch.ones(1, 8, 8))
        with (
            patch.object(stage, "_transformer_ctx", return_value=nullcontext(TinyAV())),
            patch.object(stage, "_assert_supports_conditionings", return_value=None),
        ):
            for schedule in (api.sigmas, [0.5, 0.2, 0], [0.0], [0.25, 0]):
                calls.clear()
                generator = torch.Generator().manual_seed(42)
                initial = generator.get_state()
                result = ltx._joint_refine(api, stage, video, audio, ctx, 12.5, schedule, generator)
                self.assertEqual(len(calls), len(schedule) - 1)
                self.assertTrue(all(torch.equal(a, calls[0]) for a in calls))
                self.assertEqual(result.shape, video.shape)
                self.assertTrue(torch.isfinite(result).all())
                if len(schedule) == 1:
                    self.assertIs(result, video)
                    self.assertTrue(torch.equal(generator.get_state(), initial))

    @unittest.skipUnless(HAS_LTX, "optional LTX 1.6.3 and torchaudio integration")
    @torch.inference_mode()
    def test_ltx_audio_affects_video(self):
        # Test actual cross-attention on a one-layer LTX transformer with synthetic weights.
        tag = os.getenv("LTX_SMOKE_DEVICE", "cpu")
        if tag.startswith("cuda"):

            if torch.cuda.device_count() != 1:
                self.fail("Expose only one device for this optional test")
            torch.cuda.set_device(0)
            torch.cuda.set_per_process_memory_fraction(0.05, 0)
            if torch.cuda.mem_get_info(0)[0] < 8 * 2**30:
                self.skipTest("Less than 8 GiB free on selected GPU")
        api = ltx._api()
        from ltx_core.model.transformer.model import LTXModel, X0Model
        from ltx_core.model.transformer.attention import AttentionOps

        device = torch.device(tag)
        dtype = torch.bfloat16
        torch.manual_seed(74)
        stage = api.DiffusionStage.from_checkpoint("unused.safetensors", dtype, device)
        fused = AttentionOps(ltx._cuda_attention, ltx._cuda_attention) if device.type == "cuda" else None
        model = LTXModel(
            num_layers=1,
            num_attention_heads=2,
            audio_num_attention_heads=2,
            cross_attention_dim=256,
            audio_cross_attention_dim=128,
            apply_gated_attention=True,
            cross_attention_adaln=True,
            ff_bias=False,
            audio_ff_bias=False,
            use_keyframes_abs_pos_embedding=True,
            attention_ops=fused,
        )
        for param in model.parameters():
            param.uniform_(-0.07, 0.07)
        model = X0Model(model).eval().to(device=device, dtype=dtype)
        video = torch.zeros(1, 128, 4, 4, 6, dtype=dtype, device=device)
        audio = torch.randn(1, 8, 50, 16, dtype=dtype).to(device)
        ctx = (
            torch.ones(1, 8, 256, dtype=dtype, device=device),
            torch.ones(1, 8, 128, dtype=dtype, device=device),
        )

        def generate(sound):
            with (
                patch.object(stage, "_transformer_ctx", return_value=nullcontext(model)),
                patch.object(stage, "_assert_supports_conditionings", return_value=None),
            ):
                generator = torch.Generator(device=device).manual_seed(42)
                return ltx._joint_refine(api, stage, video, sound, ctx, 12.5, api.sigmas, generator).cpu()

        y = generate(audio)
        z = generate(-audio)
        self.assertTrue(torch.isfinite(y).all() and torch.isfinite(z).all())
        self.assertTrue(torch.equal(y, generate(audio)), "Fixed seed must reproduce fixed-audio video")
        self.assertFalse(torch.equal(y, z), "Changing only frozen audio must affect LTX video")
        print("[LTX] one-layer AV forward on", device, "max video change", (y - z).abs().max().item())


if __name__ == "__main__":
    unittest.main(verbosity=2)
