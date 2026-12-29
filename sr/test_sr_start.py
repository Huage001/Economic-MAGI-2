"""Exercise the real MAGI denoising loop and TeaCache on CPU without model weights."""

from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch


def load_sampler():
    # Keep the actual pipeline source, shifts, attention plan, TeaCache and SR
    # parser. Isolate imports of the GPU models, I/O and distributed runtime.
    opt = Path(__file__).resolve().parents[1] / "opt"
    spec = spec_from_file_location("inference.pipeline._cpu_sampler", opt / "inference/pipeline/pipeline.py")
    mod = module_from_spec(spec)
    unused = (
        "soundfile", "PIL", "inference.common.magi2_config", "inference.infra", "inference.infra.checkpoint",
        "inference.model.ear_vae", "inference.model.magi2", "inference.model.text_encoder",
        "inference.model.turbo_vaed", "inference.model.vae2_2", "inference.prompt_enhancement",
        "inference.utils", "inference.pipeline.data_proxy", "inference.pipeline.references",
    )
    modules = {name: Mock(name=name) for name in unused}
    modules[spec.name] = mod
    with patch.object(sys, "path", [str(opt), *sys.path]), patch.dict(sys.modules, modules):
        spec.loader.exec_module(mod)
    return mod.denoise


denoise = load_sampler()


class RecordingSequence:
    grid = (3, 1, 2)
    V, A = 6, 3
    cfg = SimpleNamespace(time_channel_dim=2)

    def __init__(self):
        self.calls = []
        self.computed = []

    def forward(self, model, video, video_t, audio, audio_t, *, step, plan, tea):
        self.calls.append((step, video.clone(), video_t.clone(), audio.clone(), audio_t))
        hidden = torch.ones(self.V + self.A, 3, device="cpu")
        hidden[:self.V, 0] = video_t.repeat_interleave(2)
        hidden[self.V:, 0] = audio_t

        # Nonconstant, distinct velocities expose a rescaled schedule or
        # an accidental use of the video timestep for the audio update.
        def compute(x):
            self.computed.append(step)
            out = x.clone()
            out[:self.V, 2] = 1 + 2 * x[:self.V, 0]
            out[self.V:, 2] = -2 - x[self.V:, 0].square()
            return out

        out = tea.apply(hidden, step=step, stage=plan.stage(step, self.V), row_start=0, compute=compute)
        return (out[:self.V, 2].reshape(1, *self.grid).expand_as(video),
                out[self.V:, 2:3].expand_as(audio))


def clock(i, shift):
    # Independent scalar reference for the original 16-step schedule.
    return (16 - i) * shift / (i + (16 - i) * shift)


class HandoffTests(unittest.TestCase):
    def sample(self, start, stop, *, hold=True, cache=False, skips=()):
        seq = RecordingSequence()
        video = torch.linspace(-1, 1, 12, device="cpu").view(2, *seq.grid)
        audio = torch.linspace(-2, 2, 192, device="cpu").view(seq.A, 64)
        first = torch.full_like(video[:, :1], 7.0) if hold else None
        env = dict(MAGI2_ATTN="hybrid", MAGI2_TEACACHE_THRESHOLD="0.25" if cache else "0",
                   MAGI2_TEACACHE_MAX_SKIP="1", MAGI2_TEACACHE_TIME_WEIGHT="0.25", MAGI2_TEACACHE_COEFFS="")
        options = {} if start is None else {"sr_start": start}
        with patch.dict(os.environ, env):
            result_v, result_a = denoise(object(), seq, video=video.clone(), audio=audio.clone(),
                                         first_frame=first, steps=16, video_shift=7, audio_shift=3, **options)

        self.assertEqual(len(seq.calls), stop)
        self.assertEqual(seq.handoff["scheduled_steps"], 16)
        self.assertEqual(seq.handoff["base_steps"], stop)
        self.assertEqual(seq.handoff["x0_predicted"], stop < 16)
        self.assertAlmostEqual(seq.handoff["last_video_t"], clock(stop - 1, 7), places=6)
        self.assertAlmostEqual(seq.handoff["last_audio_t"], clock(stop - 1, 3), places=6)
        self.assertEqual(seq.teacache_enabled, cache)
        self.assertEqual(seq.computed, [i for i in range(stop) if i + 1 not in skips])
        self.assertEqual([e["step"] + 1 for e in seq.optimization_trace if e["skipped"]], list(skips))
        self.assertEqual([e["stage"] for e in seq.optimization_trace], (["spark"] * 4 + ["block"] * 12)[:stop])

        # Integrate with scalar times and a separate reference for each stream.
        # Skips reuse the last velocity, not the last step's time interval.
        shift_v = shift_a = 0.0
        moving = slice(1, None) if hold else slice(None)
        for i, (step, x, tv, y, ta) in enumerate(seq.calls):
            self.assertEqual(step, i)
            v, a = clock(i, 7), clock(i, 3)
            torch.testing.assert_close(tv[moving], torch.full_like(tv[moving], v))
            self.assertAlmostEqual(ta, a, places=6)
            if hold:
                self.assertEqual(tv[0].item(), 0.0)
                torch.testing.assert_close(x[:, :1], first, rtol=0, atol=0)
            torch.testing.assert_close(x[:, moving], video[:, moving] - shift_v)
            torch.testing.assert_close(y, audio - shift_a)
            if i + 1 not in skips:
                velocity_v, velocity_a = 1 + 2 * v, -2 - a * a
            next_v = clock(i + 1, 7) if i + 1 < stop else 0.0
            next_a = clock(i + 1, 3) if i + 1 < stop else 0.0
            shift_v += velocity_v * (v - next_v)
            shift_a += velocity_a * (a - next_a)
        if hold:
            torch.testing.assert_close(result_v[:, :1], first, rtol=0, atol=0)
        torch.testing.assert_close(result_v[:, moving], video[:, moving] - shift_v)
        torch.testing.assert_close(result_a, audio - shift_a)
        return seq, result_v, result_a

    def test_original_clocks_and_clean_handoff(self):
        for start, stop in ((1e-9, 1), (0.0625, 1), (0.06251, 2), (0.75, 12), (0.75001, 13), (1.0, 16)):
            for hold in (False, True):
                with self.subTest(start=start, first_frame=hold):
                    seq, _, _ = self.sample(start, stop, hold=hold)
                    self.assertEqual(seq.handoff["sr_start"], start)

    def test_full_schedule_is_the_default(self):
        _, v, a = self.sample(None, 16)
        seq, full_v, full_a = self.sample("100%", 16)
        self.assertEqual(seq.handoff["sr_start"], 1.0)
        torch.testing.assert_close(v, full_v, rtol=0, atol=0)
        torch.testing.assert_close(a, full_a, rtol=0, atol=0)

    def test_twelfth_step_forces_fresh_velocity(self):
        full, _, _ = self.sample(1.0, 16, cache=True, skips=(6, 8, 10, 12, 14))
        early, _, _ = self.sample("75%", 12, cache=True, skips=(6, 8, 10))
        self.assertTrue(full.optimization_trace[11]["skipped"])
        self.assertFalse(early.optimization_trace[11]["skipped"])
        self.assertEqual(early.computed[-1], 11)
        self.assertEqual(early.handoff["sr_start"], 0.75)
        for before, after in zip(full.calls, early.calls):
            torch.testing.assert_close(before, after, rtol=0, atol=0)

    def test_single_step_with_cache(self):
        self.sample(1e-9, 1, cache=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
