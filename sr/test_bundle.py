"""CPU-only checks for MAGI-2's Wan and LTX safetensors handoff.

Run with PYTHONPATH=opt python3 sr/test_bundle.py from the project root.
No weights, encoder, decoder, GPU, or network are required.
"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from inference.pipeline import sr_bundle as bundle
from safetensors.torch import save_file

# Explicit expectations independent of geometry(). Each audio row decodes to 1024 samples.
# seconds: (Wan T, LTX T, actual frames, working frames, EAR rows, aligned samples per channel)
TIMES = {
    1: (4, 3, 13, 17, 45, 45864),
    2: (7, 4, 25, 25, 87, 88200),
    10: (32, 17, 125, 129, 431, 441000),
}
SIZES = {"256p": (448, 256), "540p": (896, 512)}


def request(resolution="256p", seconds=2, **overrides):
    attrs = {
        "resolution": resolution,
        "seconds": seconds,
        "fps": 12.5,
        "aspect_ratio": "16:9",
        "seed": 73,
        "prompt": "雪中赤狐",
    }
    return SimpleNamespace(**(attrs | overrides))


def inputs(req):
    width, height = SIZES[req.resolution]
    wan_t, _, _, _, ear_t, _ = TIMES[req.seconds]
    video = torch.zeros(48, wan_t, height // 16, width // 16)
    video[0, :, 0, 0] = torch.arange(wan_t)
    ear = torch.arange(ear_t * 64, dtype=torch.float32).reshape(ear_t, 64)
    # The real EAR decoder supplies a transposed, channel-last NumPy view.
    source = torch.arange(ear_t * 1024, dtype=torch.float32)
    pcm = torch.stack((source / 524288, -(source + 1) / 524288))
    pcm[1, 0] = -0.0
    return video, ear, pcm


class BundleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="magi2-bundle-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_windows_keep_every_temporal_position_once(self):
        from uni_route import _windows

        for t in range(1, 258):
            padded = t + int(t % 2 == 0)
            for limit in (5, 7, 13):
                result = []
                for span, discard in _windows(padded, limit):
                    self.assertEqual(span.start % 2, 0)
                    self.assertEqual(span.stop % 2, 1)
                    self.assertLessEqual(span.stop - span.start, limit)
                    positions = list(range(span.start, span.stop, 2))
                    result.extend(positions[discard:])
                self.assertEqual(result, list(range(0, padded, 2)))

    def test_geometry_and_tail_padding(self):
        for profile, (w, h) in SIZES.items():
            for seconds, (wan_t, ltx_t, frames, working, _, samples) in TIMES.items():
                with self.subTest(profile=profile, seconds=seconds):
                    geo = bundle.geometry(profile, seconds)
                    self.assertEqual(geo["size"], [w, h])
                    self.assertEqual(geo["output"], [2 * w, 2 * h])
                    self.assertEqual(geo["fps"], 12.5)
                    self.assertEqual(geo["wan"], [1, 48, wan_t, h // 16, w // 16])
                    self.assertEqual(geo["ltx"], [1, 128, ltx_t, h // 32, w // 32])
                    self.assertEqual(geo["upscaled"], [1, 128, 2 * ltx_t - 1, h // 16, w // 16])
                    self.assertEqual(geo["temporal_factor"], 2)
                    self.assertEqual(geo["output_fps"], 25)
                    self.assertEqual(geo["output_frames"], 2 * frames - 1)
                    self.assertEqual((geo["frames"], geo["working_frames"]), (frames, working))
                    self.assertEqual(working, 8 * (ltx_t - 1) + 1)
                    self.assertEqual(working - frames, 4 if wan_t % 2 == 0 else 0)
                    self.assertEqual(round(geo["frames"] * 44100 / geo["fps"]), samples)
        # Float noise at an exact boundary must not add another four frames.
        self.assertEqual(bundle.geometry("540p", 2.000000001)["frames"], 25)
        self.assertEqual(bundle.geometry("540p", 2.01)["frames"], 29)

    def test_custom_size_and_25fps_tail(self):
        from run_sr import _decoded_view, workspace_gib
        from uni_route import _pad_wan_spatial

        for profile, target in (("256p", 12), ("512p", 19), ("720p", 26)):
            for fps in (12.5, 25):
                self.assertEqual(workspace_gib(bundle.geometry(profile, 10, fps=fps)), target)
        for seconds in (1, 2, 10):
            geo = bundle.geometry("656x368", seconds, fps=25)
            self.assertEqual(geo["size"], [656, 368])
            self.assertEqual(geo["output"], [1312, 736])
            self.assertEqual(geo["frames"], 4 * (geo["wan"][2] - 1) + 2)
            self.assertEqual(geo["output_frames"], geo["frames"])
            self.assertEqual((geo["output_fps"], geo["temporal_factor"]), (25, 1))
            self.assertEqual(geo["ltx"][-2:], [12, 21])
            self.assertEqual(geo["upscaled"], [1, 128, geo["ltx"][2], 24, 42])
            wan = torch.randn(1, 1, 1, 23, 41)
            padded = _pad_wan_spatial(wan)
            self.assertEqual(tuple(padded.shape[-2:]), (24, 42))
            self.assertTrue(torch.equal(padded[..., :23, :41], wan))
            self.assertTrue(torch.equal(padded[..., -1, :], padded[..., -2, :]))
            self.assertTrue(torch.equal(padded[..., -1], padded[..., -2]))
            t = geo["working_frames"]
            fake = torch.arange(t).view(-1, 1, 1, 1).expand(t, 768, 1344, 3)
            view, tail = _decoded_view(fake, geo)
            self.assertEqual(tail, 1)
            self.assertEqual(tuple(view.shape), (geo["frames"] - 1, 736, 1312, 3))
            self.assertEqual(view[-1, 0, 0, 0].item(), geo["frames"] - 2)

    def test_raw_pcm_cropped_once_and_bit_identical_across_bundles(self):
        for profile in SIZES:
            for seconds, (_, ltx_t, frames, _, _, samples) in TIMES.items():
                with self.subTest(profile=profile, seconds=seconds):
                    req = request(profile, seconds)
                    video, ear, raw = inputs(req)
                    self.assertGreater(raw.size(1), samples)
                    expected = raw[:, :samples].unsqueeze(0).contiguous()
                    base = self.root / profile / str(seconds)
                    wan_path, ltx_path = base / "clip.wan.safetensors", base / "clip.ltx.safetensors"
                    bundle.save_wan(wan_path, req, video, ear, raw.T.numpy())
                    wan, meta, geo = bundle.read(wan_path, "wan")
                    self.assertEqual(meta["prompt"], req.prompt)
                    self.assertEqual(meta["seed"], "73")
                    self.assertEqual(meta["audio_rate"], "44100")
                    self.assertEqual(meta["frames"], str(frames))
                    self.assertTrue(torch.equal(wan["video"], video[None]))
                    self.assertTrue(torch.equal(wan["ear"], ear))
                    self.assertEqual(wan["waveform"].shape, (1, 2, samples))
                    self.assertEqual(wan["waveform"].dtype, torch.float32)
                    self.assertTrue(
                        torch.equal(wan["waveform"].view(torch.int32), expected.view(torch.int32))
                    )

                    # Substitute a synthetic translated latent. The handoff must preserve the original PCM.
                    translated = torch.zeros(geo["ltx"], dtype=torch.bfloat16)
                    translated[0, 0, :, 0, 0] = torch.arange(ltx_t)
                    ltx_meta = meta | {"space": "ltx"}
                    bundle.write(ltx_path, {"video": translated, "waveform": wan["waveform"]}, ltx_meta)
                    ltx, meta2, geo2 = bundle.read(ltx_path, "ltx")
                    self.assertEqual(meta2, ltx_meta)
                    self.assertEqual(geo2, geo)
                    self.assertTrue(torch.equal(ltx["video"], translated))
                    self.assertTrue(
                        torch.equal(ltx["waveform"].view(torch.int32), expected.view(torch.int32))
                    )
                    self.assertNotIn("ear", ltx)
                    with self.assertRaises(ValueError):
                        bundle.read(wan_path, "ltx")
                    with self.assertRaises(ValueError):
                        bundle.read(ltx_path, "wan")

    def test_invalid_requests_or_short_audio_do_not_publish(self):
        for seconds in (0, -1, float("inf"), float("nan")):
            with self.subTest(seconds=seconds), self.assertRaises(ValueError):
                bundle.geometry("256p", seconds)
        with self.assertRaises((ValueError, KeyError)):
            bundle.geometry("657x368", 2)
        video, ear, raw = inputs(request())
        target = self.root / "bad.safetensors"
        for changes in ({"fps": 24}, {"aspect_ratio": "9:16"}, {"prompt": "  "}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                bundle.save_wan(target, request(**changes), video, ear, raw.T)
        for pcm in (raw.T[:88199], raw.T[:, :1], raw):
            with self.subTest(shape=tuple(pcm.shape)), self.assertRaises(ValueError):
                bundle.save_wan(target, request(), video, ear, pcm)
        with self.assertRaises(ValueError):
            bundle.save_wan(target, request(), video, ear[:-1], raw.T)
        self.assertFalse(target.exists())

    def test_reject_invalid_tensors_metadata_and_padded_audio(self):
        req = request("256p", 10)
        video, ear, raw = inputs(req)
        source = self.root / "wan.safetensors"
        bundle.save_wan(source, req, video, ear, raw.T)
        tensors, meta, geo = bundle.read(source, "wan")
        invalid = self.root / "invalid.safetensors"
        for changes in (
            {"format": "other"},
            {"space": "unknown"},
            {"frames": "129"},
            {"audio_rate": "48000"},
            {"fps": "25"},
            {"resolution": "540p"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                bundle.write(invalid, tensors, meta | changes)
        for field, replacement in (
            ("video", tensors["video"][:, :-1]),
            ("video", tensors["video"].to(torch.int8)),
            ("ear", torch.full_like(ear, torch.nan)),
            ("waveform", tensors["waveform"].half()),
            ("waveform", torch.full_like(tensors["waveform"], float("inf"))),
        ):
            with self.subTest(field=field, dtype=replacement.dtype), self.assertRaises(ValueError):
                bundle.write(invalid, tensors | {field: replacement}, meta)
        self.assertFalse(invalid.exists())
        # A valid safetensors container with PCM extended to 129 working frames
        # must also be rejected on read. The final video only lasts 125 frames.
        save_file(
            {"video": torch.zeros(geo["ltx"]), "waveform": torch.zeros(1, 2, 129 * 3528)},
            str(invalid),
            metadata=meta | {"space": "ltx"},
        )
        with self.assertRaises(ValueError):
            bundle.read(invalid, "ltx")

    def test_existing_wan_and_ltx_files_remain_intact(self):
        req = request()
        video, ear, raw = inputs(req)
        wan = self.root / "sample.wan.safetensors"
        bundle.save_wan(wan, req, video, ear, raw.T)
        tensors, meta, geo = bundle.read(wan, "wan")
        ltx = self.root / "sample.ltx.safetensors"
        ltx_tensors = {"video": torch.zeros(geo["ltx"]), "waveform": tensors["waveform"]}
        bundle.write(ltx, ltx_tensors, meta | {"space": "ltx"})
        original = {p: p.read_bytes() for p in (wan, ltx)}
        with self.assertRaises(FileExistsError):
            bundle.save_wan(wan, req, video + 1, ear, raw.T)
        with self.assertRaises(FileExistsError):
            bundle.write(ltx, ltx_tensors, meta | {"space": "ltx", "seed": 99})
        self.assertEqual({p: p.read_bytes() for p in (wan, ltx)}, original)
        self.assertEqual(list(self.root.glob("*.partial")), [])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
