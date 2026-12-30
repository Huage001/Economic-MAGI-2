"""Small CPU checkpoint round trips. Run as python tools/redroman/test_calibrated.py."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from safetensors.torch import load_file, save_file

import download
from download import check_recipe
from magi2_int4.audit import _verify_hashes
from magi2_int4.convert import AUDIO, INDEX, MANIFEST, SUFFIXES, atomic_json, convert
from magi2_int4.quant import FORMAT, quantize_bank, unpack


class Calibration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.src, self.dest, self.stats = root / "bf16", root / "g64", root / "amax.safetensors"
        self.src.mkdir()
        generator = torch.Generator().manual_seed(42)
        self.weights = {"block.layers.2.mlp" + suffix: torch.randn(
            3, n, k, generator=generator, dtype=torch.bfloat16)
            for suffix, n, k in zip(SUFFIXES, (128, 64), (64, 64))}
        self.peaks = {key: torch.rand(3, value.size(-1), generator=generator) * 7
                      for key, value in self.weights.items()}
        for value in self.peaks.values():
            value[0].zero_()
        save_file(self.peaks, str(self.stats))
        save_file(self.weights, str(self.src / "model.safetensors"))
        save_file({"dummy": torch.ones(1)}, str(self.src / AUDIO))
        atomic_json(self.src / INDEX, {"weight_map": {key: "model.safetensors" for key in self.weights}})

    def test_fit(self):
        # The solution for these exact lattice points has zero error and uses -8.
        row = torch.arange(-8, 8, dtype=torch.bfloat16).repeat(4)
        data = torch.stack([row.roll(i) for i in range(64)]).unsqueeze(0)
        fit = quantize_bank(data, amax=torch.full((1, 64), 2.), mse_fit=True)
        codes = unpack(fit["q"]).transpose(1, 2).flatten(2)
        self.assertTrue(torch.equal(codes, data))
        self.assertTrue(torch.all(fit["scale"] == .5))
        self.assertTrue(torch.all(fit["inv"] == 2))
        self.assertEqual(fit["q"][0, 0, 0, 0].item(), 0x98)

    @patch.dict("os.environ", {"RR_SUB_BATCH": "1"})
    def test_expert_shards(self):
        convert(self.src, self.dest, batch=2, mse_fit=True, calibration=self.stats)
        manifest = json.loads((self.dest / MANIFEST).read_text())
        self.assertTrue(manifest["smooth"] and manifest["mse_fit"])
        self.assertEqual(manifest["smooth_alpha"], 0.5)
        for key, bank in manifest["banks"].items():
            self.assertEqual([[a, b] for a, b, _ in bank["parts"]], [[0, 2], [2, 3]])
            fields = [load_file(str(self.dest / name)) for _, _, name in bank["parts"]]
            ref = quantize_bank(self.weights[key], amax=self.peaks[key], mse_fit=True)
            self.assertTrue(torch.all(ref["inv"][0] == 1))
            self.assertTrue(torch.any(ref["inv"][1:] != 1))
            for field in ("q", "scale", "inv"):
                self.assertTrue(torch.equal(torch.cat([part[field] for part in fields]), ref[field]))

    def test_bad_stats(self):
        for invalid in (-1., float("nan"), float("inf")):
            next(iter(self.peaks.values()))[0, 0] = invalid
            save_file(self.peaks, str(self.stats))
            with self.assertRaisesRegex(ValueError, "Expected finite"):
                convert(self.src, self.dest, mse_fit=True, calibration=self.stats)
            self.assertFalse(self.dest.exists())

    def test_g64_and_legacy_hash_ledgers(self):
        convert(self.src, self.dest, batch=2, mse_fit=True, calibration=self.stats)
        required = {AUDIO, MANIFEST, INDEX} | {p.name for p in self.dest.glob("experts-*.safetensors")}
        digests = {name: hashlib.sha256((self.dest / name).read_bytes()).hexdigest() for name in required}
        ledger = self.dest / "SHA256.json"
        atomic_json(ledger, digests)
        self.assertEqual(_verify_hashes(self.dest, required, 2), len(required))
        records = {name: dict(bytes=(self.dest / name).stat().st_size, sha256=digest)
                   for name, digest in digests.items()}
        atomic_json(ledger, {"files": records})
        self.assertEqual(_verify_hashes(self.dest, required, 2), len(required))
        records[INDEX]["bytes"] += 1
        atomic_json(ledger, {"files": records})
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            _verify_hashes(self.dest, required, 2)
        for key in (INDEX, MANIFEST, AUDIO, "experts-000-000000.safetensors"):
            atomic_json(ledger, {k: v for k, v in digests.items() if k != key})
            with self.assertRaisesRegex(ValueError, "missing digests"):
                _verify_hashes(self.dest, required, 2)
        for value, message in (("z" * 64, "invalid digest"), ("0" * 64, "digest mismatch")):
            atomic_json(ledger, {**digests, AUDIO: value})
            with self.assertRaisesRegex(ValueError, message):
                _verify_hashes(self.dest, required, 2)
        atomic_json(ledger, {**digests, "../other": "0" * 64})
        with self.assertRaisesRegex(ValueError, "outside checkpoint"):
            _verify_hashes(self.dest, required, 2)

    @patch.dict("os.environ", {"MAGI2_INT4_URL": "org/checkpoint", "RR_DOWNLOAD_WORKERS": "3"}, clear=True)
    def test_download_checks_before_publish(self):
        self.dest.mkdir()
        hub = Mock()
        commit = "b" * 40
        hub.HfApi.return_value.model_info.return_value.sha = commit

        def get_metadata(*, repo_id, revision, local_dir, filename):
            self.assertEqual((repo_id, revision), ("org/checkpoint", commit))
            path = Path(local_dir) / filename
            if filename == INDEX:
                atomic_json(path, {"weight_map": {str(i): "dense.safetensors" for i in range(784)}})
            else:
                self.assertEqual(filename, MANIFEST)
                banks = {}
                for layer in range(2, 38):
                    for name, n, k in (("W_gate_up", 4096, 512), ("W_down", 512, 2048)):
                        banks[f"block.layers.{layer}.mlp.moe_mlp.{name}"] = {
                            "shape": [4096, n, k], "parts": [[0, 4096, f"experts-{len(banks)}.safetensors"]]}

                atomic_json(path, dict(format=FORMAT, rank=0, banks=banks, smooth=True, smooth_alpha=.5, mse_fit=True))
            return path

        def get_shards(*, local_dir, allow_patterns, max_workers, **kwargs):
            self.assertIn(AUDIO, allow_patterns)
            self.assertIn("experts-71.safetensors", allow_patterns)
            self.assertEqual(max_workers, 3)
            for name in allow_patterns:
                if name.endswith(".safetensors"):
                    (Path(local_dir) / name).write_bytes(b"data")

        hub.hf_hub_download.side_effect = get_metadata
        hub.snapshot_download.side_effect = get_shards
        with patch.dict(sys.modules, huggingface_hub=hub), \
                patch.object(download, "audit", side_effect=[ValueError("bad shard"), {}]) as audit:
            with self.assertRaisesRegex(ValueError, "bad shard"):
                download.fetch(self.dest)
            self.assertEqual(list(self.dest.iterdir()), [])
            download.fetch(self.dest)
            download.fetch(self.dest)
            self.assertEqual(hub.snapshot_download.call_count, 2)
            calls = hub.snapshot_download.call_args_list
            self.assertEqual(calls[0].kwargs["local_dir"], calls[1].kwargs["local_dir"])
            self.assertEqual(calls[1].kwargs["revision"], commit)
            hub.HfApi.return_value.model_info.assert_called_once_with("org/checkpoint", revision="main")
            self.assertEqual(audit.call_count, 2)
            self.assertTrue((self.dest / MANIFEST).is_file())

    def test_unrelated_revision(self):
        manifest = self.src / MANIFEST
        desc = dict(format=FORMAT, rank=0, banks={str(i): {} for i in range(72)}, smooth=False)
        atomic_json(manifest, desc)
        with self.assertRaisesRegex(ValueError, "not a calibrated"):
            check_recipe(manifest)
        atomic_json(manifest, dict(desc, smooth=True, mse_fit=True, smooth_alpha=.5))
        check_recipe(manifest)


if __name__ == "__main__":
    unittest.main()
