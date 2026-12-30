"""A5 launcher tests. No network access, torch imports, weights or NPU required."""
import json
import os
from pathlib import Path
import subprocess
import sys
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from opt import prepare_weights as prep


class StartupTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name) / "mxfp4"
        env = patch.dict(os.environ, MAGI2_QUANT="mxfp4", MAGI2_MXFP4_DIR=str(self.dest),
                         MAGI2_QUANT_SOURCE="", MAGI2_MXFP4_SOURCE="auto", MAGI2_MXFP4_URL="", MAGI2_MXFP4_SMOOTH="head025",
                         MAGI2_DEVICES="0,1", MAGI2_BF16_DIR=str(self.dest.parent / "base"),
                         MAGI2_CKPT_ROOT=tmp.name, MAGI2_MXFP4_CALIB=str(self.dest.parent / "calib"))
        env.start()
        self.addCleanup(env.stop)

    def test_preflight_rejects_truncated_shards(self):
        from fetch import check_safetensors

        header = b'{"qw":{"shape":[4],"dtype":"U8","data_offsets":[0,4]}}'
        data = struct.pack("<Q", len(header)) + header + b"1234"
        path = self.dest.parent / "weights.safetensors"
        path.write_bytes(data)
        self.assertIn("qw", check_safetensors(path))
        path.write_bytes(data[:-1])
        with self.assertRaisesRegex(ValueError, "Wrong-sized"):
            check_safetensors(path)

    def test_prepacked_and_original_weights_do_not_convert(self):
        with patch.object(prep, "convert") as convert, patch.object(prep, "prepare_quant") as download:
            for mode in ("bf16", "w8a8", "int8"):
                with patch.dict(os.environ, MAGI2_QUANT=mode):
                    prep.prepare()
            with patch.dict(os.environ, MAGI2_MXFP4_SOURCE="local"):
                prep.prepare()
            with patch.dict(os.environ, MAGI2_QUANT_SOURCE="local"):
                prep.prepare()
            self.dest.mkdir()
            (self.dest / prep.MANIFEST).touch()
            prep.prepare()
            convert.assert_not_called()
            download.assert_not_called()

    def test_auto_or_explicit_quantize(self):
        self.dest.mkdir()
        (self.dest / ".mxfp4-conversion.json").touch()
        with patch.object(prep, "check_assets"), patch.object(subprocess, "run") as run:
            prep.prepare()
            self.assertEqual(run.call_count, 2)
            first, second = [call.args[0] for call in run.call_args_list]
            self.assertIn("--nproc_per_node=2", first)
            self.assertIn("quant.collect_calib_amax", first)
            self.assertIn("quant.quantize_mxfp4", second)
            self.assertIn("--calib", second)
            run.reset_mock()
            Path(os.environ["MAGI2_MXFP4_CALIB"]).touch()
            prep.prepare()
            run.assert_called_once()
            self.assertIn("head025", run.call_args.args[0])
            run.reset_mock()
            with patch.dict(os.environ, MAGI2_MXFP4_SMOOTH="none", MAGI2_MXFP4_SOURCE="quantize",
                            MAGI2_MXFP4_URL="org/repo"):
                prep.prepare()
            run.assert_called_once()
            self.assertNotIn("--calib", run.call_args.args[0])

    def test_staged_download(self):
        def download(quant, dest, url, revision):
            self.assertEqual(quant, "mxfp4")
            self.assertEqual(url, "hf://Huage001/Economic-MAGI-2/MXFP4")
            dest.mkdir()
            (dest / prep.MANIFEST).touch()

        with patch("prepare_quant.download", side_effect=download) as request:
            prep.prepare()
            prep.prepare()
            request.assert_called_once()
            self.assertTrue((self.dest / prep.MANIFEST).exists())

    def test_invalid_download_is_not_a_quantization_fallback(self):
        with patch.object(prep, "convert") as convert:
            for url in ("https://bad.example/o/m", "a/..", "a/b/../c", "file:///models"):
                with patch.dict(os.environ, MAGI2_MXFP4_SOURCE="download", MAGI2_MXFP4_URL=url), \
                        self.assertRaises(ValueError):
                    prep.prepare()
            convert.assert_not_called()

    def test_all_rank_counts_and_invalid_devices(self):
        for mode in ("int8", "w8a8", "mxfp4", "bf16"):
            for n in (1, 2, 4, 8):
                devices = ",".join(str(i) for i in range(n))
                result = subprocess.run(["bash", "run.sh", "--quant", mode, "--plan"], check=True,
                                        env=dict(os.environ, MAGI2_DEVICES=devices), capture_output=True, text=True)
                plan = json.loads(result.stdout)
                self.assertEqual(plan["world_size"], n)
                self.assertEqual(plan["quant"], "w8a8" if mode == "int8" else mode)
                self.assertEqual(plan["rust"], mode == "mxfp4")
                if mode == "bf16":
                    self.assertEqual(plan["text_mode"], "stream" if n < 4 else "pp_bf16")
        for devices in ("0,1,2", "4,4", "8", "0,"):
            proc = subprocess.run(["bash", "run.sh", "--plan"], env=dict(os.environ, MAGI2_DEVICES=devices),
                                  capture_output=True)
            self.assertEqual(proc.returncode, 64)
