"""Offline tests for the shared launcher, without accelerator or checkpoint dependencies."""
import io
import json
import os
from pathlib import Path
import sys
import unittest
from contextlib import redirect_stdout
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import prepare_quant as prep


class Prepare(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.assets = self.root / "weights"
        self.ckpt = self.assets / "ckpt"
        self.enterContext(patch.dict(os.environ, {"MAGI2_ASSETS": str(self.assets)}, clear=True))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(prep, "supported", return_value=(*prep.FORMATS, "int8", "w8a8")))

    def test_local_precedes_download_even_on_read_only_installs(self):
        for quant, (var, _, filename, _) in prep.FORMATS.items():
            dest = self.root / quant
            dest.mkdir()
            (dest / filename).write_text("{}")
            os.environ[var] = str(dest)
            with patch.object(prep, "download") as get, patch.object(prep, "convert") as make:
                self.assertEqual(prep.prepare(quant, source="download"), dest)
                get.assert_not_called()
                make.assert_not_called()
            self.assertFalse(dest.with_name(f".{quant}.quant.lock").exists())

    def test_int8_remains_load_time_only(self):
        with patch.object(prep, "download") as get, patch.object(prep, "convert") as make:
            for name in ("w8a8", "int8"):
                prep.prepare(name)
                prep.prepare(name, source="quantize")
            get.assert_not_called()
            make.assert_not_called()
        self.assertFalse(self.ckpt.exists())

    def test_strict_local_and_missing_url(self):
        for quant in prep.FORMATS:
            with self.assertRaises(FileNotFoundError):
                prep.prepare(quant, source="local")
            with self.assertRaisesRegex(ValueError, "_URL"):
                prep.prepare(quant, source="download")

    def test_legacy_g64_directory_priority(self):
        for dest in (self.ckpt / "int4", self.root / "MAGI-2-INT4-G64/base", self.ckpt / "int4-g64"):
            dest.mkdir(parents=True)
            (dest / "magi2_int4.json").write_text("{}")
            self.assertEqual(prep.prepare("int4"), dest)

    def test_calibration_and_resume(self):
        source = self.ckpt / "base"
        source.mkdir(parents=True)
        (source / prep.INDEX).write_text("{}")
        dest = self.ckpt / "int4-g64"
        calib = self.root / "calibration.safetensors"
        os.environ["RR_CALIBRATION"] = str(calib)
        with patch.object(prep.subprocess, "run") as run:
            for present in (False, True):
                if present:
                    calib.touch()
                run.reset_mock()
                # An interrupted converter cannot publish an absent manifest.
                with self.assertRaises(FileNotFoundError):
                    prep.prepare("int4")
                if not present:
                    self.assertEqual(run.call_args_list[0].args[0][1], "opt/quant/calibrate.sh")
                self.assertEqual(run.call_count, 1 if present else 2)
                self.assertEqual(run.call_args.args[0], ["bash", "convert_int4.sh", "--calibrated"])
                self.assertEqual(run.call_args.kwargs["env"]["MAGI2_RR_DIR"], str(dest))

    def test_fp4_branch_conversion(self):
        source = self.ckpt / "base"
        source.mkdir(parents=True)
        (source / prep.INDEX).write_text("{}")
        for mode in ("nvfp4", "mxfp4"):
            with patch.object(prep.subprocess, "run") as run:
                with self.assertRaises(FileNotFoundError):
                    prep.prepare(mode, source="quantize")
                self.assertEqual(run.call_args.kwargs["env"][f"MAGI2_{mode.upper()}_SOURCE"], "quantize")

    def test_hf_paths(self):
        for ref in ("owner/repo/sub", "hf://owner/repo/sub", "https://huggingface.co/owner/repo/tree/main/sub"):
            self.assertEqual(prep.repository(ref), ("owner/repo", "sub", "main"))
        for invalid in ("owner", "foo/../x", "/local/dir", "https://example.org/o/r",
                        "https://user@huggingface.co/o/r", "hf://o/r?token=bad"):
            with self.assertRaises(ValueError):
                prep.repository(invalid)

    def test_hf_revision_pinning_and_atomic_publish(self):
        dest = self.ckpt / "int4-g64"
        def fetch(filename, **opts):
            self.assertEqual(opts["revision"], "a"*40)
            path = Path(opts["local_dir"]) / filename
            path.parent.mkdir(exist_ok=True)
            data = {"weight_map": {"w": "dense-a.safetensors"}} if filename.endswith(prep.INDEX) else {
                "format": "magi2-int4.s4-g64-v1", "rank": 0, "smooth": True, "smooth_alpha": .5, "mse_fit": True,
                "banks": {str(k): {"parts": [[0, 1, f"experts-{k}.safetensors"]]} for k in range(72)}}
            path.write_text(json.dumps(data))
            return str(path)
        def snapshot(**opts):
            self.assertEqual(opts["revision"], "a"*40)
            self.assertIn("sub/experts-0.safetensors", opts["allow_patterns"])
            self.assertFalse(dest.exists())
            (Path(opts["local_dir"]) / "sub" / prep.AUDIO).touch()
        api = SimpleNamespace(model_info=lambda *a, **kw: SimpleNamespace(sha="a"*40))
        hub = SimpleNamespace(HfApi=lambda: api, hf_hub_download=fetch, snapshot_download=snapshot)
        with patch.dict(sys.modules, {"huggingface_hub": hub}), patch.object(prep, "validate_download") as validate:
            validate.side_effect = ValueError("invalid metadata")
            with self.assertRaisesRegex(ValueError, "invalid metadata"):
                prep.prepare("int4", url="hf://owner/repo/sub")
            self.assertFalse(dest.exists())
            validate.side_effect = None
            self.assertEqual(prep.prepare("int4", url="hf://owner/repo/sub"), dest)
            self.assertTrue((dest / "magi2_int4.json").exists())
