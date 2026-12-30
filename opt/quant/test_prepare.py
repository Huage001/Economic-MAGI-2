"""Offline checks of the first-start state machine. No remote repository required."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from . import prepare as prep


class Preparation(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.dest = self.root/"nvfp4"
        self.calib = self.root/"magi2_redroman_calib_amax.safetensors"
        (self.root/"base").mkdir()
        (self.root/"base"/prep.INDEX).write_text("{}")
        env = patch.dict(os.environ, dict(MAGI2_CKPT_ROOT=str(self.root), MAGI2_NVFP4_DIR=str(self.dest),
                                          MAGI2_DEVICES="0,2,4,6", MAGI2_NVFP4_SOURCE="quantize"), clear=True)
        env.start()
        self.addCleanup(env.stop)
        def audit(path):
            if not (path/prep.MANIFEST).is_file():
                raise FileNotFoundError(path)
            return {"ok":True}
        verify = patch.object(prep, "audit", side_effect=audit)
        verify.start()
        self.addCleanup(verify.stop)

    def test_reuse_does_not_download_or_start_workers(self):
        self.dest.mkdir()
        (self.dest/prep.MANIFEST).touch()
        with patch.object(prep,"_download") as download, patch.object(prep,"_convert") as quant:
            for mode in ("local","auto","download","quantize"):
                os.environ["MAGI2_NVFP4_SOURCE"] = mode
                self.assertEqual(prep.prepare(),self.dest)
            download.assert_not_called()
            quant.assert_not_called()

    def test_convert_and_reuse_calibration(self):
        cmds = []
        def run(cmd, **kwargs):
            cmds.append(cmd)
            self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"],"0,2,4,6")
            if cmd[0]=="bash":
                self.calib.touch()
            else:
                self.assertIn("--nproc_per_node=4",cmd)
                self.assertIn("head025",cmd)
                self.assertEqual(cmd[cmd.index("--smooth-dn")+1],"none")
                self.assertEqual(cmd[-2:],["--calib",str(self.calib)])
                self.dest.mkdir(exist_ok=True)
                (self.dest/prep.MANIFEST).touch()
        with patch.object(prep.subprocess,"run",side_effect=run):
            prep.prepare()
            (self.dest/prep.MANIFEST).unlink()
            prep.prepare()
        self.assertEqual(len(cmds),3)
        self.assertEqual(cmds[0][1],"opt/quant/calibrate.sh")

    def test_fresh_small_world_calibration(self):
        for ids in ("2", "2,6"):
            with self.subTest(ids=ids), patch.dict(os.environ, MAGI2_DEVICES=ids), \
                    patch.object(prep.subprocess, "run") as launch:
                # A stub launcher writes no file. Preparation must stop before conversion.
                with self.assertRaisesRegex(RuntimeError, "Calibration did not produce"):
                    prep.prepare()
                launch.assert_called_once()
                self.assertEqual(launch.call_args.args[0][1], "opt/quant/calibrate.sh")
                self.assertEqual(launch.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], ids)

    def test_download_resume_is_pinned_and_checks_before_publish(self):
        os.environ["MAGI2_NVFP4_SOURCE"] = "auto"
        os.environ["MAGI2_NVFP4_URL"]="https://huggingface.co/example/magi/tree/main"
        hub = SimpleNamespace(HfApi=Mock(),snapshot_download=Mock())
        hub.HfApi.return_value.model_info.return_value.sha="a"*40
        def transfer(**kwargs):
            self.assertFalse(self.dest.exists())
            self.assertEqual(kwargs["repo_id"],"example/magi")
            self.assertEqual(kwargs["revision"],"a"*40)
            self.assertIn("experts-*.safetensors",kwargs["allow_patterns"])
            self.assertNotIn("*.py",kwargs["allow_patterns"])
            if hub.snapshot_download.call_count==1:
                raise OSError("lost link")
            (kwargs["local_dir"]/prep.MANIFEST).touch()
        hub.snapshot_download.side_effect=transfer
        with patch.dict(sys.modules, huggingface_hub=hub):
            with self.assertRaises(OSError):
                prep.prepare()
            self.assertFalse(self.dest.exists())
            with patch.dict(os.environ, MAGI2_NVFP4_URL=""), patch.object(prep, "_convert") as conversion:
                with self.assertRaisesRegex(ValueError, "Incomplete NVFP4 download"):
                    prep.prepare()
                conversion.assert_not_called()
            prep.prepare()
            prep.prepare()
        self.assertEqual(hub.snapshot_download.call_count,2)
        hub.HfApi.return_value.model_info.assert_called_once()
        self.assertTrue((self.dest/prep.MANIFEST).exists())

    def test_inference_uses_completed_audit(self):
        self.dest.mkdir()
        (self.dest/prep.MANIFEST).touch()
        with patch("cuda_rr.check.check") as check:
            prep.prepare(for_inference=True)
            check.assert_called_once_with(self.dest, prepared={"ok": True})
            self.assertEqual(prep.audit.call_count, 1)

    def test_reject_calibration_inside_destination(self):
        with patch.object(prep.subprocess, "run") as launch:
            os.environ["MAGI2_NVFP4_CALIB"] = str(self.dest / "calib.safetensors")
            with self.assertRaisesRegex(ValueError, "outside"):
                prep.prepare()
            launch.assert_not_called()

    def test_builtin_download_and_folder_override(self):
        for url in ("", "hf://owner/model/NVFP4", "https://huggingface.co/owner/model/tree/main/NVFP4"):
            with self.subTest(url=url), patch.dict(os.environ, MAGI2_NVFP4_SOURCE="download", MAGI2_NVFP4_URL=url), \
                    patch.object(prep, "prepare_quant", return_value=self.dest) as download, \
                    patch.object(prep, "_convert") as convert:
                prep.prepare()
                download.assert_called_once_with("nvfp4", source="download",
                                                 url=url or "hf://Huage001/Economic-MAGI-2/NVFP4")
                convert.assert_not_called()

    def test_bad_input_does_not_launch_a_different_job(self):
        with patch.object(prep.subprocess,"run") as launch:
            for mode, exc in (("local",FileNotFoundError),("unknown",ValueError)):
                os.environ["MAGI2_NVFP4_SOURCE"]=mode
                with self.assertRaises(exc):
                    prep.prepare()
            os.environ.update(MAGI2_NVFP4_SOURCE="quantize", MAGI2_DEVICES="0,0")
            with self.assertRaisesRegex(ValueError,"distinct"):
                prep.prepare()
            launch.assert_not_called()
        for url in ("https://" + "user:secret@huggingface.co/a/b","https://example.com/x/y","a/..",""):
            with self.assertRaises(ValueError):
                prep.repository(url)
