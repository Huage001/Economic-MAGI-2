"""Offline coverage for the shared SR acquisition CLI. No model downloads."""
import contextlib
from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import assets as sr
else:
    import assets as sr


class Sources(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        env = patch.dict(os.environ, {"MAGI2_ASSETS": str(self.root), "HF_HUB_OFFLINE": "1"}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.raw = b"test output"
        self.item = sr.Asset("weights.pt", self.root / "stage" / "weights.pt", len(self.raw),
                             hashlib.sha256(self.raw).hexdigest())

    def test_inventory(self):
        def items(backend):
            return {x.key: x for x in sr.inventory(backend)}
        ltx, wan, both = map(items, ("ltx", "wan21", "all"))
        self.assertEqual(len(ltx), 20)
        self.assertEqual(len(both), 25)
        self.assertEqual(both, {**ltx, **wan})
        self.assertNotIn("projector_21000.pt", ltx)
        if (sr.BASE / "wan21_cli.py").exists():
            self.assertEqual(len(wan), 16)
            self.assertFalse(any("ltx" in key for key in wan))
        self.assertEqual(ltx["Wan2.2_VAE.pth"].dest, self.root / "ckpt/vae/Wan2.2_VAE.pth")
        self.assertEqual(wan["posi_prompt.pth"].dest, self.root / "sr/ckpt/FlashVSR/weights/posi_prompt.pth")
        sr.validate(ltx[sr.CONTEXT], ltx[sr.CONTEXT].dest, full=True)
        sources = sr.override_file(sr.BASE / "assets.json")
        self.assertEqual({k for k, a in both.items() if not sources.get(k, a.source)},
                         {"projector_21000.pt", "decoder_head_1950.safetensors"})
        for key, asset in both.items():
            src = sources.get(key, asset.source)
            if src and key != sr.CONTEXT:
                repo, rev, filename = sr.parse_source(src, key)
                self.assertEqual(Path(filename).name, key)
                self.assertRegex(rev, r"^[0-9a-f]{40}$")
                self.assertRegex(asset.sha256, r"^[0-9a-f]{64}$")

    def test_overrides_and_legacy_temporal(self):
        os.environ.update(MAGI2_CKPT_ROOT="/models", LTX_ROOT=str(self.root), WAN21_VAE="/wan/21.pth",
                          UNI_ROOT="/m/uni", LTX_TRANSFORMER="/m/dit", WAN21_FLASH_WEIGHTS="/flash")
        old = self.root / "latent_upscale_models" / sr.LEGACY_TEMPORAL
        old.parent.mkdir()
        old.touch()
        paths = {x.key: str(x.dest) for x in sr.inventory("all")}
        self.assertEqual(paths[sr.TEMPORAL], str(old))
        self.assertEqual(paths["Wan2.2_VAE.pth"], "/models/vae/Wan2.2_VAE.pth")
        self.assertEqual(paths["Wan2.1_VAE.pth"], "/wan/21.pth")
        self.assertEqual(paths["TCDecoder.ckpt"], "/flash/TCDecoder.ckpt")
        self.assertEqual(paths["fm_backbone_ema.pt"], "/m/uni/substrate/fm_backbone_ema.pt")
        self.assertIn("/m/dit", paths.values())
        os.environ["LTX_TEMPORAL_UPSCALER"] = "/m/up"
        self.assertEqual(next(x.dest for x in sr.inventory("ltx") if x.key == sr.TEMPORAL), Path("/m/up"))

    def test_hub_and_local_paths(self):
        for src in ("https://huggingface.co/org/model/blob/test/a/b", "hf://org/model@test/a/b",
                    "org/model@test/a/b", "https://huggingface.co/org/model/resolve/test/a/b"):
            self.assertEqual(sr.parse_source(src, "filename"), ("org/model", "test", "a/b"))
        self.assertEqual(sr.parse_source("https://huggingface.co/org/model/tree/main/a", "f"),
                         ("org/model", "main", "a/f"))
        self.assertEqual(sr.parse_source("org/model", "f"), ("org/model", "main", "f"))
        for bad in ("https://unknown/org/model/file", "hf://org/model/a/../x",
                    "org/model/%2E%2E/f", "org/model?key=value", ""):
            with self.assertRaises(ValueError):
                sr.parse_source(bad, "weights.pt")
        config = self.root / "sources.json"
        config.write_text(json.dumps({"TCDecoder.ckpt": "./weights.pt"}))
        self.assertEqual(sr.override_file(config)["TCDecoder.ckpt"], str(self.root / "weights.pt"))
        config.write_text(json.dumps({"incorrect-file": "org/model"}))
        with self.assertRaisesRegex(ValueError, "Unknown"):
            sr.override_file(config)

    def test_local_and_existing(self):
        src = self.root / "weights.pt"
        src.write_bytes(self.raw)
        self.assertEqual(sr.prepare(self.item, str(src), check=False, verify=False), "Linked")
        self.assertEqual(self.item.dest.resolve(), src.resolve())
        with patch.object(sr, "fetch", side_effect=AssertionError):
            self.assertEqual(sr.prepare(self.item, "o/r", check=False, verify=True), "OK")
        src.write_bytes(b"x" * len(self.raw))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            sr.prepare(self.item, "o/r", check=False, verify=True)
        self.assertEqual(src.read_bytes(), b"x" * len(self.raw))

    def test_hub_validates_before_publishing(self):
        def download(*, repo_id, revision, filename, local_dir):
            self.assertEqual((repo_id, revision, filename), ("org/repo", "main", "folder/test"))
            out = Path(local_dir) / filename
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(self.raw)
            return out
        hub = SimpleNamespace(hf_hub_download=Mock(side_effect=download))
        with patch.dict(sys.modules, {"huggingface_hub": hub}):
            src = "hf://org/repo/folder/test"
            original = self.raw
            self.raw = b"x" * len(original)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                sr.prepare(self.item, src, check=False, verify=False)
            self.assertFalse(self.item.dest.exists())
            self.raw = original
            self.assertEqual(sr.prepare(self.item, src, check=False, verify=False), "Downloaded")
            self.assertEqual(self.item.dest.read_bytes(), self.raw)
            self.assertEqual(sr.prepare(self.item, src, check=False, verify=False), "OK")
            self.assertEqual(hub.hf_hub_download.call_count, 2)

    def test_tiny_mirror_profile(self):
        asset = replace(self.item, key="support_ltx23_T33.npz")
        name = f"support_profiles/{asset.key}"
        repo = "RedRoman/UniLatent"
        os.environ["HF_ENDPOINT"] = "https://mirror.invalid"
        with patch.object(sr, "urlopen", return_value=io.BytesIO(self.raw)) as get:
            self.assertFalse(sr.mirrored_profile(asset, "other/repo", "main", name))
            self.assertFalse(sr.mirrored_profile(asset, repo, "main", "weights.pt"))
            self.assertFalse(sr.mirrored_profile(replace(asset, size=65536), repo, "main", name))
            get.assert_not_called()
            asset.dest.parent.mkdir()
            self.assertTrue(sr.mirrored_profile(asset, repo, "main", name))
            get.assert_called_once_with(f"https://mirror.invalid/{repo}/resolve/main/{name}", timeout=20)
            self.assertEqual(asset.dest.read_bytes(), self.raw)

    def test_offline_modes(self):
        with patch.object(sr, "fetch", side_effect=AssertionError), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(sr.main(["--backend", "ltx", "--check"]), 1)
            self.assertEqual(sr.main(["--backend", "all", "--list"]), 0)
        self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
