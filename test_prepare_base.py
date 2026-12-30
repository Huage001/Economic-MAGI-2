"""Small local fixtures for prepare_base.py. No network, GPU or model files."""
import contextlib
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

import prepare_base as base


class BaseDownload(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        env = patch.dict(os.environ, {"MAGI2_ASSETS": str(self.root), "HF_HUB_OFFLINE": "1"}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.data = b"test data"
        self.row = dict(folder="text_encoder", path="parts/test.bin", size=len(self.data),
                        repo="owner/model", revision="a" * 40,
                        sha256=hashlib.sha256(self.data).hexdigest(), git_blob=None)
        self.dest = self.root / "ckpt/text_encoder/parts/test.bin"

    def test_manifest_and_custom_roots(self):
        aux, all_rows = list(base.inventory(True)), list(base.inventory(False))
        self.assertEqual((len(aux), len(all_rows)), (32, 79))
        self.assertEqual({r["folder"] for r, _ in aux}, {"ear_vae", "turbo_vae", "text_encoder", "vae"})
        self.assertEqual(len({p for _, p in all_rows}), len(all_rows))
        for r, p in all_rows:
            self.assertEqual(p, self.root / "ckpt" / r["folder"] / r["path"])
            self.assertRegex(r["revision"], "^[0-9a-f]{40}$")
            self.assertEqual(len(r["sha256"] or r["git_blob"]), 64 if r["sha256"] else 40)
        os.environ.update(MAGI2_CKPT_ROOT="/common", MAGI2_BF16_DIR="/bf16", WAN22_VAE="/vae/test.pth")
        paths = dict((r["folder"], p) for r, p in base.inventory(False))
        self.assertEqual(paths["base"].parent, Path("/bf16"))
        self.assertEqual(paths["text_encoder"].parent, Path("/common/text_encoder"))
        self.assertEqual(paths["vae"], Path("/vae/test.pth"))

    def test_digests_and_preexisting(self):
        self.dest.parent.mkdir(parents=True)
        self.dest.write_bytes(self.data)
        git_id = hashlib.sha1(b"blob 9\0" + self.data, usedforsecurity=False).hexdigest()
        with patch.dict(sys.modules, {"huggingface_hub": None}):
            for row in (self.row, dict(self.row, sha256=None, git_blob=git_id)):
                self.assertEqual(base.prepare(row, self.dest, check=False, verify=True), "existing")
            self.dest.write_bytes(b"x" * len(self.data))
            with self.assertRaisesRegex(ValueError, "digest"):
                base.prepare(self.row, self.dest, check=False, verify=True)
            self.dest.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "expected"):
                base.prepare(self.row, self.dest, check=False, verify=False)
            self.assertEqual(self.dest.read_bytes(), b"bad")

    def test_validated_publication(self):
        payload = b"x" * len(self.data)
        def download(*, repo_id, revision, filename, local_dir):
            self.assertEqual((repo_id, revision, filename), ("owner/model", "a" * 40, "parts/test.bin"))
            out = Path(local_dir) / filename
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(payload)
            return out
        hub = SimpleNamespace(hf_hub_download=Mock(side_effect=download))
        with patch.dict(sys.modules, {"huggingface_hub": hub}):
            with self.assertRaisesRegex(ValueError, "digest"):
                base.prepare(self.row, self.dest, check=False, verify=False)
            self.assertFalse(self.dest.exists())
            payload = self.data
            self.assertEqual(base.prepare(self.row, self.dest, check=False, verify=False), "downloaded")
            self.assertEqual(base.prepare(self.row, self.dest, check=False, verify=False), "existing")
            self.assertEqual(self.dest.read_bytes(), payload)
            self.assertEqual(hub.hf_hub_download.call_count, 2)

    def test_offline_cli(self):
        with patch.dict(sys.modules, {"huggingface_hub": None}), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(base.main(["--aux", "--list"]), 0)
            self.assertEqual(base.main(["--all", "--check"]), 1)
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertEqual(list(self.root.iterdir()), [])
            with self.assertRaises(SystemExit):
                base.main(["--all", "--aux"])

    def test_unsafe_manifest(self):
        fixture = self.root / "inventory.json"
        with patch.object(base, "MANIFEST", fixture):
            for name in ("/tmp/other", "../../unrelated", ""):
                fixture.write_text(json.dumps([dict(self.row, path=name)]))
                with self.assertRaises(ValueError):
                    list(base.inventory(True))


if __name__ == "__main__":
    unittest.main()
