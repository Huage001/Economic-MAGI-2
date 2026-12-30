"""Offline tests for the shared launcher, without accelerator or checkpoint dependencies."""
import hashlib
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


def metadata(quant):
    banks = {}
    for layer in range(2, 38):
        for name, n, k in (("W_gate_up", 4096, 512), ("W_down", 512, 2048)):
            parts = [[start, start+256, f"experts-{len(banks):03}-{start:06}.safetensors"]
                     for start in range(0, 4096, 256)]
            banks[f"block.layers.{layer}.mlp.moe_mlp.{name}"] = {
                "parts": parts, "shape": [4096, n, k], "smooth": "head025" if k == 512 else "none",
            }
    desc = dict(banks=banks, format=prep.SCHEMES[quant])
    if quant == "int4":
        desc.update(rank=0, smooth=True, smooth_alpha=.5, mse_fit=True)
    else:
        desc.update(hadamard=32, block_size=32 if quant == "mxfp4" else 16,
                    smooth_gu="head025", smooth_dn="none")
    index = {"weight_map": {f"weight_{i}": f"dense-{i%41:04}.safetensors" for i in range(784)}}
    return desc, index


class Prepare(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.assets = self.root / "weights"
        self.ckpt = self.assets / "ckpt"
        self.enterContext(patch.dict(os.environ, {"MAGI2_ASSETS": str(self.assets)}, clear=True))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(prep, "supported", return_value=(*prep.FORMATS, "int8", "w8a8", "bf16")))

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

    def test_bf16_never_packs_or_downloads_a_quantized_checkpoint(self):
        with patch.object(prep, "download") as get, patch.object(prep, "convert") as make:
            for mode in (None, "auto", "local"):
                prep.prepare("bf16", source=mode)
            for invalid in (dict(source="quantize"), dict(source="download"), dict(url="org/model")):
                with self.assertRaisesRegex(ValueError, "prepare_base"):
                    prep.prepare("bf16", **invalid)
            get.assert_not_called()
            make.assert_not_called()
        self.assertFalse(self.ckpt.exists())

    def test_int8_remains_load_time_only(self):
        with patch.object(prep, "download") as get, patch.object(prep, "convert") as make:
            for name in ("w8a8", "int8"):
                prep.prepare(name)
                prep.prepare(name, source="quantize")
            get.assert_not_called()
            make.assert_not_called()
        self.assertFalse(self.ckpt.exists())

    def test_strict_local(self):
        for quant in prep.FORMATS:
            with self.assertRaises(FileNotFoundError):
                prep.prepare(quant, source="local")

    def test_unpublished_nvfp4_has_no_pinned_revision_or_partial_install(self):
        info = SimpleNamespace(sha="a"*40, siblings=[SimpleNamespace(rfilename="NVFP4/README.md")])
        api = SimpleNamespace(model_info=lambda *a, **kw: info)
        hub = SimpleNamespace(HfApi=lambda: api, hf_hub_download=None, snapshot_download=None)
        with patch.dict(sys.modules, {"huggingface_hub": hub}), patch.object(prep, "convert") as convert:
            with self.assertRaisesRegex(ValueError, "Missing NVFP4/nvfp4_manifest.json.*--source quantize"):
                prep.prepare("nvfp4", source="download")
            convert.assert_not_called()
        self.assertFalse(list(self.ckpt.rglob(".origin.json")))
        self.assertFalse((self.ckpt / "nvfp4").exists())

    def test_nvfp4_source_selection_with_bf16(self):
        base = self.ckpt / "base"
        base.mkdir(parents=True)
        (base / prep.INDEX).touch()
        with patch.object(prep, "download", side_effect=OSError("test transfer")) as get, \
                patch.object(prep, "convert") as make:
            for opts in ({}, {"source": "download"}, {"url": "org/custom"}, {"revision": "stable"}):
                with self.assertRaisesRegex(OSError, "test transfer"):
                    prep.prepare("nvfp4", **opts)
            stage = self.ckpt / ".nvfp4.quant-download"
            stage.mkdir()
            (stage / ".origin.json").touch()
            with self.assertRaisesRegex(OSError, "test transfer"):
                prep.prepare("nvfp4")
            self.assertEqual(get.call_count, 5)
            make.assert_not_called()

    def test_default_hub_paths_and_empty_environment(self):
        def install(quant, dest, url, revision):
            self.assertEqual(url, f"hf://Huage001/Economic-MAGI-2/{folder}")
            dest.mkdir()
            (dest / prep.FORMATS[quant][2]).write_text("{}")

        for quant, folder in (("int4", "INT4-G64"), ("mxfp4", "MXFP4"), ("nvfp4", "NVFP4")):
            with patch.dict(os.environ, {f"MAGI2_{quant.upper()}_URL": ""}), \
                    patch.object(prep, "download", side_effect=install) as get, patch.object(prep, "convert") as make:
                result = prep.prepare(quant)
                self.assertEqual(result, prep.prepare(quant, source="local"))
                get.assert_called_once()
                make.assert_not_called()

    def test_reject_bad_metadata_before_transfer(self):
        for quant in prep.FORMATS:
            desc, index = metadata(quant)
            self.assertEqual(len(prep.checkpoint_shards(quant, desc, index)), 1152+41+1)
            first = next(iter(desc["banks"].values()))
            for bad in ("../x.safetensors", "dense-0000.safetensors", prep.AUDIO):
                first["parts"][0][2] = bad
                with self.assertRaises(ValueError):
                    prep.checkpoint_shards(quant, desc, index)
            first["parts"].pop(0)
            with self.assertRaises(ValueError):
                prep.checkpoint_shards(quant, desc, index)
            del desc["banks"][next(iter(desc["banks"]))]
            with self.assertRaises(ValueError):
                prep.checkpoint_shards(quant, desc, index)

    def test_download_hashes_support_flat_and_sized_records(self):
        ledger = self.root / "SHA256.json"
        index = self.root / prep.INDEX
        shard = self.root / "experts-001-000000.safetensors"
        index.write_bytes(b"{}")
        shard.write_bytes(b"test")
        checks = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (shard, index)}
        files = set(checks)
        with self.assertRaises(FileNotFoundError):
            prep.verify_ledger(self.root, files, full=True)
        ledger.write_text(json.dumps(checks))
        prep.verify_ledger(self.root, files, full=False)
        checked = {name: {"bytes": (self.root / name).stat().st_size, "sha256": d} for name, d in checks.items()}
        ledger.write_text(json.dumps({"files": checked}))
        prep.verify_ledger(self.root, files, full=True)
        shard.write_bytes(b"oops")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            prep.verify_ledger(self.root, files, full=True)
        index.write_bytes(b"[]")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            prep.verify_ledger(self.root, files, full=False)
        with self.assertRaisesRegex(ValueError, "Missing checkpoint digests"):
            prep.verify_ledger(self.root, files | {prep.AUDIO}, full=False)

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
                    prep.prepare("int4", source="quantize")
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
            with patch.object(prep.subprocess, "run") as run, patch.object(prep, "download") as get:
                with self.assertRaises(FileNotFoundError):
                    prep.prepare(mode, source="quantize")
                get.assert_not_called()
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
        desc, index = metadata("int4")
        os.environ["HF_HUB_OFFLINE"] = "1"

        def fetch(filename, **opts):
            self.assertEqual(opts["revision"], "a"*40)
            path = Path(opts["local_dir"]) / filename
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(index if filename.endswith(prep.INDEX) else desc))
            return str(path)

        def snapshot(**opts):
            self.assertEqual(opts["revision"], "a"*40)
            self.assertIn("sub/experts-000-000000.safetensors", opts["allow_patterns"])
            self.assertFalse(dest.exists())
            for name in opts["allow_patterns"]:
                if name.endswith(".safetensors"):
                    (Path(opts["local_dir"]) / name).write_bytes(b"data")

        api = SimpleNamespace(model_info=lambda *a, **kw: SimpleNamespace(sha="a"*40))
        hub = SimpleNamespace(HfApi=lambda: api, hf_hub_download=fetch, snapshot_download=snapshot)
        with patch.dict(sys.modules, {"huggingface_hub": hub}), patch.object(prep, "validate_download") as validate:
            validate.side_effect = ValueError("invalid metadata")
            with self.assertRaisesRegex(ValueError, "invalid metadata"):
                prep.prepare("int4", url="hf://owner/repo/sub")
            self.assertFalse(dest.exists())
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            validate.side_effect = None
            self.assertEqual(prep.prepare("int4", url="hf://owner/repo/sub"), dest)
            self.assertTrue((dest / "magi2_int4.json").exists())
            self.assertEqual(json.loads((dest / ".origin.json").read_text())["commit"], "a"*40)

    def test_partial_upload_does_not_pin_unusable_commit(self):
        info = SimpleNamespace(sha="1"*40, siblings=[SimpleNamespace(rfilename="MXFP4/README.md")])
        api = SimpleNamespace(model_info=lambda *a, **kw: info)
        hub = SimpleNamespace(HfApi=lambda: api, hf_hub_download=None, snapshot_download=None)
        with patch.dict(sys.modules, {"huggingface_hub": hub}), self.assertRaisesRegex(ValueError, "Missing MXFP4"):
            prep.prepare("mxfp4")
        self.assertFalse(list(self.ckpt.rglob(".origin.json")))

    def test_catalog_is_pinned_and_read_once_across_resumes(self):
        for quant, folder in prep.HUB_FOLDERS.items():
            with self.subTest(quant=quant):
                rev = "b" * 40
                manifest = prep.FORMATS[quant][2]
                names = [f"{folder}/{n}" for n in (manifest, prep.INDEX, "SHA256.json", prep.AUDIO)]
                info = SimpleNamespace(sha=rev, siblings=[SimpleNamespace(rfilename=n)
                                                         for n in ["config.json", *names]])
                config = self.root / "config.json"
                entry = dict(folder=folder, manifest=manifest, format=prep.SCHEMES[quant])
                config.write_text(json.dumps({"checkpoints": {quant: entry}}))
                requests = []

                def fetch(filename, **opts):
                    self.assertEqual(opts["repo_id"], prep.HUB_MODEL)
                    self.assertEqual(opts["revision"], rev)
                    requests.append(filename)
                    if filename == "config.json":
                        self.assertNotIn("local_dir", opts)
                        return config
                    raise OSError("interrupted")

                api = SimpleNamespace(model_info=lambda *a, **kw: info)
                hub = SimpleNamespace(HfApi=lambda: api, hf_hub_download=fetch, snapshot_download=None)
                with patch.dict(sys.modules, {"huggingface_hub": hub}):
                    for _ in range(2):
                        with self.assertRaisesRegex(OSError, "interrupted"):
                            prep.prepare(quant)
                self.assertEqual(requests, ["config.json", names[0], names[0]])

    def test_incompatible_catalog_fails_before_pinning_or_fetching_shards(self):
        entry = dict(folder="NVFP4", manifest="nvfp4_manifest.json", format=prep.SCHEMES["nvfp4"])
        config = self.root / "config.json"
        names = ["config.json", "NVFP4/nvfp4_manifest.json", "NVFP4/" + prep.INDEX,
                 "NVFP4/SHA256.json", "NVFP4/" + prep.AUDIO]
        info = SimpleNamespace(sha="c"*40, siblings=[SimpleNamespace(rfilename=n) for n in names])
        api = SimpleNamespace(model_info=lambda *a, **kw: info)

        def fetch(filename, **opts):
            self.assertEqual(filename, "config.json")
            return config

        hub = SimpleNamespace(HfApi=lambda: api, hf_hub_download=fetch, snapshot_download=None)
        with patch.dict(sys.modules, {"huggingface_hub": hub}):
            for invalid in (None, {}, *({**entry, k: "incorrect"} for k in entry)):
                config.write_text(json.dumps({"checkpoints": {"nvfp4": invalid}}))
                with self.assertRaisesRegex(ValueError, "config.json"):
                    prep.prepare("nvfp4")
                self.assertFalse(list(self.ckpt.rglob(".origin.json")))

    def test_combined_hub_never_requests_the_other_precision(self):
        for quant, folder in (("int4", "INT4-G64"), ("mxfp4", "MXFP4"), ("nvfp4", "NVFP4")):
            desc, index = metadata(quant)
            def fetch(filename, **opts):
                self.assertEqual(opts["repo_id"], "Huage001/Economic-MAGI-2")
                self.assertTrue(filename.startswith(folder + "/"))
                path = Path(opts["local_dir"]) / filename
                path.parent.mkdir(exist_ok=True)
                path.write_text(json.dumps(index if filename.endswith(prep.INDEX) else desc))
                return path

            def snapshot(**opts):
                patterns = opts["allow_patterns"]
                self.assertTrue(all(name.startswith(folder + "/") for name in patterns))
                self.assertEqual(sum(name.endswith(".safetensors") for name in patterns), 1194)
                self.assertFalse(any(name.endswith(".py") for name in patterns))
                # Simulate a missing file. An incomplete snapshot must not be published.
            # A pinned legacy revision has a file listing but no root config.json.
            legacy = [f"{folder}/{n}" for n in (prep.FORMATS[quant][2], prep.INDEX, "SHA256.json", prep.AUDIO)]
            info = SimpleNamespace(sha="a"*40, siblings=[SimpleNamespace(rfilename=n) for n in legacy])
            api = SimpleNamespace(model_info=lambda *a, **kw: info)
            hub = SimpleNamespace(HfApi=lambda: api, hf_hub_download=fetch, snapshot_download=snapshot)
            with patch.dict(sys.modules, {"huggingface_hub": hub}), self.assertRaisesRegex(ValueError, "Missing"):
                prep.prepare(quant, url="Huage001/Economic-MAGI-2" if quant == "mxfp4" else None)
            self.assertFalse((self.ckpt / prep.FORMATS[quant][1]).exists())
