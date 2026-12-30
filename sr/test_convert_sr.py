"""CPU round trips from synthetic legacy files, without network or accelerator."""
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

if __package__:
    from . import convert_sr as conv, uni_route
    from .vendor.flash.paths import flash_pair
else:
    import convert_sr as conv
    import uni_route
    from vendor.flash.paths import flash_pair


class RoundTrip(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "export"
        self.quiet = redirect_stdout(io.StringIO())
        self.quiet.__enter__()
        self.addCleanup(self.quiet.__exit__, None, None, None)
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)

    def test_mapper_all_groups_and_legacy(self):
        state = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3).t()
        # Include shared storage, an integer scalar and non-finite values.
        tensors = {"layer.weight": state, "layer.shared": state, "layer.counter": torch.tensor(7),
                   "layer.bias": torch.tensor([float("nan"), -0.0, 0.0])}
        for rel in conv.UNI_FILES:
            path = self.root / rel
            path.parent.mkdir(exist_ok=True)
            if "adapter_" in rel:
                payload = {group: tensors for group in conv.UNI_STATES[1:]}
                payload.update(vae="wan22" if "wan22" in rel else "ltx23", lora_rank=4, unlock_dw_norms=True)
            elif "backbone" in rel:
                payload = {"config": dict.fromkeys(conv.UNI_DIMS, 2), "state": tensors}
            else:
                payload = {"vaes": ["wan21"], "state": tensors}
            payload["step"] = 10
            torch.save(payload, path)
            legacy = uni_route._uni_checkpoint(self.root, rel)
            conv.convert_uni(path, self.out)
            with patch.object(torch, "load", side_effect=AssertionError):
                restored = uni_route._uni_checkpoint(self.out, rel)
            self.assertEqual(legacy.keys(), restored.keys())
            for key, original in legacy.items():
                if key in conv.UNI_STATES:
                    self.assertEqual(original.keys(), restored[key].keys())
                    for name, tensor in original.items():
                        torch.testing.assert_close(tensor, restored[key][name], rtol=0, atol=0, equal_nan=True)
                else:
                    self.assertEqual(original, restored[key])

    def test_unsupported_keys_and_bad_outputs_fail_closed(self):
        path = self.root / "fm_backbone_ema.safetensors"
        save_file({"bad.weight": torch.zeros(2)}, path, metadata={"config": "{}"})
        with self.assertRaisesRegex(ValueError, "Unexpected UniLatent"):
            uni_route._uni_checkpoint(self.root, "substrate/fm_backbone_ema.pt")
        with self.assertRaises(FileExistsError):
            conv.publish(path, {"new": torch.ones(2)}, config={})
        with safe_open(path, framework="pt") as f:
            self.assertEqual(f.keys(), ["bad.weight"])

    def test_matching_projector_hash_and_actual_head_loader(self):
        # Import just the adapter to avoid loading the full FlashVSR DiT.
        code = Path(__file__).resolve().parent / "vendor/flash/wan_sr"
        spec = importlib.util.spec_from_file_location("wan_adapter", code / "adapter.py")
        adapter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(adapter)
        model = dict(hidden=256, blocks=6, out_dim=1536)
        projector = adapter.load_module(code / "projector.py", adapter.PROJECTOR_SHA).LatentProjector(**model)
        head_args = dict(width=2, blocks=0)
        head = adapter.DecoderHead(**head_args)
        project = self.root / "projector_21000.pt"
        torch.save(dict(model=projector.state_dict(), config=dict(model=model, convention="raw", log_dir="/private"),
                        optimizer={"state": torch.tensor(1)}, step=21000), project)
        config = dict(head_stage=2, head=head_args, projector_code_sha256=adapter.PROJECTOR_SHA,
                      tc_sha256=adapter.TC_SHA, projector_sha256=conv.digest(project), train_dir="/private")
        meta = dict(config=json.dumps(config), metrics=json.dumps(dict(step=1950)))
        source = self.root / "decoder_head_1950.safetensors"
        save_file(head.state_dict(), source, metadata=meta)
        conv.convert_flash(self.root, self.out)
        conv.convert_flash(self.root, self.out)  # deterministic and safe to repeat
        p, h = flash_pair(self.out)
        with patch.object(torch, "load", side_effect=AssertionError):
            restored, cfg = adapter.load_projector(code / "projector.py", p)
            restored_head = adapter.load_head(h, p)
        self.assertNotIn("log_dir", cfg)
        with safe_open(h, framework="pt") as f:
            self.assertNotIn("/private", f.metadata()["config"])
            self.assertEqual(json.loads(f.metadata()["config"])["projector_sha256"], conv.digest(p))
        for original, loaded in ((projector, restored), (head, restored_head)):
            torch.testing.assert_close(original.state_dict(), loaded.state_dict(), rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "different frozen weights"):
            adapter.load_head(h, project)
        with self.assertRaisesRegex(ValueError, "different frozen weights"):
            adapter.load_head(source, p)
        with project.open("ab") as f:
            f.write(b"changed")
        with self.assertRaisesRegex(ValueError, "different projector"):
            conv.convert_flash(self.root, self.out)


if __name__ == "__main__":
    unittest.main()
