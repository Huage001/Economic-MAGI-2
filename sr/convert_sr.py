"""Convert local inference checkpoints into the two portable SR folders.

Only the inference tensors and configuration are published. Training optimizer
state, training paths, and unrelated run statistics are deliberately omitted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch
from safetensors import safe_open
from safetensors.torch import save_file

UNI_FILES = (
    "substrate/fm_backbone_ema.pt", "substrate/fm_known_plugins_ema.pt",
    "adapters/adapter_fm_wan22_ema.pt", "adapters/adapter_fm_ltx23_ema.pt",
)
UNI_STATES = ("state", "plugin_state", "lora_enc_state", "lora_dec_state")
UNI_DIMS = ("base_dim", "mid_dim", "sub_dim", "canonical_ch", "stem_dim", "k_t")
ADAPTER_FIELDS = (
    "vae", "interface_v2", "graft_enc", "graft_dec", "center_unlock", "v2_stem_dim",
    "v2_unet_mid", "graft2x_wide", "ltx_wide", "lora_rank", "unlock_dw_norms",
)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def compact(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fields(obj, keys):
    return {k: obj[k] for k in keys if k in obj}


def canonical_metadata(path):
    # Rust HashMap key order varies across runs. Normalize the two metadata
    # strings of the decoder, keeping the padded header length and offsets.
    with path.open("r+b") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
        header["__metadata__"] = dict(sorted(header["__metadata__"].items()))
        raw = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode()
        if len(raw) > size:
            raise ValueError("Unexpected safetensors header length")
        f.seek(8)
        f.write(raw.ljust(size, b" "))


def publish(path, tensors, **metadata):
    if not tensors:
        raise ValueError(f"No tensors for {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Clone each key independently, including any shared or strided views.
    state = {k: t.detach().clone(memory_format=torch.contiguous_format) for k, t in tensors.items()}
    metadata = {k: compact(v) for k, v in metadata.items()}
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        output = Path(temp) / path.name
        save_file(state, output, metadata=metadata)
        if len(metadata) > 1:
            canonical_metadata(output)
        with safe_open(output, framework="pt", device="cpu") as f:
            if metadata != f.metadata() or set(f.keys()) != tensors.keys():
                raise ValueError(f"Metadata or keys changed for {path.name}")
            for key, original in tensors.items():
                restored = f.get_tensor(key)
                if (original.dtype != restored.dtype or original.shape != restored.shape
                        or not torch.equal(original.reshape(-1).contiguous().view(torch.uint8),
                                           restored.reshape(-1).view(torch.uint8))):
                    raise ValueError(f"Tensor changed for {path.name}: {key}")
        sha = digest(output)
        if path.exists():
            if digest(path) != sha:
                raise FileExistsError(f"Refusing to overwrite a different file: {path}")
        else:
            os.link(output, path)
    print(f"{path.parent.name}/{path.name} {path.stat().st_size} {sha} {len(state)} tensors", flush=True)
    return sha


def load_pt(path):
    if not path.is_file() and path.with_suffix(".pth").is_file():
        path = path.with_suffix(".pth")
    return torch.load(path, map_location="cpu", weights_only=True)


def convert_uni(path, out):
    obj = load_pt(path)
    if "config" in obj and "state" in obj:
        config = {"config": {k: obj["config"][k] for k in UNI_DIMS}}
    elif "vaes" in obj:
        config = {"vaes": obj["vaes"]}
    else:
        config = fields(obj, ADAPTER_FIELDS)
    if "step" in obj:
        config["step"] = obj["step"]
    expected = UNI_STATES[:1] if "state" in obj else UNI_STATES[1:]
    tensors = {group + "." + k: t for group in expected for k, t in obj[group].items()}
    return publish(out / path.with_suffix(".safetensors").name, tensors, config=config)


def convert_flash(root, out):
    project = root / "projector_21000.pt"
    if not project.is_file():
        project = project.with_suffix(".pth")
    with safe_open(root / "decoder_head_1950.safetensors", framework="pt", device="cpu") as f:
        cfg = json.loads(f.metadata()["config"])
        metrics = json.loads(f.metadata()["metrics"])
        head = {key: f.get_tensor(key) for key in f.keys()}
    if cfg["projector_sha256"] != digest(project):
        raise ValueError("The source decoder was trained with a different projector")
    payload = load_pt(project)
    settings = fields(payload["config"], ("model", "convention", "smoke"))
    settings["step"] = payload["step"]
    new_sha = publish(out / "projector.safetensors", payload["model"], config=settings)
    target = fields(cfg, ("head_stage", "head", "projector_code_sha256", "tc_sha256"))
    target["projector_sha256"] = new_sha
    publish(out / "decoder_head.safetensors", head, config=target, metrics={"step": metrics["step"]})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uni-root", type=Path, help="UniLatent directory with substrate/ and adapters/")
    parser.add_argument("--flash-root", type=Path, help="FlashVSR weights directory")
    parser.add_argument("--output", type=Path, required=True, help="Parent directory for the exported folders")
    args = parser.parse_args(argv)
    if not args.uni_root and not args.flash_root:
        parser.error("provide --uni-root and/or --flash-root")
    torch.set_num_threads(1)
    if args.uni_root:
        for name in UNI_FILES:
            convert_uni(args.uni_root / name, args.output / "Upsampler_LTX25")
    if args.flash_root:
        convert_flash(args.flash_root, args.output / "Upsampler_Wan21")


if __name__ == "__main__":
    main()
