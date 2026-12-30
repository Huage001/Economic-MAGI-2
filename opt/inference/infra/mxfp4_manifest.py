"""MXFP4-H32 layout shared by the Ascend 950 converter and both inference engines."""
import json
from pathlib import Path

FORMAT = "magi2-mxfp4-h32-g32-v1"
MANIFEST = "mxfp4_manifest.json"
INDEX = "model.safetensors.index.json"
AUDIO = "audio_latent_stats.safetensors"
SMOOTH_GU = ("head025", "head050", "none")
EXPERTS_PER_HEAD = 256
HEADS = 16
BANK_SHAPES = {
    f"block.layers.{layer}.mlp.moe_mlp.{name}": [HEADS * EXPERTS_PER_HEAD, n, k]
    for layer in range(2, 38)
    for name, n, k in (("W_gate_up", 4096, 512), ("W_down", 512, 2048))
}


def read_manifest(root):
    """Fail before model allocation on a missing shard or incompatible calibration."""
    root = Path(root)
    data = json.loads((root / MANIFEST).read_text())
    if data.get("format") != FORMAT or data.get("block_size") != 32 or data.get("hadamard") != 32:
        raise ValueError(f"Expected {FORMAT} with H32 and group size 32")
    # Rust applies one smoothing vector before gate/up dispatch. It has no
    # per-expert inverse or down-projection inverse in its packed head layout.
    if data.get("smooth_gu") not in SMOOTH_GU or data.get("smooth_dn") != "none":
        raise ValueError("MXFP4 requires per-head or no gate/up smoothing and smooth_dn=none")
    banks = data["banks"]
    if set(banks) != set(BANK_SHAPES):
        raise ValueError("Expected both MXFP4 banks for layers 2 through 37")
    for key, shape in BANK_SHAPES.items():
        bank = banks[key]
        smooth = data["smooth_gu"] if key.endswith("W_gate_up") else "none"
        if bank["shape"] != shape or bank["smooth"] != smooth or len(bank["parts"]) != HEADS:
            raise ValueError(f"Incompatible MXFP4 bank {key}")
        for head, (start, stop, name) in enumerate(bank["parts"]):
            if start != head * EXPERTS_PER_HEAD or stop != start + EXPERTS_PER_HEAD:
                raise ValueError(f"Expected one head per MXFP4 shard at {key}, head {head}")
            if Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError(f"Invalid MXFP4 shard name {name}")
            if not (root / name).is_file():
                raise FileNotFoundError(root / name)
    return data
