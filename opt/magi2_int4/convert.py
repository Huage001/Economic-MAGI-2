"""RedRoman checkpoint names and path checks. Adapted for this inference-only distribution."""
from pathlib import Path

INDEX = "model.safetensors.index.json"
MANIFEST = "magi2_int4.json"
AUDIO = "audio_latent_stats.safetensors"


def confined(root, rel):
    p = (Path(root) / rel).resolve()
    if not p.is_relative_to(Path(root).resolve()):
        raise ValueError(f"path outside checkpoint: {rel}")
    return p
