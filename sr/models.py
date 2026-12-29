"""Model locations for the MAGI-2 to LTX-2.5 workflow. No implicit network requests."""

import json
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
ASSETS = Path(os.getenv("MAGI2_ASSETS", ROOT)).expanduser().resolve()
SR_ASSETS = ASSETS / "sr"
LTX = json.loads((BASE / "ltx_manifest.json").read_text())


def locate(name):
    return Path(
        os.environ.get(
            "LTX_" + name.upper(), Path(os.environ.get("LTX_ROOT", SR_ASSETS / "ckpt/LTX-2.5")) / LTX[name]["path"]
        )
    ).expanduser()


def uni_args():
    return dict(
        weights=Path(os.environ.get("UNI_ROOT", SR_ASSETS / "ckpt/UniLatent")),
        wan_vae=Path(os.environ.get("WAN22_VAE", ASSETS / "ckpt/vae/Wan2.2_VAE.pth")),
        anchor_vae=Path(os.environ.get("WAN21_VAE", SR_ASSETS / "ckpt/vae/Wan2.1_VAE.pth")),
        ltx_vae=locate("video_vae"),
        repo=BASE / "vendor/uni",
    )


def locate_temporal_upscaler():
    if os.environ.get("LTX_TEMPORAL_X2", "1") == "0":
        return None
    env_p = os.environ.get("LTX_TEMPORAL_UPSCALER")
    if env_p:
        return str(Path(env_p).expanduser())
    root = Path(os.environ.get("LTX_ROOT", SR_ASSETS / "ckpt/LTX-2.5")).expanduser()
    for rel in (
        "latent_upscale_models/ltx-2.5-latent-temporal-upscaler-x2-bf16-1.0.safetensors",
        "latent_upscale_models/ltx-2.3-temporal-upscaler-x2-1.0.safetensors",
    ):
        cand = root / rel
        if cand.is_file():
            return str(cand)
    return None


def ltx_args():
    out = {k + "_path": str(locate(k)) for k in LTX}
    tp = locate_temporal_upscaler()
    if tp:
        out["temporal_upscaler_path"] = tp
    return out
