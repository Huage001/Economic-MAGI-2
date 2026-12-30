"""Model locations for the MAGI-2 to LTX-2.5 workflow. No implicit network requests."""

import json
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
LTX = json.loads((BASE / "ltx_manifest.json").read_text())


def assets():
    return Path(os.environ.get("MAGI2_ASSETS", ROOT)).expanduser()


def magi_weights():
    return Path(os.environ.get("MAGI2_CKPT_ROOT", assets() / "ckpt")).expanduser()


def sr_weights():
    return Path(os.environ.get("MAGI2_SR_CKPT_ROOT", assets() / "sr/ckpt")).expanduser()


def locate(name):
    return Path(
        os.environ.get(
            "LTX_" + name.upper(), Path(os.environ.get("LTX_ROOT", sr_weights() / "LTX-2.5")) / LTX[name]["path"]
        )
    ).expanduser()


def uni_args():
    return dict(
        weights=Path(os.environ.get("UNI_ROOT", sr_weights() / "UniLatent")).expanduser(),
        wan_vae=Path(os.environ.get("WAN22_VAE", magi_weights() / "vae/Wan2.2_VAE.pth")).expanduser(),
        anchor_vae=Path(os.environ.get("WAN21_VAE", sr_weights() / "vae/Wan2.1_VAE.pth")).expanduser(),
        ltx_vae=locate("video_vae"),
        repo=BASE / "vendor/uni",
    )


def locate_temporal_upscaler():
    if os.environ.get("LTX_TEMPORAL_X2", "1") == "0":
        return None
    env_p = os.environ.get("LTX_TEMPORAL_UPSCALER")
    if env_p:
        return str(Path(env_p).expanduser())
    root = Path(os.environ.get("LTX_ROOT", sr_weights() / "LTX-2.5")).expanduser()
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
