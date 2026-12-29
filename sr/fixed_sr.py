"""Fixed SoL-H3 refinement text for the LTX-2.5 W8A8 connector. No online encoding."""
import hashlib
import os
from pathlib import Path

from models import BASE, LTX

PROMPT = "4K, refined, high quality, cinematic detail, clean textures, natural motion."
TAG = hashlib.sha256(PROMPT.encode()).hexdigest()
CONTEXT = Path(os.getenv("LTX_FIXED_CONTEXT", BASE / "context_cache" / f"{TAG[:24]}.safetensors")).resolve()
META = dict(prompt_sha256=TAG, transformer_sha256=LTX["transformer"]["sha256"],
            text_encoder_sha256=LTX["text_encoder"]["sha256"], connector="ltx25-w8a8-convrot-v1")


def validate(path=CONTEXT):
    from safetensors import safe_open
    with safe_open(str(path), framework="numpy") as f:
        meta = f.metadata() or {}
        if any(meta.get(k) != v for k, v in META.items()):
            raise ValueError("Incompatible fixed SR prompt or connector metadata")
        for key, channels in (("video_encoding", 4096), ("audio_encoding", 2048)):
            t = f.get_slice(key)
            if t.get_shape() != [1, 1024, channels] or t.get_dtype() != "BF16":
                raise ValueError(f"Invalid fixed SR conditioning {key}")
    return path


def prepare():
    import argparse
    import fcntl
    import tempfile
    from run_sr import reserve
    from models import locate

    parser = argparse.ArgumentParser()
    parser.add_argument("--npu", type=int, choices=range(8), required=True)
    card = parser.parse_args().npu
    CONTEXT.parent.mkdir(parents=True, exist_ok=True)
    with CONTEXT.with_suffix(".lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if CONTEXT.exists():
            print("Reusing", validate())
            return
        for name in ("text_encoder", "transformer"):
            if locate(name).stat().st_size != LTX[name]["size"]:
                raise RuntimeError("Unexpected LTX checkpoint for " + name)
        with reserve(card) as device, tempfile.TemporaryDirectory(dir=CONTEXT.parent) as tmp:
            import torch
            from safetensors.torch import save_file
            from ltx_stage import _api, _contexts
            api = _api()
            from ltx_core import devices
            from ltx_int8 import prepare_prompt_encoder
            original = devices.supports_float64
            devices.supports_float64 = lambda dev: False if devices.resolve_device(dev).type == "npu" else original(dev)
            paths = api.ModelPaths.from_split(transformer_path=str(locate("transformer")),
                                             text_encoder_path=str(locate("text_encoder")))
            with torch.inference_mode():
                video, audio = _contexts(api, paths, PROMPT, device, torch.bfloat16, None, None, prepare_prompt_encoder)
                stage = Path(tmp) / "fixed.safetensors"
                save_file(dict(video_encoding=video.cpu().contiguous(), audio_encoding=audio.cpu().contiguous()),
                          str(stage), metadata=META)
                validate(stage)
                os.link(stage, CONTEXT)
            print("Prepared once", CONTEXT, TAG, flush=True)


if __name__ == "__main__":
    prepare()
