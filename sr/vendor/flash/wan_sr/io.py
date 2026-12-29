"""Tensor I/O. A rank-4 input is treated as a single clip."""
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open


def _select(keys, key):
    if key is not None:
        if key not in keys:
            raise KeyError(f"Missing {key!r}. Available tensors: {keys}")
        return key
    if len(keys) == 1:
        return keys[0]
    matches = [x for x in keys if x in ("z", "latent", "latents", "wan_latent", "mapper_latent", "samples")]
    if len(matches) != 1:
        raise ValueError(f"Please select one tensor via --key. Available tensors: {keys}")
    return matches[0]


def load_latent(path, key=None):
    path = Path(path)
    if path.suffix == ".safetensors":
        with safe_open(path, framework="pt", device="cpu") as f:
            return f.get_tensor(_select(f.keys(), key))
    if path.suffix not in (".pt", ".pth"):
        raise ValueError("Expected .pt, .pth or .safetensors")
    obj = torch.load(path, weights_only=True, map_location="cpu")
    if isinstance(obj, dict):
        keys = [k for k, v in obj.items() if torch.is_tensor(v)]
        return obj[_select(keys, key)]
    if not torch.is_tensor(obj) or key is not None:
        raise ValueError("Use a tensor or a tensor dictionary, and specify --key only for dictionaries")
    return obj


def save_video(video, path, fps=24):
    """BCTHW float RGB [0, 1], first and only sample. Write and validate before rename."""
    import av
    path = Path(path)
    if path.suffix.lower() != ".mp4" or not isinstance(fps, int) or fps < 1:
        raise ValueError("Use an .mp4 path and positive integer FPS")
    batch, channels, length, height, width = video.shape
    if (batch, channels) != (1, 3) or not length or height % 2 or width % 2:
        raise ValueError(f"Invalid video shape: {tuple(video.shape)}")
    path.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        tmp = Path(temp) / "output.mp4"
        with av.open(str(tmp), "w", options={"movflags": "+faststart"}) as dst:
            stream = dst.add_stream("libx264", rate=fps)
            stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
            stream.options = {"crf": "15", "preset": "fast", "threads": "4"}
            for frame in video[0].permute(1, 2, 3, 0):
                rgb = frame.detach().cpu().float()
                if not torch.isfinite(rgb).all():
                    raise FloatingPointError("Non-finite RGB output")
                rgb8 = rgb.mul(255).round().clamp_(0, 255).byte().contiguous().numpy()
                for packet in stream.encode(av.VideoFrame.from_ndarray(rgb8, format="rgb24")):
                    dst.mux(packet)
            for packet in stream.encode():
                dst.mux(packet)
        with av.open(str(tmp)) as src:
            s = src.streams.video[0]
            if (s.width, s.height, s.average_rate, s.frames) != (width, height, fps, length):
                raise ValueError("Invalid output video metadata")
        tmp.replace(path)
