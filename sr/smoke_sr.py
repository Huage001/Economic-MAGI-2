"""Small local SR checks with synthetic inputs. Never loads the 40-layer MAGI backbone or LTX DiT."""

import os
import sys
from pathlib import Path
import tempfile
from types import SimpleNamespace
import torch
from models import locate
from inference.pipeline.sr_bundle import geometry, save_wan, read
from run_sr import SOURCE, MAPPED, mux, map_video


def device(mapping=False):
    import torch_npu  # noqa: F401

    if not os.getenv("ASCEND_RT_VISIBLE_DEVICES", "").isdigit() or torch.npu.device_count() != 1:
        raise ValueError("Expose only one NPU")
    torch.npu.set_device(0)
    torch.npu.set_per_process_memory_fraction(0.10 if mapping else 0.05, 0)
    if torch.npu.mem_get_info(0)[0] < (18 if mapping else 8) * 2**30:
        raise RuntimeError("Insufficient free space for local test")
    return torch.device("npu:0")


def handoff(job):
    geo = geometry("256p", 2)
    req = SimpleNamespace(
        resolution="256p", seconds=2.0, fps=12.5, aspect_ratio="16:9", prompt="An empty field", seed=42
    )
    x = torch.randn(geo["wan"])[0]
    save_wan(job / SOURCE, req, x, torch.randn(87, 64), torch.randn(89088, 2) * 0.001)
    map_video(job, device(mapping=True))
    a, _, _ = read(job / SOURCE, "wan")
    b, _, _ = read(job / MAPPED, "ltx")
    assert torch.equal(a["waveform"], b["waveform"])
    print("PASS real UniLatent at 448x256, source PCM preserved", b["video"].std().item())


def upsample(job):
    from ltx_stage import _api

    dev = device()
    api = _api()
    up = api.VideoUpsampler(str(locate("video_vae")), str(locate("upscaler")), torch.bfloat16, dev)
    for name in ("256p", "540p"):
        geo = geometry(name, 2.0)
        if name == "256p" and (job / MAPPED).is_file():
            x, _, _ = read(job / MAPPED, "ltx")
            latent = x["video"]
        else:
            latent = torch.randn(geo["ltx"])
        out = up(latent.bfloat16().to(dev)).cpu().float()
        spatial = [*geo["ltx"][:3], *geo["upscaled"][-2:]]
        assert list(out.shape) == spatial and out.isfinite().all() and out.std() > 0
        print("PASS real LTX 2.5 upscaler", geo["ltx"], list(out.shape), out.std().item(), flush=True)


def decode(job):
    from ltx_stage import _api

    dev = device()
    api = _api()
    decoder = api.VideoDecoder(str(locate("video_vae")), torch.bfloat16, dev, memory_efficient=False)
    x = torch.randn(1, 128, 2, 4, 6).bfloat16().to(dev)
    pieces = decoder(
        x, tiling_config=api.TileSizeConfig.default(), generator=torch.Generator(device=dev).manual_seed(42)
    )
    frames = torch.cat([part.cpu().float() for part in pieces])
    assert list(frames.shape) == [9, 128, 192, 3] and frames.isfinite().all() and frames.std() > 0
    print(
        "PASS real LTX 2.5 decoder", list(frames.shape), frames.min().item(), frames.max().item(), flush=True
    )
    geo = dict(frames=10, working_frames=9, output=[192, 128], upscaled=[1, 128, 2, 4, 6],
               fps=25, temporal_factor=1, output_fps=25, output_frames=10)
    pcm = torch.zeros(1, 2, 17640)
    with tempfile.TemporaryDirectory(dir=job) as d:
        mux(Path(d), frames.clamp(0, 1).mul(255).round().byte(), pcm, geo)


def trim():
    geo = geometry("256p", 1.0)
    assert geo["frames"] == 13 and geo["working_frames"] == 17
    with tempfile.TemporaryDirectory() as d:
        test = torch.arange(33, dtype=torch.uint8).view(-1, 1, 1, 1).expand(33, 512, 896, 3)
        mux(Path(d), test, torch.randn(1, 2, 45864) * 0.001, geo)
    # One clip with exactly one missing tail frame, one with surplus padded
    # frames. Both axes need a 16-pixel source border before conversion.
    for seconds in (1.0, 1.5):
        geo = geometry("464x272", seconds, fps=25)
        with tempfile.TemporaryDirectory() as d:
            t = geo["working_frames"]
            test = torch.arange(t, dtype=torch.uint8).view(-1, 1, 1, 1).expand(t, 576, 960, 3)
            mux(Path(d), test, torch.zeros(1, 2, geo["frames"] * 1764), geo)


if __name__ == "__main__":
    torch.set_num_threads(6)
    torch.manual_seed(111)
    action = sys.argv[1]
    if action == "trim":
        trim()
    else:
        folder = Path(sys.argv[2])
        folder.mkdir(exist_ok=True, parents=True)
        with torch.no_grad():
            {"map": handoff, "up": upsample, "decode": decode}[action](folder)
        print("peak MiB", torch.npu.max_memory_allocated() / 2**20)
