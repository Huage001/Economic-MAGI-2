"""MAGI-2 to LTX-2.x via RedRoman/UniLatent dc491d3, offline inference.

The asymmetric route needs the Wan 2.2 decoder prefix, the Wan 2.1 anchor
encoder and decoder trunks and the LTX encoder. The official training driver
also imports private training modules. We use its public model_fm primitives
directly, loading only the two required LoRA directions.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open

if __package__:
    from .assets import uni_path
else:
    from assets import uni_path


def _api(repo):
    source = Path(repo).resolve() / "src"
    expected = source / "unilatent" / "model_fm.py"
    if not expected.is_file():
        raise FileNotFoundError(expected)
    sys.path.insert(0, str(source))
    try:
        fm = importlib.import_module("unilatent.model_fm")
    finally:
        sys.path.remove(str(source))
    if Path(fm.__file__).resolve() != expected:
        raise RuntimeError("A different UniLatent package is already loaded")
    return fm


def _pt(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def _uni_checkpoint(root, rel):
    path = uni_path(root, rel)
    if path.suffix != ".safetensors":
        return _pt(path)
    with safe_open(path, framework="pt", device="cpu") as f:
        config = json.loads((f.metadata() or {}).get("config", "null"))
        groups = (("plugin_state", "lora_enc_state", "lora_dec_state")
                  if path.name.startswith("adapter_") else ("state",))
        if not isinstance(config, dict) or set(groups).intersection(config):
            raise ValueError(f"Invalid UniLatent config in {path}")
        config.update({name: {} for name in groups})
        for key in f.keys():
            group, _, name = key.partition(".")
            if not name or group not in groups:
                raise ValueError(f"Unexpected UniLatent tensor {key} in {path}")
            config[group][name] = f.get_tensor(key)
        return config


def _plugins(fm, weights, *, wan_only=False):
    """Follow scripts/train_fm_gate.py, keep the Wan22 encoder and LTX23 decoder."""
    shared = _uni_checkpoint(weights, "substrate/fm_backbone_ema.pt")
    cfg = shared["config"]
    dims = {key: cfg[key] for key in ("base_dim", "mid_dim", "sub_dim", "canonical_ch")}
    backbone = fm.FMFoundationBackbone(**dims)
    backbone.load_state_dict(shared["state"], strict=True)
    backbone.requires_grad_(False).eval()
    del shared
    base = _uni_checkpoint(weights, "substrate/fm_known_plugins_ema.pt")
    # Both endpoint-specific plugins override the Known-6 defaults. The Wan21
    # identity has no learned projection, so only check the base state here.
    known = torch.nn.ModuleDict(
        {
            name: fm.FMAdapterPlugin(
                fm.VAE_SPECS_3D[name], base_dim=cfg["base_dim"], stem_dim=cfg["stem_dim"], k_t=cfg["k_t"]
            )
            for name in base["vaes"]
        }
    )
    known.load_state_dict(base["state"], strict=True)
    if "wan21" not in known or not known["wan21"].is_anchor:
        raise ValueError("Expected Wan 2.1 as the UniLatent anchor")
    del base, known

    def direction(codec, side):
        ck = _uni_checkpoint(weights, f"adapters/adapter_fm_{codec}_ema.pt")
        expected = "wan22_4x_wan4x_t2" if side == "enc" else "wan4x_ltx4x"
        if ck["vae"] != codec or ck.get("graft_" + side) != expected:
            raise ValueError(f"Expected {codec} graft_{side}={expected}")
        kw = {
            k: ck[k]
            for k in (
                "interface_v2",
                "graft_enc",
                "graft_dec",
                "center_unlock",
                "v2_stem_dim",
                "v2_unet_mid",
                "graft2x_wide",
                "ltx_wide",
            )
            if k in ck
        }
        plugin = fm.FMAdapterPlugin(
            fm.VAE_SPECS_3D[codec],
            base_dim=cfg["base_dim"],
            stem_dim=cfg["stem_dim"],
            k_t=cfg["k_t"],
            bb_mid_dim=cfg["mid_dim"],
            bb_sub_dim=cfg["sub_dim"],
            **kw,
        )
        missing, extra = plugin.load_state_dict(ck["plugin_state"], strict=False)
        if any(not key.endswith("t1_emb") for key in missing) or extra:
            raise ValueError(f"{codec} plugin mismatch: missing={missing}, unexpected={extra}")
        if side == "enc":
            plugin.endpoint = None
        else:
            plugin.interface = None
        half = getattr(backbone, "f_" + side)
        rank = int(ck["lora_rank"])
        if rank <= 0:
            raise ValueError(f"Expected a DW-LoRA checkpoint for {codec}")
        fm.inject_lora_into_module(
            half, rank=rank, train_aux_head=False, unlock_dw_norms=bool(ck.get("unlock_dw_norms"))
        )
        state = ck[f"lora_{side}_state"]
        needed = {key for key in half.state_dict() if ".lora_a." in key or ".lora_b." in key}
        if needed - state.keys():
            raise ValueError(f"Incomplete LoRA for {codec}, missing {sorted(needed - state.keys())[:3]}")
        fm.load_lora_state_dict(half, state)
        return plugin.eval().requires_grad_(False), fm.merge_lora_module(half)

    src, enc = direction("wan22", "enc")
    if wan_only:
        return src, enc, None, None
    dst, dec = direction("ltx23", "dec")
    return src, enc, dst, dec


def _wan22_state(raw):
    """Translate the nested sampling blocks of the original Wan 2.2 .pth."""
    from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers

    residual = {"0": "norm1", "2": "conv1", "3": "norm2", "6": "conv2"}
    shared = {}
    result = {}
    for key, value in raw.items():
        if not key.startswith(("decoder.upsamples.", "encoder.downsamples.")):
            shared[key] = value
            continue
        part, _, block, _, index, tail = key.split(".", 5)
        is_up = part == "decoder"
        direction = "up" if is_up else "down"
        if int(index) == (3 if is_up else 2):
            local = f"{direction}sampler.{tail}"
        else:
            if tail.startswith("residual."):
                _, num, param = tail.split(".")
                tail = residual[num] + "." + param
            elif tail.startswith("shortcut."):
                tail = "conv_" + tail
            local = f"resnets.{index}.{tail}"
        result[f"{part}.{direction}_blocks.{block}.{local}"] = value
    result.update(convert_wan_vae_to_diffusers(shared))
    return result


def _wan(path, repo, *, anchor):
    from diffusers import AutoencoderKLWan
    from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers

    path = Path(path)
    if path.is_dir():
        model = AutoencoderKLWan.from_pretrained(str(path), local_files_only=True, use_safetensors=True)
    else:
        if path.suffix == ".safetensors":
            with safe_open(str(path), framework="pt", device="cpu") as f:
                state = {key: f.get_tensor(key) for key in f.keys()}
        else:
            state = _pt(path)
        if "decoder.conv1.weight" in state:
            state = convert_wan_vae_to_diffusers(state) if anchor else _wan22_state(state)
        cfg = {} if anchor else json.loads((Path(repo) / "wan22.json").read_text())
        cfg.pop("clip_output", None)
        with torch.device("meta"):
            model = AutoencoderKLWan.from_config(cfg)
        model.load_state_dict(state, strict=True, assign=True)
    if model.config.z_dim != (16 if anchor else 48):
        raise ValueError(f"Wrong Wan latent width at {path}")
    # Exactly identical for integer 2x, including at boundaries. Ascend kernels
    # may be missing the nearest-exact variant.
    for layer in model.modules():
        if (
            isinstance(layer, torch.nn.Upsample)
            and layer.mode == "nearest-exact"
            and layer.scale_factor == (2.0, 2.0)
        ):
            layer.mode = "nearest"
    return model.eval().requires_grad_(False)


def _ltx(path):
    """Accept a Diffusers vae/ or the VAE tensors of Lightricks' split/bundled file."""
    from diffusers import AutoencoderKLLTX2Video
    from diffusers.loaders.single_file_utils import convert_ltx2_vae_to_diffusers

    path = Path(path)
    if path.is_dir():
        model = AutoencoderKLLTX2Video.from_pretrained(str(path), local_files_only=True, use_safetensors=True)
        model.decoder = None
    else:
        with safe_open(str(path), framework="pt", device="cpu") as f:
            state = {}
            for name in f.keys():
                key = name.removeprefix("vae.")
                if key.startswith(("encoder.", "per_channel_statistics.", "latents_mean", "latents_std")):
                    state[key] = f.get_tensor(name)
        if "per_channel_statistics.mean-of-means" in state:
            state = convert_ltx2_vae_to_diffusers(state)
        with torch.device("meta"):
            # The 2.3 and 2.5 released encoders differ from Diffusers 2.0 defaults.
            model = AutoencoderKLLTX2Video(
                block_out_channels=(256, 512, 1024, 1024),
                layers_per_block=(4, 6, 4, 2, 2),
                encoder_causal=True,
                encoder_spatial_padding_mode="zeros",
            )
        model.decoder = None
        model.load_state_dict(state, strict=True, assign=True)
    if (
        model.latents_mean.numel() != 128
        or model.latents_std.numel() != 128
        or not (model.latents_std > 0).all()
    ):
        raise ValueError("Expected 128-channel LTX-2 video VAE statistics")
    return model.eval().requires_grad_(False)


def _windows(n, limit):
    """Both the start and end of each window fall on the LTX 8-frame lattice."""
    if n < 1 or n % 2 != 1 or limit < 5 or limit % 2 != 1:
        raise ValueError("Use an odd Wan sequence and an odd max_wan_tokens >= 5")
    start = seen = 0
    while True:
        stop = min(n, start + limit)
        yield slice(start, stop), seen - start // 2
        if stop == n:
            return
        seen = (stop + 1) // 2
        start = stop - 3


def _stats(x, device):
    return torch.as_tensor(x, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)


def _pad_wan_spatial(video):
    """Extend odd Wan grids to full LTX cells without shifting source pixels."""
    if video.size(-2) % 2:
        video = torch.cat((video, video[..., -1:, :]), dim=-2)
    if video.size(-1) % 2:
        video = torch.cat((video, video[..., -1:]), dim=-1)
    return video


@torch.no_grad()
def convert(video, *, weights, wan_vae, ltx_vae, repo, device, anchor_vae=None, max_wan_tokens=7, **options):
    """Normalized MAGI [1,48,T,H,W] to LTX [1,128,1+ceil((T-1)/2),ceil(H/2),ceil(W/2)].

    For an even T the last input token is extended once. Trim the final video
    to 4*(T-1)+1 frames after decoding. Long clips use overlapping windows.
    """
    if options:
        raise TypeError(f"Unknown UniLatent options {sorted(options)}")
    if video.ndim != 5 or tuple(video.shape[:2]) != (1, 48) or not video.is_floating_point():
        raise ValueError("Wan 2.2 normalized latents must be floating [1,48,T,H,W]")
    if video.size(2) < 1 or min(video.shape[-2:]) < 8 or not torch.isfinite(video).all().item():
        raise ValueError("Expected finite latents with spatial dimensions >= 8")
    video = _pad_wan_spatial(video)
    _, _, t, h, w = video.shape
    anchor_vae = anchor_vae or os.environ.get("WAN21_VAE")
    if not anchor_vae:
        raise ValueError("The released grafted adapters require anchor_vae or WAN21_VAE")
    device = torch.device(device)
    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
    weights = Path(weights)
    fm = _api(repo)
    src, enc, dst, dec = _plugins(fm, weights)
    wan = _wan(wan_vae, repo, anchor=False)
    # The UniLatent graft stops right after decoder.up_blocks[1]. Drop unused
    # modules only after strict validation against the full Wan2.2 checkpoint.
    wan.encoder = None
    wan.quant_conv = None
    wan.decoder.up_blocks = wan.decoder.up_blocks[:2]
    anchor = _wan(anchor_vae, repo, anchor=True)
    ltx = _ltx(ltx_vae)
    mean, std = (_stats(a, device) for a in (wan.config.latents_mean, wan.config.latents_std))
    lmean, lstd = (_stats(a, device) for a in (ltx.latents_mean, ltx.latents_std))
    for module in (src, enc, dst, dec):
        module.to(device)

    def graft(model):
        return SimpleNamespace(model=model.to(device=device, dtype=dtype), device=device, dtype=dtype)

    anchor_ad = graft(anchor)
    src.attach_anchor_vae(anchor_ad)
    dst.attach_anchor_vae(anchor_ad)
    src.attach_graft_vae(graft(wan))
    dst.attach_graft_vae(graft(ltx))
    raw = video.to(device=device, dtype=torch.float32) * std + mean
    if t % 2 == 0:
        raw = torch.cat((raw, raw[:, :, -1:]), dim=2)
    out = []
    for span, discard in _windows(raw.size(2), max_wan_tokens):
        part = raw[:, :, span].contiguous()
        frames = 4 * (part.size(2) - 1) + 1
        # These two graft branches ignore align_ctx. Their time axis is exact
        # and causal, so 25 frames need no estimated/interpolated T25 profile.
        with torch.autocast(device.type, enabled=dtype != torch.float32, dtype=dtype, cache_enabled=False):
            u = src.encode(enc, part, t_phys=frames, align_ctx=None)
            src.interface._last_f_mid = None
            y = dst.decode(dec, u, t_phys=frames, align_ctx=None)
            dst.endpoint._last_f_mid = None
        if y.shape != (1, 128, 1 + (frames - 1) // 8, h // 2, w // 2):
            raise RuntimeError(f"Unexpected LTX encoder output shape {tuple(y.shape)}")
        out.append(((y[:, :, discard:].float() - lmean) / lstd).contiguous())
    z = torch.cat(out, dim=2)
    if z.shape != (1, 128, 1 + t // 2, h // 2, w // 2) or not torch.isfinite(z).all().item():
        raise RuntimeError("Invalid translated LTX latent")
    return z
