"""Standalone Mapper → raw Wan latent → FlashVSR v1.1 ×2 → RGB."""
from pathlib import Path

import torch
from safetensors.torch import load_file

from .adapter import LatentTCDecoder, frozen_inputs, load_head, load_projector
from .inputs import prepare
from .utils import init_weights_on_device
from .wan_video_dit import WanModel, sinusoidal_embedding_1d

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE.parent / "weights"
DIT_FILE = "diffusion_pytorch_model_streaming_dmd.safetensors"


def resolve_device(device):
    if str(device).startswith("npu"):
        import torch_npu  # noqa: F401
    dev = torch.device(device)
    if dev.type not in ("cpu", "cuda", "npu"):
        raise ValueError("device must be npu:N, cuda:N or cpu")
    if dev.type != "cpu":
        backend = getattr(torch, dev.type)
        if dev.index is None:
            dev = torch.device(dev.type, backend.current_device())
        backend.set_device(dev)
        if dev.type == 'npu':
            backend.set_compile_mode(jit_compile=False)
    return dev


def load_dit(path, device, dtype):
    state = load_file(path, device="cpu")
    params, cfg = WanModel.state_dict_converter().from_civitai(state)
    if cfg.get("num_layers") != 30 or cfg.get("dim") != 1536:
        raise ValueError("Expected FlashVSR v1.1 30-block DiT")
    # Parameters are created on meta. RoPE tables are real CPU tensors.
    with init_weights_on_device():
        net = WanModel(**cfg)
    net.load_state_dict(params, strict=True, assign=True)
    net.eval().requires_grad_(False)
    return net.to(dtype=dtype).to(device)


class WanFlashVSR:
    """Load once. Each call starts fresh self-attention and decoder caches."""

    @torch.no_grad()
    def __init__(self, device="npu:0", weights=WEIGHTS):
        self.device = resolve_device(device)
        self.dtype = torch.float32 if self.device.type == "cpu" else torch.bfloat16
        root = Path(weights)
        project = root / "projector_21000.pt"
        head = root / "decoder_head_1950.safetensors"
        context = root / "posi_prompt.pth"
        tc = root / "TCDecoder.ckpt"
        missing = [str(p) for p in (project, head, context, tc, root / DIT_FILE) if not p.is_file()]
        if missing:
            raise FileNotFoundError("Missing model files: " + ", ".join(missing))
        with torch.random.fork_rng(devices=[]):
            self.projector = load_projector(HERE/"projector.py", project)[0].to(self.device)
            self.head = load_head(head, project).to(self.device)
            self.decoder = LatentTCDecoder(weights=tc).to(device=self.device, dtype=self.dtype)
            self.dit = load_dit(root / DIT_FILE, self.device, self.dtype)
        ctx = torch.load(context, map_location="cpu", weights_only=True)
        self.dit.reinit_cross_kv(ctx.to(device=self.device, dtype=self.dtype))
        step = torch.tensor([1000.], device=self.device, dtype=self.dtype)
        self.t = self.dit.time_embedding(sinusoidal_embedding_1d(self.dit.freq_dim, step))
        self.t_mod = self.dit.time_projection(self.t).unflatten(1, (6, self.dit.dim))

    def _denoise(self, cond, seed):
        _, steps, height, width, _ = cond.shape
        shape = (1, 16, steps, 2*height, 2*width)
        noise = torch.randn(shape, generator=torch.Generator(self.device).manual_seed(seed),
                            device=self.device, dtype=self.dtype)
        # FlashVSR v1.1 model_fn_wan_video, single step, no text encoder or VAE.
        ratio = 2.0 * 768 * 1280 / (height*16 * width*16)
        topk = int((2 * height * width // 128)**2 * ratio) - 1
        keys, values = [None] * len(self.dit.blocks), [None] * len(self.dit.blocks)
        output = []
        offset = 0
        for size in [6] + [2] * ((steps-6)//2):
            chunk = noise[:, :, offset:offset+size]
            x, grid = self.dit.patchify(chunk)
            if tuple(grid) != (size, height, width):
                raise RuntimeError("Unexpected DiT token grid")
            x = x + cond[:, offset:offset+size].flatten(1, 3)
            ft, fh, fw = self.dit.freqs
            freqs = torch.cat([
                ft[offset:offset+size].view(size, 1, 1, -1).expand(size, height, width, -1),
                fh[:height].view(1, height, 1, -1).expand(size, height, width, -1),
                fw[:width].view(1, 1, width, -1).expand(size, height, width, -1)
            ], dim=-1).reshape(size*height*width, 1, -1).to(self.device)
            for i, block in enumerate(self.dit.blocks):
                x, keys[i], values[i] = block(
                    x, None, self.t_mod, freqs, size, height, width, size//2, topk,
                    block_id=i, kv_len=3, is_full_block=False, is_stream=True,
                    pre_cache_k=keys[i], pre_cache_v=values[i], local_range=11)
            pred = self.dit.unpatchify(self.dit.head(x, self.t), grid)
            output.append(chunk - pred)
            offset += size
        return torch.cat(output, dim=2)

    @torch.no_grad()
    def __call__(self, z, *, convention, layout="bcthw", frames=None, seed=0):
        """Take a single floating point Wan clip, return [1,3,F,16H,16W] RGB in [0,1]."""
        with torch.autocast(self.device.type, enabled=False):
            z, clip = prepare(z, convention=convention, layout=layout, frames=frames)
            z = clip.pad(z.to(self.device))
            with torch.autocast(self.device.type, dtype=torch.bfloat16,
                                enabled=self.dtype == torch.bfloat16):
                hidden, cond = frozen_inputs(self.projector, z, with_dit=True)
                feature = self.head(hidden[:, :clip.steps]).to(self.dtype)
            del hidden, z
            hr = self._denoise(cond.to(self.dtype), seed)[:, :, :clip.steps].contiguous()
            del cond
            return clip.crop(self.decoder(feature, hr))
