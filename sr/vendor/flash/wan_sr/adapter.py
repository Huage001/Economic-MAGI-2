"""256 frozen channels + 16 raw Wan channels -> the additive input to TCDecoder's first ReLU."""
import hashlib
import importlib.util
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
TC_WEIGHTS = HERE.parent / 'weights' / 'TCDecoder.ckpt'
TC_SOURCE = HERE / 'TCDecoder.py'
TC_SHA = 'e224bdcf2f52745cbf4d393ff5374c2ba09e90285d5d19062d2bf63b915b6161'
SOURCE_SHA = '33f060b36a7650455745cdd73285c6e946d3bae23de32c1dfab3098a38acfd32'
PROJECTOR_SHA = '705df29629b13b5d63514a200abcb99ee1c487e3889ff2748107c7e6297851cc'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_module(path, expected):
    path = Path(path)
    if sha(path) != expected:
        raise ValueError(f'Unexpected implementation at {path}')
    spec = importlib.util.spec_from_file_location('_frozen_' + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_projector(source, weights):
    cls = load_module(source, PROJECTOR_SHA).LatentProjector
    if Path(weights).suffix == '.safetensors':
        with safe_open(weights, framework='pt') as f:
            config = json.loads(f.metadata()['config'])
        state = load_file(weights)
    else:
        payload = torch.load(weights, weights_only=True, map_location='cpu')
        state, config = payload['model'], payload['config']
    if (config['model'] != dict(hidden=256, blocks=6, out_dim=1536)
            or config['convention'] != 'raw' or config.get('smoke', False)):
        raise ValueError('Expected a trained 256-channel raw Wan Projector')
    net = cls(**config['model'])
    net.load_state_dict(state, strict=True)
    return net.eval().requires_grad_(False), config


@torch.no_grad()
def frozen_inputs(projector, z, *, with_dit=False):
    """Return [B,T,272,H,W] for the decoder, optionally the aligned DiT conditions.

    Use only real Wan steps for the decoder. Compute the extra step for DiT
    in the same causal pass when both outputs are requested at inference.
    """
    if z.ndim != 5 or z.size(1) != 16 or not z.is_floating_point() or min(z.shape) < 1:
        raise ValueError('Expected raw [B,16,T,H,W] Wan latents')
    if projector.training or any(p.requires_grad for p in projector.parameters()):
        raise RuntimeError('Projector must stay in frozen eval mode')
    b, _, t, h, w = z.shape
    x = torch.cat((z, z[:, :, -1:]), 2) if with_dit else z
    x = projector.stem(x.transpose(1, 2).reshape(-1, 16, h, w))
    for spatial, temporal in zip(projector.stages, projector.temporal):
        x, _ = temporal(spatial(x), b, None, keep_cache=False)
    hidden = projector.stages[-1](x).reshape(b, -1, 256, h, w)
    combined = torch.cat((hidden[:, :t], z.transpose(1, 2).to(hidden.dtype)), dim=2)
    dit = None
    if with_dit:
        dit = projector.head(hidden[:, 1:].permute(0, 1, 3, 4, 2).contiguous())
    return combined, dit


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.SiLU(), nn.Conv2d(width, width, 3, padding=1),
                                 nn.SiLU(), nn.Conv2d(width, width, 3, padding=1))

    def forward(self, x):
        return x + self.net(x)


class DecoderHead(nn.Module):
    """The only trainable module. Time context comes from the frozen causal backbone."""
    def __init__(self, width=128, blocks=2):
        super().__init__()
        if width < 1 or blocks < 0:
            raise ValueError('Invalid Decoder Head size')
        self.net = nn.Sequential(
            nn.Conv2d(272, width, 3, padding=1),
            *(Residual(width) for _ in range(blocks)),
            nn.SiLU(), nn.Conv2d(width, 4*width, 3, padding=1),
            nn.PixelShuffle(2), nn.SiLU(), nn.Conv2d(width, 512, 3, padding=1))

    def forward(self, x):
        b, t, c, h, w = x.shape
        if c != 272:
            raise ValueError('Expected the 256+16 channel concatenation')
        return self.net(x.flatten(0, 1)).reshape(b, t, 512, 2*h, 2*w)


def clamp(x):
    return torch.tanh(x / 3) * 3


def tc_state(path):
    if sha(path) != TC_SHA:
        raise ValueError('Expected the FlashVSR v1.1 TCDecoder checkpoint')
    state = torch.load(path, weights_only=True, map_location='cpu')
    if tuple(state['decoder.1.weight'].shape) != (512, 784, 3, 3):
        raise ValueError('Unexpected TCDecoder first convolution')
    return state


def fuse_hr(feature, hr, kernel, bias):
    """Apply HR-only frozen convolution, add the bias once, then the decoder feature."""
    b, t, c, h, w = feature.shape
    if c != 512 or tuple(hr.shape) != (b, 16, t, h, w):
        raise ValueError(f'HR latent and decoder condition disagree: {hr.shape}, {feature.shape}')
    x = hr.transpose(1, 2).flatten(0, 1).to(kernel.dtype)
    y = F.conv2d(clamp(x), kernel, bias, padding=1).reshape_as(feature)
    return y + feature.to(y.dtype)


class LatentTCDecoder(nn.Module):
    """Inference on a complete clip. Neither a pixel condition nor a color reference is used."""
    def __init__(self, source=TC_SOURCE, weights=TC_WEIGHTS):
        super().__init__()
        module = load_module(source, SOURCE_SHA)
        tc = module.build_tcdecoder(new_channels=[512, 256, 128, 128], device='cpu',
                                    dtype=torch.float32, new_latent_channels=784)
        tc.load_state_dict(tc_state(weights), strict=True)
        tc.eval().requires_grad_(False)
        first = tc.decoder[1]
        self.register_buffer('hr_kernel', first.weight[:, 768:].clone().contiguous())
        self.register_buffer('bias', first.bias.detach().clone())
        self.tail = tc.decoder[2:]  # starts at the first ReLU
        self.trim = tc.frames_to_trim
        self.apply_tail = module.apply_model_with_memblocks
        self.eval()

    @torch.no_grad()
    def forward(self, feature, hr):
        x = fuse_hr(feature, hr, self.hr_kernel, self.bias)
        # Keep references local to this video. Trim the leading three frames only once.
        y, _ = self.apply_tail(self.tail, x, parallel=False, show_progress_bar=False,
                               mem=[None]*len(self.tail))
        return y[:, self.trim:].transpose(1, 2).clamp(0, 1)


def load_head(path, projector_path):
    """Reject a different frozen backbone even if the channel dimensions match."""
    with safe_open(path, framework='pt') as f:
        cfg = json.loads(f.metadata()['config'])
        metrics = json.loads(f.metadata()['metrics'])
    if cfg['head_stage'] != 2 or metrics['step'] != 1950 or cfg['projector_code_sha256'] != PROJECTOR_SHA:
        raise ValueError('Expected RGB Stage 2 Head step 1950 with the matching projector')
    if cfg['projector_sha256'] != sha(projector_path) or cfg['tc_sha256'] != TC_SHA:
        raise ValueError('This head was trained with different frozen weights')
    head = DecoderHead(**cfg['head'])
    head.load_state_dict(load_file(path), strict=True)
    return head.eval().requires_grad_(False)
