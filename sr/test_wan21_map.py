"""CPU checks, with optional Gloo and resident NPU coverage.

python -B test_wan21_map.py
torchrun --standalone --nproc_per_node=8 test_wan21_map.py
WAN21_REAL=1 torchrun --standalone --nproc_per_node=8 test_wan21_map.py
"""

import os
from types import SimpleNamespace

import torch
import torch.distributed as dist

from wan21_map import map_wan21


class _Mapper:
    def __init__(self, group, rank, ws):
        self.group, self.rank, self.ws = group, rank, ws
        self.device, self.dtype = torch.device("cpu"), torch.float32
        self.mean = torch.arange(48).float().view(1, 48, 1, 1, 1) - 20
        self.std = self.mean.abs() / 16 + 1
        self.enc = object()
        self.src = self
        self.interface = SimpleNamespace(_last_f_mid=None, _cached_state=None)
        self.calls = []
        self.fault = None

    def encode(self, enc, raw, *, t_phys, align_ctx):
        assert enc is self.enc and align_ctx is None and raw.is_contiguous()
        assert self.interface._last_f_mid is self.interface._cached_state is None
        self.interface._last_f_mid = self.interface._cached_state = raw
        self.calls.append((t_phys, *raw.shape[-2:]))
        if self.fault == "encode":
            raise ValueError("injected encode failure")
        # A causal, window-dependent result makes any overlap mistake visible.
        z = raw[:, :16] + raw[:, 32:, :1]
        z[:, 0, :, 0, 0] = -0.0
        if self.fault == "nonfinite":
            z[0, 0, 0, 0, 0] = torch.nan
        return z.repeat_interleave(2, -1).repeat_interleave(2, -2)

    def _clear_request(self):
        assert self.interface._last_f_mid is self.interface._cached_state is None
        if self.fault == "cleanup":
            raise ValueError("injected cleanup failure")


@torch.inference_mode()
def check(group, rank, ws):
    mapper = _Mapper(group, rank, ws)
    rng = torch.Generator().manual_seed(702)
    # Expected causal starts from map_long.windows, including both tie directions.
    for t, h, w, limit, starts in [
        (1, 1, 4, 5, [0]),
        (2, 5, 7, 5, [0]),
        (5, 15, 27, 5, [0]),
        (6, 23, 40, 5, [0, 1]),
        (17, 7, 5, 5, [0, 3, 6, 9, 12]),
        (32, 5, 6, 5, list(range(0, 28, 3))),
        (33, 9, 7, 5, [0, 3, 6, 8, 11, 14, 17, 20, 22, 25, 28]),
        (20, 7, 8, 11, [0, 4, 9]),
        (5, 8, 8, 1, list(range(5))),
    ]:
        x = torch.randn((1, 48, t, w, h), generator=rng).bfloat16().transpose(-1, -2)
        mapper.calls.clear()
        y = map_wan21(mapper, x, max_tokens=limit)
        size = min(limit, t)
        assert mapper.calls == [(4 * size - 3, max(h, 5), max(w, 5))] * len(starts[rank::ws])
        assert y.is_contiguous() and y.dtype == torch.float32 and y.device.type == "cpu"
        assert y.shape == (1, 16, t, 2 * h, 2 * w)
        raw = x.float() * mapper.std + mapper.mean
        owners = [next(start for start in starts if start + size > i) for i in range(t)]
        expected = raw[:, :16] + raw[:, 32:, owners]
        expected[:, 0, :, 0, 0] = -0.0
        assert y[:, 0, :, 0, 0].signbit().all()
        assert torch.equal(y, expected.repeat_interleave(2, -1).repeat_interleave(2, -2))

    x = torch.zeros(1, 48, 5 * ws, 5, 7)
    for fault in ("encode", "nonfinite", "cleanup", "input", "limit", "mismatch"):
        if fault == "mismatch" and ws == 1:
            continue
        mapper.fault = fault if rank == ws - 1 else None
        data = x.long() if mapper.fault == "input" else x
        limit = {"limit": 0, "mismatch": 4}.get(mapper.fault, 5)
        try:
            map_wan21(mapper, data, max_tokens=limit)
        except RuntimeError as e:
            assert ("differ across ranks" if fault == "mismatch" else f"rank {ws - 1}:") in str(e), e
        else:
            raise AssertionError(f"{fault} did not propagate to rank {rank}")
        mapper.fault = None
        assert torch.isfinite(map_wan21(mapper, x)).all()


def check_resident(group):
    import torch_npu  # noqa: F401

    from uni_sp import ResidentMapper

    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    mapper = ResidentMapper(device, group)
    rng = torch.Generator().manual_seed(707)
    for t, h, w in [(1, 4, 5), (2, 7, 5), (5, 9, 8), (32, 7, 9)]:
        x = torch.randn((1, 48, t, h, w), generator=rng)
        y = map_wan21(mapper, x)
        assert y.shape == (1, 16, t, 2 * h, 2 * w) and y.std() > 0
        reference = y.clone()
        dist.broadcast(reference, src=0, group=group)
        assert torch.equal(reference, y)
        if mapper.rank == 0:
            print("PASS resident", tuple(x.shape), "->", tuple(y.shape))


if __name__ == "__main__":
    torch.set_num_threads(1)
    distributed = "RANK" in os.environ
    if distributed:
        dist.init_process_group(backend="gloo")
    try:
        if distributed:
            check(dist.group.WORLD, dist.get_rank(), dist.get_world_size())
        else:
            check(None, 0, 1)
        if os.getenv("WAN21_REAL") == "1":
            if not distributed:
                raise RuntimeError("Use torchrun for WAN21_REAL=1")
            check_resident(dist.group.WORLD)
        if not distributed or dist.get_rank() == 0:
            print("PASS Wan2.1 mapping")
    finally:
        if distributed:
            dist.destroy_process_group()
