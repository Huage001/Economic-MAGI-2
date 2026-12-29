"""Run a single real UniLatent translation without a MAGI backbone or an LTX DiT.

UNI_TEST_SIZE is 'tiny', '448x256', or '896x512'. Expose a single device
with ASCEND_RT_VISIBLE_DEVICES and set UNI_TEST_DEVICE=npu:0 for an NPU test.
"""
import os
import torch

from models import uni_args
import uni_route


def main():
    size = os.getenv("UNI_TEST_SIZE", "tiny")
    tiny = size == "tiny"
    t, h, w, limit, free = {
        "tiny": (int(os.getenv("UNI_TEST_T", "3")), 8, 8, 0.05, 8),
        "448x256": (7, 16, 28, 0.10, 18),
        "896x512": (7, 32, 56, 0.155, 24),
    }[size]
    torch.set_num_threads(6 if tiny else 4)
    torch.manual_seed(81 if tiny else 73)
    device = os.getenv("UNI_TEST_DEVICE", "cpu")
    if device.startswith("npu"):
        import torch_npu  # noqa: F401

        if not os.getenv("ASCEND_RT_VISIBLE_DEVICES", "").isdigit() or torch.npu.device_count() != 1:
            raise RuntimeError("Expose only one NPU for the smoke test")
        torch.npu.set_device(0)
        torch.npu.set_per_process_memory_fraction(limit, 0)
        if torch.npu.mem_get_info(0)[0] < free * 2**30:
            raise RuntimeError("Insufficient free memory for test")

    x = torch.randn(1, 48, t, h, w)
    z = uni_route.convert(x, **uni_args(), device=device).cpu()
    assert z.shape == (1, 128, 1 + t // 2, h // 2, w // 2) and z.isfinite().all() and z.std() > 0
    print("PASS real UniLatent", size, device, list(x.shape), list(z.shape), z.std().item())
    if device.startswith("npu"):
        print("peak MiB", torch.npu.max_memory_allocated() / 2**20)


if __name__ == "__main__":
    main()
