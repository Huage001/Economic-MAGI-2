"""Verify native A5 packaging. The optional load test needs CANN, torch and torch_npu."""
import argparse
import ctypes
from pathlib import Path
import subprocess
import sys


LIBEXEC = Path(__file__).resolve().parents[2] / "libexec"
# One representative schema per library, plus both in the combined W8A8 extension.
EXTENSIONS = {
    "magi2_mhc_950dt": ("magi2_ascend.npu_mhc_sinkhorn",),
    "magi2_mhc_mix_post_950dt": ("magi2_w8a8.mhc_mix_post",),
    "magi2_swiglu7_quant_950dt": ("magi2_w8a8.swiglu7_quant",),
    "magi2_w8a8_ops_950dt": ("magi2_w8a8.mhc_mix_post", "magi2_w8a8.swiglu7_quant"),
    "vedafast_magi2_950dt": ("vedafast_magi2.bf16_sparse_lse",),
    "spark_inverse": ("spark_inverse.inverse",),
    "spark_partition_fast": ("spark_partition_fast.partition",),
    "spark_permute": ("spark_permute.permute",),
    "spark_preproc": ("spark_preproc_v4.centroids",),
    "spark_proxy_four": ("spark_proxy_four.directions",),
    "spark_small_split": ("spark_small_split.split",),
    "spark_terminal": ("spark_terminal.partition_write",),
    "spark_joint_v4": ("spark_joint_v4_ext.forward",),
    "veda_spark128": ("veda_spark128_ext.forward",),
}
COMBINED = "magi2_w8a8_ops_950dt"


def check_files():
    paths = [LIBEXEC / f"lib{name}.so" for name in (*EXTENSIONS, "magi2_mxfp4_c", "magi2_rust_mxfp4")]
    paths.append(LIBEXEC / "magi2-mxfp4-bench")
    for path in paths:
        data = path.read_bytes()
        # ELF64, little-endian, EM_AARCH64.
        if data[:6] != b"\x7fELF\x02\x01" or data[18:20] != b"\xb7\x00":
            raise ValueError(f"Expected a Linux ARM64 binary at {path}")
        if "mxfp4" not in path.name and b"__ascend_kernel_ascend950dt_9572_" not in data:
            raise ValueError(f"Missing 950DT kernel image in {path}")
        if path.name in ("libmagi2_rust_mxfp4.so", "magi2-mxfp4-bench") and b"$ORIGIN\0" not in data:
            raise ValueError(f"Missing relocatable $ORIGIN search path in {path}")
    print(f"Found all {len(paths)} ARM64 binaries in {LIBEXEC}", flush=True)


def check_operators(names):
    import torch
    import torch_npu  # noqa: F401 - register PrivateUse1 before loading the extensions

    for name in names:
        torch.ops.load_library(str(LIBEXEC / f"lib{name}.so"))
        for signature in EXTENSIONS[name]:
            namespace, op = signature.split(".")
            getattr(getattr(torch.ops, namespace), op)
        print(f"Loaded {name}", flush=True)


def check_load():
    # Load the Rust engine first to exercise the dynamic linker without Python preloading the bridge.
    lib = ctypes.CDLL(str(LIBEXEC / "libmagi2_rust_mxfp4.so"))
    for name in ("engine_create", "exec_layer", "park_heads", "restore_heads", "engine_destroy"):
        getattr(lib, f"magi2_mxfp4_{name}")
    lib.magi2_mxfp4_head_bytes.restype = ctypes.c_size_t
    if lib.magi2_mxfp4_head_bytes() != 408 * 1024**2 + 1024:
        raise RuntimeError("Unexpected MXFP4 head layout")
    print("Loaded the MXFP4 engine and C++ bridge", flush=True)
    # The combined and two separate libraries register the same schemas.
    subprocess.run([sys.executable, __file__, "--combined-only"], check=True)
    check_operators(name for name in EXTENSIONS if name != COMBINED)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load", action="store_true", help="load all extensions without model weights")
    parser.add_argument("--combined-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.combined_only:
        check_operators([COMBINED])
    else:
        check_files()
        if args.load:
            check_load()
