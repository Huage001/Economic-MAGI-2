"""Fetch only calibrated MAGI-2 G64 model data, then validate before publication."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from magi2_int4.audit import audit
from magi2_int4.convert import MANIFEST
from magi2_int4.quant import FORMAT

ROOT = Path(__file__).resolve().parents[2]


def check_recipe(manifest: Path):
    desc = json.loads(manifest.read_text())
    if (desc.get("format") != FORMAT or desc.get("rank") != 0
            or desc.get("smooth") is not True or desc.get("smooth_alpha") != 0.5
            or desc.get("mse_fit") is not True or desc.get("input_matrices")
            or len(desc.get("banks", {})) != 72):
        raise ValueError(f"{manifest} is not a calibrated rank-0 G64 checkpoint with MSE fitting")


def verify(root: Path):
    check_recipe(root / MANIFEST)
    report = audit(root, verify_hashes=os.environ.get("RR_VERIFY_HASHES") == "1")
    print(f"Validated {root}: {json.dumps(report)}", flush=True)


def fetch(root: Path):
    """Compatibility API. Use the same pinned, resumable download as the launcher."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from prepare_quant import prepare

    overrides = {
        "MAGI2_RR_DIR": str(root),
        "MAGI2_DOWNLOAD_WORKERS": os.getenv("MAGI2_DOWNLOAD_WORKERS") or os.getenv("RR_DOWNLOAD_WORKERS") or "16",
    }
    previous = {key: os.getenv(key) for key in (*overrides, "HF_HUB_OFFLINE")}
    try:
        os.environ.update(overrides)
        return prepare("int4", source="download")
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


if __name__ == "__main__":
    os.environ.setdefault("MAGI2_DOWNLOAD_WORKERS", os.getenv("RR_DOWNLOAD_WORKERS") or "16")
    os.execv(sys.executable, [sys.executable, "-B", "-u", str(ROOT / "prepare_quant.py"),
                             "--quant", "int4", "--source", "download"])
