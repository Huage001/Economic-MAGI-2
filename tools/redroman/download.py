"""Fetch only calibrated MAGI-2 G64 model data, then validate before publication."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path

from magi2_int4.audit import audit
from magi2_int4.convert import INDEX, MANIFEST
from magi2_int4.quant import FORMAT

REPO = "Huage001/MAGI-2-INT4-G64"
REVISION = "ffe6e0c520df0ea4943bb1822e65b016c79a590f"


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
    root = root.expanduser().resolve()
    root.parent.mkdir(parents=True, exist_ok=True)
    lock = root.with_name(root.name + ".download.lock")
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            if not root.is_dir() or not (root / MANIFEST).is_file():
                raise FileExistsError(f"Choose an unused MAGI2_RR_DIR, found {root}")
            verify(root)
            return
        from huggingface_hub import hf_hub_download, snapshot_download

        stage = root.with_name(root.name + ".partial-" + REVISION[:12])
        if stage.is_symlink():
            raise ValueError(f"Refusing a symlink at {stage}")
        workers = int(os.environ.get("RR_DOWNLOAD_WORKERS", "8"))
        if workers < 1:
            raise ValueError("RR_DOWNLOAD_WORKERS must be positive")
        opts = dict(repo_id=REPO, revision=REVISION, local_dir=str(stage))
        check_recipe(Path(hf_hub_download(filename=MANIFEST, **opts)))
        snapshot_download(**opts, max_workers=workers, allow_patterns=[
            "*.safetensors", INDEX, MANIFEST, "SHA256.json", "LICENSE", "NOTICE", "MODIFICATIONS.md", "README.md",
        ])
        verify(stage)
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise FileExistsError(root)
        stage.rename(root)
        print(f"Ready at {root}", flush=True)


if __name__ == "__main__":
    fetch(Path(os.environ["MAGI2_RR_DIR"]))
