"""Read-only weight inventory for the offline inference bundle."""
import argparse
import json
import os
from pathlib import Path

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",required=True)
    parser.parse_args()
    home=Path(__file__).resolve().parent
    root=Path(os.getenv("MAGI2_CKPT_ROOT",home/"ckpt"))
    rows=json.loads((home/"manifest.json").read_text())
    missing=[]
    for row in rows:
        file=root/row["folder"]/row["path"]
        if os.getenv("MAGI2_QUANT") == "bf16":
            if row["folder"] == "base" and os.getenv("MAGI2_BF16_DIR"):
                file = Path(os.environ["MAGI2_BF16_DIR"]).expanduser() / row["path"]
            elif row["folder"] == "vae" and os.getenv("WAN22_VAE"):
                file = Path(os.environ["WAN22_VAE"]).expanduser()
        if not file.is_file() or file.stat().st_size!=row["size"]:
            missing.append(str(file))
    if missing:
        raise SystemExit(f"{len(missing)} absent or truncated files. First: {missing[0]}")
    print(f"Verified file sizes for {len(rows)} MAGI-2 files in {root}")
