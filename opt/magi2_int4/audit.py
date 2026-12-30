"""Read-only structural validation of one converted MAGI-2 transformer. No CUDA use."""
import argparse
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors import safe_open
from .convert import MANIFEST, INDEX, AUDIO, confined
from .quant import FORMAT, shapes


def require(cond, message):
    if not cond:
        raise ValueError(message)


def _verify_hashes(root, required, workers):
    """Accept the flat G64 ledger and the older size + digest records."""
    ledger = json.loads(confined(root, "SHA256.json").read_text())
    require(isinstance(ledger, dict), "invalid SHA256.json")
    checks = ledger.get("files", ledger)
    require(isinstance(checks, dict), "invalid SHA256.json files")
    missing = required.difference(checks)
    if missing:
        raise ValueError(f"missing digests for {len(missing)} files, first: {min(missing)}")

    def checksum(item):
        filename, record = item
        path = confined(root, filename)
        if isinstance(record, dict):
            size = record.get("bytes")
            require(type(size) is int and path.stat().st_size == size, filename + " size mismatch")
            record = record.get("sha256")
        require(isinstance(record, str) and len(record) == 64
                and all(c in "0123456789abcdefABCDEF" for c in record), filename + " invalid digest")
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(8 << 20), b""):
                digest.update(block)
        require(digest.hexdigest() == record.lower(), filename + " digest mismatch")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(checksum, checks.items()))
    return len(checks)


def audit(root, verify_hashes=False, workers=4):
    root=Path(root).resolve()
    def read(name):
        return json.loads(confined(root,name).read_text())
    desc=read(MANIFEST)
    require(desc["format"]==FORMAT,"format mismatch")
    dense=read(INDEX)["weight_map"]
    expected={f"block.layers.{l}.mlp.moe_mlp.{name}":(4096,n,k)
              for l in range(2,38) for name,n,k in (("W_gate_up",4096,512),("W_down",512,2048))}
    require(set(desc["banks"])==set(expected),"incomplete or duplicated expert banks")
    require(not set(dense).intersection(expected),"duplicate original expert tensors")
    require(len(dense)==784,"dense tensor count mismatch")
    require(confined(root,AUDIO).is_file(),"missing latent statistics")
    dtypes={torch.uint8:"U8",torch.bfloat16:"BF16"}
    def check_bank(item):
        name,(e,n,k)=item
        info=desc["banks"][name]
        require(info["shape"]==[e,n,k],name+" shape mismatch")
        cursor=0
        names=[]
        for a,b,filename in info["parts"]:
            require(cursor==a and a<b<=e,filename+" invalid expert interval")
            schema=shapes(b-a,n,k,desc["rank"],desc["smooth"])
            with safe_open(str(confined(root,filename)),framework="pt") as f:
                require(set(f.keys())==set(schema),filename+" key mismatch")
                for key,(shape,dtype) in schema.items():
                    t=f.get_slice(key)
                    require(list(shape)==list(t.get_shape()) and t.get_dtype()==dtypes[dtype],
                            filename+" invalid "+key)
            names.append(filename)
            cursor=b
        require(cursor==e,name+" missing experts")
        return names
    files=defaultdict(set)
    for k,p in dense.items():
        files[p].add(k)
    def check_dense(item):
        filename,keys=item
        with safe_open(str(confined(root,filename)),framework="pt") as f:
            require(set(f.keys())==keys,filename+" dense index mismatch")
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(check_dense,files.items()))
        packed=[n for group in pool.map(check_bank,expected.items()) for n in group]
    require(len(packed)==len(set(packed)) and not set(packed).intersection(files),"shard name reuse")
    total=sum(confined(root,f).stat().st_size for f in set(files)|set(packed))
    transforms=[]
    for key,head_map in desc.get("input_matrices",{}).items():
        require(key in expected and key.endswith(".W_gate_up"),"unknown input transform")
        for h,name in head_map.items():
            require(0<=int(h)<16,"head index out of range")
            with safe_open(str(confined(root,name)),framework="pt") as f:
                t=f.get_tensor("transform")
                require(tuple(t.shape)==(512,512) and t.dtype==torch.bfloat16 and torch.isfinite(t).all().item(),
                        "input transform failed validation")
            transforms.append(name)
    total+=sum(confined(root,n).stat().st_size for n in transforms)
    verified=0
    if verify_hashes:
        required = set(packed) | set(files) | set(transforms) | {AUDIO, MANIFEST, INDEX}
        verified = _verify_hashes(root, required, workers)
    return dict(format=FORMAT,layers=36,experts=36*4096,matrices=len(expected),expert_shards=len(packed),
                dense_tensors=len(dense),transforms=len(transforms),weights_bytes=total,verified_digests=verified)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--hashes",action="store_true")
    p.add_argument("--workers",type=int,choices=range(1,17),default=4)
    args=p.parse_args()
    print(json.dumps(audit(args.root,args.hashes,args.workers),indent=2))
