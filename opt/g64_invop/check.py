"""CPU test of row scheduling, or on-device bitwise checks and standalone timing."""
import argparse
from pathlib import Path
import sys
import time
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from g64_invop import load, scale_counts, scale_ids


def check_equal(label, y, ref):
    assert y.shape == ref.shape and y.dtype == ref.dtype == torch.float16
    a = y.cpu().view(torch.int16)
    b = ref.cpu().view(torch.int16)
    if not torch.equal(a, b):
        where = (a != b).nonzero()
        i, j = where[0].tolist()
        raise AssertionError(f"{label} {len(where)}/{a.numel()} different fp16 words, "
                             f"first at [{i},{j}] fused={a[i,j].item():d} eager={b[i,j].item():d}")


def schedule_sim(x, inv, routes, counts):
    """Check the kernel's partition math and single-cast reference on a CPU."""
    m, k = x.shape
    y = torch.empty_like(x, dtype=torch.float16)
    visits = [0]*m

    def run(begin, end, e):
        tile = 8192//k
        for i in range(begin, end, tile):
            j = min(end, i+tile)
            y[i:j] = (x[i:j].float()*inv[e]).half()
            for r in range(i,j):
                visits[r] += 1

    groups = (m+7)//8
    grid = min(40, groups)
    info = routes.tolist()
    for bid in range(grid):
        first = groups*bid//grid*8
        last = min(m, groups*(bid+1)//grid*8)
        if counts:
            start = 0
            for e, count in enumerate(info):
                if start >= last:
                    break
                end = start+min(count, last-start)
                if end>first and count:
                    run(max(start, first), end, e)
                start = end
            assert start==last
        else:
            for p in range(first, last, 256):
                end = min(last, p+256)
                assert p%8 == 0 and ((end+7)//8)*8 <= groups*8
                while p<end:
                    j = p+1
                    while j<end and info[j]==info[p]:
                        j+=1
                    run(p, j, info[p])
                    p=j
    assert all(n==1 for n in visits)
    return y


def routing(m, mode):
    if mode == 'single':
        ids = torch.full((m,), 255, dtype=torch.int64)
    elif mode == 'empty':
        ids = torch.randint(0, 8, (m,))*31
    else:
        ids = torch.randint(0, 256, (m,))
    counts = torch.bincount(ids,minlength=256)
    return ids, counts


def run_test(cpu, device):
    checks = 0
    scale_c = lambda a,b,c: schedule_sim(a,b,c,True) if cpu else scale_counts(a,b,c)
    scale_i = lambda a,b,c: schedule_sim(a,b,c,False) if cpu else scale_ids(a,b,c)
    for dt, k in ((torch.bfloat16,512), (torch.float16,2048), (torch.float16,512), (torch.bfloat16,2048)):
        for m, mode in ((0,'single'), (1,'single'), (7,'empty'), (8,'single'), (257,'empty'),
                        (327,'uniform'), (513,'single'), (11031,'empty')):
            if m>1024 and k>512:
                continue
            ids, counts = routing(m,mode)
            x = torch.randn(m,k).to(dt).to(device)
            inv = torch.empty(256,k).uniform_(0.125,1.875).bfloat16().float().to(device)
            for idx in (torch.int64, torch.int32):
                gl = counts.to(idx).to(device)
                by_expert = ids.sort().values.to(device)
                ref = (x.float()*inv.index_select(0,by_expert)).half()
                check_equal(f"counts {m=} {dt} {idx}", scale_c(x,inv,gl),ref)
                if m>1024:
                    # Exercise panel boundaries on the last block, with long runs.
                    shuffled = by_expert
                else:
                    shuffled = ids.to(device)
                ref = (x.float()*inv.index_select(0,shuffled)).half()
                check_equal(f"ids {m=} {dt} {idx}", scale_i(x,inv,shuffled.to(idx)),ref)
                checks += 2
    print(f"PASS {checks} cases ({'CPU schedule simulation' if cpu else 'NPU exact FP16 bits'})", flush=True)


def bench(m,k,dt,loops,device):
    _, counts = routing(m, 'uniform')
    gl = counts.to(device)
    x = torch.randn(m,k,dtype=dt,device=device)
    inv = torch.empty(256,k).uniform_(0.125,1.875).bfloat16().float().to(device)
    ids = torch.repeat_interleave(torch.arange(256,device=device,dtype=torch.long), gl, output_size=m)
    def eager():
        return (x.float()*inv.index_select(0,ids)).half()
    def fused():
        return scale_counts(x,inv,gl)
    def timed(fn):
        for _ in range(3): fn()
        torch.npu.synchronize()
        t = time.perf_counter()
        for _ in range(loops): fn()
        torch.npu.synchronize()
        return 1e3*(time.perf_counter()-t)/loops
    check_equal(f"{m,k}", fused(), eager())
    a = timed(eager)
    b = timed(fused)
    print(f"M={m} K={k} {dt} eager excluding repeat={a:.4f} ms fused={b:.4f} ms ratio={a/b:.2f}x", flush=True)


@torch.inference_mode()
def stress(device):
    """Repeatedly submit fresh large activations without intermediate synchronization."""
    x = torch.randn(65536, 2048, dtype=torch.float16, device=device)
    inv = torch.randn(256, 2048, device=device).bfloat16().float()
    gl = torch.full((256,), 256, dtype=torch.int64, device=device)
    torch.npu.synchronize()
    baseline = torch.npu.memory_allocated()
    torch.npu.reset_peak_memory_stats()
    for _ in range(384):
        out = scale_counts(x.clone(), inv, gl)
    torch.npu.synchronize()
    peak = torch.npu.max_memory_allocated()
    print(f"384 calls, peak {peak / 2**30:.3f} GiB")
    if peak - baseline > 5 * 2**30:
        raise RuntimeError("Unexpected memory retention in repeated inverse scaling")
    ids = torch.arange(256).repeat_interleave(256).to(device)
    check_equal("stress", out, (x.float() * inv.index_select(0, ids)).half())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cpu", action="store_true", help="simulate only the row partitioning")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--rows", type=int, default=16384, help="expanded routed rows; use zero to disable timing")
    p.add_argument("--loops", type=int, default=15)
    p.add_argument("--stress", action="store_true", help="check memory retention across 384 NPU calls")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(2048)
    if not args.cpu:
        import torch_npu
        torch.npu.set_device(args.device)
        load()
    dev = "cpu" if args.cpu else f"npu:{args.device}"
    run_test(args.cpu,dev)
    if args.stress and not args.cpu:
        stress(dev)
    if not args.cpu and args.rows>0:
        bench(args.rows,512,torch.bfloat16,args.loops,dev)
        bench(args.rows,2048,torch.float16,args.loops,dev)


if __name__=="__main__":
    main()
