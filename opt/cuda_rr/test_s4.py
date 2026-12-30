"""CUDA parity checks for native signed G64 grouped projections."""
import os
import unittest
from unittest.mock import patch

import torch
from magi2_int4.quant import quantize_rows, unpack
from .test_gmm import _bank
from .kernels import grouped_ffn


def reference(x, counts, gate, down):
    def dot(a, bank, index):
        if bank.inv is not None:
            a = a.float() * bank.inv[index]
        q, s = quantize_rows(a)
        z = torch.bmm(unpack(q).float().transpose(0,1),
                      unpack(bank.w[index]).float().transpose(1,2))
        scales = s.float().T[:, :, None] * bank.scale[index].float()[:, None, :]
        return (z*scales).sum(0).to(bank.scale.dtype)

    results = []
    for e, a in enumerate(x.split(counts.tolist())):
        if len(a):
            u, v = dot(a, gate, e).float().chunk(2,-1)
            u = u.clamp(max=7)
            h = (u * torch.sigmoid(u*1.702) * (v.clamp(-7,7)+1)).to(gate.scale.dtype)
            results.append(dot(h,down,e))
    return torch.cat(results)


class TestS4(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability()==(8,0),
                         "SM80 required")
    @torch.no_grad()
    def test_bf16_midpoint(self):
        # Exact /7 lands on a BF16 midpoint, while torch's reciprocal
        # product rounds up. This changes channel 1 across a quantization tie.
        gate = _bank(1,128,64,torch.float16,"cuda",True)
        down = _bank(1,64,64,torch.float16,"cuda")
        gate.w.zero_()
        gate.w[...,0] = 0x10
        gate.inv.zero_()
        gate.inv[0,0] = 0.3768310546875
        gate.inv[0,1] = 0.02691650390625
        gate.scale.fill_(1)
        down.w.fill_(0x11)
        down.scale.fill_(1)
        x = torch.ones((1,64),device="cuda",dtype=torch.bfloat16)
        c = torch.tensor([1],device="cuda")
        ref = reference(x,c,gate,down)
        self.assertEqual(ref.count_nonzero().item(), 0)
        with patch.dict(os.environ, {"MAGI2_RR_ACT_BITS":"4"}):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                actual = grouped_ffn(x,c,gate,down)
            torch.cuda.current_stream().wait_stream(stream)
        torch.testing.assert_close(actual,ref,atol=0,rtol=0)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability()==(8,0),
                         "SM80 required")
    @torch.no_grad()
    def test_g64(self):
        torch.manual_seed(42)
        for i, (dt, it, k, d, rows) in enumerate((
            (torch.float16,torch.bfloat16,512,2048,[0,1,17,0,33,72,0]),
            (torch.float16,torch.float16,64,128,[1,0,33,4457,0]),
            (torch.bfloat16,torch.bfloat16,128,256,[0,257,64,1785]))):
            e = len(rows)
            x = torch.randn(sum(rows),k,device="cuda",dtype=it)
            x[0].zero_()
            x[1,:64].zero_()
            counts = torch.tensor(rows,device="cuda" if i!=2 else "cpu")
            gate = _bank(e,2*d,k,dt,"cuda",i!=1)
            down = _bank(e,k,d,dt,"cuda",i!=1)
            ref = reference(x,counts,gate,down)
            with patch.dict(os.environ,{"MAGI2_RR_ACT_BITS":"4","MAGI2_RR_HIDDEN_MIB":"1"}):
                result = grouped_ffn(x,counts,gate,down)
                os.environ["MAGI2_RR_HIDDEN_MIB"]="0"
                full = grouped_ffn(x,counts,gate,down)
            torch.testing.assert_close(result,full,rtol=0,atol=0)
            err = ((result.float()-ref.float()).norm()/ref.float().norm()).item()
            print("S4 reference",it,dt,x.shape,d,err,flush=True)
            self.assertTrue(torch.isfinite(result).all())
            self.assertLess(err,0.004)


if __name__=="__main__":
    unittest.main()
