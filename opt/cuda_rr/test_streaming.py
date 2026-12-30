"""Test whole-head storage and stream lifetimes without requiring production weights."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from tempfile import TemporaryDirectory
import os
import unittest
from unittest.mock import patch
import torch
from torch import nn
from . import loader, streaming as st
from .test_int4 import _checkpoint, _module


class Storage(unittest.TestCase):
    def test_reference_and_slab_paths(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for smooth in (False,True):
                desc,_ = _checkpoint(root,smooth)
                for dtype in (torch.float16,torch.bfloat16):
                    m = _module(root,desc,dtype)
                    x = torch.randn(6,2,64).bfloat16()
                    probs = torch.randn(2,6,2).softmax(-1)
                    ids = torch.randint(0,3,(2,6,2))
                    m.chunk = 2
                    before = m._experts(x,probs,ids)
                    m.rr_heads = nn.ModuleList(st.read_head(root,desc,"moe",m,h,dtype) for h in (1,2))
                    after = m._experts(x,probs,ids)
                    self.assertTrue(torch.equal(before,after))
                    for head in m.rr_heads:
                        self.assertEqual(len(list(head.buffers())),1)
                        g,d,t = head.unpack_views(head.slab)
                        for field in (*g,*d,t):
                            if field is not None:
                                self.assertEqual(field.untyped_storage().data_ptr(),head.slab.data_ptr())

    def test_calibrated_both_projections(self):
        from safetensors.torch import load_file, save_file
        with TemporaryDirectory() as temp:
            root = Path(temp)
            desc, original = _checkpoint(root, True)
            desc.pop("input_matrices")
            desc.update(smooth_alpha=0.5, mse_fit=True)
            m = _module(root, desc)
            head = st.read_head(root, desc, "moe", m, 1, torch.float16)
            gate, down, transform = head.unpack_views(head.slab)
            self.assertIsNone(transform)
            for key, bank in (("W_gate_up", gate), ("W_down", down)):
                self.assertTrue(torch.equal(bank.inv, original[key]["inv"][3:6].float()))
                path = root / f"{key}.4.safetensors"
                tensors = {k: v.clone() for k, v in load_file(str(path)).items()}
                valid = tensors["inv"].clone()
                tensors["inv"][0, 0] = float("nan")
                save_file(tensors, str(path))
                with self.assertRaisesRegex(ValueError, "inverse smoothing"):
                    st.read_head(root, desc, "moe", m, 1, torch.float16)
                save_file(dict(tensors, inv=valid), str(path))

    def test_budget(self):
        m=NS(num_experts=256,d_head=512,d_expert=2048)
        size=st.Layout.for_head(m,torch.float16,False,False).nbytes
        self.assertEqual(size,408<<20)
        for n in (72,144,288,576):
            self.assertEqual(len(st.placement(n,size,n*size,2)),n)
            self.assertEqual(len(st.placement(n,size,32*size,2)),30)
            self.assertEqual(len(st.placement(n,size,2*size,2)),0)
        with self.assertRaises(RuntimeError):
            st.placement(72,size,size,2)
        self.assertEqual(list(st.bounded_map(lambda i:i*i,list(range(7)),2)),[i*i for i in range(7)])

    def test_stream_events_and_abort(self):
        log=[]
        class Event:
            def record(self,stream):
                log.append(("record",stream.name,id(self)))
        class Stream:
            def __init__(self,name):self.name=name
            def wait_event(self,event):
                log.append(("wait",self.name,id(event)))
        copy=Stream("copy")
        compute=Stream("compute")
        class Head:
            def __init__(self,i):
                self.layout=NS(nbytes=4)
                self.slab=torch.full((4,),i,dtype=torch.uint8)
            def unpack_views(self,buf):return buf
        heads=[Head(i) for i in range(5)]
        fake=NS(Stream=lambda **kw:copy,stream=lambda *_:nullcontext(),Event=Event,
                current_stream=lambda *_:compute,synchronize=lambda *_:log.append(("sync",)))
        orig=torch.empty
        def empty(*a,**kw):
            kw["device"]="cpu"
            return orig(*a,**kw)
        with patch.object(st.torch,"cuda",fake),patch.object(torch,"empty",empty):
            pool=st.CudaHeadPool(heads,torch.device("meta"),2)
            for _ in range(2):
                pool.begin()
                for i,head in enumerate(heads):
                    self.assertEqual(pool.take(head).tolist(),[i]*4)
                    pool.release(head)
                pool.end()
            self.assertEqual(pool.copies,10)
            self.assertEqual(sum(t[:2]==("wait","compute") for t in log),10)
            self.assertEqual(sum(t[:2]==("wait","copy") for t in log),8)
            self.assertNotIn(("sync",),log)
            pool.begin()
            pool.take(heads[0])
            pool.end(aborted=True)
            self.assertFalse(pool.pending or pool.slots or pool.active)
            self.assertEqual(log[-1],("sync",))

    @unittest.skipUnless(torch.cuda.is_available(),"requires CUDA")
    def test_real_nondefault_stream_reuse(self):
        device=torch.device("cuda",0)
        heads=[st.SlabHead(st.Layout((("W_gate_up","q",(32,),torch.uint8,torch.uint8,0,32),
                                      ("W_gate_up","scale",(8,),torch.float16,torch.float16,32,16),
                                      ("W_down","q",(32,),torch.uint8,torch.uint8,48,32),
                                      ("W_down","scale",(8,),torch.float16,torch.float16,80,16)),96),
                           torch.full((96,),i,dtype=torch.uint8,pin_memory=True),torch.float16)
               for i in range(6)]
        heads[2].to(device)
        torch.cuda.synchronize(device)
        pool=st.CudaHeadPool(heads,device,2)
        rows=[]
        with torch.cuda.stream(torch.cuda.Stream(device=device)):
            for _ in range(3):
                pool.begin()
                for h in heads:
                    rows.append(pool.take(h)[0].w.clone())
                    pool.release(h)
                pool.end()
            pool.release_workspace()
        self.assertEqual([int(t.cpu()[0]) for t in rows], list(range(6))*3)
        self.assertEqual(pool.copies,15)
