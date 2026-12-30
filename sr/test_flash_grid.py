"""CPU-only FlashVSR tests with tiny random weights, no checkpoints or NPU needed."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torch import nn

import flash_grid as grid


def tiny_net():
    from vendor.flash.wan_sr.pipeline import WanFlashVSR
    from vendor.flash.wan_sr.wan_video_dit import WanModel
    from vendor.flash.wan_sr.projector import LatentProjector
    from vendor.flash.wan_sr.adapter import DecoderHead, LatentTCDecoder
    from vendor.flash.wan_sr.TCDecoder import MemBlock, TGrow, apply_model_with_memblocks

    net = WanFlashVSR.__new__(WanFlashVSR)
    net.device, net.dtype = torch.device("cpu"), torch.float32
    net.projector = LatentProjector(hidden=256, blocks=0, out_dim=24).eval().requires_grad_(False)
    net.head = DecoderHead(width=4, blocks=1).eval().requires_grad_(False)
    net.dit = WanModel(24,16,48,16,24,16,1e-6,(1,2,2),1,1).eval().requires_grad_(False)
    net.dit.reinit_cross_kv(torch.randn(1, 4, 24))
    net.t = torch.randn(1,24)
    net.t_mod = torch.randn(1,6,24)
    dec = net.decoder = LatentTCDecoder.__new__(LatentTCDecoder)
    nn.Module.__init__(dec)
    dec.hr_kernel = torch.randn(512,16,3,3) * 0.01
    dec.bias = torch.randn(512) * 0.03
    dec.tail = nn.Sequential(nn.ReLU(inplace=True), nn.Conv2d(512,8,1), MemBlock(8,8),
                             TGrow(8,2), MemBlock(8,8), TGrow(8,2),
                             nn.Conv2d(8,3,1), nn.Sigmoid(), nn.Upsample(scale_factor=8))
    dec.apply_tail = apply_model_with_memblocks
    dec.trim = 3
    dec.eval().requires_grad_(False)
    return net


class GridTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)

    def test_plan(self):
        for h,w in [(1,1), (6,95), (32,56), (64,112), (90,160), (180,320), (321,31)]:
            for limit in (64, 768, 3072, 4096):
                tiles = grid.plan(h,w,max_area=limit)
                H,W = grid._grid(tiles)
                self.assertEqual((H,W), ((h+7)//8*8, (w+7)//8*8))
                self.assertEqual(len({t.shape for t in tiles}), 1)
                if limit >= 1024:
                    self.assertTrue(all(a >= 16 or b <= 8 for a,b in zip(tiles[0].shape,(h,w))))
                visits = np.zeros((H,W), np.int32)
                for tile in tiles:
                    self.assertTrue(all(i%8 == 0 for i in vars(tile).values()))
                    self.assertLessEqual(math.prod(tile.shape),limit)
                    visits[tile.top:tile.bottom,tile.left:tile.right] += 1
                self.assertGreaterEqual(visits.min(),1)
        self.assertEqual(len(grid.plan(64,112)),8)

    def test_x2_x4_tile_assignment(self):
        for ws in (1, 2, 4, 8):
            for h, w in ((32, 56), (64, 112), (90, 160)):
                for stage in (1, 2):
                    with self.subTest(workers=ws, height=h, width=w, stage=stage):
                        tiles = grid.plan(h * stage, w * stage, max_area=3072, workers=ws)
                        indices = [i for rank in range(ws) for i in range(rank, len(tiles), ws)]
                        self.assertEqual(sorted(indices), list(range(len(tiles))))
                        visits = np.zeros((h * stage, w * stage), dtype=np.int32)
                        for i in indices:
                            tile = tiles[i]
                            visits[tile.top:tile.bottom, tile.left:tile.right] += 1
                        self.assertGreaterEqual(visits.min(), 1)

    def test_shared_field_and_crops(self):
        pairs = grid.plan(31,52)
        H,W = grid._grid(pairs)
        self.assertGreater(len(pairs),1)
        reference = torch.randn((1,16,10,2*H,2*W), generator=torch.Generator().manual_seed(9))
        for t in pairs:
            parts = list(grid._noise_chunks("cpu", torch.float32, (H,W), t, 10, 9))
            self.assertEqual([p.shape[2] for p in parts],[6,2,2])
            expected = reference[...,2*t.top:2*t.bottom,2*t.left:2*t.right]
            self.assertTrue(torch.equal(torch.cat(parts,2), expected))

    def test_overlap_round_trip(self):
        h,w,steps = 43,73,2
        tiles = grid.plan(h,w,max_area=1024)
        H,W = grid._grid(tiles)
        y,x = (H-h)//2,(W-w)//2
        hr = torch.randn(1,16,steps,2*H,2*W)
        rgb = np.random.default_rng(3).integers(256,size=(5,16*H,16*W,3),dtype=np.uint8)
        with TemporaryDirectory() as d:
            for i,t in enumerate(tiles):
                np.save(grid._path(d,i,True),hr[...,2*t.top:2*t.bottom,2*t.left:2*t.right].numpy())
                np.save(grid._path(d,i,False),rgb[:,16*t.top:16*t.bottom,16*t.left:16*t.right])
            torch.testing.assert_close(grid.stitch_latent(tiles,d,h,w,steps),hr[...,2*y:2*(y+h),2*x:2*(x+w)])
            for i,frame in enumerate(grid.iter_rgb(tiles,d,h,w,steps)):
                np.testing.assert_array_equal(frame,rgb[i,16*y:16*(y+h),16*x:16*(x+w)])

    @torch.inference_mode()
    def test_streaming_matches_reference(self):
        from vendor.flash.wan_sr.pipeline import prepare, frozen_inputs

        net = tiny_net()
        for steps in (1, 6, 9, 12):
            with self.subTest(steps=steps), TemporaryDirectory() as d:
                video = torch.randn(1,16,steps,5,7)
                tiles = grid.plan(5,7)
                z, clip = prepare(video,convention="wan")
                hidden,cond = frozen_inputs(net.projector, clip.pad(z), with_dit=True)
                feature = net.head(hidden[:, :steps])
                hr = net._denoise(cond, 8)[:, :, :steps].contiguous()
                expected = clip.crop(net.decoder(feature, hr))
                grid.compute_tile(net,video,tiles,0,Path(d),latent_only=True,seed=8)
                self.assertFalse(grid._path(d,0,False).exists())
                got = grid.stitch_latent(tiles,d,5,7,steps)
                torch.testing.assert_close(got,hr[...,2:12,:14],atol=1e-5,rtol=1e-5)
                grid.compute_tile(net,video,tiles,0,Path(d),seed=8)
                actual = np.stack(list(grid.iter_rgb(tiles,d,5,7,steps)))
                expected = expected[0].permute(1,2,3,0).mul(255).round().byte().numpy()
                np.testing.assert_allclose(actual,expected,atol=1)
                self.assertFalse(list(Path(d).glob("*.partial")))

    @torch.inference_mode()
    def test_long_clips(self):
        net = tiny_net()
        tiles = grid.plan(8,8)
        for steps in (63,126):
            with TemporaryDirectory() as d:
                video = torch.randn(1,16,steps,8,8)
                grid.compute_tile(net,video,tiles,0,d,latent_only=True)
                mid = grid.stitch_latent(tiles,d,8,8,steps)
                self.assertEqual(tuple(mid.shape),(1,16,steps,16,16))
                grid.compute_tile(net,video,tiles,0,d)
                self.assertEqual(sum(1 for _ in grid.iter_rgb(tiles,d,8,8,steps)),4*steps-3)

    @torch.inference_mode()
    def test_cascade(self):
        net = tiny_net()
        z = torch.randn(1,16,3,4,4)
        with TemporaryDirectory() as d:
            first = grid.plan(4,4)
            grid.compute_tile(net,z,first,0,d,latent_only=True)
            mid = grid.stitch_latent(first,d,4,4,3)
            self.assertEqual(mid.shape,(1,16,3,8,8))
            second = grid.plan(8,8)
            grid.compute_tile(net,mid,second,0,d)
            frames = list(grid.iter_rgb(second,d,8,8,3))
            self.assertEqual(len(frames),9)
            self.assertEqual(frames[0].shape,(128,128,3))


if __name__ == "__main__":
    unittest.main(verbosity=2)
