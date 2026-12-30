"""CPU checks for the Wan2.2 causal trunk and FlashVSR pipeline. No weights needed."""
import unittest

import torch

from wan21_pipeline import _up, grids, schedule, stages


class PipelineTests(unittest.TestCase):
    def test_mapper_stages(self):
        for world, cuts in (
            (1, (0, 9)), (2, (0, 5, 9)), (4, (0, 1, 5, 7, 9)),
            (8, (0, 1, 3, 4, 5, 6, 7, 8, 9)),
        ):
            with self.subTest(world=world):
                self.assertEqual(list(stages(world)), list(zip(cuts, cuts[1:])))

    @torch.inference_mode()
    def test_causal_residuals(self):
        try:
            from diffusers.models.autoencoders.autoencoder_kl_wan import WanResidualUpBlock
        except ImportError as exc:
            self.skipTest(str(exc))

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(31)
            block = WanResidualUpBlock(8, 8, 2, temperal_upsample=True, up_flag=True).eval()
            inputs = [torch.randn(1, 8, t, 4, 6) for t in (1, 2, 2)]
            cache = [None] * 16
            expected = [block(x, feat_cache=cache, feat_idx=[0], first_chunk=i == 0)
                        for i, x in enumerate(inputs)]
            for world in (1, 2, 4, 8):
                for offset in (1, 5):
                    # Each up block has three residual ops followed by a resample and shortcut.
                    spans = [(max(0, a - offset), min(4, b - offset)) for a, b in stages(world)
                             if a < offset + 4 and b > offset]
                    caches = [[None] * 16 for _ in spans]
                    for i, h in enumerate(inputs):
                        with self.subTest(world=world, offset=offset, step=i):
                            for (lo, hi), state in zip(spans, caches):
                                h = _up(block, h, lo, hi, state, [0], i == 0).contiguous().clone()
                            torch.testing.assert_close(h, expected[i], rtol=0, atol=0)

    def test_flash_schedule(self):
        for world in (1, 2, 4, 8):
            for steps in (6, 8, 14, 34, 64, 126):
                with self.subTest(world=world, steps=steps):
                    spans, cuts = schedule(steps, world, 30)
                    self.assertEqual(list(spans), [(0, 6)] + [(i, 2) for i in range(6, steps, 2)])
                    self.assertEqual(len(cuts), world + 1)
                    widths = [b - a for a, b in zip(cuts, cuts[1:])]
                    self.assertEqual((cuts[0], cuts[-1]), (0, 30))
                    self.assertGreater(min(widths), 0)
                    self.assertLessEqual(max(widths) - min(widths), 1)

    def test_invalid_shapes(self):
        with self.assertRaises(ValueError):
            stages(3)
        with self.assertRaises(ValueError):
            schedule(7, 4, 30)
        with self.assertRaises(ValueError):
            grids((1, 16, 7, 256, 256), 4)
        with self.assertRaises(ValueError):
            grids((1, 16, 7, 32, 40), 3)

    def test_cascade_grids(self):
        # The second pass doubles the cropped latent, not the padded first-pass grid.
        for shape, first, second in (
            ((1, 16, 7, 10, 14), (8, 16, 16), (8, 24, 32)),
            ((1, 16, 1, 23, 40), (6, 24, 40), (6, 48, 80)),
            ((1, 16, 32, 64, 112), (32, 64, 112), (32, 128, 224)),
        ):
            with self.subTest(shape=shape):
                self.assertEqual(grids(shape, 2), [first])
                self.assertEqual(grids(shape, 4), [first, second])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
