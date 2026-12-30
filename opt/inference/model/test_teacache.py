"""CPU tests for offloaded TeaCache snapshots and optional in-place block execution."""

import unittest
from unittest.mock import Mock, patch

import torch

if __package__:
    from . import teacache
else:
    import teacache


class TeaCacheInputTests(unittest.TestCase):
    def compare(self, *, steps, skips, max_skip=1, consume=True, changes=False):
        config = dict(steps=steps, video_rows=6, audio_rows=2, fixed_video_rows=1,
                      time_channels=2, threshold=0.25, max_skip=max_skip)
        reference = teacache.TeaCache(**config)
        actual = teacache.TeaCache(**config)
        calls = []
        # Omit the keyword entirely for the legacy API test.
        flags = {"consume_input": True} if consume else {}
        base = torch.arange(110).reshape(11, 10)
        with patch.object(torch, "npu", Mock(spec=["empty_cache"]), create=True):
            for step in range(steps):
                stage = "spark" if step < 4 else "block"
                row_start = 0
                source = (base % 19 + 64 + step).bfloat16()
                if changes:
                    if step >= 5:
                        stage = "full"
                    if step >= 7:
                        row_start = 1
                    if step >= 9:
                        # The audio rows alone must force a fresh evaluation.
                        source[5:7].add_(110)
                delta = (base % 7 + step + 1).bfloat16()
                args = dict(step=step, row_start=row_start, stage=stage)
                with patch.object(teacache, "_offload_cache", return_value=False):
                    expected = reference.apply(source.clone(), compute=lambda x: x * 1.25 + delta, **args)

                hidden = source.clone()

                def compute(rows):
                    calls.append(step)
                    if not consume:
                        return rows * 1.25 + delta
                    self.assertEqual(rows.data_ptr(), hidden.data_ptr())
                    return rows.mul_(1.25).add_(delta)

                with patch.object(teacache, "_offload_cache", return_value=True):
                    output = actual.apply(hidden, compute=compute, **args, **flags)
                torch.testing.assert_close(output, expected, atol=0, rtol=0)
                if not consume:
                    torch.testing.assert_close(hidden, source, atol=0, rtol=0)
                # A caller may overwrite the returned buffer immediately. Neither
                # the stored pre-compute rows nor the residual may share it.
                output.zero_()
                self.assertEqual(actual.history, reference.history)
                self.assertEqual(actual._consecutive, reference._consecutive)
                self.assertEqual(actual._accumulated, reference._accumulated)
                if 4 <= step < steps - 2:
                    torch.testing.assert_close(actual._previous, source, atol=0, rtol=0)
                    torch.testing.assert_close(actual._residual, reference._residual, atol=0, rtol=0)
                else:
                    self.assertIsNone(actual._previous)
                    self.assertIsNone(actual._residual)
        self.assertEqual([r["step"] for r in actual.history if r["skipped"]], skips)
        self.assertEqual(calls, [i for i in range(steps) if i not in skips])
        return actual.history

    def test_consume_input_on_full_schedule(self):
        self.compare(steps=16, max_skip=2, skips=[5, 6, 8, 9, 11, 12, 14])

    def test_forced_last_step_on_early_handoff(self):
        self.compare(steps=12, skips=[5, 7, 9])
        self.compare(steps=1, skips=[])

    def test_stage_shard_and_audio_changes_force_recompute(self):
        history = self.compare(steps=13, max_skip=2, changes=True, skips=[6, 8, 10, 11])
        self.assertIsNone(history[5]["distance"])
        self.assertIsNone(history[7]["distance"])
        self.assertGreater(history[9]["distance"], 0.25)

    def test_default_preserves_input_on_compute_and_skip(self):
        self.compare(steps=16, consume=False, skips=[5, 7, 9, 11, 13])

    def test_consuming_requires_offload_for_enabled_cache(self):
        cache = teacache.TeaCache(steps=16, video_rows=6, audio_rows=2,
                                  time_channels=2, threshold=0.25)
        compute = Mock()
        with patch.object(teacache, "_offload_cache", return_value=False):
            with self.assertRaisesRegex(ValueError, "consume_input"):
                cache.apply(torch.ones(8, 10), step=0, stage="spark", row_start=0,
                            compute=compute, consume_input=True)
        compute.assert_not_called()
        self.assertEqual(cache.history, [])


if __name__ == "__main__":
    unittest.main()
