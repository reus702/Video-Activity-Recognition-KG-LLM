import unittest
from decimal import Decimal

from src.datasets.baxter.windows import _paired_support, temporal_windows


class BaxterWindowTests(unittest.TestCase):
    def test_exact_timestamp_windows_keep_samples_inside_boundaries(self):
        start = Decimal("1730000000.1234")
        times = [start + Decimal(i) / 20 for i in range(121)]
        windows = list(temporal_windows(times))
        self.assertEqual([a - start for a, _, _ in windows],
                         [Decimal("0"), Decimal("1.5"), Decimal("3.0")])
        for lo, hi, indices in windows:
            samples = [times[i] for i in indices]
            self.assertEqual(len(set(indices)), 16)
            self.assertEqual(hi - lo, Decimal("3.0"))
            self.assertTrue(all(lo <= sample < hi for sample in samples))
        self.assertEqual(list(temporal_windows(times[:60])), [])

    def test_support_replaces_only_short_segments_within_the_same_class(self):
        clips = [
            {"clip_id": "short", "ground_truth": "hold"},
            {"clip_id": "existing", "ground_truth": "hold"},
            {"clip_id": "replacement", "ground_truth": "hold"},
            {"clip_id": "other", "ground_truth": "lower"},
        ]
        report = {"seeds": {"0": {"support_clip_ids": ["short", "existing", "other"]}}}
        paired, replaced = _paired_support(report, clips, [0, 1, 2, 3], {"existing", "replacement", "other"})
        self.assertEqual(paired["0"], ["existing", "other", "replacement"])
        self.assertEqual(replaced["0"], ["replacement"])
