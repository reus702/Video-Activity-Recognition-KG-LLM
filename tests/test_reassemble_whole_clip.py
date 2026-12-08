import unittest

import numpy as np

from src.datasets.reassemble.whole_clip import _phase_requests, whole_segment


class WholeClipTests(unittest.TestCase):
    def test_samples_the_annotated_interval_without_using_the_end_frame(self):
        times = 100.0 + np.arange(60) / 10
        annotation = {"start": 101.0, "end": 105.0, "segment_id": "2", "action": "PLACE"}
        clip = whole_segment("recording", annotation, times)
        self.assertEqual(len(set(clip["sampled_frame_indices"])), 16)
        self.assertEqual(clip["sampled_frame_indices"][0], 10)
        self.assertEqual(clip["sampled_frame_indices"][-1], 49)
        self.assertEqual(clip["clip_id"], "recording_hand_segment_2")
        self.assertIsNone(whole_segment("recording", {**annotation, "end": 102.0}, times))

    def test_phase_requests_keep_evidence_inside_the_same_segment(self):
        times = 100.0 + np.arange(100) / 10
        first = whole_segment("r", {"start": 100.0, "end": 104.0, "segment_id": "0", "action": "PICK"}, times)
        second = whole_segment("r", {"start": 105.0, "end": 107.0, "segment_id": "1", "action": "PLACE"}, times)
        segments = {("r", "0"): first, ("r", "1"): second}
        window = {**first, "clip_id": "window"}
        self.assertEqual(_phase_requests([window], segments),
                         {("r", "0"): [window], ("r", "1"): [second]})
        with self.assertRaises(ValueError):
            _phase_requests([{**window, "segment_id": "1"}], segments)
