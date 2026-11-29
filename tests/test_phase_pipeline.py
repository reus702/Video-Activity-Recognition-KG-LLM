import unittest

from src.phase_data import annotated_cells
from src.phase_evaluation import collect_phase_support, rerank_phases


def clip(name, recording, start):
    return {"clip_id": name, "recording_id": recording,
            "original_frame_times": [start + i / 5 for i in range(16)]}


class PhasePipelineTests(unittest.TestCase):
    def test_annotations_require_a_visible_sample_and_preserve_uncovered_samples(self):
        cells = annotated_cells(clip("c", "r", 10.0), [
            {"phase": "Grasp", "start": 9.9, "end": 10.8},
            {"phase": "Lift", "start": 11.5, "end": 12.0},
            {"phase": "Pull", "start": 13.01, "end": 13.5},
        ])
        self.assertEqual(cells, [{"phases": ["Grasp"], "covered_samples": 4},
                                 {"phases": ["Lift"], "covered_samples": 2}])

    def test_ordered_rules_use_only_preceding_nonoverlapping_phases_in_same_recording(self):
        prior = clip("past", "r", 1)
        other = clip("other", "elsewhere", 3)
        query = clip("c", "r", 4)
        future = clip("future", "r", 8)
        rules = {(("Release",), "INSERT"): ["insert-single"],
                 (("Release",), "PLACE"): ["place-single"],
                 (("Align", "Release"), "INSERT"): ["ordered"],
                 (("Pull", "Release"), "PLACE"): ["invalid-prefix"]}
        cells = {"past": [{"Align": .8}, {}], "other": [{"Pull": 1.0}, {}],
                 "c": [{"Release": .9, "Pull": .95}, {}], "future": [{"Pull": 1.0}, {}]}
        singles, sequences = collect_phase_support([query, other, future, prior], cells, rules, 6)["c"]
        self.assertEqual(set(singles), {"INSERT", "PLACE"})
        self.assertEqual(set(sequences), {"INSERT"})
        self.assertEqual(sequences["INSERT"]["weight"], .8)
        self.assertEqual([e["clip_id"] for e in sequences["INSERT"]["observations"]], ["past", "c"])
        candidates = [{"action": "PLACE", "score": .55}, {"action": "INSERT", "score": .50}]
        self.assertEqual(rerank_phases(candidates, singles, sequences, .2, False)[0]["action"], "PLACE")
        ranked = rerank_phases(candidates, singles, sequences, .2, True)
        self.assertEqual(ranked[0]["action"], "INSERT")
        self.assertAlmostEqual(ranked[0]["phase_bonus"], .16)
        self.assertEqual(candidates[0]["score"], .55)
