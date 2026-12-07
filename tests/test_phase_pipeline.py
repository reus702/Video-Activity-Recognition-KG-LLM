import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.common.artifacts import write_json
from src.common.artifacts import file_digest
from src.common.feature_extraction import VIDEO_WEIGHTS
from src.datasets.reassemble.phase_data import annotated_cells
from src.common.phase_rules import rerank_phases
from src.datasets.reassemble.phase_evaluation import collect_phase_support, compare_phase_rankings
from src.datasets.reassemble.wrist_prototypes import load_prototype_embeddings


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

    def test_wrist_prototype_cache_rejects_missing_clips_and_incompatible_provenance(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            archive = directory / "embeddings.npz"
            values = np.ones((1, 512), dtype=np.float32)
            np.savez(archive, clip_ids=["query"], embeddings=values)
            write_json(directory / "embedding_manifest.json", {
                "complete": True, "camera": "hand", "frozen": True, "source_plan_sha256": "plan",
                "weights": str(VIDEO_WEIGHTS), "embedding_dim": 512,
                "embeddings_sha256": file_digest(archive),
            })
            vectors, provenance = load_prototype_embeddings(directory, "plan", {"query"})
            np.testing.assert_array_equal(vectors["query"], values[0])
            self.assertEqual(provenance["cache_sha256"], file_digest(archive))
            with self.assertRaisesRegex(ValueError, "lacks requested clips"):
                load_prototype_embeddings(directory, "plan", {"held-out"})
            with self.assertRaisesRegex(ValueError, "do not match"):
                load_prototype_embeddings(directory, "different plan", {"query"})
            with archive.open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "do not match"):
                load_prototype_embeddings(directory, "plan", {"query"})

    def test_paired_evaluation_accepts_other_dataset_labels(self):
        earlier = clip("previous", "episode", 0)
        query = {**clip("current", "episode", 3), "segment_id": "original-segment",
                 "ground_truth": "OPEN_DRAWER",
                 "candidates": [{"action": "CLOSE_DRAWER", "score": .62},
                                {"action": "OPEN_DRAWER", "score": .53}]}
        cells = {"previous": [{"ReachHandle": .8}, {}], "current": [{"PullHandle": .8}, {}]}
        rules = {(("PullHandle",), "OPEN_DRAWER"): ["single"],
                 (("ReachHandle", "PullHandle"), "OPEN_DRAWER"): ["ordered"]}
        classes = ("OPEN_DRAWER", "CLOSE_DRAWER")
        timeline = [earlier, query]
        result = compare_phase_rankings({5: [query], 7: [query]}, timeline, cells, classes, rules, .2, 6)
        self.assertEqual(result["prediction_seed"], 5)
        self.assertEqual(result["video"]["accuracy"]["mean"], 0)
        self.assertEqual(result["single_phases"]["corrected"], 0)
        self.assertEqual(result["ordered_phases"]["corrected"], 2)
        prediction = result["predictions"][0]
        self.assertEqual(prediction["segment_id"], "original-segment")
        self.assertEqual(prediction["candidates"][0]["phase_evidence"]["queries"], ["ordered"])
        with self.assertRaisesRegex(ValueError, "same distinct clips and labels"):
            compare_phase_rankings({5: [query], 7: []}, timeline, cells, classes, rules, .2, 6)
