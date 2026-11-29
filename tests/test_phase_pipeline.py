import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.batch import write_json
from src.experiment import file_digest
from src.feature_extraction import VIDEO_WEIGHTS
from src.knowrob_queries import PHASES
from src.phase_data import annotated_cells
from src.phase_evaluation import collect_phase_support, rerank_phases
from src.phase_prototypes import phase_scores, phase_segment_candidates, select_phase_support
from src.wrist_prototypes import load_prototype_embeddings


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

    def test_prototype_support_uses_covered_cells_and_distinct_segments(self):
        clips = [{**clip("positive", "r", 0), "segment_id": "s1"},
                 {**clip("negative", "r", 4), "segment_id": "s2"}]
        labels = {"r": {"events": [
            {"phase": "Grasp", "segment_id": "s1", "start": 0, "end": 1.0},
            {"phase": "Lift", "segment_id": "s1", "start": 1.6, "end": 3.2},
            {"phase": "Lift", "segment_id": "s2", "start": 4, "end": 5.6},
            {"phase": "Grasp", "segment_id": "s2", "start": 5.6, "end": 5.8},
        ]}}
        candidates = phase_segment_candidates(clips, labels)
        absent, present = candidates["Grasp"]
        self.assertEqual(present, {("r", "s1"): (5, "positive", 0)})
        self.assertIn(("r", "s1"), absent)
        self.assertEqual(select_phase_support({"Grasp": candidates["Grasp"]}, 1, 0),
                         {"Grasp": {"absent": [("negative", 0)], "present": [("positive", 0)]}})

    def test_prototype_presence_scores_compare_two_cosine_distances(self):
        vectors = np.array([[[1, 0], [0, 1], [1, 1]]])
        features = {"support": vectors[0, :2]}
        support = {phase: {"present": [("support", 0)], "absent": [("support", 1)]} for phase in PHASES}
        expected = np.broadcast_to(np.array([1.0, 0.0, 0.5]).reshape(1, 3, 1), (1, 3, len(PHASES)))
        np.testing.assert_allclose(phase_scores(vectors, support, features), expected)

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
