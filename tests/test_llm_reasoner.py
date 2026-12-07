import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.common.artifacts import write_json
from src.common.evaluation import classification_metrics
from src.datasets.reassemble.knowledge import ACTIONS
from src.datasets.reassemble.llm_reasoner import MODEL, blocks_shared_phase_override, build_input, can_change_with_guard, checked_decision
from src.datasets.reassemble.llm_reasoner import compare_shared_phase_guard, replay_reasoner


def review_row(index, truth="PLACE"):
    clip_id = f"r_hand_clip_{index:04}"
    release = {"phase": "Release", "start": 10.0, "end": 11.0, "available_at": 11.0,
               "clip_id": clip_id, "confidence": 0.75}
    return {"recording_id": "r", "clip_id": clip_id, "segment_id": "annotation_segment_id",
            "ground_truth": truth, "visual_top1": "PLACE",
            "candidates": [
                {"action": "INSERT", "score": 1.05, "phase_bonus": 0.14,
                 "phase_evidence": {"phases": ["Align", "Release"], "observations": [
                     {"phase": "Align", "start": 7.0, "end": 8.0, "available_at": 9.0,
                      "clip_id": "r_hand_clip_0000", "confidence": 0.7}, release]}},
                {"action": "PLACE", "score": 1.02, "phase_bonus": 0.075,
                 "phase_evidence": {"phases": ["Release"], "observations": [release]}},
                {"action": "PICK", "score": 0.85, "phase_bonus": 0.0, "phase_evidence": None},
                {"action": "REMOVE", "score": 0.80, "phase_bonus": 0.0, "phase_evidence": None},
            ]}


class LLMReasonerTests(unittest.TestCase):
    def test_change_needs_evidence_for_the_proposed_action(self):
        payload = build_input(review_row(1), 6)
        change = {"action": "PLACE", "decision": "change", "evidence_ids": ["e2"]}
        self.assertEqual(checked_decision(change, payload)[:2], ("change", "PLACE"))
        for ids in ([], ["e1"], ["unknown"]):
            with self.subTest(ids=ids):
                reply = {**change, "evidence_ids": ids}
                self.assertEqual(checked_decision(reply, payload)[:2], ("invalid", "INSERT"))
        uncertain = {"action": "INSERT", "decision": "uncertain", "evidence_ids": []}
        self.assertEqual(checked_decision(uncertain, payload)[:2], ("uncertain", "INSERT"))

    def test_future_and_out_of_recording_evidence_are_rejected(self):
        row = review_row(1)
        for key, value in (("available_at", 12), ("clip_id", "other_hand_clip_0000"), ("end", 10.5)):
            with self.subTest(key=key):
                bad = deepcopy(row)
                bad["candidates"][0]["phase_evidence"]["observations"][0][key] = value
                with self.assertRaisesRegex(ValueError, "Invalid temporal evidence"):
                    build_input(bad, 6)

    def test_payload_preserves_single_and_ordered_matches_and_marks_shared_phases(self):
        row = review_row(1)
        first, second = row["candidates"][:2]
        single = {"INSERT": second["phase_evidence"], "PLACE": second["phase_evidence"]}
        ordered = {"INSERT": first["phase_evidence"]}
        rules = {(("Align", "Release"), "INSERT"), (("Release",), "INSERT"), (("Release",), "PLACE")}
        payload = build_input(row, 6, matches=(single, ordered), rules=rules)
        self.assertEqual([(item["id"], item["supports"], item["phases"], item["shared_with"])
                          for item in payload["phase_evidence"]], [
            ("e1", "INSERT", ["Align", "Release"], []),
            ("e2", "PLACE", ["Release"], ["INSERT"]),
            ("e3", "INSERT", ["Release"], ["PLACE"]),
        ])
        self.assertEqual(payload["candidates"], build_input(row, 6)["candidates"])

    def test_guard_blocks_shared_single_phase_against_specific_sequence(self):
        row = review_row(1)
        decision = {"clip_id": row["clip_id"], "status": "change", "action": "PLACE",
                    "input": build_input(row, 6), "evidence_ids": ["e2"]}
        rules = {(("Align", "Release"), "INSERT"), (("Release",), "INSERT"), (("Release",), "PLACE")}
        self.assertTrue(blocks_shared_phase_override(decision, rules))
        result = compare_shared_phase_guard([row], [decision], ACTIONS, rules)
        self.assertEqual(result["blocked_overrides"],
                         {row["clip_id"]: {"proposed_action": "PLACE", "kept_action": "INSERT"}})
        self.assertEqual(result["metrics"], classification_metrics([row], ACTIONS))
        self.assertEqual((result["corrected"], result["regressed"]), (0, 0))

    def test_guard_allows_distinct_evidence_or_baseline_without_ordered_rule(self):
        payload = build_input(review_row(1), 6)
        decision = {"status": "change", "action": "PLACE", "input": payload, "evidence_ids": ["e2"]}
        rules = {(("Align", "Release"), "INSERT"), (("Release",), "INSERT"), (("Release",), "PLACE")}
        self.assertFalse(blocks_shared_phase_override(decision, rules - {(("Release",), "INSERT")}))
        self.assertFalse(blocks_shared_phase_override(decision, rules | {(("Align", "Release"), "PLACE")}))
        payload["phase_evidence"] = [evidence for evidence in payload["phase_evidence"] if evidence["id"] != "e1"]
        self.assertFalse(blocks_shared_phase_override(decision, rules))

    def test_guard_only_skips_windows_without_any_possible_override(self):
        payload = build_input(review_row(1), 6)
        shared = {(("Align", "Release"), "INSERT"), (("Release",), "INSERT"), (("Release",), "PLACE")}
        self.assertFalse(can_change_with_guard(payload, shared))
        self.assertTrue(can_change_with_guard(payload, shared - {(("Release",), "INSERT")}))
        payload["phase_evidence"] = [item for item in payload["phase_evidence"] if item["supports"] == "INSERT"]
        self.assertFalse(can_change_with_guard(payload, shared))

    def test_replay_excludes_annotations_and_preserves_unreviewed_predictions(self):
        ambiguous = review_row(1)
        clear = review_row(2, "INSERT")
        clear["visual_top1"] = "INSERT"
        clear["candidates"][0]["score"] = 1.2
        rows = [ambiguous, clear]
        baseline = classification_metrics(rows, ACTIONS)
        report = {"partition": "validation", "phase_source": "wrist_rgb", "primary_variant": "ordered_phases",
                  "prediction_seed": 0, "history_seconds": 6, "predictions": rows,
                  "by_seed": {"0": {"ordered_phases": {"metrics": baseline}}}}
        reply = {"action": "PLACE", "decision": "change", "evidence_ids": ["e2"]}
        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            source = path / "baseline.json"
            write_json(source, report)
            with patch("src.datasets.reassemble.llm_reasoner._request") as network:
                preview = replay_reasoner(source, path / "preview.json", dry_run=True)
                network.assert_not_called()
                self.assertEqual(preview["selected_count"], 1)
                network.side_effect = [
                    {"models": [{"name": MODEL, "digest": "model-digest"}]},
                    {"message": {"content": json.dumps(reply)}},
                ]
                result = replay_reasoner(source, path / "result.json")
                api_body = network.call_args.args[2]
                self.assertEqual(network.call_args.args[0], "/api/chat")
                self.assertFalse(api_body["stream"])
                content = api_body["messages"][1]["content"]
                for field in ("ground_truth", "annotation_segment_id", "segment_id", "clip_id"):
                    self.assertNotIn(field, content)
            self.assertEqual(result["statuses"], {"change": 1})
            self.assertEqual((result["corrected"], result["regressed"]), (1, 0))
            self.assertEqual(result["metrics"]["accuracy"], 1.0)
            self.assertEqual(result["metrics"]["query_count"], 2)
            with self.assertRaisesRegex(ValueError, "requested partition"):
                replay_reasoner(source, path / "different.json", partition="test", dry_run=True)
            with self.assertRaises(FileExistsError):
                replay_reasoner(source, path / "result.json", dry_run=True)
