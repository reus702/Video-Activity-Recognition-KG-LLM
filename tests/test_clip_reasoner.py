import unittest
from unittest.mock import patch

from src.common.clip_reasoner import answer_video, build_payload, decision_from_response


class ClipReasonerTests(unittest.TestCase):
    def test_decision_is_grounded_in_dataset_rules_and_positive_evidence(self):
        visual = [{"action": "drop", "score": .87}, {"action": "lower", "score": .86}]
        evidence = {"phases": ["HeldObjectDescending"], "observations": [
            {"phase": "HeldObjectDescending", "confidence": 1.0, "source": "robot_telemetry",
             "start": 1.0, "end": 1.5, "clip_id": "filename-with-answer"}]}
        rules = {(("HeldObjectDescending",), "lower"): ["ontology-query"]}
        payload = build_payload(visual, visual, ({"lower": evidence},), rules)
        self.assertNotIn("filename-with-answer", str(payload))
        raw = {"decision": "change", "action": "lower", "evidence_ids": ["e1"], "explanation": "Discesa in presa."}
        self.assertEqual(decision_from_response(raw, payload)["action"], "lower")
        self.assertEqual(decision_from_response({**raw, "evidence_ids": ["unknown"]}, payload)["action"], "drop")
        report_only = build_payload(visual, visual, ({"lower": evidence},), rules,
                                    nonvoting_sources=("robot_telemetry",))
        self.assertEqual(decision_from_response(raw, report_only)["status"], "blocked")

    def test_video_answer_uses_plain_observations_and_only_requested_times(self):
        timeline = [{"start": 2.0, "end": 4.0, "action": "drop",
                     "candidates": [{"action": "drop", "kg_score": .88}],
                     "evidence": [{"id": "test-evidence", "supports": "drop", "bonus": .2,
                                   "observations": [{"phase": "GripperOpening", "confidence": .9}]}]}]
        with patch("src.common.clip_reasoner._chat", return_value={"answer": "La pinza si apre."}) as chat:
            answer_video("Che cosa vedi?", timeline)
            payload = chat.call_args.args[2]
            self.assertEqual(payload["sequenza"], [
                {"azione": "Lascia cadere l'oggetto", "nome": "drop", "indizi": ["La pinza si apre"]}])
            self.assertNotIn("kg_score", str(payload))
            self.assertNotIn("test-evidence", str(payload))
            answer_video("Quando cade l'oggetto?", timeline, automatic=True)
            timed = chat.call_args.args[2]
            self.assertEqual((timed["sequenza"][0]["inizio_s"], timed["sequenza"][0]["fine_s"]), (2.0, 4.0))
            self.assertTrue(timed["tempi_approssimativi"])
