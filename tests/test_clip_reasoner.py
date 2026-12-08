import unittest

from src.common.clip_reasoner import build_payload, decision_from_response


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
