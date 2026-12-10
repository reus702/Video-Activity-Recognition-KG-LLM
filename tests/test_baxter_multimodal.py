import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.common.phase_rules import phase_support
from src.datasets.baxter.knowledge import baxter_rule_export
from src.datasets.baxter.telemetry import telemetry_evidence, uploaded_telemetry_evidence
from src.datasets.baxter.visual_cues import SENSOR_CUES, clip_observations, cue_scores, cue_targets
from src.video_demo import _baxter_matches


class BaxterMultimodalTests(unittest.TestCase):
    def test_descent_supports_lower_when_the_gripper_is_holding(self):
        stamps = [{"secs": 1000, "nsecs": i * 50_000_000} for i in range(20)]
        gripper = [{"position": 55, "gripping": 1, "force": 30, "timestamp": stamp} for stamp in stamps]
        endpoint = [{"header": {"stamp": stamp}, "pose": {"position": {"x": 0.6, "y": 0.1, "z": 0.3 - i / 100}}}
                    for i, stamp in enumerate(stamps)]
        rules = {(tuple(rule["phases"]), rule["action"]): rule["queries"]
                 for rule in baxter_rule_export()["phase_rules"]}
        observations = telemetry_evidence(gripper, endpoint, "clip-with-no-action-in-its-name")
        singles, ordered = phase_support(observations, (), rules, 15)
        self.assertEqual(list(singles), ["lower"])
        self.assertEqual(list(ordered), ["lower"])
        self.assertEqual(ordered["lower"]["phases"], ["ObjectHeld", "HeldObjectDescending"])
        self.assertEqual(uploaded_telemetry_evidence(gripper, endpoint, 1.0),
                         telemetry_evidence(gripper, endpoint, "upload"))
        with self.assertRaises(ValueError):
            uploaded_telemetry_evidence(gripper, endpoint, 20.0)

        for sample in gripper:
            sample.update(gripping=0, force=0)
        self.assertEqual(telemetry_evidence(gripper, endpoint, "unheld"), [])

    def test_video_cues_are_clip_wide_and_cannot_create_an_ordered_pattern(self):
        scores = [0.85 if cue in ("ObjectHeld", "HeldObjectDescending") else 0.1 for cue in SENSOR_CUES]
        evidence = clip_observations(scores, 0.5, 1.0, 4.0)
        singles, ordered = phase_support(evidence, (), {
            (("HeldObjectDescending",), "lower"): ["single"],
            (("ObjectHeld", "HeldObjectDescending"), "lower"): ["ordered"],
        }, 15)
        self.assertEqual([SENSOR_CUES[i] for i, value in enumerate(cue_targets(evidence)) if value],
                         ["ObjectHeld", "HeldObjectDescending"])
        self.assertEqual(singles["lower"]["observations"][0]["source"], "rgb_predicted_cue")
        self.assertEqual(ordered, {})

    def test_audio_does_not_replace_scoring_video_evidence_for_drop(self):
        feature = torch.tensor([1.0, 0.0])
        bias = [2.0 if cue == "GripperOpening" else -2.0 for cue in SENSOR_CUES]
        head = {"cues": SENSOR_CUES, "weight": np.zeros((len(SENSOR_CUES), 2)).tolist(),
                "bias": bias, "threshold": 0.5}
        self.assertGreater(cue_scores(feature.numpy(), head)[SENSOR_CUES.index("GripperOpening")], 0.5)
        audio = {"phase": "DropAcousticCue", "confidence": 1.0, "source": "audio", "start": 1, "end": 1}
        profile = {"cue_head": head, "visual_weights": (0.02, 0.0), "rules": {
            (("GripperOpening",), "drop"): ["visual"], (("DropAcousticCue",), "drop"): ["acoustic"]}}
        with patch("src.video_demo._audio_events", return_value=[audio]):
            (singles, _), weights, report_only = _baxter_matches(
                profile, feature, None, 0, 2, None, use_visual_cues=True)
        self.assertEqual(weights, (0.02, 0.0))
        self.assertEqual(singles["drop"]["phases"], ["GripperOpening"])
        self.assertEqual(report_only["drop"]["phases"], ["DropAcousticCue"])
