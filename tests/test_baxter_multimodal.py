import unittest

from src.common.phase_rules import phase_support
from src.datasets.baxter.ablation import VESSEL_LABELS, object_features
from src.datasets.baxter.knowledge import baxter_rule_export
from src.datasets.baxter.telemetry import telemetry_evidence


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

        for sample in gripper:
            sample.update(gripping=0, force=0)
        self.assertEqual(telemetry_evidence(gripper, endpoint, "unheld"), [])

    def test_yolo_features_require_vessel_boxes(self):
        entry = {"width": 100, "height": 100,
                 "frames": [{"boxes": [{"label": "person", "score": .9, "xyxy": [0, 0, 10, 10]}]},
                            {"boxes": []}]}
        self.assertEqual(object_features(entry), [0] * (len(VESSEL_LABELS) * 7))
        entry["frames"][0]["boxes"].append({"label": "bottle", "score": .6, "xyxy": [0, 0, 10, 20]})
        self.assertEqual(object_features(entry)[:2], [.5, .6])
