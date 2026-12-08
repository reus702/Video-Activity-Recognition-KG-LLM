import unittest

import numpy as np

from src.common.phase_rules import phase_support
from src.datasets.reassemble.telemetry import PERIOD, resisted_pull_events, telemetry_events
from src.datasets.reassemble.telemetry_evaluation import _replay


class ReassembleTelemetryTests(unittest.TestCase):
    def test_motion_requires_a_prior_closure_and_release_has_no_lookahead(self):
        width = np.r_[np.full(8, 0.08), np.linspace(0.08, 0.02, 6), np.full(44, 0.02),
                      np.linspace(0.02, 0.08, 6), np.full(10, 0.08)]
        height = np.r_[np.zeros(20), np.linspace(0.0, 0.09, 18), np.linspace(0.09, 0.0, 20),
                       np.zeros(len(width) - 58)]
        times = np.arange(len(width)) * PERIOD
        valid = np.ones(len(times), dtype=bool)
        events = telemetry_events(times, width, height, valid)
        rules = {
            (("ObjectHeld", "HeldObjectRising"), "PICK"): [],
            (("HeldObjectDescending", "GripperOpening"), "PLACE"): [],
        }
        _, matches = phase_support(events, (), rules, 2.0)
        self.assertEqual(set(matches), {"PICK", "PLACE"})
        early = telemetry_events(times[:58], width[:58], height[:58], valid[:58])
        self.assertEqual(early, [event for event in events if event["end"] <= times[57]])
        self.assertTrue(all(event["phase"] != "GripperOpening" for event in early))
        self.assertEqual(telemetry_events(times, np.full(len(width), 0.02), height, valid), [])

    def test_telemetry_bonus_does_not_count_an_existing_visual_lift_twice(self):
        row = {"clip_id": "clip", "ground_truth": "PICK", "candidates": [
            {"action": "REMOVE", "score": 0.80, "phase_evidence": None},
            {"action": "PICK", "score": 0.78, "phase_evidence": {"phases": ["Grasp", "Lift"]}},
        ]}
        data = {"rows": [row], "classes": ["PICK", "REMOVE"],
                "matches": {"clip": {"PICK": {"phases": ["ObjectHeld", "HeldObjectRising"]}}}}
        self.assertEqual(_replay(data, {"PICK": 0.08})["changed"], 0)
        row["candidates"][1]["phase_evidence"] = {"phases": ["Grasp"]}
        self.assertEqual(_replay(data, {"PICK": 0.08})["corrected"], 1)

    def test_remove_requires_resistance_relief_with_motion_and_a_stable_grip(self):
        times = np.arange(22) * PERIOD
        position = np.zeros((len(times), 3))
        position[:, 0] = np.arange(len(times)) * 0.002
        force = np.zeros_like(position)
        force[:9, 0] = -2.0
        force[9:, 0] = -0.3
        width = np.full(len(times), 0.024)
        held = np.ones(len(times), dtype=bool)
        events = resisted_pull_events(times, position, force, width, held)
        self.assertTrue(events)
        self.assertEqual(events[0]["phase"], "PullAgainstResistance")
        self.assertEqual(events[1]["phase"], "ContinuedPullAfterForceDrop")
        self.assertEqual(events[0]["available_at"], events[1]["end"])
        self.assertEqual(resisted_pull_events(times, position, -force, width, held), [])
        self.assertEqual(resisted_pull_events(times, np.zeros_like(position), force, width, held), [])
        self.assertEqual(resisted_pull_events(times, position, force, width, ~held), [])
        self.assertEqual(resisted_pull_events(times, position, force, np.linspace(0.02, 0.08, len(times)),
                                              held), [])
        rules = {(("PullAgainstResistance", "ContinuedPullAfterForceDrop"), "REMOVE"): []}
        self.assertIn("REMOVE", phase_support(events[:2], (), rules, 2.0)[1])
        self.assertEqual(phase_support([events[0], events[3]], (), rules, 2.0)[1], {})
