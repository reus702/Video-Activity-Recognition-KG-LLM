import io
import unittest
from pathlib import PurePosixPath
from zipfile import ZipFile

import numpy as np

from src.common.clip_reasoner import decision_from_response
from src.datasets.atlas_dione.annotations import ACTIONS, _parse_workbook, max_cross_action_overlap
from src.datasets.atlas_dione.experiment import subject_split
from src.datasets.atlas_dione.llm_review import _payload


class AtlasDioneTests(unittest.TestCase):
    def test_workbook_keeps_ids_times_and_attempts(self):
        data = io.BytesIO()
        with ZipFile(data, "w") as book:
            book.writestr("xl/worksheets/sheet1.xml", """
                <worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
                  <sheetData>
                    <row><c r="A1" t="inlineStr"><is><t>Clip</t></is></c></row>
                    <row><c r="A2"><v>1</v></c><c r="B2"><v>2.5</v></c><c r="C2"><v>7.5</v></c>
                      <c r="D2" t="inlineStr"><is><t>Pull Though</t></is></c></row>
                    <row><c r="A3"><v>4</v></c><c r="B3"><v>6</v></c><c r="C3"><v>12</v></c>
                      <c r="D3" t="inlineStr"><is><t>Pull Off (partial)</t></is></c></row>
                  </sheetData>
                </worksheet>""")
        rec, rows = _parse_workbook(PurePosixPath("0003_22_Clip_List.xlsx"), data.getvalue())
        self.assertEqual(rec, "0003_22")
        self.assertEqual([x["subject_id"] for x in rows], ["0003", "0003"])
        self.assertEqual([x["ground_truth"] for x in rows], ["Pull Through", "Pull Off"])
        self.assertEqual([x["status"] for x in rows], ["unmarked", "partial"])
        self.assertEqual(max_cross_action_overlap(rows), {"0003_22:1": 1.5, "0003_22:4": 1.5})

    def test_subjects_stay_disjoint_and_rare_labels_receive_support(self):
        clips = [{"subject_id": f"{subject:04}", "ground_truth": action}
                 for subject in range(10) for action in ACTIONS
                 if action != "Pull Off" or subject in (0, 1, 2, 3)]
        split = subject_split(clips, shots=2)
        self.assertEqual([len(split[name]) for name in ("support", "validation", "test")], [6, 2, 2])
        self.assertEqual(len(set(sum(split.values(), []))), 10)
        for partition, minimum in (("support", 2), ("validation", 1), ("test", 1)):
            self.assertGreaterEqual(sum(x["ground_truth"] == "Pull Off" and x["subject_id"] in split[partition]
                                        for x in clips), minimum)

    def test_atlas_revision_requires_a_specific_local_citation(self):
        row = {"start": 2.0, "end": 5.0, "action": "UVA Pull Through", "kg_top": "UVA Pull Through",
               "rgb_top": "UVA Pick Up", "clip_id": "private_id", "ground_truth": "private_label",
               "candidates": [{"action": label, "score": .5, "rgb_score": .5, "kg_score": .5}
                              for label in ("UVA Pull Through", "UVA Pick Up")],
               "evidence": [{"id": "ordered", "supports": "UVA Pull Through",
                             "phases": ["UVA Pick Up", "UVA Pull Through"], "bonus": .08, "observations": []}]}
        payload, locked = _payload(row, np.array([.5, 0]))
        self.assertFalse(locked)
        self.assertNotIn("clip_id", payload)
        self.assertNotIn("ground_truth", payload)
        decision = {"decision": "change", "action": "UVA Pick Up", "explanation": "", "evidence_ids": ["local_crop_head"]}
        self.assertEqual(decision_from_response(decision, payload)["status"], "blocked")
        self.assertEqual(decision_from_response(decision, payload, protect_ordered=False)["status"], "change")
        without_evidence = {**decision, "evidence_ids": ["ordered"]}
        self.assertEqual(decision_from_response(without_evidence, payload, protect_ordered=False)["status"], "blocked")
        weak, _ = _payload(row, np.array([.1, 0]))
        self.assertEqual(decision_from_response(decision, weak, protect_ordered=False)["status"], "blocked")

    def test_atlas_protocol_protects_the_pipeline_action(self):
        row = {"start": 2.0, "end": 5.0, "action": "Pull Off", "kg_top": "Pull Through", "rgb_top": "Pull Through",
               "candidates": [{"action": label, "score": .5, "rgb_score": .5, "kg_score": .5}
                              for label in ("Pull Off", "Pull Through")],
               "evidence": [{"id": "pull_protocol", "supports": "Pull Off", "phases": ["Sesta posizione"],
                             "bonus": .08, "observations": []}]}
        payload, locked = _payload(row, None)
        self.assertTrue(locked)
        self.assertFalse(any(item["can_revise"] for item in payload["evidence"]))
