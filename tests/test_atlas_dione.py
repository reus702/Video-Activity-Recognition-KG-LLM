import io
import unittest
from pathlib import PurePosixPath
from zipfile import ZipFile

from src.datasets.atlas_dione.annotations import ACTIONS, _parse_workbook, max_cross_action_overlap
from src.datasets.atlas_dione.experiment import subject_split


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
