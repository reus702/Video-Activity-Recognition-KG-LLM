import gzip
import io
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
import wave
from unittest.mock import Mock, patch
from zipfile import ZipFile

import numpy as np

from src.datasets.baxter.audio import audio_features, extract_audio_features
from src.datasets.baxter.knowledge import NAMESPACE, baxter_rule_export
from src.common.phase_rules import phase_support, rerank_phases


def impulse_wav():
    buffer = io.BytesIO()
    rate = 16000
    samples = np.zeros(rate, dtype="<i2")
    samples[8001:8030] = 10000
    with wave.open(buffer, "wb") as stream:
        stream.setparams((1, 2, rate, len(samples), "NONE", "not compressed"))
        stream.writeframes(samples.tobytes())
    return buffer.getvalue()


class BaxterAudioTests(unittest.TestCase):
    def test_reads_audio_in_the_second_archive_part(self):
        clip = "baxter_blue-buttons-50g/trial-0/baxter_7-drop_sensor_data"
        wav = impulse_wav()
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as archive:
            member = tarfile.TarInfo(f"{clip}/audio/audio.wav")
            member.size = len(wav)
            archive.addfile(member, io.BytesIO(wav))
        data = gzip.compress(buffer.getvalue())

        with TemporaryDirectory() as temporary:
            archive_path = Path(temporary) / "Baxter.zip"
            with ZipFile(archive_path, "w") as archive:
                archive.writestr("Baxter_Dataset/Baxter_Dataset.tar.gz.aa", data[:10])
                archive.writestr("Baxter_Dataset/Baxter_Dataset.tar.gz.ab", data[10:])
            observations = extract_audio_features(archive_path, [clip])

        self.assertEqual(observations[clip], audio_features(wav))
        self.assertAlmostEqual(observations[clip]["onset_seconds"], 0.5)

    def test_acoustic_evidence_supports_only_drop(self):
        report = baxter_rule_export()
        self.assertEqual(len(report["phase_rules"]), 19)
        catch = [row for row in report["phase_rules"] if "DropAcousticCue" in row["phases"]]
        self.assertEqual([(row["phases"], row["action"]) for row in catch], [(["DropAcousticCue"], "drop")])
        rules = {(tuple(row["phases"]), row["action"]): row["queries"] for row in catch}
        candidates = [{"action": "lower", "score": .87}, {"action": "drop", "score": .85}]
        event = {"phase": "DropAcousticCue", "confidence": 1.0, "source": "audio"}
        singles, ordered = phase_support([event], (), rules, 1)
        updated = rerank_phases(candidates, singles, ordered, .08, False)
        self.assertEqual(updated[0]["action"], "drop")
        self.assertEqual(updated[1]["score"], candidates[0]["score"])

    def test_export_checks_each_formula_in_knowrob(self):
        report = baxter_rule_export()
        answer = Mock(return_value=True)

        def load_rules(paths, *, prefix):
            self.assertEqual(prefix, ("baxter", NAMESPACE))
            path, = paths
            self.assertEqual(path.suffix, ".ttl")
            turtle = path.read_text(encoding="utf-8")
            self.assertIn("baxter:DropAcousticCue baxter:phaseSupportsAction baxter:drop .", turtle)
            return answer

        with patch("src.common.knowrob._positive_answers", side_effect=load_rules):
            verified = baxter_rule_export(verify_with_knowrob=True)
            expected = [query for rule in report["phase_rules"] for query in rule["queries"]]
            self.assertEqual([call.args[0] for call in answer.call_args_list], expected)
        self.assertEqual(verified, {**report, "source": "KnowRob"})
