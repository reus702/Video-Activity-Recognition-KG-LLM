"""Compare additional activity rules using saved Atlas Dione predictions and box tracks."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.common.artifacts import file_digest, write_json
from src.common.evaluation import classification_metrics
from src.common.prototype_classifier import PrototypeClassifier
from src.datasets.atlas_dione.ablation import _intervene, previous_clips
from src.datasets.atlas_dione.annotations import ACTIONS
from src.datasets.atlas_dione.knowledge import load_rules
from src.datasets.atlas_dione.rule_replay import PULL_ACTIONS, evaluate_proposals as _apply, pull_targets


RING_ACTIONS = {"Placing Rings", "Placing Rings 2 arms"}
SINGLE_RULES = ("pull_protocol", "repeat_suture_tie", "repeat_uva_tie", "ring_motion_proxy")
BONUSES = (0.0, 0.005, 0.01, 0.02, 0.04, 0.08)


def ring_motion_proxy(evidence):
    """Find nearby tools with different dominant moving sides before and after."""
    times = evidence["timestamps"]
    directions = []
    for a, b, step in zip(times[:-1], times[1:], evidence["movement_pixels"], strict=True):
        direction = None
        if b > a and all(side is not None and side[1] is not None for side in step):
            speeds = [side[1] / (b - a) for side in step]
            leader = int(speeds[1] > speeds[0])
            if speeds[leader] > 25 and speeds[leader] >= 1.5 * speeds[1 - leader]:
                direction = leader
        directions.append(direction)
    for i, (stamp, detections) in enumerate(zip(times, evidence["detections"], strict=True)):
        if not all(detections):
            continue
        boxes = np.asarray([detection[0] for detection in detections])
        centres = (boxes[:, :2] + boxes[:, 2:]) / 2
        if np.linalg.norm(centres[0] - centres[1]) > 90:
            continue
        before = {directions[j] for j in range(max(0, i - 2), i) if stamp - times[j] <= 2}
        after = {directions[j] for j in range(i, min(i + 2, len(directions))) if times[j + 1] - stamp <= 2}
        if (0 in before and 1 in after) or (1 in before and 0 in after):
            return True
    return False


def _proposals(rows, raw, previous, recordings, motion):
    positions = pull_targets(recordings, raw)
    proposals = {}
    for row in rows:
        clip = row["clip_id"]
        first, second = (candidate["action"] for candidate in row["candidates"][:2])
        if {first, second} == PULL_ACTIONS and clip in positions:
            proposals[clip] = ("pull_protocol", positions[clip])
        if {first, second} == RING_ACTIONS and ring_motion_proxy(motion[clip]):
            proposals[clip] = ("ring_motion_proxy", "Placing Rings 2 arms")
        if clip in previous:
            earlier, gap = previous[clip]
            for name, limit in (("Suture", 2), ("UVA", 30)):
                if (first.startswith(name + " ") and second == f"{name} Tie"
                        and raw[earlier] == second and -1 <= gap < limit):
                    proposals[clip] = (f"repeat_{name.lower()}_tie", second)
    return proposals


def _replay_tip_head(rows, entries):
    edits = {row["clip_id"]: row for row in entries}
    for row in rows:
        edit = edits.pop(row["clip_id"], None)
        if edit is None:
            yield row
            continue
        before, after, *tail = row["candidates"]
        if (before["action"], after["action"]) != (edit["baseline"], edit["selected"]):
            raise ValueError(f"Tip-head replay mismatch for {row['clip_id']}")
        yield {**row, "candidates": [{**after, "score": after["score"] + edit["crop_bonus"]}, before, *tail]}
    if edits:
        raise ValueError("Tip-head report contains clips outside the current split")


def _operator_check(rows, embeddings, recordings):
    """Check the protocol with each operator excluded from visual prototype fitting."""
    operations = defaultdict(list)
    for i, row in enumerate(rows):
        operations[row["subject_id"]].append(i)
    before, after = [], []
    for indices in operations.values():
        held_out = set(indices)
        train = [i for i in range(len(rows)) if i not in held_out]
        model = PrototypeClassifier()
        model.fit(embeddings[train], [rows[i]["ground_truth"] for i in train])
        labels = len(ACTIONS)
        query = [{**rows[i], "candidates": model.predict(embeddings[i], top_k=labels)} for i in indices]
        raw = {row["clip_id"]: row["candidates"][0]["action"] for row in query}
        goals = pull_targets(recordings, raw)
        proposals = {row["clip_id"]: ("pull_protocol", goals[row["clip_id"]]) for row in query
                     if row["clip_id"] in goals and {c["action"] for c in row["candidates"][:2]} == PULL_ACTIONS}
        before.extend(query)
        edits = {row["clip_id"]: row["to"] for row in _apply(query, proposals, {"pull_protocol": .02})["interventions"]}
        for row in query:
            first, second, *rest = row["candidates"]
            if row["clip_id"] in edits:
                row = {**row, "candidates": [second, first, *rest]}
            after.append(row)
    return {"operators": len(operations), "baseline": classification_metrics(before, ACTIONS),
            "pull_protocol": classification_metrics(after, ACTIONS)}


def evaluate_sequences(baseline, motion_file, kg_file, tip_report, output):
    if output.exists():
        raise FileExistsError(output)
    report_file = baseline / "result.json"
    clips_file, embeddings_file = baseline / "clips.json", baseline / "embeddings.npz"
    report = json.loads(report_file.read_bytes())
    clips = json.loads(clips_file.read_bytes())
    motion = json.loads(motion_file.read_bytes())
    tip = json.loads(tip_report.read_bytes())
    kg = load_rules(kg_file)
    if (report["clips_sha256"] != file_digest(clips_file)
            or report["embeddings_sha256"] != file_digest(embeddings_file)
            or motion["clip_manifest_sha256"] != report["clips_sha256"]
            or tip["rgb_report_sha256"] != file_digest(report_file)
            or tip["measurement_sha256"] != file_digest(motion_file)
            or tip["ontology_sha256"] != kg["ontology_sha256"]
            or tip["head_classes"] != ["UVA Pick Up", "UVA Pull Through"]):
        raise ValueError("Expected matching RGB, motion, KnowRob and binary-head artifacts")
    indices = {row["clip_id"]: i for i, row in enumerate(clips)}
    with np.load(embeddings_file) as data:
        if data["clip_ids"].tolist() != list(indices):
            raise ValueError("Clip and embedding manifests differ")
        vectors = data["embeddings"]
    cached = [*clips, *report["excluded_annotations"]]
    previous = previous_clips(cached)
    recordings = defaultdict(list)
    for row in cached:
        recordings[row["recording_id"]].append(row)
    for sequence in recordings.values():
        sequence.sort(key=lambda row: (row["start_seconds"], row["end_seconds"], row["segment_id"]))
    split = report["split_by_subject"]
    support = [i for i, row in enumerate(clips) if row["subject_id"] in split["support"]]
    model = PrototypeClassifier()
    model.fit(vectors[support], [clips[i]["ground_truth"] for i in support])

    def replay(part):
        rows = report["seeds"]["0"][part]["predictions"]
        full = {row["clip_id"]: model.predict(vectors[indices[row["clip_id"]]], top_k=len(ACTIONS)) for row in rows}
        graph, _ = _intervene(rows, "all_support", full, previous, True, rules=kg, motion=motion["clips"])
        expected = tip["comparison"][part]["crop_head"]
        ranked = list(_replay_tip_head(graph, expected["interventions"]))
        if classification_metrics(ranked, ACTIONS)["confusion_matrix"] != expected["metrics"]["confusion_matrix"]:
            raise ValueError("The recovered baseline does not match the saved tip-head report")
        raw = {cid: ranking[0]["action"] for cid, ranking in full.items()}
        proposals = _proposals(ranked, raw, previous, recordings, motion["clips"])
        return ranked, proposals

    validation, evidence = replay("validation")
    grid, weights = {}, {}
    for rule in SINGLE_RULES:
        grid[rule] = {bonus: _apply(validation, evidence, {rule: bonus}) for bonus in BONUSES}
        weights[rule] = max(BONUSES, key=lambda bonus: (
            grid[rule][bonus]["metrics"]["macro_f1"], grid[rule][bonus]["metrics"]["accuracy"], -bonus))
    test, test_evidence = replay("test")
    summaries = {}
    for name, rows, proposals in (("validation", validation, evidence), ("test", test, test_evidence)):
        summaries[name] = {
            "baseline": _apply(rows, proposals, {}),
            **{rule: _apply(rows, proposals, {rule: .02}) for rule in SINGLE_RULES},
            "all_selected_on_validation": _apply(rows, proposals, weights),
        }
    data = {"split_by_subject": split, "tip_report_sha256": file_digest(tip_report),
            "motion_measurement_sha256": file_digest(motion_file), "ontology_sha256": kg["ontology_sha256"],
            "validation_grid": grid, "selected_bonuses": weights, "comparisons": summaries,
            "operator_check_pull_rule": _operator_check(clips, vectors, recordings)}
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "result.json", data)
    return data
