import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from src.common.artifacts import file_digest, write_json
from src.common.evaluation import aggregate_f1_by_class, aggregate_metrics, classification_metrics
from src.common.linear_scores import ridge_scores
from src.common.phase_rules import phase_adjustment, phase_support
from src.datasets.baxter.audio_evaluation import AUDIO_PHASE
from src.datasets.baxter.knowledge import baxter_rule_export
from src.datasets.baxter.media import STATE_STREAMS, read_cache_manifest
from src.datasets.baxter.pilot import load_pilot
from src.datasets.baxter.telemetry import telemetry_evidence


VESSEL_LABELS = ("bottle", "cup", "bowl")
BASE_GRID = (0.0, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64)


def object_features(entry):
    """Summarize vessel detections, including motion of the most confident boxes."""
    features = []
    for label in VESSEL_LABELS:
        boxes = [max((box for box in frame["boxes"] if box["label"] == label),
                     key=lambda box: box["score"], default=None) for frame in entry["frames"]]
        present = [box for box in boxes if box]
        features.extend((len(present) / len(boxes), max((box["score"] for box in present), default=0)))
        if not present:
            features.extend((0, 0, 0, 0, 0))
            continue
        dimensions = [entry["width"], entry["height"]] * 2
        coords = np.array([box["xyxy"] for box in present]) / dimensions
        centers = (coords[:, :2] + coords[:, 2:]) / 2
        size = np.prod(coords[:, 2:] - coords[:, :2], axis=1)
        features.extend((*np.ptp(centers, axis=0), *(centers[-1] - centers[0]), np.mean(size)))
    return features


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def evaluate_ablation(rgb_path, media_path, yolo_path, audio_path, rules_path, output_path):
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(output_path)
    report, clips, splits = load_pilot(rgb_path)
    rgb_digest = file_digest(rgb_path)
    classes = report["class_order"]
    annotations = {clip["clip_id"]: clip for clip in clips}
    ids = list(annotations)
    index = {cid: i for i, cid in enumerate(ids)}
    detections = _read(yolo_path)
    audio = _read(audio_path)
    knowledge = _read(rules_path)
    if knowledge != {**baxter_rule_export(), "source": "KnowRob"}:
        raise ValueError("Use the KnowRob export for this ontology")
    if (detections["clips_sha256"] != report["clips_sha256"] or set(detections["clips"]) != set(ids)
            or audio["clips_sha256"] != report["clips_sha256"] or audio["rgb_report_sha256"] != rgb_digest):
        raise ValueError("The supplementary observations belong to another pilot")
    rules = {(tuple(rule["phases"]), rule["action"]): rule["queries"] for rule in knowledge["phase_rules"]}

    with ZipFile(media_path) as media:
        manifest = read_cache_manifest(media, report)
        events = {}
        for cid in ids:
            files = manifest["state_files"][cid]
            gripper, endpoint = [json.loads(media.read(files[name])) for name in STATE_STREAMS]
            events[cid] = telemetry_evidence(gripper, endpoint, cid)
    matches = {cid: phase_support(events[cid], (), rules, 15.0) for cid in ids}
    audio_match = {}
    for partition in ("validation", "test"):
        states = audio["partitions"][partition]["audio_clip_scores"]
        if set(states) != {ids[i] for i in splits[partition]}:
            raise ValueError(f"Audio clip IDs differ in {partition}")
        for cid, row in states.items():
            obs = {"phase": AUDIO_PHASE, "confidence": 1.0, "source": "audio",
                   "onset_seconds_in_wav": row["onset_seconds_in_wav"], "clip_id": cid}
            audio_match[cid] = phase_support([obs] if row["detected"] else [], (), rules, 1.0)[0]

    matrix = np.asarray([object_features(detections["clips"][cid]) for cid in ids])
    targets = np.eye(len(classes))[[classes.index(annotations[cid]["ground_truth"]) for cid in ids]]
    object_scores, object_model = ridge_scores(matrix, targets, splits["support"])
    object_scores = np.clip(object_scores, 0.0, 1.0)
    object_scores[~matrix.any(axis=1)] = 0.0
    primary = {"validation": {}, "test": {}}
    for partition, by_seed in primary.items():
        expected = {ids[i] for i in splits[partition]}
        for seed, source in report["seeds"].items():
            rows = source[partition]["predictions"]
            if ({row["clip_id"] for row in rows} != expected or len(rows) != len(expected)
                    or any(row["ground_truth"] != annotations[row["clip_id"]]["ground_truth"] for row in rows)):
                raise ValueError(f"RGB pilot predictions differ in {partition}, seed {seed}")
            by_seed[seed] = rows

    def evaluate(partition, weights, *, keep_rows=False):
        ws, wo, wy, wa = weights
        metrics = []
        corrected = regressed = changed = 0
        details = []
        for seed, rows in primary[partition].items():
            predictions = []
            for row in rows:
                cid = row["clip_id"]
                single, ordered = matches[cid]
                rank = []
                for candidate in row["candidates"]:
                    action = candidate["action"]
                    phase_bonus, _ = phase_adjustment(single.get(action), ordered.get(action), ws, wo)
                    object_bonus = wy * object_scores[index[cid], classes.index(action)]
                    audio_bonus = wa * 0.5 * audio_match[cid].get(action, {}).get("weight", 0.0)
                    rank.append({**candidate, "score": candidate["score"] + phase_bonus + object_bonus + audio_bonus,
                                 "kg_bonus": phase_bonus, "yolo_bonus": float(object_bonus),
                                 "audio_bonus": audio_bonus})
                rank.sort(key=lambda candidate: candidate["score"], reverse=True)
                previous, current, expected = row["candidates"][0]["action"], rank[0]["action"], row["ground_truth"]
                changed += current != previous
                corrected += previous != expected and current == expected
                regressed += previous == expected and current != expected
                predictions.append({**row, "candidates": rank})
            metrics.append(classification_metrics(predictions, classes))
            if keep_rows and seed == next(iter(primary[partition])):
                details = predictions
        return {
            "metrics": aggregate_metrics(metrics), "f1_by_class": aggregate_f1_by_class(metrics),
            "corrected": corrected, "regressed": regressed, "changed": changed,
            "detailed_seed_predictions": details,
        }

    weights = {"rgb": (0.0, 0.0, 0.0, 0.0)}
    grids = {}

    def tune(stage, parent, column):
        candidates = {}
        for bonus in BASE_GRID:
            values = list(weights[parent])
            values[column] = bonus
            summary = evaluate("validation", values)
            candidates[bonus] = summary["metrics"]["macro_f1"]["mean"]
        selected = max(candidates, key=lambda value: (candidates[value], -value))
        values = list(weights[parent])
        values[column] = selected
        weights[stage] = tuple(values)
        grids[stage] = candidates

    tune("rgb_kg_single", "rgb", 0)
    tune("rgb_kg_ordered", "rgb_kg_single", 1)
    tune("rgb_kg_yolo", "rgb_kg_ordered", 2)
    tune("rgb_kg_yolo_audio", "rgb_kg_yolo", 3)
    tune("rgb_yolo_only", "rgb", 2)
    tune("rgb_audio_only", "rgb", 3)
    # Predeclared sensitivity controls to measure a positive contribution even when validation selects zero.
    weights["rgb_kg_ordered_fixed"] = (weights["rgb_kg_single"][0], 0.08, 0.0, 0.0)
    weights["rgb_kg_ordered_yolo_fixed"] = (*weights["rgb_kg_ordered"][:2], 0.08, 0.0)
    weights["rgb_kg_ordered_audio_fixed"] = (*weights["rgb_kg_ordered"][:2], 0.0, 0.08)
    result = {"rgb_report_sha256": rgb_digest, "clips_sha256": report["clips_sha256"],
              "yolo_report_sha256": file_digest(yolo_path), "audio_report_sha256": file_digest(audio_path),
              "phase_rules": knowledge, "object_labels": VESSEL_LABELS, "object_model": object_model,
              "weights_order": ["single", "ordered", "yolo", "audio"], "validation_grid": grids,
              "results": {}}
    for part in primary:
        phase_counts = Counter(event["phase"] for i in splits[part] for event in events[ids[i]])
        matched_rules = Counter((tuple(evidence["phases"]), action) for i in splits[part]
                                for group in matches[ids[i]] for action, evidence in group.items())
        result["results"][part] = {
            "count": len(splits[part]), "yolo_clip_coverage": int(matrix[splits[part]].any(axis=1).sum()),
            "phase_counts": phase_counts,
            "matched_rules": [{"phases": phases, "action": action, "clips": count}
                              for (phases, action), count in sorted(matched_rules.items())],
            "stages": {stage: {"weights": values, **evaluate(part, values, keep_rows=True)}
                       for stage, values in weights.items()}}
        for stage, summary in result["results"][part]["stages"].items():
            metrics = summary["metrics"]
            print(f"{part} | {stage} | accuracy {metrics['accuracy']['mean']:.2%} | "
                  f"Macro-F1 {metrics['macro_f1']['mean']:.2%} | {summary['weights']}", flush=True)
    result["telemetry_evidence"] = events
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_path, result)
    return result
