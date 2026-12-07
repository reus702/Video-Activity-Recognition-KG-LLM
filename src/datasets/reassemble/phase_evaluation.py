import json
import math
from collections import defaultdict, deque
from pathlib import Path

from src.common.evaluation import aggregate_metrics, classification_metrics
from src.common.phase_rules import action_comparison, phase_support
from src.datasets.reassemble.knowledge import ACTIONS, PHASES, phase_ontology_digest


def load_phase_rules(evidence_path):
    evidence = json.loads(Path(evidence_path).read_text(encoding="utf-8"))
    if (evidence.get("schema_version") != 1 or evidence.get("source") != "KnowRob"
            or evidence.get("ontology_sha256") != phase_ontology_digest()):
        raise ValueError("Export the current phase ontology with src.knowrob_queries --phases")
    rules = {}
    for row in evidence["phase_rules"]:
        phases = tuple(row["phases"])
        key = phases, row["action"]
        if (len(phases) not in (1, 2) or len(set(phases)) != len(phases)
                or any(phase not in PHASES for phase in phases) or row["action"] not in ACTIONS
                or key in rules or len(row["queries"]) != (1 if len(phases) == 1 else 3)):
            raise ValueError(f"Invalid phase evidence rule {key}")
        rules[key] = row["queries"]
    if {len(phases) for phases, _ in rules} != {1, 2}:
        raise ValueError("Expected both single-phase and ordered phase rules")
    return rules


def sampled_cells(clip):
    """Align the two R(2+1)D temporal features with two groups of eight RGB samples."""
    times = clip["original_frame_times"]
    if len(times) != 16 or not all(map(math.isfinite, times)) or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError(f"Expected 16 increasing RGB sample timestamps for {clip['clip_id']}")
    return times[:8], times[8:]


def local_phase_evidence(clip, cells):
    return [{"phase": phase, "start": times[0], "end": times[-1], "confidence": confidence,
             "clip_id": clip["clip_id"], "available_at": clip["original_frame_times"][-1]}
            for times, scores in zip(sampled_cells(clip), cells, strict=True)
            for phase, confidence in scores.items()]


def collect_phase_support(clips, cell_scores, rules, history_seconds):
    if not math.isfinite(history_seconds) or history_seconds <= 0:
        raise ValueError("History duration must be positive and finite")
    seen = defaultdict(deque)
    supports = {}
    ordered = sorted(clips, key=lambda c: (c["recording_id"], c["original_frame_times"][-1], c["clip_id"]))
    for clip in ordered:
        clip_id = clip["clip_id"]
        history = seen[clip["recording_id"]]
        current = local_phase_evidence(clip, cell_scores[clip_id])
        earliest = clip["original_frame_times"][0] - history_seconds
        while history and history[0][0] < earliest:
            history.popleft()
        past = [event for _, observations in history for event in observations]
        supports[clip_id] = phase_support(current, past, rules, history_seconds)
        history.append((clip["original_frame_times"][-1], current))
    return supports


def compare_phase_rankings(rankings, clips, cell_scores, classes, rules, bonus, history_seconds):
    """Compare RGB and phase rules on the same queries, using an already prepared video timeline.

    Rankings map each support seed to RGB candidate rows. The timeline includes any
    unlabeled windows used as context. Cell scores contain thresholded phase confidence
    dictionaries per clip. The caller supplies the dataset's classes and exported rules.
    """
    if not rankings:
        raise ValueError("Provide RGB rankings for at least one seed")
    prediction_seed = next(iter(rankings))
    query_metadata = ("recording_id", "segment_id", "ground_truth")
    expected_queries = {row["clip_id"]: tuple(row[key] for key in query_metadata)
                        for row in rankings[prediction_seed]}
    supports = collect_phase_support(clips, cell_scores, rules, history_seconds)
    detailed_predictions = []
    by_seed = {}
    for seed, visual in rankings.items():
        if (len(visual) != len(expected_queries)
                or {row["clip_id"]: tuple(row[key] for key in query_metadata) for row in visual} != expected_queries):
            raise ValueError("All seeds must evaluate the same distinct clips and labels")
        singles, _ = action_comparison(visual, supports, classes, bonus)
        ordered, predictions = action_comparison(visual, supports, classes, bonus, True)
        by_seed[seed] = {"video": classification_metrics(visual, classes),
                         "single_phases": singles, "ordered_phases": ordered}
        if seed == prediction_seed:
            for prediction in predictions:
                single, sequence = supports[prediction["clip_id"]]
                prediction["phase_rule_matches"] = {"single": single, "ordered": sequence}
            detailed_predictions = predictions

    result = {"primary_variant": "ordered_phases", "prediction_seed": prediction_seed,
              "predictions": detailed_predictions, "by_seed": by_seed,
              "video": aggregate_metrics([row["video"] for row in by_seed.values()])}
    for variant in ("single_phases", "ordered_phases"):
        rows = [row[variant] for row in by_seed.values()]
        result[variant] = {"metrics": aggregate_metrics([row["metrics"] for row in rows]),
                           **{key: sum(row[key] for row in rows) for key in
                              ("corrected", "regressed", "changed", "errors_favoring_true_action")},
                           "rule_coverage_per_seed": rows[0]["rule_coverage"]}
    return result
