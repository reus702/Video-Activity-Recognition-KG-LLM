import json
import math
from collections import defaultdict, deque
from pathlib import Path

from src.batch import write_json
from src.evaluation import classification_metrics
from src.experiment import file_digest
from src.knowrob_queries import ACTIONS, PHASES, phase_ontology_digest
from src.phase_data import annotated_cells, load_phase_targets, sampled_cells
from src.wrist_rgb import load_wrist_clips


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


def local_phase_evidence(clip, cells):
    return [{"phase": phase, "start": times[0], "end": times[-1], "confidence": confidence,
             "clip_id": clip["clip_id"], "available_at": clip["original_frame_times"][-1]}
            for times, scores in zip(sampled_cells(clip), cells, strict=True)
            for phase, confidence in scores.items()]


def phase_support(current, history, rules, history_seconds):
    """Match only positive evidence with an ordered, non-overlapping prefix."""
    singles, sequences = {}, {}
    available_prefixes = (*history, *current)
    for (phases, action), queries in rules.items():
        for last in current:
            if last["phase"] != phases[-1]:
                continue
            observations = [last]
            weight = last["confidence"]
            if len(phases) == 2:
                earlier = [event for event in available_prefixes if event["phase"] == phases[0]
                           and 0 < last["start"] - event["end"] <= history_seconds]
                if not earlier:
                    continue
                first = max(earlier, key=lambda event: (event["confidence"], event["end"]))
                observations.insert(0, first)
                weight = min(weight, first["confidence"])
            choice = singles if len(phases) == 1 else sequences
            if action not in choice or weight > choice[action]["weight"]:
                choice[action] = {"weight": weight, "phases": list(phases), "queries": queries,
                                  "observations": observations}
    return singles, sequences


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


def rerank_phases(candidates, singles, sequences, bonus, use_order):
    ranked = []
    for candidate in candidates:
        action = candidate["action"]
        single, sequence = singles.get(action), sequences.get(action) if use_order else None
        single_weight = 0.5 * single["weight"] if single else 0.0
        sequence_weight = sequence["weight"] if sequence else 0.0
        weight = max(single_weight, sequence_weight)
        evidence = sequence if sequence_weight > single_weight else single
        ranked.append({**candidate, "score": candidate["score"] + bonus * weight,
                       "phase_bonus": bonus * weight, "phase_evidence": evidence})
    return sorted(ranked, key=lambda candidate: candidate["score"], reverse=True)


def action_comparison(visual_rows, supports, classes, bonus, use_order=False):
    predictions = []
    counts = {"corrected": 0, "regressed": 0, "changed": 0, "rule_coverage": 0,
              "errors_favoring_true_action": 0}
    for row in visual_rows:
        cid = row["clip_id"]
        before = row["candidates"]
        ranked = rerank_phases(before, *supports[cid], bonus, use_order)
        old, new, truth = before[0]["action"], ranked[0]["action"], row["ground_truth"]
        counts["changed"] += old != new
        counts["corrected"] += old != truth and new == truth
        counts["regressed"] += old == truth and new != truth
        counts["rule_coverage"] += any(candidate["phase_bonus"] for candidate in ranked)
        adjustments = {candidate["action"]: candidate["phase_bonus"] for candidate in ranked}
        counts["errors_favoring_true_action"] += old != truth and adjustments[truth] > adjustments[old]
        predictions.append({"recording_id": row["recording_id"], "clip_id": cid, "segment_id": row["segment_id"],
                            "ground_truth": truth, "candidates": ranked, "visual_top1": old})
    return {"metrics": classification_metrics(predictions, classes), **counts}, predictions


def phase_oracle(plan_path, action_run, targets_path, evidence_path, output_path, bonuses,
                 history_seconds=6.0, rgb_dir=None):
    """Use annotated phases in a validation diagnostic before any subaction training."""
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"Phase oracle result already exists: {output_path}")
    if not bonuses or len(bonuses) != len(set(bonuses)) or any(not 0 < bonus <= 1 for bonus in bonuses):
        raise ValueError("Use distinct score bonuses in (0, 1]")
    plan, _, clips = load_wrist_clips(plan_path, ("validation",), rgb_dir)
    targets = load_phase_targets(targets_path, plan_path, plan)
    candidates_path = Path(action_run) / "validation_predictions.json"
    run = json.loads((Path(action_run) / "run.json").read_text(encoding="utf-8"))
    summary = json.loads((Path(action_run) / "summary.json").read_text(encoding="utf-8"))
    if (not summary["complete"] or run["source_plan_sha256"] != file_digest(plan_path)
            or run["classes"] != plan["classes"]):
        raise ValueError("Action run must come from the same wrist validation split")
    visual = json.loads(candidates_path.read_text(encoding="utf-8"))
    expected = {clip["clip_id"]: clip for clip in clips if clip["ground_truth"] in plan["classes"]}
    if len(visual) != len(expected) or {row["clip_id"] for row in visual} != expected.keys():
        raise ValueError("Use the action run covering all labeled wrist validation clips")
    for row in visual:
        clip = expected[row["clip_id"]]
        if any(row[key] != clip[key] for key in ("recording_id", "segment_id", "ground_truth", "original_frame_times")):
            raise ValueError(f"Saved predictions differ from the wrist timeline for {row['clip_id']}")

    rules = load_phase_rules(evidence_path)
    cells = {clip["clip_id"]: [{name: 1.0 for name in cell["phases"]}
                              for cell in annotated_cells(clip, targets[clip["recording_id"]]["events"])]
             for clip in clips}
    supports = collect_phase_support(clips, cells, rules, history_seconds)
    classes = plan["classes"]
    comparisons = []
    for bonus in bonuses:
        single, _ = action_comparison(visual, supports, classes, bonus)
        ordered, _ = action_comparison(visual, supports, classes, bonus, True)
        comparisons.append({"bonus": bonus, "single_phases": single, "ordered_phases": ordered})
    result, predictions = action_comparison(visual, supports, classes, bonuses[0], True)
    details = [row for row in predictions if row["visual_top1"] != row["candidates"][0]["action"]
               or row["ground_truth"] != row["visual_top1"]]
    report = {"schema_version": 1, "partition": "validation", "phase_source": "annotated_rgb_samples",
              "source_plan_sha256": file_digest(plan_path), "targets_sha256": file_digest(targets_path),
              "visual_predictions_sha256": file_digest(candidates_path),
              "phase_rules_sha256": file_digest(evidence_path), "history_seconds": history_seconds,
              "video": classification_metrics(visual, classes), "comparisons": comparisons,
              "detail_bonus": bonuses[0], "detail_result": result, "audit": details}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_path, report)
    return report
