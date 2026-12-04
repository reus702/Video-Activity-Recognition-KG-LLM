import json
import math
from collections import defaultdict, deque
from pathlib import Path

from src.evaluation import classification_metrics
from src.knowrob_queries import ACTIONS, PHASES, phase_ontology_digest
from src.phase_data import sampled_cells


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
