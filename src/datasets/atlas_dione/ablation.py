"""Replay prototype and action-transition variants on the saved RGB embeddings."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.common.artifacts import file_digest, write_json
from src.common.evaluation import aggregate_f1_by_class, aggregate_metrics, classification_metrics
from src.common.prototype_classifier import PrototypeClassifier
from src.datasets.atlas_dione.annotations import ACTIONS
from src.datasets.atlas_dione.knowledge import load_rules


SPECIALIST_PAIRS = {frozenset((f"{family} Pick Up", f"{family} Pull Through")) for family in ("UVA", "Suture")}


def previous_clips(clips):
    """Find immediate neighbours within each recording, preserving barriers in the timeline."""
    recordings = defaultdict(list)
    for row in clips:
        recordings[row["recording_id"]].append(row)
    previous = {}
    for rows in recordings.values():
        rows.sort(key=lambda row: (row["start_seconds"], row["end_seconds"], row["segment_id"]))
        for earlier, current in zip(rows, rows[1:]):
            if (earlier["status"] == current["status"] == "unmarked"
                    and earlier["start_seconds"] < current["start_seconds"]
                    and earlier["end_seconds"] < current["end_seconds"]):
                previous[current["clip_id"]] = (earlier["clip_id"], current["start_seconds"] - earlier["end_seconds"])
    return previous


def specialize(candidates, all_support):
    """Replace the ordering within an eligible top-two pair using full-support similarities."""
    pair = frozenset(candidate["action"] for candidate in candidates[:2])
    if pair not in SPECIALIST_PAIRS:
        return candidates
    two = [candidate for candidate in all_support if candidate["action"] in pair]
    return [*two, *candidates[2:]]


def _boost_runner_up(candidates, rule):
    first, second, *rest = candidates
    second = {**second, "score": second["score"] + rule["bonus"], "kg_rule": rule["id"]}
    two = (second, first) if second["score"] > first["score"] else (first, second)
    return [*two, *rest], rule["bonus"]


def apply_transition(candidates, previous_action, gap, transitions=None):
    """Apply a retrieved transition if it supports the runner-up of the same family."""
    transitions = load_rules()["transitions"] if transitions is None else transitions
    first, second = candidates[:2]
    target = second["action"]
    if first["action"].split()[0] == target.split()[0]:
        for rule in transitions:
            if (rule["previous"] == previous_action and rule["action"] == target
                    and rule["min_gap"] <= gap < rule["max_gap"]):
                return _boost_runner_up(candidates, rule)
    return candidates, 0.0


def apply_motion_rule(candidates, evidence, rule):
    """Use only paired movements after camera compensation."""
    if evidence is None or rule["cue"] != "bothToolsActive":
        return candidates, 0.0
    first, second = candidates[:2]
    if (first["action"], second["action"]) != (rule["alternative"], rule["action"]):
        return candidates, 0.0
    both_active, paired = paired_motion_counts(evidence, rule["speed_threshold"])
    if paired >= rule["min_paired_steps"] and both_active / paired >= rule["min_fraction"]:
        return _boost_runner_up(candidates, rule)
    return candidates, 0.0


def paired_motion_counts(evidence, speed_threshold):
    both_active, paired = 0, 0
    intervals = np.diff(evidence["timestamps"])
    for seconds, steps in zip(intervals, evidence["movement_pixels"], strict=True):
        if seconds > 0 and all(side is not None and side[1] is not None for side in steps):
            paired += 1
            both_active += all(side[1] / seconds > speed_threshold for side in steps)
    return both_active, paired


def _intervene(rows, mode, full_rankings, previous, temporal, *, rules=None, motion=None):
    rules = load_rules() if rules is None else rules
    original = {row["clip_id"]: row["candidates"] for row in rows}
    raw = full_rankings if mode == "all_support" else original
    predictions, decisions = [], []
    for row in rows:
        cid = row["clip_id"]
        ranked = raw[cid]
        if mode == "specialist":
            ranked = specialize(ranked, full_rankings[cid])
        before_temporal = ranked[0]["action"]
        previous_id, previous_action, gap, bonus = None, None, None, 0.0
        if temporal and cid in previous:
            previous_id, gap = previous[cid]
            previous_action = raw[previous_id][0]["action"]
            ranked, bonus = apply_transition(ranked, previous_action, gap, rules["transitions"])
        motion_bonus = 0.0
        if motion is not None:
            for rule in rules["motion_rules"]:
                ranked, awarded = apply_motion_rule(ranked, motion.get(cid), rule)
                motion_bonus += awarded
        predictions.append({**row, "candidates": ranked})
        baseline = original[cid][0]["action"]
        if bonus or motion_bonus or before_temporal != baseline or ranked[0]["action"] != baseline:
            decisions.append({"clip_id": cid,
                              **({"ground_truth": row["ground_truth"]} if "ground_truth" in row else {}),
                              "baseline": baseline, "before_temporal": before_temporal,
                              "selected": ranked[0]["action"], "previous_clip_id": previous_id,
                              "previous_rgb_action": previous_action, "gap_seconds": gap, "bonus": bonus,
                              "motion_bonus": motion_bonus,
                              "rule_ids": [item["kg_rule"] for item in ranked if "kg_rule" in item]})
    return predictions, decisions


def _summary(runs, reference):
    metrics = [run["metrics"] for run in runs.values()]
    counts = Counter()
    for seed, run in runs.items():
        before = reference[seed]
        for old, new in zip(before, run["top1"], strict=True):
            counts["changed"] += old["action"] != new
            counts["corrected"] += old["action"] != old["truth"] and new == old["truth"]
            counts["regressed"] += old["action"] == old["truth"] and new != old["truth"]
    return {"metrics": aggregate_metrics(metrics), "f1_by_class": aggregate_f1_by_class(metrics),
            "counts_vs_rgb_10": dict(counts)}


def evaluate_ablation(baseline, output, *, no_overlap=False, verified_export=None, motion_file=None):
    baseline, output = Path(baseline), Path(output)
    if output.exists():
        raise FileExistsError(output)
    cached_report = baseline / "result.json"
    clips_path, vectors_path = baseline / "clips.json", baseline / "embeddings.npz"
    report = json.loads(cached_report.read_bytes())
    if (report["dataset"] != "ATLAS Dione" or report["class_order"] != list(ACTIONS)
            or report["shots"] != 10 or report["clips_sha256"] != file_digest(clips_path)
            or report["embeddings_sha256"] != file_digest(vectors_path)):
        raise ValueError("Expected the matching ATLAS Dione 10-shot RGB artifacts")
    clips = json.loads(clips_path.read_bytes())
    rules = load_rules(verified_export)
    motion = None
    if motion_file is not None:
        measurements = json.loads(Path(motion_file).read_bytes())
        motion = measurements["clips"]
        if (measurements["clip_manifest_sha256"] != report["clips_sha256"]
                or set(motion) != {row["clip_id"] for row in clips}
                or any(motion[row["clip_id"]]["timestamps"] != row["sampled_frame_times_seconds"] for row in clips)):
            raise ValueError("Movement measurements do not match the RGB clip manifest")
    with np.load(vectors_path) as cache:
        if cache["clip_ids"].tolist() != [row["clip_id"] for row in clips]:
            raise ValueError("Cached embedding IDs differ from the clip manifest")
        vectors = cache["embeddings"]
    split = report["split_by_subject"]
    support = [i for i, row in enumerate(clips) if row["subject_id"] in split["support"]]
    support_ids = {clips[i]["clip_id"] for i in support}
    if any(not set(run["support_clip_ids"]) <= support_ids for run in report["seeds"].values()):
        raise ValueError("Baseline support clips include held-out operators")
    labels = [clips[i]["ground_truth"] for i in support]
    prototype = PrototypeClassifier()
    prototype.fit(vectors[support], labels)
    previous = previous_clips([*clips, *report["excluded_annotations"]])
    if no_overlap:
        previous = {clip_id: link for clip_id, link in previous.items() if link[1] >= 0}
    results = {}
    for partition in ("validation", "test"):
        full = {row["clip_id"]: prototype.predict(vectors[i], top_k=len(ACTIONS))
                for i, row in enumerate(clips) if row["subject_id"] in split[partition]}
        references = {}
        output_runs = defaultdict(dict)
        for seed, run in report["seeds"].items():
            rows = run[partition]["predictions"]
            if len(rows) != len(full) or {row["clip_id"] for row in rows} != full.keys():
                raise ValueError(f"Cached ranking coverage differs from the {partition} clip manifest")
            references[seed] = [{"action": row["candidates"][0]["action"], "truth": row["ground_truth"]}
                                for row in rows]
            variants = [(f"{mode}_temporal" if temporal else mode, mode, temporal, None)
                        for mode in ("rgb_10", "specialist", "all_support") for temporal in (False, True)]
            if motion is not None:
                variants.append(("all_support_temporal_motion", "all_support", True, motion))
            for name, mode, temporal, movement in variants:
                predictions, decisions = _intervene(rows, mode, full, previous, temporal, rules=rules, motion=movement)
                output_runs[name][seed] = {
                    "metrics": {**classification_metrics(predictions, ACTIONS), "unit": "annotated_segment"},
                    "top1": [row["candidates"][0]["action"] for row in predictions], "interventions": decisions,
                }
        results[partition] = {
            "clip_ids_by_seed": {seed: [row["clip_id"] for row in run[partition]["predictions"]]
                                 for seed, run in report["seeds"].items()},
            "variants": {variant: {**_summary(runs, references), "seeds": runs}
                         for variant, runs in output_runs.items()},
        }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "result.json", {
        "dataset": report["dataset"], "unit": "annotated_segment", "class_order": ACTIONS,
        "rgb_report_sha256": file_digest(cached_report), "clips_sha256": report["clips_sha256"],
        "embeddings_sha256": report["embeddings_sha256"], "split_by_subject": split,
        "full_support_counts": Counter(labels), "full_support_clip_ids": sorted(support_ids),
        "specialist_pairs": [sorted(pair) for pair in sorted(SPECIALIST_PAIRS, key=sorted)],
        "knowledge": rules, "motion_measurements_sha256": file_digest(motion_file) if motion is not None else None,
        "transition_overlap_allowed": not no_overlap, "results": results,
    })
    return results
