import json
from pathlib import Path

import numpy as np

from src.common.artifacts import file_digest, write_json
from src.datasets.baxter.audio import FEATURE_NAMES, extract_audio_features
from src.datasets.baxter.knowledge import baxter_rule_export
from src.common.evaluation import aggregate_f1_by_class, aggregate_metrics, classification_metrics
from src.common.linear_scores import ridge_scores
from src.common.phase_rules import action_comparison, phase_support


AUDIO_PHASE = "DropAcousticCue"
BONUS_OPTIONS = (0.0, 0.02, 0.04, 0.08, 0.16)


def _fit_audio_scores(matrix, truth, support):
    targets = truth[support]
    positive = float(targets.mean())
    if not 0 < positive < 1:
        raise ValueError("The support split must include drop and other actions")
    weights = np.where(targets, 0.5 / positive, 0.5 / (1 - positive))
    return ridge_scores(matrix, truth, support, weights=weights)


def _audio_metrics(truth, detected):
    tp = int(np.sum(detected & truth))
    fp = int(np.sum(detected & ~truth))
    fn = int(np.sum(~detected & truth))
    tn = len(truth) - tp - fp - fn
    return {"true_positive": tp, "false_positive": fp, "false_negative": fn, "true_negative": tn,
            "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0}


def evaluate_baxter_audio(rgb_report_path, output_path, *, archive_path=None, audio_features_path=None,
                          phase_rules_path=None):
    """Compare fixed RGB rankings with the same rankings plus acoustic KG evidence."""
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(output_path)
    if (archive_path is None) == (audio_features_path is None):
        raise ValueError("Provide either the source archive or a compatible audio cache")
    rgb_report_path = Path(rgb_report_path)
    report = json.loads(rgb_report_path.read_text(encoding="utf-8"))
    clips_path = rgb_report_path.with_name("clips.json")
    clips_digest = file_digest(clips_path)
    if clips_digest != report["clips_sha256"]:
        raise ValueError("The RGB report and its clip manifest do not match")
    clips = json.loads(clips_path.read_text(encoding="utf-8"))
    ids = [row["clip_id"] for row in clips]
    if len(set(ids)) != len(ids):
        raise ValueError("Baxter clip IDs must be unique")
    if archive_path is not None:
        source = Path(archive_path).stat()
        identity = source.st_size, source.st_mtime_ns
        if identity != (report["archive_size"], report["archive_mtime_ns"]):
            raise ValueError("The source archive differs from the original RGB run")
        audio = extract_audio_features(archive_path, ids)
        after = Path(archive_path).stat()
        if (after.st_size, after.st_mtime_ns) != identity:
            raise ValueError("The archive changed during audio extraction")
    else:
        cache = json.loads(Path(audio_features_path).read_text(encoding="utf-8"))
        audio = cache["clips"]
        if cache["clips_sha256"] != clips_digest or cache["features"] != list(FEATURE_NAMES) or set(audio) != set(ids):
            raise ValueError("The audio cache was generated for other clips or features")

    ontology = baxter_rule_export()
    if phase_rules_path is not None:
        exported = json.loads(Path(phase_rules_path).read_text(encoding="utf-8"))
        if exported != {**ontology, "source": "KnowRob"}:
            raise ValueError("The KnowRob export must match the current Baxter ontology")
        ontology = exported
    rules = {(tuple(rule["phases"]), rule["action"]): rule["queries"]
             for rule in ontology["phase_rules"] if rule["phases"] == [AUDIO_PHASE]}
    if set(rules) != {((AUDIO_PHASE,), "drop")}:
        raise ValueError("Expected the acoustic observation to support drop")

    splits = {name: set(objects) for name, objects in report["split_by_object"].items()}
    if set(splits) != {"support", "validation", "test"} or (
        len(set.union(*splits.values())) != sum(map(len, splits.values()))
        or {row["object_id"] for row in clips} != set.union(*splits.values())
    ):
        raise ValueError("Support, validation and test objects must be disjoint")
    partitions = {name: [i for i, row in enumerate(clips) if row["object_id"] in objects]
                  for name, objects in splits.items()}
    truth = np.array([clip["ground_truth"] == "drop" for clip in clips])
    matrix = np.array([audio[cid]["features"] for cid in ids], dtype=float)
    if matrix.shape != (len(ids), len(FEATURE_NAMES)) or not np.isfinite(matrix).all():
        raise ValueError("Invalid acoustic features")
    scores, model = _fit_audio_scores(matrix, truth, partitions["support"])
    validation = partitions["validation"]
    threshold = max(np.unique(scores[validation]), key=lambda value: (
        _audio_metrics(truth[validation], scores[validation] >= value)["f1"], value))
    detected = scores >= threshold
    observations = {}
    for i, cid in enumerate(ids):
        onset = audio[cid]["onset_seconds"]
        events = [{"phase": AUDIO_PHASE, "confidence": 1.0, "clip_id": cid, "onset_seconds_in_wav": onset,
                   "source": "audio"}] if detected[i] else []
        observations[cid] = phase_support(events, (), rules, 1)

    rankings = {"validation": {}, "test": {}}
    classes = report["class_order"]
    for partition, by_seed in rankings.items():
        reference = {clips[i]["clip_id"]: clips[i] for i in partitions[partition]}
        for seed, entry in report["seeds"].items():
            saved = entry[partition]["predictions"]
            if ({row["clip_id"] for row in saved} != reference.keys() or len(saved) != len(reference)
                    or any(row["ground_truth"] != reference[row["clip_id"]]["ground_truth"] for row in saved)):
                raise ValueError("Saved RGB rankings do not cover the expected labeled clips")
            by_seed[seed] = [{**row, "recording_id": row["trial_id"], "segment_id": row["clip_id"]} for row in saved]

    def comparisons(partition, bonus):
        return {seed: action_comparison(rows, observations, classes, bonus)
                for seed, rows in rankings[partition].items()}

    validation_grid = {}
    for bonus in BONUS_OPTIONS:
        trial = comparisons("validation", bonus)
        validation_grid[bonus] = aggregate_metrics([summary["metrics"] for summary, _ in trial.values()])
    bonus = max(BONUS_OPTIONS, key=lambda value: (validation_grid[value]["macro_f1"]["mean"], -value))

    result = {"rgb_report_sha256": file_digest(rgb_report_path), "clips_sha256": clips_digest,
              "phase_rules": ontology, "audio_features": FEATURE_NAMES, "audio_model": model,
              "audio_threshold": float(threshold), "bonus_before_single_phase_weight": bonus,
              "validation_bonus_grid": validation_grid, "partitions": {}}
    for partition, by_seed in rankings.items():
        indices = partitions[partition]
        fused = comparisons(partition, bonus)
        base_metrics = [classification_metrics(rows, classes) for rows in by_seed.values()]
        fused_metrics = [summary["metrics"] for summary, _ in fused.values()]
        result["partitions"][partition] = {
            "unit": "behavior_clip", "audio": _audio_metrics(truth[indices], detected[indices]),
            "rgb": aggregate_metrics(base_metrics), "rgb_kg_audio": aggregate_metrics(fused_metrics),
            "rgb_f1_by_class": aggregate_f1_by_class(base_metrics),
            "fused_f1_by_class": aggregate_f1_by_class(fused_metrics),
            "by_seed": {seed: summary for seed, (summary, _) in fused.items()},
            "detailed_seed": next(iter(fused)), "predictions": next(iter(fused.values()))[1],
            "audio_clip_scores": {ids[i]: {"score": float(scores[i]), "detected": bool(detected[i]),
                                           "onset_seconds_in_wav": audio[ids[i]]["onset_seconds"]}
                                  for i in indices},
        }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_path, result)
    return result
