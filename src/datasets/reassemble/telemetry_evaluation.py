import json
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from src.common.artifacts import file_digest, source_identity, write_json
from src.common.evaluation import classification_metrics
from src.common.phase_rules import phase_support
from src.datasets.reassemble.knowledge import (
    ACTIONS, REMOVE_TELEMETRY_ONTOLOGY, REMOVE_TELEMETRY_PHASES,
    TELEMETRY_ONTOLOGY, TELEMETRY_PHASES, phase_ontology_digest,
)
from src.datasets.reassemble.telemetry import extract_telemetry
from src.datasets.reassemble.wrist_rgb import load_wrist_clips


BONUSES = (0.0, 0.02, 0.04, 0.08, 0.12, 0.16)
RULE_HISTORY_SECONDS = 2.0
CONTROL_BONUS = 0.08


def load_telemetry_rules(path):
    export = json.loads(Path(path).read_text(encoding="utf-8"))
    base_digest = phase_ontology_digest(TELEMETRY_ONTOLOGY)
    extended_digest = phase_ontology_digest(TELEMETRY_ONTOLOGY, REMOVE_TELEMETRY_ONTOLOGY)
    if (export.get("schema_version") != 1 or export.get("source") != "KnowRob"
            or export.get("ontology_sha256") not in (base_digest, extended_digest)):
        raise ValueError("Export the current rules with src.knowrob_queries --telemetry or --telemetry-remove")
    vocabulary = TELEMETRY_PHASES
    if export["ontology_sha256"] == extended_digest:
        vocabulary += REMOVE_TELEMETRY_PHASES
    rules = {}
    for row in export["phase_rules"]:
        phases, action = tuple(row["phases"]), row["action"]
        key = phases, action
        if (len(phases) != 2 or len(set(phases)) != 2 or not set(phases) <= set(vocabulary)
                or action not in ACTIONS or key in rules or len(row["queries"]) != 3):
            raise ValueError(f"Invalid telemetry rule {key}")
        rules[key] = row["queries"]
    if not rules:
        raise ValueError("No rules in the telemetry export")
    return rules


def _pair_report(plan_file, report_path, raw_dir, partition, rules, rgb_dir):
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    if (report.get("partition") != partition or report.get("source_plan_sha256") != file_digest(plan_file)
            or report.get("primary_variant") != "ordered_phases" or report.get("phase_source") != "wrist_rgb"):
        raise ValueError(f"Provide the matching REASSEMBLE ordered-KG {partition} report")
    plan, _, timeline = load_wrist_clips(plan_file, (partition,), rgb_dir)
    classes = plan["classes"]
    clips = {clip["clip_id"]: clip for clip in timeline if clip["ground_truth"] in classes}
    rows = report["predictions"]
    if (len(rows) != len(clips) or {row["clip_id"] for row in rows} != clips.keys()
            or any(any(row[key] != clips[row["clip_id"]][key]
                       for key in ("recording_id", "segment_id", "ground_truth"))
                   or {candidate["action"] for candidate in row["candidates"]} != set(classes)
                   for row in rows)):
        raise ValueError("The saved KG rankings do not match the fixed query windows")
    grouped = defaultdict(list)
    for clip in clips.values():
        grouped[clip["recording_id"]].append(clip)
    observations, sources, matches = Counter(), {}, {}
    include_remove = any(set(phases).intersection(REMOVE_TELEMETRY_PHASES) for phases, _ in rules)
    for step, (recording_id, windows) in enumerate(sorted(grouped.items()), start=1):
        path = Path(raw_dir) / f"{recording_id}.h5"
        sources[recording_id] = source_identity(path)
        events = extract_telemetry(path, windows, include_remove=include_remove)
        if source_identity(path) != sources[recording_id]:
            raise ValueError(f"The recording changed while reading telemetry: {recording_id}")
        observations.update(row["phase"] for row in events)
        times = [event["end"] for event in events]
        for clip in windows:
            start, end = clip["original_frame_times"][0], clip["original_frame_times"][-1]
            begin = bisect_left(times, start)
            past = bisect_left(times, start - RULE_HISTORY_SECONDS)
            through = bisect_right(times, end)
            current = [event for event in events[begin:through] if event.get("available_at", event["end"]) <= end]
            history = [event for event in events[past:begin] if event.get("available_at", event["end"]) <= end]
            _, matches[clip["clip_id"]] = phase_support(current, history, rules, RULE_HISTORY_SECONDS)
        print(f"{partition} | telemetria {step}/{len(grouped)} registrazioni | {len(matches)} finestre",
              flush=True)
    seed = str(report["prediction_seed"])
    baseline = classification_metrics(rows, classes)
    if baseline != report["by_seed"][seed]["ordered_phases"]["metrics"]:
        raise ValueError("Replayed baseline metrics differ from the saved report")
    config = {key: report[key] for key in ("source_plan_sha256", "action_checkpoint_sha256",
              "phase_checkpoint_sha256", "phase_rules_sha256", "confidence", "bonus", "history_seconds")}
    config["weights"] = report["macroaction_model"]["weights"]
    config["shots"] = report["macroaction_model"]["shots"]
    return {"rows": rows, "classes": classes, "matches": matches, "sources": sources, "observations": observations,
            "seed": seed, "baseline": baseline, "report_sha256": file_digest(report_path), "config": config}


def _replay(data, weights, *, details=False, reference=None):
    changed = corrected = regressed = 0
    corrected_classes, regressed_classes = Counter(), Counter()
    predictions = []
    for row in data["rows"]:
        matches = data["matches"][row["clip_id"]]
        ranked = []
        for candidate in row["candidates"]:
            action = candidate["action"]
            match = matches.get(action)
            phases = (candidate["phase_evidence"] or {}).get("phases", ())
            duplicates_lift = bool(match and "HeldObjectRising" in match["phases"] and "Lift" in phases)
            bonus = weights.get(action, 0.0) if match and not duplicates_lift else 0.0
            ranked.append({**candidate, "score": candidate["score"] + bonus, "telemetry_bonus": bonus,
                           "telemetry_evidence": match})
        ranked.sort(key=lambda candidate: candidate["score"], reverse=True)
        original = row["candidates"][0]["action"]
        initial = reference[row["clip_id"]] if reference is not None else original
        final, truth = ranked[0]["action"], row["ground_truth"]
        changed += initial != final
        if initial != truth and final == truth:
            corrected += 1
            corrected_classes[truth] += 1
        if initial == truth and final != truth:
            regressed += 1
            regressed_classes[truth] += 1
        predictions.append({**row, "candidates": ranked, "original_kg_top": original, "comparison_top": initial})
    result = {"metrics": classification_metrics(predictions, data["classes"]), "changed": changed,
              "corrected": corrected, "regressed": regressed,
              "corrected_by_class": corrected_classes, "regressed_by_class": regressed_classes}
    if details:
        result["predictions"] = predictions
    return result


def _summary(data, weights, fixed, prior):
    matches = Counter((action, row["ground_truth"]) for row in data["rows"]
                      for action in data["matches"][row["clip_id"]])
    baseline = data["baseline"]
    reference = None
    if prior is not None:
        replay = _replay(data, fixed, details=True)
        reference = {row["clip_id"]: row["candidates"][0]["action"] for row in replay["predictions"]}
        archived = {row["clip_id"]: row["candidates"][0]["action"] for row in prior["selected"]["predictions"]}
        if (data["report_sha256"] != prior["report_sha256"] or reference != archived
                or replay["metrics"] != prior["selected"]["metrics"]):
            raise ValueError("The fixed bonuses do not reproduce the prior comparison")
        baseline = replay["metrics"]
    control = {**dict.fromkeys(weights, CONTROL_BONUS), **fixed}
    return {"report_sha256": data["report_sha256"], "recordings": data["sources"],
            "observations": data["observations"], "baseline": baseline,
            "matches_by_action_and_label": [{"action": choice, "ground_truth": actual, "count": n}
                                            for (choice, actual), n in sorted(matches.items())],
            "selected": _replay(data, weights, details=True, reference=reference),
            "positive_bonus_control": _replay(data, control, reference=reference)}


def evaluate_telemetry(plan, raw_dir, validation_report, test_report, evidence, output, *, rgb_dir=None,
                       freeze_bonuses_from=None):
    """Fit bounded rule bonuses in validation and replay the paired held-out test."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    rules = load_telemetry_rules(evidence)
    prior = json.loads(Path(freeze_bonuses_from).read_text(encoding="utf-8")) if freeze_bonuses_from else None
    fixed = prior["selected_bonuses"] if prior is not None else {}
    actions = {action for _, action in rules}
    if not set(fixed) <= actions or not actions - fixed.keys():
        raise ValueError("The comparison needs an exported rule for each fixed bonus and a new bonus to evaluate")
    tuned = sorted(actions - fixed.keys())
    validation = _pair_report(plan, validation_report, raw_dir, "validation", rules, rgb_dir)
    grid = []
    for values in product(BONUSES, repeat=len(tuned)):
        weights = {**fixed, **dict(zip(tuned, values, strict=True))}
        replay = _replay(validation, weights)
        grid.append({"weights": weights, "macro_f1": replay["metrics"]["macro_f1"]})
    selected = max(grid, key=lambda row: (row["macro_f1"], -sum(row["weights"].values())))
    weights = selected["weights"]
    print(f"Bonus scelti in validazione | {weights} | Macro-F1 {selected['macro_f1']:.2%}", flush=True)
    test = _pair_report(plan, test_report, raw_dir, "test", rules, rgb_dir)
    if (validation["seed"] != test["seed"] or validation["config"] != test["config"]
            or set(validation["sources"]) & set(test["sources"])):
        raise ValueError("Use the same model configuration and support seed on disjoint recordings")
    result = {"prediction_seed": test["seed"], "rules_sha256": file_digest(evidence),
              "source_kg_config": test["config"], "history_seconds": RULE_HISTORY_SECONDS, "selected_bonuses": weights,
              "positive_control_bonus": CONTROL_BONUS, "validation_grid": grid, "fixed_bonuses": fixed,
              "prior_comparison_sha256": file_digest(freeze_bonuses_from) if prior is not None else None,
              "validation": _summary(validation, weights, fixed, prior["validation"] if prior is not None else None),
              "test": _summary(test, weights, fixed, prior["test"] if prior is not None else None)}
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result)
    for partition in ("validation", "test"):
        section = result[partition]
        for name in ("selected", "positive_bonus_control"):
            paired = section[name]
            scores = paired["metrics"]
            baseline = section["baseline"]
            print(f"{partition} | {name} | accuracy {baseline['accuracy']:.2%} -> {scores['accuracy']:.2%} | "
                  f"Macro-F1 {baseline['macro_f1']:.2%} -> {scores['macro_f1']:.2%} | "
                  f"{paired['corrected']} correzioni, {paired['regressed']} regressioni", flush=True)
    return result
