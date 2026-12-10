"""Paired macroaction ablation with measured or video-predicted Baxter cues."""

import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from src.common.artifacts import file_digest, source_identity, write_json
from src.common.evaluation import aggregate_f1_by_class, aggregate_metrics, classification_metrics
from src.common.feature_extraction import VIDEO_WEIGHTS, VideoFeatureExtractor
from src.common.phase_rules import phase_adjustment, phase_support
from src.datasets.baxter.knowledge import graph_rules
from src.datasets.baxter.media import STATE_STREAMS, read_cache_manifest, read_frames
from src.datasets.baxter.pilot import load_pilot
from src.datasets.baxter.rgb import CAMERA, FRAME_COUNT
from src.datasets.baxter.sensor_evaluation import BASE_GRID
from src.datasets.baxter.telemetry import _time, telemetry_evidence
from src.datasets.baxter.visual_cues import SENSOR_CUES, clip_observations, cue_metrics, cue_scores, cue_targets, fit_cue_head


def _read_inputs(rgb_path, sensor_path, media_path):
    report, clips, splits = load_pilot(rgb_path)
    sensor = json.loads(sensor_path.read_bytes())
    rgb_digest = file_digest(rgb_path)
    if (sensor["rgb_report_sha256"] != rgb_digest or sensor["clips_sha256"] != report["clips_sha256"]
            or report["camera"] != CAMERA or report["weights"] != str(VIDEO_WEIGHTS)):
        raise ValueError("Use the original Kinetics Baxter head-camera pilot and its paired sensor report")
    embedding_path = rgb_path.with_name("embeddings.npz")
    embedding_digest = file_digest(embedding_path)
    if embedding_digest != report["embeddings_sha256"]:
        raise ValueError("The Baxter embedding cache differs from the original pilot")
    ids = [row["clip_id"] for row in clips]
    with np.load(embedding_path) as cached:
        embeddings = cached["embeddings"]
        if cached["clip_ids"].tolist() != ids or embeddings.shape != (len(ids), 512):
            raise ValueError("Embedding order or dimensions differ from the clip manifest")

    events, offsets = {}, []
    media_identity = source_identity(media_path)
    with ZipFile(media_path) as media:
        manifest = read_cache_manifest(media, report)
        for clip in clips:
            cid = clip["clip_id"]
            files = manifest["state_files"][cid]
            gripper, endpoint = [json.loads(media.read(files[name])) for name in STATE_STREAMS]
            events[cid] = telemetry_evidence(gripper, endpoint, cid)
            if events[cid] != sensor["telemetry_evidence"][cid]:
                raise ValueError(f"Sensor cue extraction differs from the verified replay for {cid}")
            offsets.append(min(_time(row["timestamp"]) for row in gripper) - float(clip["start_timestamp"]))
    if source_identity(media_path) != media_identity:
        raise ValueError("Baxter media cache changed during extraction")
    metadata = {"rgb_report_sha256": rgb_digest, "clips_sha256": report["clips_sha256"],
                "embeddings_sha256": embedding_digest, "sensor_report_sha256": file_digest(sensor_path),
                "media": media_identity, "camera": CAMERA, "encoder_weights": str(VIDEO_WEIGHTS),
                "frames_per_clip": FRAME_COUNT, "video_and_sensor_clock_start_delta_seconds": {
                    "min": min(offsets), "median": float(np.median(offsets)), "max": max(offsets)},
                "split_by_object": report["split_by_object"],
                "clip_ids": {part: [ids[i] for i in indices] for part, indices in splits.items()}}
    return report, clips, splits, embeddings, sensor, events, metadata


def evaluate_cue_rankings(report, clips_by_id, expected_ids, partition, matches, weights, *, details=False):
    by_seed, changes = {}, Counter()
    detailed_rows = []
    for seed, entry in report["seeds"].items():
        rows = entry[partition]["predictions"]
        if len(rows) != len(expected_ids) or {row["clip_id"] for row in rows} != expected_ids:
            raise ValueError(f"RGB pilot queries differ for {partition}/{seed}")
        predictions = []
        for row in rows:
            cid = row["clip_id"]
            singles, ordered = matches[cid]
            if row["ground_truth"] != clips_by_id[cid]["ground_truth"]:
                raise ValueError(f"RGB pilot label differs from the manifest for {cid}")
            ranking = []
            for candidate in row["candidates"]:
                action = candidate["action"]
                bonus, evidence = phase_adjustment(singles.get(action), ordered.get(action), *weights)
                ranking.append({**candidate, "score": candidate["score"] + bonus,
                                "kg_bonus": bonus, "rule": evidence})
            ranking.sort(key=lambda candidate: candidate["score"], reverse=True)
            rgb_top, kg_top, truth = row["candidates"][0]["action"], ranking[0]["action"], row["ground_truth"]
            changes["changed"] += rgb_top != kg_top
            changes["corrected"] += rgb_top != truth and kg_top == truth
            changes["regressed"] += rgb_top == truth and kg_top != truth
            changes["coverage"] += any(candidate["kg_bonus"] > 0 for candidate in ranking)
            predictions.append({**row, "visual_top1": rgb_top, "candidates": ranking})
            if details and (seed == "0" or rgb_top != kg_top):
                detailed_rows.append({"seed": seed, **predictions[-1]})
        by_seed[seed] = {**classification_metrics(predictions, report["class_order"]), "unit": "clip"}
    metrics = list(by_seed.values())
    return {"metrics": aggregate_metrics(metrics), "f1_by_class": aggregate_f1_by_class(metrics),
            "by_seed": by_seed, "changes_vs_rgb": dict(changes), "predictions": detailed_rows}


def _tune(evaluate, visual_matches, sensor_matches):
    grid = {}

    def select(name, matches, weight_options):
        grid[name] = [{"weights": weights, "macro_f1": evaluate("validation", matches, weights)["metrics"]["macro_f1"]["mean"]}
                      for weights in weight_options]
        return max(grid[name], key=lambda row: (row["macro_f1"], *(-value for value in row["weights"])))["weights"]

    visual = select("rgb_kg_visual", visual_matches, [(bonus, 0.0) for bonus in BASE_GRID])
    sensor_single = select("rgb_kg_sensor_single", sensor_matches, [(bonus, 0.0) for bonus in BASE_GRID])
    sensor_ordered = select("rgb_kg_sensor_ordered", sensor_matches,
                            [(sensor_single[0], bonus) for bonus in BASE_GRID])
    return {"rgb": (visual_matches, (0.0, 0.0)), "rgb_kg_visual": (visual_matches, visual),
            "rgb_kg_sensor_single": (sensor_matches, sensor_single),
            "rgb_kg_sensor_ordered": (sensor_matches, sensor_ordered)}, grid


def train_and_evaluate(rgb_path, sensor_path, media_path, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    report, clips, splits, embeddings, sensor, measured, metadata = _read_inputs(
        Path(rgb_path), Path(sensor_path), Path(media_path))
    print(f"Baxter | verified paired RGB and telemetry for {len(clips)} clips | "
          + " / ".join(f"{part} {len(indices)}" for part, indices in splits.items()), flush=True)
    rules = graph_rules(sensor["phase_rules"])
    active = {key: queries for key, queries in rules.items()
              if set(key[0]) <= set(SENSOR_CUES) and key[1] in report["class_order"]}
    ids = [row["clip_id"] for row in clips]
    targets = np.asarray([cue_targets(measured[cid]) for cid in ids], dtype=np.float32)
    torch.set_num_threads(min(torch.get_num_threads(), 2))
    head, training_grid = fit_cue_head(embeddings, targets, splits["support"], splits["validation"])
    scores = cue_scores(embeddings, head)
    observations = {cid: clip_observations(score, head["threshold"], 0.0,
                                          float(row["end_timestamp"]) - float(row["start_timestamp"]))
                    for cid, score, row in zip(ids, scores, clips, strict=True)}
    single_rules = {key: queries for key, queries in active.items() if len(key[0]) == 1}
    visual_matches = {cid: phase_support(events, (), single_rules, 15.0) for cid, events in observations.items()}
    sensor_matches = {cid: phase_support(events, (), active, 15.0) for cid, events in measured.items()}
    clips_by_id = {clip["clip_id"]: clip for clip in clips}

    def evaluate(partition, matches, weights, *, details=False):
        return evaluate_cue_rankings(report, clips_by_id, set(metadata["clip_ids"][partition]), partition,
                                     matches, weights, details=details)

    stages, bonus_grid = _tune(evaluate, visual_matches, sensor_matches)
    result = {"schema_version": 1, "provenance": metadata, "training_grid": training_grid,
              "cue_threshold": head["threshold"], "validation_bonus_grid": bonus_grid,
              "weights_order": ["single", "ordered"], "phase_rules": sensor["phase_rules"],
              "sensor_rules": [{"phases": phases, "action": action, "queries": queries}
                               for (phases, action), queries in active.items()],
              "visual_rule_scope": "single_in_clip", "results": {}}
    for part in ("validation", "test"):
        indices = splits[part]
        summary = {"cue_metrics": cue_metrics(targets[indices], scores[indices] >= head["threshold"]), "stages": {}}
        print(f"{part} | cue Macro-F1 {summary['cue_metrics']['macro_f1']:.2%}", flush=True)
        for stage, (matches, weights) in stages.items():
            measured_stage = evaluate(part, matches, weights, details=True)
            summary["stages"][stage] = {"weights": weights, **measured_stage}
            metrics, change = measured_stage["metrics"], measured_stage["changes_vs_rgb"]
            print(f"{part} | {stage} | accuracy {metrics['accuracy']['mean']:.2%} | "
                  f"Macro-F1 {metrics['macro_f1']['mean']:.2%} | +{change['corrected']} / -{change['regressed']} "
                  f"| weights {weights}", flush=True)
        for name in ("rgb", "rgb_kg_sensor_single", "rgb_kg_sensor_ordered"):
            old_name = name.replace("_sensor", "")
            if summary["stages"][name]["metrics"] != sensor["results"][part]["stages"][old_name]["metrics"]:
                raise ValueError(f"Historical Baxter metrics differ for {part}/{name}")
        result["results"][part] = summary
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "head.json", {**head, "provenance": metadata})
    write_json(output / "cue_predictions.json", {cid: {"video_cue_scores": dict(zip(SENSOR_CUES, scores[i].tolist())),
               "video_observations": observations[cid], "sensor_observations": measured[cid]} for i, cid in enumerate(ids)})
    write_json(output / "result.json", result)
    print(f"Saved: {output / 'result.json'}", flush=True)
    return result


def check_cue_motion(rgb_path, head_path, media_path, output):
    """Use held rise/descent clips to probe sensitivity to frame order and static appearance."""
    if output.exists():
        raise FileExistsError(output)
    report, clips, splits = load_pilot(rgb_path)
    head = json.loads(head_path.read_bytes())
    provenance = head["provenance"]
    if (provenance["rgb_report_sha256"] != file_digest(rgb_path) or provenance["media"] != source_identity(media_path)
            or provenance["encoder_weights"] != str(VIDEO_WEIGHTS)):
        raise ValueError("The motion probe must use the training report's video sources")
    cues = ("HeldObjectRising", "HeldObjectDescending")
    columns = [SENSOR_CUES.index(cue) for cue in cues]
    modes = ("chronological", "reversed", "static_center")
    encoder = VideoFeatureExtractor()
    rows = []
    with ZipFile(media_path) as media:
        manifest = read_cache_manifest(media, report)
        for i in splits["test"]:
            clip = clips[i]
            cid = clip["clip_id"]
            files = manifest["state_files"][cid]
            gripper, endpoint = [json.loads(media.read(files[name])) for name in STATE_STREAMS]
            measured = {row["phase"] for row in telemetry_evidence(gripper, endpoint, cid)}
            vertical = measured.intersection(cues)
            if "ObjectHeld" not in measured or len(vertical) != 1:
                continue
            measured_direction, = vertical
            frames = read_frames(media, clip)
            embeddings = encoder.extract_batch((frames, frames[::-1], [frames[len(frames) // 2]] * len(frames)))
            scores = cue_scores(embeddings, head)[:, columns]
            by_mode = {}
            for mode, values in zip(modes, scores, strict=True):
                chosen = cues[int(np.argmax(values))] if max(values) >= head["threshold"] else None
                by_mode[mode] = {"scores": dict(zip(cues, values.tolist())), "predicted": chosen}
            rows.append({"clip_id": cid, "measured": measured_direction, "probes": by_mode})
            if len(rows) % 10 == 0:
                print(f"Motion probe | {len(rows)} clips processed", flush=True)
    counts = {mode: {"matches_original": sum(row["probes"][mode]["predicted"] == row["measured"] for row in rows),
                     "opposite": sum(row["probes"][mode]["predicted"] not in (row["measured"], None) for row in rows),
                     "abstained": sum(row["probes"][mode]["predicted"] is None for row in rows)}
              for mode in modes}
    result = {"head_sha256": file_digest(head_path), "rgb_report_sha256": file_digest(rgb_path),
              "partition": "test", "count": len(rows), "counts": counts, "clips": rows}
    write_json(output, result)
    print(f"Motion probe | {len(rows)} clips | {counts}\nSaved: {output}", flush=True)
    return result
