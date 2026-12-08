from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from src.common.artifacts import file_digest, source_identity, write_json
from src.common.evaluation import aggregate_f1_by_class, aggregate_metrics, classification_metrics
from src.common.feature_extraction import VIDEO_WEIGHTS, preprocess_frames
from src.common.phase_rules import action_comparison, phase_support
from src.common.progress import print_progress
from src.common.prototype_classifier import PrototypeClassifier
from src.common.video_processing import iter_sampled_frames
from src.datasets.reassemble.knowledge import PHASES
from src.datasets.reassemble.labeling import load_annotations
from src.datasets.reassemble.phase_evaluation import load_phase_rules, local_phase_evidence
from src.datasets.reassemble.phase_training import load_phase_inference, phase_logits
from src.datasets.reassemble.splitting import select_support
from src.datasets.reassemble.wrist_rgb import frozen_wrist_encoder, load_wrist_clips, wrist_device


CONFIDENCE = 0.65
HISTORY_SECONDS = 6.0
BONUSES = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30)


def whole_segment(recording_id, annotation, timestamps):
    """Take 16 distinct video frames within the annotated action boundaries."""
    first, end = np.searchsorted(timestamps, [annotation["start"], annotation["end"]])
    if end - first < 16:
        return None
    indices = np.rint(np.linspace(first, end - 1, 16)).astype(int)
    return {"recording_id": recording_id, "segment_id": annotation["segment_id"],
            "clip_id": f"{recording_id}_hand_segment_{annotation['segment_id']}",
            "ground_truth": annotation["action"], "start": annotation["start"], "end": annotation["end"],
            "sampled_frame_indices": indices.tolist(), "original_frame_times": timestamps[indices].tolist()}


def _catalog(raw_dir, recordings, classes):
    segments, excluded, raw_sources = {}, Counter(), {}
    for rid, recording in sorted(recordings.items()):
        raw_path = Path(raw_dir) / f"{rid}.h5"
        identity = source_identity(raw_path)
        annotations, times = load_annotations(raw_path, "hand")
        if source_identity(raw_path) != identity:
            raise ValueError(f"Source changed while reading {rid}")
        directory = recording["directory"]
        saved = np.load(directory / f"{directory.name}_timestamps.npy", allow_pickle=False)
        if not np.array_equal(times, saved):
            raise ValueError(f"Raw and extracted wrist timestamps differ for {rid}")
        raw_sources[rid] = identity
        for annotation in annotations:
            if annotation["action"] in classes:
                whole = whole_segment(rid, annotation, times)
                if whole is None:
                    excluded[annotation["action"]] += 1
                else:
                    segments[rid, annotation["segment_id"]] = whole
    return segments, excluded, raw_sources


def _phase_requests(windows, segments):
    by_segment = defaultdict(list)
    for row in windows:
        key = row["recording_id"], row["segment_id"]
        if key in segments:
            parent = segments[key]
            if (row["ground_truth"] != parent["ground_truth"]
                    or not parent["start"] <= row["original_frame_times"][0]
                    <= row["original_frame_times"][-1] < parent["end"]):
                raise ValueError(f"Window does not match its parent segment: {row['clip_id']}")
            by_segment[key].append(row)
    return {key: by_segment.get(key, [row]) for key, row in segments.items()}


@torch.inference_mode()
def _encode(recordings, rgb_rows, phase_rows, encoders, head, device, batch_size, partition):
    jobs = defaultdict(list)
    for kind, rows in (("rgb", rgb_rows), ("phase", phase_rows)):
        for row in rows:
            jobs[row["recording_id"]].append((kind, row))
    transform = VIDEO_WEIGHTS.transforms()
    vectors, observations = {}, {}
    started = monotonic()
    for step, (rid, rows) in enumerate(sorted(jobs.items()), start=1):
        batches = {"rgb": [], "phase": []}

        def flush(kind):
            batch = batches[kind]
            if not batch:
                return
            features = encoders[kind](torch.stack([tensor for _, tensor in batch]).to(device)).cpu()
            if not torch.isfinite(features).all():
                raise ValueError(f"Nonfinite {kind} features in {rid}")
            if kind == "rgb":
                vectors.update((row["clip_id"], feature.numpy())
                               for (row, _), feature in zip(batch, features.mean(dim=2), strict=True))
            else:
                probabilities = phase_logits(head, features).sigmoid().tolist()
                for (row, _), cells in zip(batch, probabilities, strict=True):
                    accepted = [{phase: score for phase, score in zip(PHASES, cell, strict=True)
                                 if score >= CONFIDENCE} for cell in cells]
                    observations[row["clip_id"]] = local_phase_evidence(row, accepted)
            batch.clear()

        directory = recordings[rid]["directory"]
        video = directory / f"{directory.name}.mp4"
        counts = Counter(index for _, row in rows for index in row["sampled_frame_indices"])
        frame_source = iter_sampled_frames(video, sorted(counts))
        frames, last_frame = {}, -1
        try:
            for kind, row in sorted(rows, key=lambda job: job[1]["sampled_frame_indices"][-1]):
                indices = row["sampled_frame_indices"]
                while last_frame < indices[-1]:
                    last_frame, frame = next(frame_source)
                    frames[last_frame] = frame
                batches[kind].append((row, preprocess_frames([frames[index] for index in indices], transform)))
                for index in indices:
                    counts[index] -= 1
                    if not counts[index]:
                        del frames[index]
                if len(batches[kind]) == batch_size:
                    flush(kind)
            for kind in batches:
                flush(kind)
        finally:
            frame_source.close()
        print_progress(f"{partition} | RGB recordings", step, len(jobs), started, every=5)
    return vectors, observations


def _evaluate(rankings, evidence, classes, bonuses):
    per_seed = {}
    detailed = {}
    first_seed = next(iter(rankings))
    for seed, rows in rankings.items():
        rgb = classification_metrics(rows, classes)
        rgb["unit"] = "segment"
        per_seed[seed] = {"rgb": {"metrics": rgb}}
        if seed == first_seed:
            detailed["rgb"] = rows
        for mode, bonus in bonuses.items():
            summary, predictions = action_comparison(rows, evidence, classes, bonus, use_order=mode == "ordered")
            summary["metrics"]["unit"] = "segment"
            per_seed[seed][mode] = summary
            if seed == first_seed:
                detailed[mode] = predictions
    modes = {}
    for mode in ("rgb", *bonuses):
        values = [seed[mode] for seed in per_seed.values()]
        metrics = [item["metrics"] for item in values]
        modes[mode] = {"metrics": aggregate_metrics(metrics), "f1_by_class": aggregate_f1_by_class(metrics)}
        if mode != "rgb":
            modes[mode].update({key: sum(item[key] for item in values)
                                for key in ("corrected", "regressed", "changed")})
    return {"prediction_seed": first_seed, "seeds": per_seed, "modes": modes, "predictions": detailed}


def evaluate_whole_clips(plan_file, raw_dir, action_run, phase_run, rules_file, output, *, batch_size=4,
                         rgb_dir=None):
    output = Path(output)
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    output.mkdir(parents=True)
    plan, support_recordings, support_windows = load_wrist_clips(plan_file, ("support",), rgb_dir)
    classes = plan["classes"]
    rules = load_phase_rules(rules_file)
    device = wrist_device()
    rgb_model = frozen_wrist_encoder(device)
    phase_model, head = load_phase_inference(plan_file, plan, action_run, phase_run, device)
    encoders = {"rgb": rgb_model, "phase": phase_model}
    support, _, support_sources = _catalog(raw_dir, support_recordings, classes)
    chosen = {seed: [support[row["recording_id"], row["segment_id"]]
                     for row in select_support(support_windows, plan["split"]["support"], classes, 10, seed)]
              for seed in range(10)}
    support_rows = {row["clip_id"]: row for rows in chosen.values() for row in rows}
    print(f"REASSEMBLE whole RGB | {device} | {len(support_rows)} unique support segments", flush=True)
    vectors, _ = _encode(support_recordings, list(support_rows.values()), [], encoders, head, device,
                         batch_size, "support")
    classifiers = {}
    for seed, rows in chosen.items():
        classifier = PrototypeClassifier()
        classifier.fit([vectors[row["clip_id"]] for row in rows], [row["ground_truth"] for row in rows])
        classifiers[seed] = classifier
    result = {"unit": "segment", "camera": "hand", "inference_sources": ["video_rgb"],
              "encoder": str(VIDEO_WEIGHTS), "plan_sha256": file_digest(plan_file),
              "rules_sha256": file_digest(rules_file),
              "action_checkpoint_sha256": file_digest(Path(action_run) / "checkpoint.pt"),
              "phase_checkpoint_sha256": file_digest(Path(phase_run) / "checkpoint.pt"),
              "confidence": CONFIDENCE, "history_seconds": HISTORY_SECONDS, "support_sources": support_sources,
              "shots": 10, "support_segments": {seed: [row["clip_id"] for row in rows]
                                               for seed, rows in chosen.items()}}
    for partition in ("validation", "test"):
        _, recordings, windows = load_wrist_clips(plan_file, (partition,), rgb_dir)
        segments, excluded, sources = _catalog(raw_dir, recordings, classes)
        requests = _phase_requests(windows, segments)
        query = list(segments.values())
        phase_rows = [row for rows in requests.values() for row in rows]
        print(f"{partition} | {len(query)} whole segments | {len(phase_rows)} RGB phase inputs", flush=True)
        vectors, observations = _encode(recordings, query, phase_rows, encoders, head, device, batch_size, partition)
        rankings = {seed: [{**row, "candidates": classifier.predict(vectors[row["clip_id"]], len(classes))}
                           for row in query] for seed, classifier in classifiers.items()}
        evidence = {}
        for key, rows in requests.items():
            events = [event for row in rows for event in observations[row["clip_id"]]]
            evidence[segments[key]["clip_id"]] = phase_support(events, (), rules, HISTORY_SECONDS)
        if partition == "validation":
            grid = {}
            for bonus in BONUSES:
                comparison = _evaluate(rankings, evidence, classes, {"single": bonus, "ordered": bonus})
                grid[bonus] = {mode: comparison["modes"][mode]["metrics"]["macro_f1"]["mean"]
                               for mode in ("single", "ordered")}
            bonuses = {mode: max(BONUSES, key=lambda b: (grid[b][mode], -b)) for mode in ("single", "ordered")}
            result.update({"validation_grid": grid, "selected_bonuses": bonuses})
            print(f"Validation bonuses | {bonuses}", flush=True)
        comparison = _evaluate(rankings, evidence, classes, bonuses)
        comparison.update({"annotated_segments": len(query) + sum(excluded.values()), "eligible_segments": len(query),
                           "excluded_short_by_class": excluded, "raw_sources": sources,
                           "phase_inputs": len(phase_rows), "whole_clip_phase_fallbacks": sum(
                               rows[0]["clip_id"] == segments[key]["clip_id"] for key, rows in requests.items())})
        report_path = output / f"{partition}.json"
        write_json(report_path, comparison)
        result[partition] = {key: comparison[key] for key in
                             ("annotated_segments", "eligible_segments", "excluded_short_by_class",
                              "phase_inputs", "whole_clip_phase_fallbacks", "modes")}
        for mode, values in comparison["modes"].items():
            metrics = values["metrics"]
            print(f"{partition} | {mode} | accuracy {metrics['accuracy']['mean']:.2%} | "
                  f"Macro-F1 {metrics['macro_f1']['mean']:.2%}", flush=True)
    write_json(output / "result.json", result)
    return result
