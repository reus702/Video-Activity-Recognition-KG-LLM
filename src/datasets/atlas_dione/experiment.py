import hashlib
import random
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from src.common.artifacts import file_digest, source_identity, write_json
from src.common.evaluation import aggregate_f1_by_class, aggregate_metrics, classification_metrics
from src.common.feature_extraction import VIDEO_WEIGHTS, VideoFeatureExtractor
from src.common.prototype_classifier import PrototypeClassifier
from src.common.uploaded_media import encode_intervals, video_times
from src.datasets.atlas_dione.annotations import ACTIONS, archive_members, load_intervals


SENSITIVITY_OVERLAP_SECONDS = 1.0


def subject_split(clips, shots):
    """Use annotation coverage to freeze a 6/2/2 subject split before measuring accuracy."""
    by_subject = defaultdict(Counter)
    for row in clips:
        by_subject[row["subject_id"]][row["ground_truth"]] += 1
    subjects = sorted(by_subject)
    if len(subjects) != 10:
        raise ValueError(f"Expected ten ATLAS Dione subjects, found {len(subjects)}")
    best_score = best_split = None
    for validation in combinations(subjects, 2):
        rest = sorted(set(subjects) - set(validation))
        for test in combinations(rest, 2):
            support = [subject for subject in rest if subject not in test]
            groups = (support, validation, test)
            counts = [sum((by_subject[subject] for subject in group), Counter()) for group in groups]
            minimum = [min(count[action] for action in ACTIONS) for count in counts]
            if minimum[0] < shots or min(minimum[1:]) < 1:
                continue
            score = (min(minimum[1:]), min(sum(counts[1].values()), sum(counts[2].values())))
            if best_score is None or score > best_score:
                best_score = score
                best_split = dict(zip(("support", "validation", "test"), map(list, groups), strict=True))
    if best_split is None:
        raise ValueError(f"No split covers all labels with {shots} support clips per class")
    return best_split


def _encode(videos_path, recordings, encoder, batch_size):
    encoded = {}
    seen = set()
    for member, video in archive_members(videos_path, ".mkv"):
        recording_id = member.stem
        if recording_id in seen or recording_id not in recordings:
            raise ValueError(f"Unexpected or duplicate video: {member}")
        seen.add(recording_id)
        rows = [row for row in recordings[recording_id] if row["status"] == "unmarked"]
        times, duration, origin = video_times(video)
        intervals = sorted({(row["start_seconds"], row["end_seconds"]) for row in rows})
        vectors = {(start, end): (sampled, vector.numpy()) for (start, end, sampled), vector in
                   encode_intervals(video, times, intervals, encoder.model, encoder.device, batch_size)}
        digest = hashlib.sha256(video).hexdigest()
        for row in rows:
            key = row["start_seconds"], row["end_seconds"]
            if key not in vectors:
                raise ValueError(f"Fewer than 16 usable video frames for {row['clip_id']}")
            sampled, vector = vectors[key]
            if (vector.shape != (512,) or not np.isfinite(vector).all() or np.linalg.norm(vector) == 0
                    or len(set(sampled)) != 16 or not key[0] <= sampled[0] < sampled[-1] < key[1]):
                raise ValueError(f"Invalid sampled interval or embedding for {row['clip_id']}")
            encoded[row["clip_id"]] = ({**row, "video_member": str(member), "video_sha256": digest,
                                       "video_duration_seconds": duration, "video_origin_seconds": origin,
                                       "sampled_frame_times_seconds": sampled}, vector)
        print(f"ATLAS Dione | recordings {len(seen)}/{len(recordings)} | {len(encoded)} embeddings", flush=True)
    if seen != recordings.keys():
        raise ValueError(f"Missing videos for {sorted(recordings.keys() - seen)}")
    clips, embeddings = zip(*(encoded[clip_id] for clip_id in sorted(encoded)), strict=True)
    return clips, np.stack(embeddings)


def _fit_and_score(clips, embeddings, split, shots, seeds):
    groups = {name: [i for i, row in enumerate(clips) if row["subject_id"] in subjects]
              for name, subjects in split.items()}
    choices = {action: [i for i in groups["support"] if clips[i]["ground_truth"] == action] for action in ACTIONS}
    runs = {}
    for seed in range(seeds):
        rng = random.Random(seed)
        selected = [i for action in ACTIONS for i in rng.sample(choices[action], shots)]
        classifier = PrototypeClassifier()
        classifier.fit(embeddings[selected], [clips[i]["ground_truth"] for i in selected])
        run = {"support_clip_ids": [clips[i]["clip_id"] for i in selected],
               "prototypes": {name: value.tolist() for name, value in classifier.prototypes.items()}}
        for partition in ("validation", "test"):
            predictions = [{**clips[i], "candidates": classifier.predict(embeddings[i], top_k=len(ACTIONS))}
                           for i in groups[partition]]
            metrics = {**classification_metrics(predictions, ACTIONS), "unit": "annotated_segment"}
            clear = [row for row in predictions if row["cross_action_overlap_seconds"] <= SENSITIVITY_OVERLAP_SECONDS]
            clear_counts = Counter(row["ground_truth"] for row in clear)
            run[partition] = {"metrics": metrics, "predictions": predictions,
                              "overlap_sensitivity": {"count": len(clear), "class_counts": clear_counts,
                                  "metrics": classification_metrics(clear, ACTIONS) if all(clear_counts[a] for a in ACTIONS) else None}}
        runs[str(seed)] = run
    summary = {}
    for partition in ("validation", "test"):
        results = [run[partition]["metrics"] for run in runs.values()]
        sensitivity = [run[partition]["overlap_sensitivity"]["metrics"] for run in runs.values()]
        summary[partition] = {"metrics": aggregate_metrics(results), "f1_by_class": aggregate_f1_by_class(results),
                              "query_count": len(groups[partition]), "class_counts": results[0]["class_counts"],
                              "overlap_sensitivity": {"count": runs["0"][partition]["overlap_sensitivity"]["count"],
                                  "metrics": aggregate_metrics(sensitivity) if all(sensitivity) else None}}
    return runs, summary


def evaluate_rgb(videos_path, timestamps_path, output, *, shots=10, seeds=10, batch_size=4):
    if min(shots, seeds, batch_size) < 1:
        raise ValueError("Shots, seeds and batch size must be positive")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    sources = {"videos": source_identity(videos_path), "timestamps": source_identity(timestamps_path)}
    recordings = load_intervals(timestamps_path)
    all_rows = [row for rows in recordings.values() for row in rows]
    split = subject_split([row for row in all_rows if row["status"] == "unmarked"], shots)
    print(f"ATLAS Dione | subject split {split} | {shots} shots per class, {seeds} seeds", flush=True)
    encoder = VideoFeatureExtractor()
    clips, embeddings = _encode(videos_path, recordings, encoder, batch_size)
    if sources != {"videos": source_identity(videos_path), "timestamps": source_identity(timestamps_path)}:
        raise ValueError("ATLAS Dione source archives changed during evaluation")
    runs, summary = _fit_and_score(clips, embeddings, split, shots, seeds)
    output.mkdir(parents=True, exist_ok=False)
    manifest = output / "clips.json"
    write_json(manifest, clips)
    embeddings_path = output / "embeddings.npz"
    with embeddings_path.open("xb") as stream:
        np.savez_compressed(stream, clip_ids=[row["clip_id"] for row in clips], embeddings=embeddings)
    write_json(output / "result.json", {"dataset": "ATLAS Dione", "unit": "annotated_segment", "sources": sources,
               "timestamp_archive_sha256": file_digest(timestamps_path), "clips_sha256": file_digest(manifest),
               "embeddings_sha256": file_digest(embeddings_path), "frames_per_clip": 16, "weights": str(VIDEO_WEIGHTS),
               "device": str(encoder.device), "class_order": ACTIONS, "split_by_subject": split,
               "shots": shots, "annotation_status_counts": Counter(row["status"] for row in all_rows),
               "excluded_annotations": [row for row in all_rows if row["status"] != "unmarked"],
               "overlap_sensitivity_seconds": SENSITIVITY_OVERLAP_SECONDS, "results": summary, "seeds": runs})
    return summary
