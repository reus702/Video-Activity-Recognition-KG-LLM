import random
from bisect import bisect_left
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from time import monotonic

import numpy as np

from src.common.artifacts import file_digest, source_identity, write_json
from src.common.evaluation import aggregate_f1_by_class, aggregate_metrics, classification_metrics
from src.common.feature_extraction import VIDEO_WEIGHTS, VideoFeatureExtractor
from src.datasets.baxter.archive import open_baxter_tar
from src.datasets.baxter.pilot import load_pilot, score_prototypes
from src.datasets.baxter.rgb import CAMERA, FRAME_COUNT, _object_groups, decode_jpeg


WINDOW = Decimal("3.0")
STRIDE = Decimal("1.5")
BATCH_SIZE = 4


def temporal_windows(times):
    """Use original timestamps and sample 16 distinct frames inside each complete window."""
    if not times or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("Expected strictly increasing timestamps")
    start = times[0]
    while start + WINDOW <= times[-1]:
        end = start + WINDOW
        begin_frame = bisect_left(times, start)
        end_frame = bisect_left(times, end, lo=begin_frame)
        if end_frame - begin_frame >= FRAME_COUNT:
            samples = np.linspace(begin_frame, end_frame - 1, FRAME_COUNT, dtype=int).tolist()
            yield start, end, samples
        start += STRIDE


def _encode_windows(source, clips, encoder):
    by_object = defaultdict(dict)
    for row in clips:
        by_object[row["object_id"]][row["clip_id"]] = row
    windows, features = [], []
    seen = set()
    started = monotonic()
    with open_baxter_tar(source) as tar:
        for object_id, rows in _object_groups(tar):
            if object_id not in by_object:
                continue
            expected = by_object[object_id]
            actual = {f"{object_id}/{trial}/{behavior}": sorted(frames)
                      for (trial, behavior), frames in rows.items()}
            if actual.keys() != expected.keys():
                raise ValueError(f"Archive does not reproduce the original pilot clips for {object_id}")
            window_rows = []
            for cid, clip in expected.items():
                frames = actual[cid]
                times = [entry[0] for entry in frames]
                if (len(times) != clip["original_frame_count"] or times[0] != Decimal(clip["start_timestamp"])
                        or times[-1] != Decimal(clip["end_timestamp"])):
                    raise ValueError(f"Source frames differ from the original pilot for {cid}")
                for index, (start, end, indices) in enumerate(temporal_windows(times)):
                    selected = [frames[i] for i in indices]
                    metadata = {**{key: clip[key] for key in ("object_id", "trial_id", "ground_truth")},
                                "clip_id": f"{cid}/window_{index:03d}", "segment_id": cid,
                                "start_timestamp": str(start), "end_timestamp_exclusive": str(end),
                                "sampled_frame_indices_zero_based": indices,
                                "sampled_frame_members": [frame[1] for frame in selected],
                                "sampled_frame_timestamps": [str(frame[0]) for frame in selected]}
                    window_rows.append((metadata, selected))
            for start in range(0, len(window_rows), BATCH_SIZE):
                batch = window_rows[start:start + BATCH_SIZE]
                images = [[decode_jpeg(payload, name) for _, name, payload in selected] for _, selected in batch]
                encoded = encoder.extract_batch(images)
                if (encoded.shape != (len(batch), 512) or not np.isfinite(encoded).all()
                        or np.any(np.linalg.norm(encoded, axis=1) == 0)):
                    raise ValueError(f"Invalid RGB embedding batch for {object_id}")
                windows.extend(metadata for metadata, _ in batch)
                features.append(encoded)
            seen.add(object_id)
            print(f"Baxter | objects {len(seen)}/{len(by_object)} | {len(windows)} windows | "
                  f"{monotonic() - started:.0f}s", flush=True)
            if seen == by_object.keys():
                break
    if seen != by_object.keys() or not windows:
        raise ValueError("Couldn't recover all objects or any windows from the original pilot")
    return windows, np.concatenate(features)


def _paired_support(report, clips, support, eligible):
    """Keep the original support segments where feasible, replacing short clips within their class."""
    by_id = {clip["clip_id"]: clip for clip in clips}
    choices = defaultdict(list)
    for i in support:
        clip = clips[i]
        if clip["clip_id"] in eligible:
            choices[clip["ground_truth"]].append(clip["clip_id"])
    result, replacements = {}, {}
    for seed, entry in report["seeds"].items():
        rng = random.Random(int(seed))
        original = entry["support_clip_ids"]
        counts = Counter(by_id[cid]["ground_truth"] for cid in original if cid not in eligible)
        retained = [cid for cid in original if cid in eligible]
        for action, count in sorted(counts.items()):
            retained.extend(rng.sample([cid for cid in choices[action] if cid not in retained], count))
        result[seed] = retained
        replacements[seed] = [cid for cid in retained if cid not in original]
    return result, replacements


def _grouped_predictions(rows, windows, parents, classes):
    by_segment = defaultdict(list)
    for row in rows:
        window = windows[row["clip_id"]]
        by_segment[window["segment_id"]].append(row)
    variants = defaultdict(list)
    for segment_id, predictions in by_segment.items():
        predictions.sort(key=lambda row: Decimal(windows[row["clip_id"]]["start_timestamp"]))
        parent = parents[segment_id]
        midpoint = (Decimal(parent["start_timestamp"]) + Decimal(parent["end_timestamp"])) / 2
        central = min(predictions, key=lambda row: abs(
            Decimal(windows[row["clip_id"]]["start_timestamp"]) + WINDOW / 2 - midpoint))
        rankings = [{item["action"]: item["score"] for item in row["candidates"]} for row in predictions]
        mean = [{"action": action, "score": float(np.mean([ranking[action] for ranking in rankings]))}
                for action in classes]
        mean.sort(key=lambda item: (-item["score"], item["action"]))
        variants["first_window"].append({**parent, "candidates": predictions[0]["candidates"],
                                         "window_id": predictions[0]["clip_id"]})
        variants["central_window"].append({**parent, "candidates": central["candidates"],
                                           "window_id": central["clip_id"]})
        variants["mean_over_windows"].append({**parent, "candidates": mean})
    return variants


def compare_windows(rgb_report, source, output):
    """Compare whole and sliding samples on the same held-out Baxter segments."""
    report, clips, splits = load_pilot(rgb_report)
    if report["camera"] != CAMERA or report["weights"] != str(VIDEO_WEIGHTS):
        raise ValueError("Use the original Kinetics Baxter head-camera pilot")
    identity = source_identity(source)
    if (identity["size"], identity["mtime_ns"]) != (report["archive_size"], report["archive_mtime_ns"]):
        raise ValueError("Use the archive that produced the original RGB pilot")
    original_path = Path(rgb_report).with_name("embeddings.npz")
    if file_digest(original_path) != report["embeddings_sha256"]:
        raise ValueError("Original Baxter embeddings differ from the report")
    with np.load(original_path, allow_pickle=False) as archive:
        if archive["clip_ids"].tolist() != [row["clip_id"] for row in clips]:
            raise ValueError("Original embedding IDs differ from the clip manifest")
        original = archive["embeddings"]
    output = Path(output)
    output.mkdir(parents=True)
    encoder = VideoFeatureExtractor()
    windows, embeddings = _encode_windows(source, clips, encoder)
    if source_identity(source) != identity:
        raise ValueError("The archive changed during RGB extraction")
    window_path = output / "windows.json"
    write_json(window_path, windows)
    embeddings_path = output / "embeddings.npz"
    with embeddings_path.open("xb") as stream:
        np.savez_compressed(stream, clip_ids=[row["clip_id"] for row in windows], embeddings=embeddings)

    classes = report["class_order"]
    eligible = {row["segment_id"] for row in windows}
    paired_support, replacements = _paired_support(report, clips, splits["support"], eligible)
    paired_splits = {part: [i for i in indices if clips[i]["clip_id"] in eligible]
                     for part, indices in splits.items()}
    parents = {row["clip_id"]: row for row in clips}
    window_splits = {}
    for part, indices in paired_splits.items():
        segments = {clips[i]["clip_id"] for i in indices}
        window_splits[part] = [i for i, row in enumerate(windows) if row["segment_id"] in segments]
    window_by_id = {row["clip_id"]: row for row in windows}
    center_by_segment = {}
    for row in windows:
        cid = row["segment_id"]
        parent = parents[cid]
        midpoint = (Decimal(parent["start_timestamp"]) + Decimal(parent["end_timestamp"])) / 2
        distance = abs(Decimal(row["start_timestamp"]) + WINDOW / 2 - midpoint)
        entry = distance, row["clip_id"]
        if cid not in center_by_segment or entry < center_by_segment[cid]:
            center_by_segment[cid] = entry
    window_support = {seed: [center_by_segment[cid][1] for cid in ids] for seed, ids in paired_support.items()}
    original_rankings, _ = score_prototypes(clips, original, classes, paired_splits, paired_support)
    window_rankings, _ = score_prototypes(windows, embeddings, classes, window_splits, window_support)
    metrics = {}
    for part in ("validation", "test"):
        variants = defaultdict(list)
        details = {}
        for seed in paired_support:
            whole = original_rankings[seed][part]["predictions"]
            query_rows = window_rankings[seed][part]["predictions"]
            grouped = _grouped_predictions(query_rows, window_by_id, parents, classes)
            for name, rows in {"whole_clip_paired": whole, "sliding_windows": query_rows, **grouped}.items():
                variants[name].append(classification_metrics(rows, classes))
                if seed == next(iter(paired_support)):
                    details[name] = rows
        metrics[part] = {name: {"metrics": aggregate_metrics(values), "per_seed": values,
                                "f1_by_class": aggregate_f1_by_class(values), "count": len(details[name])}
                         for name, values in variants.items()}
        write_json(output / f"{part}_predictions_first_seed.json", details)
        for name, values in metrics[part].items():
            score = values["metrics"]
            print(f"{part} | {name} | {values['count']} | accuracy {score['accuracy']['mean']:.2%} | "
                  f"Macro-F1 {score['macro_f1']['mean']:.2%}", flush=True)
    coverage = {part: {"original_segments": len(indices), "eligible_segments": len(paired_splits[part]),
                       "windows": len(window_splits[part]),
                       "excluded_segments": [clips[i]["clip_id"] for i in indices if clips[i]["clip_id"] not in eligible]}
                for part, indices in splits.items()}
    result = {"source_report_sha256": file_digest(rgb_report), "archive": identity,
              "encoder": str(VIDEO_WEIGHTS), "device": str(encoder.device), "camera": CAMERA,
              "window_seconds": float(WINDOW), "stride_seconds": float(STRIDE), "frames": FRAME_COUNT,
              "split_by_object": report["split_by_object"], "class_order": classes, "coverage": coverage,
              "windows_sha256": file_digest(window_path), "embeddings_sha256": file_digest(embeddings_path),
              "paired_support_by_seed": paired_support, "support_window_by_seed": window_support,
              "replacement_support_by_seed": replacements, "results": metrics}
    write_json(output / "result.json", result)
    return result
