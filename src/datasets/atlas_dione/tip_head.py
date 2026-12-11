"""Fit an experimental UVA action head on RGB crops around the tool jaws."""

import hashlib
import io
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import av
import cv2
import numpy as np

from src.common.artifacts import file_digest, source_identity, write_json
from src.common.evaluation import classification_metrics
from src.common.feature_extraction import VIDEO_WEIGHTS, VideoFeatureExtractor
from src.common.prototype_classifier import PrototypeClassifier
from src.datasets.atlas_dione.ablation import _intervene, previous_clips
from src.datasets.atlas_dione.annotations import ACTIONS, archive_members
from src.datasets.atlas_dione.knowledge import load_rules


LABELS = ("UVA Pick Up", "UVA Pull Through", "UVA Tie")
CROP_SIZE = 112
MIN_VISIBLE = 4
REGULARIZATION = (0.03, 0.3, 3.0)
BONUS_CAPS = (0.0, 0.005, 0.01, 0.02, 0.04, 0.08)
PREVIEW_IDS = {"1000_Task25_X29:1", "1000_Task25_X29:17"}


def crop_tool(frame, box):
    """Keep the full detected jaw region and some surrounding material."""
    height, width = frame.shape[:2]
    left, top, right, bottom = box
    size = min(height, width, max(80, round(1.65 * max(right - left, bottom - top))))
    x = int(np.clip(round((left + right - size) / 2), 0, width - size))
    y = int(np.clip(round((top + bottom - size) / 2), 0, height - size))
    return cv2.resize(frame[y:y + size, x:x + size], (CROP_SIZE, CROP_SIZE))


def _read_frames(data, requested):
    result = {}
    with av.open(io.BytesIO(data)) as container:
        decoded = iter(container.decode(video=0))
        frame = next(decoded)
        origin = frame.time
        for stamp in requested:
            while round((frame.time - origin) * 1e6) < stamp:
                frame = next(decoded)
            if round((frame.time - origin) * 1e6) != stamp:
                raise ValueError(f"Original frame missing at {stamp / 1e6:.6f}s")
            result[stamp] = frame.to_ndarray(format="bgr24")
    return result


def _samples(frames, evidence, *, preview=False):
    times = evidence["timestamps"]
    detections = evidence["detections"]
    if len(times) != 16 or len(detections) != len(times):
        raise ValueError("Expected 16 aligned frame detections per clip")
    blank = np.zeros((CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)
    sequences, counts, panels = [], [], []
    for instrument in range(2):
        crops = [None if boxes[instrument] is None else crop_tool(frames[round(time * 1e6)], boxes[instrument][0])
                 for time, boxes in zip(times, detections, strict=True)]
        if preview:
            panels.append(cv2.hconcat([crops[i] if crops[i] is not None else blank for i in (0, 3, 7, 8, 11, 15)]))
        for half in (crops[:8], crops[8:]):
            found = sum(patch is not None for patch in half)
            counts.append(found)
            sequences.append([patch if patch is not None else blank for patch in half] if found >= MIN_VISIBLE else None)
    return sequences, counts, panels


def _extract(videos, rows, measurements, encoder, output, batch_size):
    groups = defaultdict(list)
    for row in rows:
        groups[row["recording_id"]].append(row)
    seen, coverage, features, previews = set(), {}, {}, {}
    for member, video in archive_members(videos, ".mkv"):
        subset = groups.get(member.stem)
        if subset is None:
            continue
        if member.stem in seen or hashlib.sha256(video).hexdigest() != subset[0]["video_sha256"]:
            raise ValueError(f"Unexpected video source for {member}")
        times = sorted({round(t * 1e6) for row in subset for t in row["sampled_frame_times_seconds"]})
        frames = _read_frames(video, times)
        jobs = []
        for row in subset:
            clip_id = row["clip_id"]
            features[clip_id] = np.zeros((4, 512), dtype=np.float32)
            sequences, counts, panels = _samples(frames, measurements[clip_id], preview=clip_id in PREVIEW_IDS)
            coverage[clip_id] = counts
            jobs.extend((clip_id, i, clip) for i, clip in enumerate(sequences) if clip is not None)
            if panels:
                header = np.zeros((25, panels[0].shape[1], 3), dtype=np.uint8)
                cv2.putText(header, f"{clip_id} | {row['ground_truth']} (annotation)",
                            (8, 17), cv2.FONT_HERSHEY_SIMPLEX, .46, (255, 255, 255), 1)
                previews[clip_id] = cv2.vconcat([header, *panels])
        for start in range(0, len(jobs), batch_size):
            batch = jobs[start:start + batch_size]
            embeddings = encoder.extract_batch([clip for _, _, clip in batch])
            if not np.isfinite(embeddings).all():
                raise ValueError(f"Nonfinite crop embeddings in {member}")
            for (clip_id, index, _), embedding in zip(batch, embeddings, strict=True):
                length = np.linalg.norm(embedding)
                if length > 0:
                    features[clip_id][index] = embedding / length
        seen.add(member.stem)
        if len(seen) % 5 == 0 or seen == groups.keys():
            print(f"Tool crops | {len(seen)}/{len(groups)} recordings | {len(features)}/{len(rows)} clips", flush=True)
    if seen != groups.keys():
        raise ValueError("Missing video recordings for tool crops")
    if previews and not cv2.imwrite(str(output / "crop_preview.jpg"), cv2.vconcat(list(previews.values()))):
        raise OSError("Could not save crop preview")
    return features, coverage


def _fit_head(vectors, truth, regularization, classes=LABELS):
    indices = np.array([classes.index(label) for label in truth])
    targets = np.eye(len(classes))[indices]
    weights = len(vectors) / (len(classes) * targets.sum(axis=0)[indices])
    center = np.average(vectors, axis=0, weights=weights)
    scaled = (vectors - center) * np.sqrt(weights[:, None])
    dual = scaled @ scaled.T + np.eye(len(vectors)) * regularization
    coefficients = scaled.T @ np.linalg.solve(dual, (targets - 1 / len(classes)) * np.sqrt(weights[:, None]))
    return center, coefficients


def _score(rows, features, head, cap, classes):
    center, coefficients = head
    predictions, trace = [], []
    for row in rows:
        first, second, *rest = row["candidates"]
        crop = features.get(row["clip_id"])
        if cap and crop is not None and crop.any() and {first["action"], second["action"]} <= set(classes):
            logits = (crop.ravel() - center) @ coefficients
            margin = logits[classes.index(second["action"])] - logits[classes.index(first["action"])]
            bonus = float(cap * np.clip(margin, 0, 1))
            if second["score"] + bonus > first["score"]:
                trace.append({"clip_id": row["clip_id"], "baseline": first["action"], "selected": second["action"],
                              "truth": row["ground_truth"], "crop_bonus": bonus})
                row = {**row, "candidates": [{**second, "score": second["score"] + bonus}, first, *rest]}
        predictions.append(row)
    metrics = classification_metrics(predictions, ACTIONS)
    return {"metrics": metrics, "uva_macro_f1": float(np.mean([metrics["f1_by_class"][label] for label in LABELS])),
            "head_classes_macro_f1": float(np.mean([metrics["f1_by_class"][label] for label in classes])),
            "interventions": trace}


def evaluate_tip_head(videos, baseline, motion, kg_export, output, *, batch_size=8, crop_cache=None, pick_pull_only=False):
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    if output.exists():
        raise FileExistsError(output)
    report_file = baseline / "result.json"
    report = json.loads(report_file.read_bytes())
    clips_path, embeddings_path = baseline / "clips.json", baseline / "embeddings.npz"
    clips = json.loads(clips_path.read_bytes())
    measured = json.loads(motion.read_bytes())
    if (report["dataset"] != "ATLAS Dione" or report["clips_sha256"] != file_digest(clips_path)
            or report["embeddings_sha256"] != file_digest(embeddings_path)
            or measured["clip_manifest_sha256"] != report["clips_sha256"]):
        raise ValueError("Expected matching ATLAS Dione RGB and YOLO measurements")
    indices = {row["clip_id"]: i for i, row in enumerate(clips)}
    for row in clips:
        if measured["clips"][row["clip_id"]]["timestamps"] != row["sampled_frame_times_seconds"]:
            raise ValueError(f"Mismatched tool timestamps for {row['clip_id']}")
    with np.load(embeddings_path) as cache:
        if cache["clip_ids"].tolist() != list(indices):
            raise ValueError("Global RGB embedding IDs differ from the clip manifest")
        global_vectors = cache["embeddings"]
    split = report["split_by_subject"]
    support = [i for i, row in enumerate(clips) if row["subject_id"] in split["support"]]
    model = PrototypeClassifier()
    model.fit(global_vectors[support], [clips[i]["ground_truth"] for i in support])
    previous = previous_clips([*clips, *report["excluded_annotations"]])
    rules = load_rules(kg_export)
    baselines = {}
    for partition in ("validation", "test"):
        rows = report["seeds"]["0"][partition]["predictions"]
        raw = {row["clip_id"]: model.predict(global_vectors[indices[row["clip_id"]]], top_k=len(ACTIONS))
               for row in rows}
        baselines[partition], _ = _intervene(rows, "all_support", raw, previous, True,
                                            rules=rules, motion=measured["clips"])

    classes = LABELS[:2] if pick_pull_only else LABELS
    training = [clips[i] for i in support if clips[i]["ground_truth"] in classes]
    gated = {row["clip_id"] for rows in baselines.values() for row in rows
             if all(candidate["action"] in classes for candidate in row["candidates"][:2])}
    selected_ids = gated | {row["clip_id"] for row in training}
    selected = [row for row in clips if row["clip_id"] in selected_ids]
    provenance = {
        "rgb_report_sha256": file_digest(report_file), "measurement_sha256": file_digest(motion),
        "video_archive": source_identity(videos), "encoder": str(VIDEO_WEIGHTS),
        "crop_size": CROP_SIZE, "min_visible_frames_per_half": MIN_VISIBLE,
        "channels": ["left_first", "left_second", "right_first", "right_second"],
    }
    output.mkdir(parents=True, exist_ok=False)
    if crop_cache is None:
        encoder = VideoFeatureExtractor()
        device = str(encoder.device)
        print(f"Tool crops | {len(selected)} clips selected | encoder {device}", flush=True)
        features, coverage = _extract(videos, selected, measured["clips"], encoder, output, batch_size)
    else:
        manifest = json.loads((crop_cache / "crop_manifest.json").read_bytes())
        cache_file = crop_cache / "crop_features.npz"
        if (any(manifest[key] != value for key, value in provenance.items())
                or manifest["crop_feature_sha256"] != file_digest(cache_file)):
            raise ValueError("The crop cache provenance does not match this run")
        with np.load(cache_file) as cache:
            features = dict(zip(cache["clip_ids"].tolist(), cache["embeddings"], strict=True))
        if not selected_ids <= features.keys() or not selected_ids <= manifest["visible_counts"].keys():
            raise ValueError("The crop cache does not cover the selected clips")
        features = {row["clip_id"]: features[row["clip_id"]] for row in selected}
        device = manifest["device"]
        coverage = {clip_id: manifest["visible_counts"][clip_id] for clip_id in features}
        preview = crop_cache / "crop_preview.jpg"
        if preview.is_file():
            shutil.copyfile(preview, output / preview.name)
    with (output / "crop_features.npz").open("xb") as stream:
        np.savez_compressed(stream, clip_ids=list(features), embeddings=np.stack(list(features.values())))
    crop_manifest = {**provenance, "device": device, "visible_counts": coverage,
                     "crop_feature_sha256": file_digest(output / "crop_features.npz")}
    write_json(output / "crop_manifest.json", crop_manifest)
    available = [row for row in training if features[row["clip_id"]].any()]
    truth = [row["ground_truth"] for row in available]
    if set(truth) != set(classes):
        raise ValueError("The training split lacks a UVA class with visible tools")
    train_vectors = np.stack([features[row["clip_id"]].ravel() for row in available])
    heads = {strength: _fit_head(train_vectors, truth, strength, classes) for strength in REGULARIZATION}
    grid = [{"regularization": strength, "max_bonus": cap, **_score(baselines["validation"], features, head, cap, classes)}
            for strength, head in heads.items() for cap in BONUS_CAPS]
    chosen = max(grid, key=lambda row: (row["head_classes_macro_f1"], row["metrics"]["macro_f1"], -row["max_bonus"]))
    head = heads[chosen["regularization"]]
    comparison = {partition: {
        "baseline": _score(rows, features, head, 0, classes),
        "crop_head": _score(rows, features, head, chosen["max_bonus"], classes),
        "gated": sum(row["clip_id"] in gated for row in rows),
        "gated_with_crops": sum(row["clip_id"] in features and bool(features[row["clip_id"]].any()) for row in rows),
    } for partition, rows in baselines.items()}
    with (output / "head.npz").open("xb") as stream:
        np.savez_compressed(stream, classes=list(classes), center=head[0], coefficients=head[1],
                            max_bonus=chosen["max_bonus"])
    write_json(output / "result.json", {
        "knowledge_source": rules["source"], "ontology_sha256": rules["ontology_sha256"],
        **crop_manifest,
        "split_by_subject": split, "head_classes": classes, "train_clip_ids": [row["clip_id"] for row in available],
        "train_counts": Counter(truth), "validation_grid": grid,
        "selected_max_bonus": chosen["max_bonus"], "selected_regularization": chosen["regularization"],
        "comparison": comparison,
    })
    return comparison
