import random
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path, PurePosixPath
from time import monotonic

import cv2
import numpy as np

from src.common.artifacts import file_digest, source_identity, write_json
from src.common.feature_extraction import VIDEO_WEIGHTS, VideoFeatureExtractor
from src.datasets.baxter.archive import open_baxter_tar
from src.datasets.baxter.pilot import CLASSES, choose_support, score_prototypes


CAMERA = "camera_rgb_image_raw"
FRAME_COUNT = 16


def behavior_name(folder):
    return folder.split("_", maxsplit=2)[1].split("-", maxsplit=1)[1]


def decode_jpeg(payload, source):
    image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Invalid JPEG: {source}")
    return image


def _object_groups(tar):
    previous = None
    clips = defaultdict(list)
    seen = set()
    for entry in tar:
        parts = PurePosixPath(entry.name).parts
        if not parts or not parts[0].startswith("baxter_"):
            continue
        object_id = parts[0]
        if object_id != previous:
            if previous is not None:
                yield previous, clips
            if object_id in seen:
                raise ValueError(f"Object files are not contiguous: {object_id}")
            seen.add(object_id)
            previous, clips = object_id, defaultdict(list)
        if (len(parts) == 5 and parts[3] == CAMERA and entry.isfile() and parts[4].endswith(".jpg")
                and behavior_name(parts[2]) in CLASSES):
            with tar.extractfile(entry) as stream:
                clips[parts[1], parts[2]].append((Decimal(Path(parts[4]).stem), entry.name, stream.read()))
    if previous is not None:
        yield previous, clips


def _encode_clip(encoder, trial_id, behavior, frames):
    frames = sorted(frames)
    times = [entry[0] for entry in frames]
    if len(times) < FRAME_COUNT or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError(f"Insufficient unique RGB timestamps: {trial_id}/{behavior}")
    indices = np.rint(np.linspace(0, len(frames) - 1, FRAME_COUNT)).astype(int)
    selected = [frames[i] for i in indices]
    images = [decode_jpeg(payload, name) for _, name, payload in selected]
    embedding = encoder.extract(images)
    if embedding.shape != (512,) or not np.isfinite(embedding).all() or np.linalg.norm(embedding) == 0:
        raise ValueError(f"Invalid RGB embedding in {trial_id}/{behavior}")
    return {
        "clip_id": f"{trial_id}/{behavior}", "object_id": trial_id.split("/")[0], "trial_id": trial_id,
        "ground_truth": behavior_name(behavior), "start_timestamp": str(times[0]), "end_timestamp": str(times[-1]),
        "sampled_frame_indices_zero_based": indices.tolist(),
        "sampled_frame_members": [entry[1] for entry in selected],
        "sampled_frame_timestamps": [str(entry[0]) for entry in selected], "original_frame_count": len(frames),
    }, embedding


def prepare_rgb_pilot(source, output, *, object_limit=12, shots=10):
    """Build the first complete object groups in the release and the initial RGB report."""
    if object_limit < 5 or not 1 <= shots <= 5 * int(object_limit * 0.6):
        raise ValueError("Use at least five objects and enough support objects for the requested shots")
    output = Path(output)
    output.mkdir(parents=True)
    identity = source_identity(source)
    encoder = VideoFeatureExtractor()
    objects, clips, features = [], [], []
    started = monotonic()
    with open_baxter_tar(source) as tar:
        for identifier, rows in _object_groups(tar):
            counts = Counter(behavior_name(behavior) for _, behavior in rows)
            if counts != {label: 5 for label in CLASSES}:
                print(f"Skipped incomplete object {identifier}", flush=True)
                continue
            for (trial, behavior), frames in sorted(rows.items()):
                entry, vector = _encode_clip(encoder, f"{identifier}/{trial}", behavior, frames)
                clips.append(entry)
                features.append(vector)
            objects.append(identifier)
            print(f"Baxter RGB | {len(objects)}/{object_limit} objects | {monotonic() - started:.0f}s", flush=True)
            if len(objects) == object_limit:
                break
    if len(objects) != object_limit or source_identity(source) != identity:
        raise ValueError("The archive changed or contains too few complete objects")
    shuffled = sorted(objects)
    random.Random(42).shuffle(shuffled)
    n_support, n_validation = int(object_limit * 0.6), int(object_limit * 0.2)
    split = {"support": sorted(shuffled[:n_support]), "validation": sorted(shuffled[n_support:n_support+n_validation]),
             "test": sorted(shuffled[n_support+n_validation:])}
    indices = {part: [i for i, row in enumerate(clips) if row["object_id"] in set(values)]
               for part, values in split.items()}
    support = {str(seed): choose_support(clips, indices["support"], CLASSES, shots, seed) for seed in range(10)}
    embeddings = np.vstack(features)
    em_path = output / "embeddings.npz"
    with em_path.open("xb") as stream:
        np.savez_compressed(stream, clip_ids=[row["clip_id"] for row in clips], embeddings=embeddings)
    write_json(output / "clips.json", clips)
    seeds, partitions = score_prototypes(clips, embeddings, CLASSES, indices, support)
    report = {"schema_version": 1, "dataset": "Baxter-UR5 95-Objects (Baxter)", "camera": CAMERA,
              "frame_count": FRAME_COUNT, "weights": str(VIDEO_WEIGHTS), "device": str(encoder.device),
              "archive": str(source), "archive_size": identity["size"], "archive_mtime_ns": identity["mtime_ns"],
              "sampling": "16 uniformly spaced head RGB JPEGs per clip", "class_order": CLASSES,
              "split_by_object": split, "shots": shots, "split_seed": 42, "seeds": seeds,
              "clips_sha256": file_digest(output / "clips.json"), "embeddings_sha256": file_digest(em_path),
              **partitions}
    write_json(output / "result.json", report)
    return report
