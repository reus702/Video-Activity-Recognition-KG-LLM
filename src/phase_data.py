import json
import math
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

from src.batch import source_identity, write_json
from src.experiment import file_digest
from src.knowrob_queries import PHASES
from src.wrist_rgb import load_wrist_clips


DEVELOPMENT_PARTITIONS = ("support", "validation")


def sampled_cells(clip):
    """Align the two R(2+1)D temporal features with two groups of eight RGB samples."""
    times = clip["original_frame_times"]
    if len(times) != 16 or not all(map(math.isfinite, times)) or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError(f"Expected 16 increasing RGB sample timestamps for {clip['clip_id']}")
    return times[:8], times[8:]


def read_phases(path, original_camera_times):
    events, omitted = [], []
    with h5py.File(path, "r") as source:
        camera_times = np.asarray(source["timestamps/hand"]).reshape(-1)
        if not np.array_equal(camera_times, original_camera_times):
            raise ValueError(f"Original hand timestamps differ from saved RGB for {path.name}")
        for segment_id, segment in source["segments_info"].items():
            for phase_id, phase in segment.get("low_level", {}).items():
                name = phase["text"][()].decode().strip()
                if name not in PHASES:
                    raise ValueError(f"Unexpected phase {name!r} in {path.name}")
                start, end = float(phase["start"][()]), float(phase["end"][()])
                event = {"segment_id": segment_id, "phase_id": phase_id, "phase": name,
                         "success": bool(phase["success"][()])}
                if not math.isfinite(start) or not math.isfinite(end) or start >= end:
                    omitted.append(event)
                    continue
                events.append({**event, "start": start, "end": end})
    return sorted(events, key=lambda event: event["start"]), omitted


def annotated_cells(clip, events):
    """Return observed phase names and annotation coverage for each group of samples."""
    cells = []
    for times in sampled_cells(clip):
        assignments = [set() for _ in times]
        for event in events:
            if event["start"] > times[-1]:
                break
            if event["end"] <= times[0]:
                continue
            for names, time in zip(assignments, times, strict=True):
                if event["start"] <= time < event["end"]:
                    names.add(event["phase"])
        names = set().union(*assignments)
        cells.append({"phases": sorted(names), "covered_samples": sum(bool(names) for names in assignments)})
    return cells


def prepare_phases(plan_path, raw_dir, output_path, rgb_dir=None):
    """Read low-level intervals from the support and validation recordings only."""
    raw_dir, output_path = Path(raw_dir), Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"Phase labels already exist: {output_path}")
    plan, recordings, clips = load_wrist_clips(plan_path, DEVELOPMENT_PARTITIONS, rgb_dir)
    records = {}
    partitions = {rid: part for part in DEVELOPMENT_PARTITIONS for rid in plan["split"][part]}
    for recording_id, source in sorted(recordings.items()):
        path = raw_dir / f"{recording_id}.h5"
        original = source["directory"] / f"{recording_id}_hand_timestamps.npy"
        identity = source_identity(path)
        intervals, omitted = read_phases(path, np.load(original, allow_pickle=False))
        if source_identity(path) != identity:
            raise ValueError(f"Recording changed while reading {path}")
        records[recording_id] = {"partition": partitions[recording_id], "source": identity,
                                 "events": intervals, "invalid_intervals": omitted}

    counts = {part: Counter() for part in DEVELOPMENT_PARTITIONS}
    clip_counts = Counter()
    for clip in clips:
        record = records[clip["recording_id"]]
        cells = annotated_cells(clip, record["events"])
        for cell in cells:
            if cell["covered_samples"] >= 4:
                counts[record["partition"]].update(cell["phases"])
        clip_counts[record["partition"]] += any(cell["covered_samples"] >= 4 for cell in cells)
    result = {"schema_version": 1, "source_plan_sha256": file_digest(plan_path), "camera": "hand",
              "counts_by_partition": {part: {phase: counts[part][phase] for phase in PHASES}
                                      for part in DEVELOPMENT_PARTITIONS},
              "usable_clips": dict(clip_counts),
              "omitted_intervals": sum(len(row["invalid_intervals"]) for row in records.values()),
              "recordings": records}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_path, result)
    return result


def load_phase_targets(path, plan_path, plan):
    targets = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = {rid: part for part in DEVELOPMENT_PARTITIONS for rid in plan["split"][part]}
    actual = {rid: row["partition"] for rid, row in targets["recordings"].items()}
    if (targets.get("schema_version") != 1 or targets["camera"] != "hand"
            or targets["source_plan_sha256"] != file_digest(plan_path) or actual != expected):
        raise ValueError("Phase targets must match the wrist plan, support and validation recordings")
    return targets["recordings"]
