"""Replay a frozen Atlas Dione action head on test clips without overlap."""

import json
import math
from collections import defaultdict
from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F

from src.common.artifacts import file_digest, write_json
from src.common.evaluation import classification_metrics
from src.datasets.atlas_dione.ablation import previous_clips
from src.datasets.atlas_dione.action_head import CosineActionHead, _align_scores, _graph_replay, _prototype_scores, _rank
from src.datasets.atlas_dione.annotations import ACTIONS
from src.datasets.atlas_dione.knowledge import load_rules
from src.datasets.atlas_dione.reasoner import export_timelines


def overlapping_ids(recordings, minimum_seconds):
    """Mark both participants of every overlap, including pairs with the same label."""
    excluded = set()
    for sequence in recordings.values():
        for earlier, later in combinations(sequence, 2):
            overlap = min(earlier["end_seconds"], later["end_seconds"]) - max(earlier["start_seconds"], later["start_seconds"])
            if overlap > minimum_seconds:
                excluded.update((earlier["clip_id"], later["clip_id"]))
    return excluded


def _metrics(rows):
    result = classification_metrics(rows, ACTIONS)
    observed = [label for label, count in result["class_counts"].items() if count]
    return {**result, "macro_f1_present_classes": float(np.mean([result["f1_by_class"][label] for label in observed])),
            "absent_test_classes": sorted(set(ACTIONS) - set(observed))}


def replay_without_overlap(baseline, action_run, graph_file, motion_file, output, *, minimum_seconds=0.0,
                           export_timeline=False, partition="test"):
    if output.exists():
        raise FileExistsError(output)
    if not math.isfinite(minimum_seconds) or minimum_seconds < 0:
        raise ValueError("Minimum overlap must be finite and nonnegative")
    if partition not in ("validation", "test"):
        raise ValueError("Choose validation or test")
    rgb_report_file = baseline / "result.json"
    clip_file, vectors_file = baseline / "clips.json", baseline / "embeddings.npz"
    rgb = json.loads(rgb_report_file.read_bytes())
    clips = json.loads(clip_file.read_bytes())
    measurements = json.loads(motion_file.read_bytes())
    graph = load_rules(graph_file)
    action_report_file, checkpoint_file = action_run / "result.json", action_run / "head.pt"
    report = json.loads(action_report_file.read_bytes())
    if (report["rgb_report_sha256"] != file_digest(rgb_report_file)
            or rgb["clips_sha256"] != file_digest(clip_file)
            or report["embedding_sha256"] != file_digest(vectors_file)
            or report["motion_sha256"] != file_digest(motion_file)
            or report["ontology_sha256"] != graph["ontology_sha256"]
            or report["head_checkpoint_sha256"] != file_digest(checkpoint_file)):
        raise ValueError("Expected the matching RGB, head checkpoint, motion and KnowRob artifacts")
    with np.load(vectors_file) as data:
        if data["clip_ids"].tolist() != [row["clip_id"] for row in clips]:
            raise ValueError("Clip and embedding manifests differ")
        vectors = torch.from_numpy(data["embeddings"])
    split = report["split_by_subject"]
    train = [i for i, row in enumerate(clips) if row["subject_id"] in split["support"]]
    query = [i for i, row in enumerate(clips) if row["subject_id"] in split[partition]]
    if [clips[i]["clip_id"] for i in train] != report["train_clip_ids"]:
        raise ValueError("Saved training clip IDs differ from the support split")
    state = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
    selected = state["score_fusion"]
    if tuple(state["classes"]) != ACTIONS or selected != report["selected_fusion"]:
        raise ValueError("Classifier and report calibration differ")
    head = CosineActionHead(vectors.shape[1], state["calibration"]["hidden_size"])
    head.load_state_dict(state["parameters"])
    head.eval()
    with torch.inference_mode():
        scores = head(F.normalize(vectors - state["centre"])).numpy()
    prototypes = _prototype_scores(vectors, train, clips)
    portion = selected["head_fraction"]
    fused = scores if portion is None else portion * _align_scores(scores, prototypes) + (1 - portion) * prototypes

    recording_ids = {clips[i]["recording_id"] for i in query}
    records = defaultdict(list)
    for row in [*clips, *rgb["excluded_annotations"]]:
        if row["recording_id"] in recording_ids:
            records[row["recording_id"]].append(row)
    for rows in records.values():
        rows.sort(key=lambda row: (row["start_seconds"], row["end_seconds"], row["segment_id"]))
    excluded = overlapping_ids(records, minimum_seconds)
    kept = [i for i in query if clips[i]["clip_id"] not in excluded]
    if not kept:
        raise ValueError(f"The overlap filter excluded all {partition} clips")
    kept_ids = {clips[i]["clip_id"] for i in kept}
    filtered_records = {name: [{**row, "status": "excluded_overlap"} if row["clip_id"] in excluded else row
                               for row in rows] for name, rows in records.items()}

    def replay(indices, recordings):
        rank = _rank(clips, indices, fused)
        previous = previous_clips(row for rows in recordings.values() for row in rows)
        on_graph, trace, protocol, protocol_rank = _graph_replay(rank, graph, previous, recordings, measurements["clips"],
                                                               selected["kg_bonus"], selected["pull_protocol_bonus"])
        return {"head_only": _rank(clips, indices, scores), "fusion_rgb": rank, "fusion_kg": on_graph,
                "fusion_kg_protocol": protocol_rank}, trace, protocol

    full, _, _ = replay(query, records)
    strict, trace, protocol = replay(kept, filtered_records)
    for name, original in (("head_only", "supervised_rgb"), ("fusion_rgb", "selected_rgb"),
                           ("fusion_kg", "selected_rgb_kg"), ("fusion_kg_protocol", "selected_rgb_kg_protocol")):
        if _metrics(full[name])["confusion_matrix"] != report["results"][partition][original]["metrics"]["confusion_matrix"]:
            raise ValueError(f"Full replay differs from saved results for {name}")
    result = {
        "action_report_sha256": file_digest(action_report_file), f"{partition}_subjects": split[partition],
        "selection": {"exclude_whole_clip_if_overlap_seconds_greater_than": minimum_seconds,
                      "include_same_label_and_marked_annotations": True,
                      f"considered_{partition}_clips": len(query), "excluded_ids": sorted(excluded & {clips[i]["clip_id"] for i in query}),
                      "kept_ids": sorted(kept_ids)},
        f"full_{partition}": {name: _metrics(rows) for name, rows in full.items()},
        f"kept_{partition}_full_context": {name: _metrics([row for row in rows if row["clip_id"] in kept_ids])
                                          for name, rows in full.items()},
        f"kept_{partition}_filtered_context": {name: _metrics(rows) for name, rows in strict.items()},
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "result.json", result)
    if export_timeline:
        timelines = export_timelines(strict["fusion_rgb"], strict["fusion_kg"], strict["fusion_kg_protocol"],
                                     trace, protocol, filtered_records, graph, measurements["clips"], selected)
        write_json(output / "reasoner_replay.json", {**timelines, "partition": partition,
                   "clip_manifest_sha256": rgb["clips_sha256"], "action_report_sha256": result["action_report_sha256"]})
    return result
