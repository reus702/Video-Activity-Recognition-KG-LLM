"""Baxter window-level cues from approximately aligned video and robot streams."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from src.common.artifacts import file_digest, source_identity, write_json
from src.common.phase_rules import phase_support
from src.datasets.baxter.ablation import BASE_GRID
from src.datasets.baxter.knowledge import graph_rules
from src.datasets.baxter.media import STATE_STREAMS, read_cache_manifest
from src.datasets.baxter.pilot import load_pilot
from src.datasets.baxter.telemetry import _time
from src.datasets.baxter.visual_cue_evaluation import evaluate_cue_rankings
from src.datasets.baxter.visual_cues import clip_observations, cue_metrics, cue_scores, fit_cue_head


CUES = ("ObjectHeld", "HeldObjectRising", "HeldObjectDescending")
VERTICAL_ACTIONS = ("pick", "lower")
ALIGNMENT_JITTER = 0.15


def _read_streams(cache, files):
    gripper, endpoint = (json.loads(cache.read(files[name])) for name in STATE_STREAMS)
    gripper.sort(key=lambda row: _time(row["timestamp"]))
    endpoint.sort(key=lambda row: _time(row["header"]["stamp"]))
    hand_t = np.array([_time(row["timestamp"]) for row in gripper])
    arm_t = np.array([_time(row["header"]["stamp"]) for row in endpoint])
    held = np.array([row["gripping"] == 1 or row["force"] >= 8 for row in gripper])
    xyz = np.array([[row["pose"]["position"][axis] for axis in ("x", "y", "z")] for row in endpoint])
    return hand_t, arm_t, held, xyz


def align_clip(clip_start, clip_end, hand_times, peers):
    """Estimate offset from other paired clip endings in the same trial."""
    if len(peers) < 3:
        return {"status": "insufficient_peers"}
    offset = float(np.median(peers))
    early = float(hand_times[0] - offset - clip_start)
    late = float(hand_times[-1] - offset - clip_end)
    spread = float(np.median(np.abs(np.asarray(peers) - offset)))
    accepted = spread <= 0.12 and abs(late) <= 0.25 and -0.25 <= early <= 0.65
    return {"status": "accepted" if accepted else "boundary_residual", "offset_seconds": offset,
            "start_residual_seconds": early, "end_residual_seconds": late, "peer_mad_seconds": spread}


def _target(sensor_start, sensor_end, streams):
    hand_t, arm_t, held, xyz = streams
    lo = max(sensor_start, hand_t[0], arm_t[0])
    hi = min(sensor_end, hand_t[-1], arm_t[-1])
    if hi - lo < 0.75 * (sensor_end - sensor_start):
        return None
    times = np.linspace(lo, hi, 20)
    grip = held[np.searchsorted(hand_t, times, side="right") - 1].mean()
    motion = np.column_stack([np.interp(times, arm_t, axis) for axis in xyz.T])
    dz = float(np.median(motion[-3:, 2]) - np.median(motion[:3, 2]))
    travel = np.abs(np.diff(motion[:, 2])).sum()
    vertical = (grip >= 0.8 and abs(dz) >= 0.02 and abs(dz) >= 0.60 * travel
                and np.linalg.norm(np.ptp(motion[:, :2], axis=0)) < 0.12)
    return int(grip >= 0.7), int(vertical and dz > 0), int(vertical and dz < 0)


def window_target(start, end, offset, streams):
    """Keep a supervision target only if it survives plausible clock changes."""
    labels = {_target(start + offset + jitter, end + offset + jitter, streams)
              for jitter in (-ALIGNMENT_JITTER, 0.0, ALIGNMENT_JITTER)}
    return labels.pop() if len(labels) == 1 else None


def _load_windows(report_path, rgb_path, report):
    entry = json.loads(report_path.read_bytes())
    index = report_path.with_name("windows.json")
    vectors = report_path.with_name("embeddings.npz")
    if (entry["source_report_sha256"] != file_digest(rgb_path) or entry["camera"] != report["camera"]
            or entry["encoder"] != report["weights"] or entry["split_by_object"] != report["split_by_object"]
            or entry["windows_sha256"] != file_digest(index) or entry["embeddings_sha256"] != file_digest(vectors)):
        raise ValueError("The Baxter window cache does not match the RGB pilot")
    windows = json.loads(index.read_bytes())
    with np.load(vectors, allow_pickle=False) as cache:
        ids = [row["clip_id"] for row in windows]
        matrix = cache["embeddings"]
        if len(set(ids)) != len(ids) or ids != cache["clip_ids"].tolist() or matrix.shape != (len(ids), 512):
            raise ValueError("Invalid window IDs or embeddings")
    return windows, matrix


def _supervision(clips, windows, rgb, media_path):
    groups, streams, alignment = defaultdict(list), {}, {}
    with ZipFile(media_path) as media:
        manifest = read_cache_manifest(media, rgb)
        for clip in clips:
            cid = clip["clip_id"]
            streams[cid] = _read_streams(media, manifest["state_files"][cid])
            end_offset = float(streams[cid][0][-1] - float(clip["end_timestamp"]))
            groups[clip["trial_id"]].append((cid, end_offset))
    for clip in clips:
        cid = clip["clip_id"]
        peers = [offset for peer_id, offset in groups[clip["trial_id"]] if peer_id != cid]
        alignment[cid] = align_clip(float(clip["start_timestamp"]), float(clip["end_timestamp"]), streams[cid][0], peers)
    labels = {}
    for window in windows:
        cid = window["segment_id"]
        shift = alignment[cid]
        if shift["status"] == "accepted":
            a, b = (float(window["sampled_frame_timestamps"][i]) for i in (0, -1))
            target = window_target(a, b, shift["offset_seconds"], streams[cid])
            if target is not None:
                labels[window["clip_id"]] = target
    return alignment, labels


def temporal_observations(windows, scores, threshold, clips_by_id):
    grouped = defaultdict(list)
    for window, values in zip(windows, scores, strict=True):
        cid = window["segment_id"]
        origin = float(clips_by_id[cid]["start_timestamp"])
        start, end = [float(window["sampled_frame_timestamps"][i]) - origin for i in (0, -1)]
        for cue, score in zip(CUES, values, strict=True):
            if score >= threshold:
                grouped[cid].append({"phase": cue, "confidence": float(score), "source": "rgb_predicted_window_cue",
                                     "start": start, "end": end, "clip_id": cid, "window_id": window["clip_id"]})
    return grouped


def train_temporal_cues(rgb_path, windows_path, clip_cue_path, media_path, output):
    if output.exists():
        raise FileExistsError(output)
    rgb, clips, splits = load_pilot(rgb_path)
    prior = json.loads(clip_cue_path.read_bytes())
    if (prior["provenance"]["rgb_report_sha256"] != file_digest(rgb_path)
            or prior["provenance"]["media"] != source_identity(media_path)):
        raise ValueError("Use the same RGB pilot and sensor cache as the whole-clip experiment")
    clips_by_id = {clip["clip_id"]: clip for clip in clips}
    windows, matrix = _load_windows(windows_path, rgb_path, rgb)
    for win in windows:
        parent = clips_by_id[win["segment_id"]]
        if (win["object_id"] != parent["object_id"] or win["trial_id"] != parent["trial_id"]
                or not float(parent["start_timestamp"]) <= float(win["sampled_frame_timestamps"][0])
                < float(win["sampled_frame_timestamps"][-1]) <= float(parent["end_timestamp"])):
            raise ValueError(f"Window does not belong to its parent clip: {win['clip_id']}")
    alignment, labels = _supervision(clips, windows, rgb, media_path)
    part_ids = {part: {clips[i]["clip_id"] for i in ids} for part, ids in splits.items()}
    labeled_rows = {part: [i for i, win in enumerate(windows)
                          if win["segment_id"] in ids and win["clip_id"] in labels] for part, ids in part_ids.items()}
    targets = np.asarray([labels.get(w["clip_id"], (0, 0, 0)) for w in windows], dtype=np.float32)
    coverage = {part: {"alignment": dict(Counter(alignment[cid]["status"] for cid in part_ids[part])),
                       "labeled_windows": len(indices), "positive_windows": dict(zip(CUES, targets[indices].sum(0).tolist()))}
                for part, indices in labeled_rows.items()}
    for part, row in coverage.items():
        print(f"Baxter local cues | {part} | {row}", flush=True)
    torch.set_num_threads(min(torch.get_num_threads(), 2))
    head, grid = fit_cue_head(matrix, targets, labeled_rows["support"], labeled_rows["validation"], cues=CUES)
    scores = cue_scores(matrix, head, cues=CUES)
    timed = temporal_observations(windows, scores, head["threshold"], clips_by_id)
    old_head = json.loads(clip_cue_path.with_name("head.json").read_bytes())
    embedding_path = rgb_path.with_name("embeddings.npz")
    if file_digest(embedding_path) != rgb["embeddings_sha256"] or old_head["provenance"] != prior["provenance"]:
        raise ValueError("The whole-clip head and training cache must match the comparison")
    with np.load(embedding_path, allow_pickle=False) as cache:
        if cache["clip_ids"].tolist() != list(clips_by_id):
            raise ValueError("Whole-clip embedding IDs differ")
        whole_scores = cue_scores(cache["embeddings"], old_head)
    rules = graph_rules(prior["phase_rules"])
    singles = {key: value for key, value in rules.items() if len(key[0]) == 1}
    temporal = {key: value for key, value in rules.items()
                if key[1] in VERTICAL_ACTIONS and set(key[0]) <= set(CUES)}
    eligible = {win["segment_id"] for win in windows}
    baseline, new = {}, {}
    for clip, values in zip(clips, whole_scores, strict=True):
        cid = clip["clip_id"]
        duration = float(clip["end_timestamp"]) - float(clip["start_timestamp"])
        obs = clip_observations(values, old_head["threshold"], 0.0, duration)
        baseline[cid] = phase_support(obs, (), singles, 15.0)
        if cid not in eligible:
            new[cid] = baseline[cid]
            continue
        local_single, local_ordered = phase_support(timed.get(cid, ()), (), temporal, 15.0)
        retained = {action: evidence for action, evidence in baseline[cid][0].items() if action not in VERTICAL_ACTIONS}
        new[cid] = ({**retained, **local_single}, local_ordered)

    def run(part, matches, weights, details=False):
        return evaluate_cue_rankings(rgb, clips_by_id, part_ids[part], part, matches, weights, details=details)

    base_weights = prior["results"]["validation"]["stages"]["rgb_kg_visual"]["weights"]
    ordered_grid = {bonus: run("validation", new, (base_weights[0], bonus))["metrics"]["macro_f1"]["mean"]
                    for bonus in BASE_GRID}
    ordered_bonus = max(ordered_grid, key=lambda bonus: (ordered_grid[bonus], -bonus))
    stages = {"rgb": (baseline, (0.0, 0.0)), "whole_clip_kg": (baseline, base_weights),
              "window_single": (new, (base_weights[0], 0.0)),
              "window_ordered": (new, (base_weights[0], ordered_bonus)),
              "window_ordered_fixed_control": (new, (base_weights[0], 0.08))}
    results = {}
    for part in ("validation", "test"):
        selected = labeled_rows[part]
        reference_matches = Counter((action, clips_by_id[cid]["ground_truth"])
                                    for cid in part_ids[part] for action in new[cid][1])
        summary = {"cue_metrics": cue_metrics(targets[selected], scores[selected] >= head["threshold"], CUES),
                   "ordered_matches": dict(Counter(action for cid in part_ids[part] for action in new[cid][1])),
                   "ordered_matches_by_reference_action": [{"supported": action, "reference": reference, "clips": count}
                                                          for (action, reference), count in sorted(reference_matches.items())],
                   "stages": {}}
        print(f"{part} | local cue Macro-F1 {summary['cue_metrics']['macro_f1']:.2%} | "
              f"pairs {summary['ordered_matches']}", flush=True)
        for stage, (matches, weights) in stages.items():
            score = run(part, matches, weights, True)
            summary["stages"][stage] = {"weights": weights, **score}
            metrics = score["metrics"]
            print(f"{part} | {stage} | accuracy {metrics['accuracy']['mean']:.2%} | "
                  f"Macro-F1 {metrics['macro_f1']['mean']:.2%} | {score['changes_vs_rgb']}", flush=True)
        if summary["stages"]["whole_clip_kg"]["metrics"] != prior["results"][part]["stages"]["rgb_kg_visual"]["metrics"]:
            raise ValueError(f"The previous whole-clip result could not be reproduced: {part}")
        results[part] = summary
    provenance = {"rgb_report_sha256": file_digest(rgb_path), "windows_report_sha256": file_digest(windows_path),
                  "clip_cue_report_sha256": file_digest(clip_cue_path), "media": source_identity(media_path)}
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "head.json", {**head, "provenance": provenance})
    write_json(output / "alignment.json", {"clip_alignment": alignment, "window_targets": labels})
    write_json(output / "window_predictions.json", {win["clip_id"]: dict(zip(CUES, row.tolist()))
                                                     for win, row in zip(windows, scores, strict=True)})
    write_json(output / "result.json", {"provenance": provenance, "coverage": coverage, "training_grid": grid,
               "alignment_jitter_seconds": ALIGNMENT_JITTER, "ordered_bonus_grid": ordered_grid,
               "rules": [{"phases": phases, "action": action, "queries": queries}
                         for (phases, action), queries in temporal.items()], "results": results})
    print(f"Saved: {output / 'result.json'}", flush=True)
