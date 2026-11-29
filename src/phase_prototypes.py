from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from src.batch import source_identity, write_json
from src.evaluation import aggregate_metrics, classification_metrics
from src.experiment import file_digest
from src.feature_extraction import VIDEO_WEIGHTS
from src.knowrob_queries import PHASES
from src.phase_data import annotated_cells, load_phase_targets, sampled_cells
from src.phase_evaluation import action_comparison, collect_phase_support, load_phase_rules
from src.phase_training import phase_metrics
from src.prototype_classifier import PrototypeClassifier
from src.splitting import select_support
from src.wrist_rgb import encode_wrist, frozen_wrist_encoder, load_wrist_clips, wrist_device


def phase_segment_candidates(clips, labels):
    """Keep one eligible cell per recording and segment for each phase and sign."""
    candidates = {phase: ({}, {}) for phase in PHASES}
    events_by_segment = defaultdict(list)
    for recording_id in {clip["recording_id"] for clip in clips}:
        for event in labels[recording_id]["events"]:
            events_by_segment[recording_id, event["segment_id"]].append(event)
    for clip in clips:
        key = clip["recording_id"], clip["segment_id"]
        events = events_by_segment[key]
        if not events:
            continue
        for index, times in enumerate(sampled_cells(clip)):
            covered = set()
            by_phase = defaultdict(set)
            for event in events:
                samples = {time for time in times if event["start"] <= time < event["end"]}
                by_phase[event["phase"]].update(samples)
                covered.update(samples)
            if len(covered) < 4:
                continue
            for phase in PHASES:
                count = len(by_phase[phase])
                absent, present = candidates[phase]
                if count == 0 and (key not in absent or len(covered) > absent[key][0]):
                    absent[key] = (len(covered), clip["clip_id"], index)
                if count >= 4 and (key not in present or count > present[key][0]):
                    present[key] = (count, clip["clip_id"], index)
    return candidates


def select_phase_support(candidates, shots, seed):
    """Draw positive and negative cells from different segments for each phase."""
    rng = np.random.default_rng(seed)
    selected = {}
    for phase, (absent, present) in candidates.items():
        positive_keys = sorted(present)
        if len(positive_keys) < shots:
            raise ValueError(f"{phase} needs {shots} positive segments, found {len(positive_keys)}")
        positive = [positive_keys[i] for i in rng.choice(len(positive_keys), shots, replace=False)]
        negative_keys = sorted(absent.keys() - set(positive))
        if len(negative_keys) < shots:
            raise ValueError(f"{phase} needs {shots} distinct negative segments, found {len(negative_keys)}")
        negative = [negative_keys[i] for i in rng.choice(len(negative_keys), shots, replace=False)]
        selected[phase] = {"absent": [absent[key][1:] for key in negative],
                           "present": [present[key][1:] for key in positive]}
    return selected


def phase_scores(vectors, support, features):
    """Score presence by relative cosine distance to the two class means."""
    shape = vectors.shape[:-1]
    vectors = vectors.astype(np.float64).reshape(-1, vectors.shape[-1])
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    scores = []
    for phase in PHASES:
        selected = support[phase]
        classifier = PrototypeClassifier()
        labels = [label for label, cells in selected.items() for _ in cells]
        embeddings = [features[cid][index] for cells in selected.values() for cid, index in cells]
        classifier.fit(embeddings, labels)
        means = np.stack([classifier.prototypes[label] for label in ("absent", "present")])
        directions = means / np.linalg.norm(means, axis=1, keepdims=True)
        distances = np.clip(1 - vectors @ directions.T, 0, 2)
        total = distances.sum(axis=1)
        scores.append(np.divide(distances[:, 0], total, out=np.full(len(total), 0.5), where=total > 0))
    return np.stack(scores, axis=-1).reshape(*shape, len(PHASES))


def ordered_examples(visual, single, ordered):
    examples = {}
    for before, after_single, after in zip(visual, single, ordered, strict=True):
        truth = before["ground_truth"]
        old, middle, new = [row["candidates"][0]["action"] for row in (before, after_single, after)]
        if old != truth and new == truth:
            kind = "ordered_only_correction" if middle != truth else "correction"
        elif old == truth and new != truth:
            kind = "regression"
        else:
            continue
        examples.setdefault(kind, {"clip_id": before["clip_id"], "recording_id": before["recording_id"],
                                   "segment_id": before["segment_id"], "ground_truth": truth,
                                   "original_frame_times": before["original_frame_times"],
                                   "visual": before["candidates"], "single": after_single["candidates"],
                                   "ordered": after["candidates"]})
    return examples


def evaluate_phase_prototypes(plan_path, targets_path, rules_path, output_dir, *, shots=10, seeds=(0,),
                              confidences=(0.55,), bonuses=(0.02, 0.2), batch_size=4, history_seconds=6, rgb_dir=None):
    """Run the paired wrist validation with two prototype branches and a frozen encoder."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    if (shots < 1 or batch_size < 1 or not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds)
            or not confidences or len(set(confidences)) != len(confidences)
            or not bonuses or len(set(bonuses)) != len(bonuses)
            or any(not 0.5 <= value <= 1 for value in confidences)
            or any(not 0 < value <= 1 for value in bonuses)
            or not np.isfinite(history_seconds) or history_seconds <= 0):
        raise ValueError("Invalid support, reranking or batch settings")
    plan, recordings, clips = load_wrist_clips(plan_path, ("support", "validation"), rgb_dir)
    labels = load_phase_targets(targets_path, plan_path, plan)
    rules = load_phase_rules(rules_path)
    classes = plan["classes"]
    support_ids = set(plan["split"]["support"])
    validation_ids = set(plan["split"]["validation"])
    phase_pool = phase_segment_candidates([row for row in clips if row["recording_id"] in support_ids], labels)
    action_support = {seed: select_support(clips, support_ids, classes, shots, seed) for seed in seeds}
    phase_support = {seed: select_phase_support(phase_pool, shots, seed) for seed in seeds}
    support_needed = {row["clip_id"] for support in action_support.values() for row in support}
    support_needed.update(cid for support in phase_support.values() for sign in support.values()
                          for cells in sign.values() for cid, _ in cells)
    timeline = [row for row in clips if row["recording_id"] in validation_ids]
    query = [row for row in timeline if row["ground_truth"] in classes]
    selected = [row for row in clips if row["clip_id"] in support_needed] + timeline
    clip_ids = [row["clip_id"] for row in selected]
    if len(set(clip_ids)) != len(clip_ids):
        raise ValueError("Support and validation clips must be distinct")

    device = wrist_device()
    print(f"Frozen Kinetics encoder | {device} | {len(support_needed)} support clips | "
          f"{len(timeline)} validation clips ({len(query)} macroaction queries)", flush=True)
    encoder = frozen_wrist_encoder(device)
    used_recordings = {row["recording_id"] for row in selected}
    video_paths = {rid: row["directory"] / f"{row['directory'].name}.mp4"
                   for rid, row in recordings.items() if rid in used_recordings}
    sources = {rid: source_identity(path) for rid, path in video_paths.items()}
    data = encode_wrist(selected, recordings, encoder, batch_size, device, "Frozen RGB").numpy().transpose(0, 2, 1)
    if data.shape != (len(selected), 2, 512) or np.any(np.linalg.norm(data, axis=-1) == 0):
        raise ValueError("Expected two nonzero temporal embeddings for each wrist clip")
    if any(source_identity(video_paths[rid]) != identity for rid, identity in sources.items()):
        raise ValueError("A wrist video changed during extraction")
    features = dict(zip(clip_ids, data, strict=True))
    timeline_vectors = np.stack([features[row["clip_id"]] for row in timeline])
    validation_cells = [annotated_cells(row, labels[row["recording_id"]]["events"]) for row in timeline]
    truth = torch.tensor([[[phase in cell["phases"] for phase in PHASES] for cell in cells]
                          for cells in validation_cells])
    mask = torch.tensor([[cell["covered_samples"] >= 4 for cell in cells] for cells in validation_cells])
    visual_by_seed, results = {}, []
    for seed in seeds:
        support = action_support[seed]
        classifier = PrototypeClassifier()
        classifier.fit([features[row["clip_id"]].mean(axis=0) for row in support],
                       [row["ground_truth"] for row in support])
        visual = [{**row, "candidates": classifier.predict(features[row["clip_id"]].mean(axis=0), len(classes))}
                  for row in query]
        visual_by_seed[seed] = classification_metrics(visual, classes)
        scores = phase_scores(timeline_vectors, phase_support[seed], features)
        for confidence in confidences:
            cells = {row["clip_id"]: [{name: float(score) for name, score in zip(PHASES, vector, strict=True)
                                       if score >= confidence} for vector in cell_vectors]
                     for row, cell_vectors in zip(timeline, scores, strict=True)}
            evidence = collect_phase_support(timeline, cells, rules, history_seconds)
            metrics = phase_metrics(torch.from_numpy(scores - confidence), truth, mask)
            for bonus in bonuses:
                singles, single_rows = action_comparison(visual, evidence, classes, bonus)
                ordered, ordered_rows = action_comparison(visual, evidence, classes, bonus, True)
                entry = {"seed": seed, "confidence": confidence, "bonus": bonus, "phases": metrics,
                         "single": singles, "ordered": ordered}
                if seed == seeds[0]:
                    entry["examples"] = ordered_examples(visual, single_rows, ordered_rows)
                results.append(entry)
        print(f"Seed {seed} | RGB Macro-F1 {visual_by_seed[seed]['macro_f1']:.2%} | phase and KG comparisons complete",
              flush=True)
    output_dir.mkdir(parents=True)
    embedding_path = output_dir / "temporal_embeddings.npz"
    with embedding_path.open("xb") as stream:
        np.savez_compressed(stream, clip_ids=np.array(clip_ids), embeddings=data)
    report = {"complete": True, "camera": "hand", "partition": "validation", "classes": classes, "shots": shots,
              "seeds": list(seeds), "confidences": list(confidences), "bonuses": list(bonuses),
              "history_seconds": history_seconds, "query_count_per_seed": len(query), "timeline_count": len(timeline),
              "phase_score": "cosine_distance_to_absent / sum_of_distances",
              "weights": str(VIDEO_WEIGHTS), "source_plan_sha256": file_digest(plan_path),
              "targets_sha256": file_digest(targets_path), "phase_rules_sha256": file_digest(rules_path),
              "temporal_embeddings_sha256": file_digest(embedding_path), "source_videos": sources,
              "device": str(device), "batch_size": batch_size,
              "action_support": {seed: [row["clip_id"] for row in support] for seed, support in action_support.items()},
              "phase_support": phase_support, "visual_by_seed": visual_by_seed,
              "visual": aggregate_metrics(list(visual_by_seed.values())), "comparisons": results}
    write_json(output_dir / "validation_comparison.json", report)
    return report
