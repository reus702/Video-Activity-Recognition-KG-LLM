import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.batch import write_json
from src.experiment import file_digest
from src.knowrob_queries import PHASES
from src.phase_data import DEVELOPMENT_PARTITIONS, annotated_cells, load_phase_targets
from src.wrist_rgb import encode_wrist, load_action_encoder, load_wrist_clips, wrist_device
from src.video_training import rank_predictions


def select_phase_clips(clips, recordings, per_phase, seed):
    selected, targets, masks = [], [], []
    for clip in clips:
        cells = annotated_cells(clip, recordings[clip["recording_id"]]["events"])
        known = [cell["covered_samples"] >= 4 for cell in cells]
        if any(known):
            selected.append(clip)
            targets.append([[phase in cell["phases"] for phase in PHASES] for cell in cells])
            masks.append(known)
    target = np.asarray(targets, dtype=np.float32).reshape(-1, 2, len(PHASES))
    mask = np.asarray(masks, dtype=bool).reshape(-1, 2)
    if per_phase:
        rng = np.random.default_rng(seed)
        active = (target.astype(bool) & mask[:, :, None]).any(axis=1)
        chosen = set()
        for phase_index in range(len(PHASES)):
            indices = np.flatnonzero(active[:, phase_index])
            if len(indices):
                chosen.update(rng.choice(indices, min(per_phase, len(indices)), replace=False).tolist())
        indices = sorted(chosen)
        selected = [selected[i] for i in indices]
        target, mask = target[indices], mask[indices]
    positive = target[mask].sum(axis=0)
    if np.any(positive == 0) or np.any(positive == mask.sum()):
        raise ValueError("Each phase needs positive and negative cells in each partition. Increase the pilot sample.")
    return selected, torch.from_numpy(target), torch.from_numpy(mask)


def phase_logits(head, features):
    if features.shape[2] != 2:
        raise ValueError("The phase head requires 16 RGB samples and two temporal cells")
    return head(features.transpose(1, 2))


def phase_metrics(logits, targets, mask):
    guess = logits[mask] >= 0
    truth = targets[mask].bool()
    per_phase = {}
    for i, phase in enumerate(PHASES):
        tp = int((guess[:, i] & truth[:, i]).sum())
        predicted, actual = int(guess[:, i].sum()), int(truth[:, i].sum())
        per_phase[phase] = {"positives": actual, "predicted": predicted, "true_positives": tp,
                            "precision": tp / predicted if predicted else 0.0,
                            "recall": tp / actual if actual else 0.0,
                            "f1": 2 * tp / (actual + predicted) if actual + predicted else 0.0}
    return {"known_cells": int(mask.sum()), "macro_f1": sum(row["f1"] for row in per_phase.values()) / len(PHASES),
            "per_phase": per_phase}


def train_phases(plan_path, action_run, targets_path, output_dir, epochs=12, batch_size=4,
                 train_per_phase=256, validation_per_phase=128, seed=0, learning_rate=0.001,
                 dry_run=False, rgb_dir=None):
    if (min(epochs, batch_size) < 1 or min(train_per_phase, validation_per_phase, seed) < 0
            or not math.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError("Use positive epochs, batch size and learning rate, and nonnegative sampling limits and seed")
    output_dir = Path(output_dir)
    if not dry_run and output_dir.exists():
        raise FileExistsError(f"Phase run already exists: {output_dir}")
    plan, recordings, clips = load_wrist_clips(plan_path, DEVELOPMENT_PARTITIONS, rgb_dir)
    labels = load_phase_targets(targets_path, plan_path, plan)
    selections = {}
    for partition, limit in zip(DEVELOPMENT_PARTITIONS, (train_per_phase, validation_per_phase), strict=True):
        timeline = [clip for clip in clips if labels[clip["recording_id"]]["partition"] == partition]
        selections[partition] = select_phase_clips(timeline, labels, limit, seed)
        subset, targets, mask = selections[partition]
        counts = dict(zip(PHASES, targets[mask].sum(0).int().tolist(), strict=True))
        print(f"{partition} | {len(subset)} clips | {int(mask.sum())} annotated cells | {counts}", flush=True)
    for subset, _, _ in selections.values():
        for recording_id in {clip["recording_id"] for clip in subset}:
            directory = recordings[recording_id]["directory"]
            if not (directory / f"{directory.name}.mp4").is_file():
                raise FileNotFoundError(f"Missing wrist video for {recording_id}: {directory}")

    device = wrist_device()
    print(f"Phase encoder | {device}", flush=True)
    encoder, action_head = load_action_encoder(action_run, plan_path, plan, device)
    torch.manual_seed(seed)
    head = nn.Linear(action_head.in_features, len(PHASES))
    if dry_run:
        subset = [selections[partition][0][0] for partition in DEVELOPMENT_PARTITIONS]
        features = encode_wrist(subset, recordings, encoder, batch_size, device, "Preflight RGB")
        with torch.no_grad():
            scores = phase_logits(head, features)
        print(f"Preflight complete | RGB features {tuple(features.shape)} | phase logits {tuple(scores.shape)}")
        return {"device": str(device), "sample_shape": list(scores.shape),
                "clips": {partition: len(values[0]) for partition, values in selections.items()}}

    features = {part: encode_wrist(entry[0], recordings, encoder, batch_size, device, f"Phase RGB | {part}")
                for part, entry in selections.items()}
    _, training, train_mask = selections["support"]
    _, validation, val_mask = selections["validation"]
    positive = training[train_mask].sum(0)
    pos_weight = ((train_mask.sum() - positive) / positive).sqrt().clamp(1, 10)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    loader = DataLoader(TensorDataset(features["support"], training, train_mask),
                        batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(head.parameters(), lr=learning_rate)
    history, best = [], None
    for epoch in range(1, epochs + 1):
        head.train()
        for vectors, targets, mask in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(phase_logits(head, vectors)[mask], targets[mask])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite phase training loss")
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            logits = phase_logits(head.eval(), features["validation"])
            scores = phase_metrics(logits, validation, val_mask)
        history.append({"epoch": epoch, "metrics": scores})
        print(f"Phase epoch {epoch}/{epochs} | validation phase Macro-F1 {scores['macro_f1']:.4f}", flush=True)
        if best is None or scores["macro_f1"] > best[0]:
            best = scores["macro_f1"], epoch, {key: value.detach().clone() for key, value in head.state_dict().items()}
    _, epoch, best_weights = best
    metadata = {"schema_version": 1, "epoch": epoch, "phases": list(PHASES),
                "source_plan_sha256": file_digest(plan_path), "targets_sha256": file_digest(targets_path),
                "action_checkpoint_sha256": file_digest(Path(action_run) / "checkpoint.pt")}
    output_dir.mkdir(parents=True)
    with (output_dir / "checkpoint.pt").open("xb") as stream:
        torch.save({**metadata, "head": best_weights}, stream)
    result = {**metadata, "complete": True, "seed": seed, "device": str(device), "batch_size": batch_size,
              "train_per_phase": train_per_phase, "validation_per_phase": validation_per_phase,
              "learning_rate": learning_rate, "history": history, "metrics": history[epoch - 1]["metrics"],
              "clips": {part: [clip["clip_id"] for clip in entry[0]] for part, entry in selections.items()}}
    write_json(output_dir / "summary.json", result)
    return result


@torch.no_grad()
def evaluate_predicted_phases(plan_path, action_run, phase_run, evidence_path, output_path,
                              partition="validation", batch_size=4, confidence=0.65, bonus=0.2,
                              history_seconds=6.0, rgb_dir=None, prototype_shots=None,
                              prototype_seeds=(), prototype_dir=None):
    from src.evaluation import aggregate_metrics, classification_metrics
    from src.phase_evaluation import action_comparison, collect_phase_support, load_phase_rules

    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"Phase evaluation already exists: {output_path}")
    if partition not in ("validation", "test") or batch_size < 1 or not 0.5 <= confidence <= 1 or not 0 < bonus <= 1:
        raise ValueError("Use validation or test, positive batch size and bonus, and confidence in [0.5, 1]")
    if not math.isfinite(history_seconds) or history_seconds <= 0:
        raise ValueError("History duration must be positive and finite")
    if prototype_shots is not None and (prototype_shots < 1 or not prototype_seeds or min(prototype_seeds) < 0
                                         or len(set(prototype_seeds)) != len(prototype_seeds)):
        raise ValueError("Prototype evaluation requires positive shots and distinct nonnegative seeds")
    plan, recordings, clips = load_wrist_clips(plan_path, (partition,), rgb_dir)
    classes = plan["classes"]
    selected = [i for i, clip in enumerate(clips) if clip["ground_truth"] in classes]
    query = [clips[i] for i in selected]
    rules = load_phase_rules(evidence_path)
    device = wrist_device()
    plan_digest = file_digest(plan_path)
    action_digest = file_digest(Path(action_run) / "checkpoint.pt")
    phase_path = Path(phase_run) / "checkpoint.pt"
    checkpoint = torch.load(phase_path, map_location="cpu", weights_only=True)
    if (checkpoint.get("schema_version") != 1 or checkpoint["source_plan_sha256"] != plan_digest
            or checkpoint["action_checkpoint_sha256"] != action_digest or checkpoint["phases"] != list(PHASES)):
        raise ValueError("Phase checkpoint does not match the wrist split, action checkpoint, or phase labels")
    if prototype_shots is not None:
        from src.wrist_prototypes import build_prototype_rankings

        rankings, prototype_info = build_prototype_rankings(
            plan_path, plan, recordings, query, prototype_shots, prototype_seeds, batch_size, device,
            rgb_dir=rgb_dir, prototype_dir=prototype_dir,
        )
        print(f"Prototype rankings | {len(rankings)} seeds | {len(query)} queries per seed", flush=True)
    encoder, action_head = load_action_encoder(action_run, plan_path, plan, device)
    head = nn.Linear(action_head.in_features, len(PHASES)).eval()
    head.load_state_dict(checkpoint["head"])
    features = encode_wrist(clips, recordings, encoder, batch_size, device, f"Phase RGB | {partition}")
    logits = phase_logits(head, features)
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite phase logits")
    cells = {clip["clip_id"]: [{phase: score for phase, score in zip(PHASES, cell, strict=True)
                              if score >= confidence} for cell in probabilities]
             for clip, probabilities in zip(clips, logits.sigmoid().tolist(), strict=True)}
    supports = collect_phase_support(clips, cells, rules, history_seconds)
    result = {"schema_version": 1, "partition": partition, "phase_source": "wrist_rgb",
              "source_plan_sha256": plan_digest, "action_checkpoint_sha256": action_digest,
              "phase_checkpoint_sha256": file_digest(phase_path), "phase_rules_sha256": file_digest(evidence_path),
              "confidence": confidence, "bonus": bonus, "history_seconds": history_seconds}
    if prototype_shots is None:
        probabilities = action_head.cpu()(features.mean(dim=2)).softmax(dim=1).numpy()
        visual = rank_predictions(query, probabilities[selected], classes)
        singles, _ = action_comparison(visual, supports, classes, bonus)
        ordered, predictions = action_comparison(visual, supports, classes, bonus, True)
        result.update(video=classification_metrics(visual, classes), single_phases=singles,
                      ordered_phases=ordered, predictions=predictions)
    else:
        by_seed = {}
        for seed, visual in rankings.items():
            singles, _ = action_comparison(visual, supports, classes, bonus)
            ordered, predictions = action_comparison(visual, supports, classes, bonus, True)
            by_seed[seed] = {"video": classification_metrics(visual, classes),
                             "single_phases": singles, "ordered_phases": ordered}
            if seed == prototype_seeds[0]:
                for prediction in predictions:
                    single, sequence = supports[prediction["clip_id"]]
                    prediction["phase_rule_matches"] = {"single": single, "ordered": sequence}
                result.update(prediction_seed=seed, predictions=predictions)
        result.update(primary_variant="ordered_phases", macroaction_model=prototype_info, by_seed=by_seed,
                      video=aggregate_metrics([row["video"] for row in by_seed.values()]))
        for variant in ("single_phases", "ordered_phases"):
            rows = [row[variant] for row in by_seed.values()]
            result[variant] = {"metrics": aggregate_metrics([row["metrics"] for row in rows]),
                               **{key: sum(row[key] for row in rows) for key in
                                  ("corrected", "regressed", "changed", "errors_favoring_true_action")},
                               "rule_coverage_per_seed": rows[0]["rule_coverage"]}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_path, result)
    return result
