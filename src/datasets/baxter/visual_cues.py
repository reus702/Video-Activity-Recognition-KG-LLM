"""A clip-level RGB head supervised by paired Baxter sensor observations."""

import numpy as np
import torch
from torch import nn


SENSOR_CUES = (
    "GripperClosing", "GripperOpening", "ObjectHeld", "HeldObjectRising",
    "HeldObjectDescending", "StableHeldObject", "OscillatingHeldObject",
)
THRESHOLDS = (0.35, 0.5, 0.65, 0.8, 0.9)
DECAYS = (0.001, 0.01, 0.1)


def cue_targets(events):
    observed = {event["phase"] for event in events}
    if not observed <= set(SENSOR_CUES):
        raise ValueError(f"Unknown Baxter sensor cues: {observed - set(SENSOR_CUES)}")
    return [int(cue in observed) for cue in SENSOR_CUES]


def _normalized(embeddings):
    matrix = np.asarray(embeddings, dtype=np.float32)
    lengths = np.linalg.norm(matrix, axis=-1, keepdims=True)
    if not np.isfinite(matrix).all() or np.any(lengths == 0):
        raise ValueError("Invalid visual embeddings")
    return (matrix / lengths) * np.float32(np.sqrt(matrix.shape[-1]))


def cue_scores(embeddings, head, *, cues=SENSOR_CUES):
    """Apply the fitted head to visual embeddings with no sensor input."""
    if tuple(head["cues"]) != tuple(cues):
        raise ValueError("Unexpected Baxter cue order")
    logits = _normalized(embeddings) @ np.asarray(head["weight"], np.float32).T + head["bias"]
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))


def clip_observations(scores, threshold, start, end):
    """Return clip-wide support with explicit RGB provenance and no invented event order."""
    return [{"phase": cue, "confidence": float(score), "source": "rgb_predicted_cue",
             "start": start, "end": end}
            for cue, score in zip(SENSOR_CUES, scores, strict=True) if score >= threshold]


def cue_metrics(targets, predicted, cues=SENSOR_CUES):
    summaries = {}
    for i, cue in enumerate(cues):
        actual = targets[:, i].astype(bool)
        guess = predicted[:, i].astype(bool)
        tp = int((actual & guess).sum())
        fp = int((~actual & guess).sum())
        fn = int((actual & ~guess).sum())
        summaries[cue] = {"positives": tp + fn, "tp": tp, "fp": fp, "fn": fn,
                          "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
                          "f1": 2 * tp / max(1, 2 * tp + fp + fn)}
    return {"macro_f1": float(np.mean([row["f1"] for row in summaries.values()])), "per_cue": summaries}


def fit_cue_head(embeddings, targets, support, validation, *, cues=SENSOR_CUES):
    """Fit linear multilabel heads on support and select regularization and threshold on validation."""
    features = torch.from_numpy(_normalized(embeddings))
    labels = torch.from_numpy(np.asarray(targets, dtype=np.float32))
    train_x, train_y = features[support], labels[support]
    positives = train_y.sum(0)
    if torch.any((positives == 0) | (positives == len(support))):
        raise ValueError("Every cue needs positive and negative support examples")
    loss_for = nn.BCEWithLogitsLoss(pos_weight=((len(support) - positives) / positives).sqrt())
    trials = []
    for decay in DECAYS:
        layer = nn.Linear(train_x.shape[1], train_y.shape[1])
        nn.init.zeros_(layer.weight)
        nn.init.zeros_(layer.bias)
        optimizer = torch.optim.AdamW(layer.parameters(), lr=0.01, weight_decay=decay)
        for _ in range(150):
            optimizer.zero_grad()
            loss_for(layer(train_x), train_y).backward()
            optimizer.step()
        state = {"cues": cues, "weight": layer.weight.detach().tolist(),
                 "bias": layer.bias.detach().tolist()}
        scores = cue_scores(embeddings[validation], state, cues=cues)
        thresholds = {t: cue_metrics(targets[validation], scores >= t, cues)["macro_f1"] for t in THRESHOLDS}
        threshold = max(thresholds, key=lambda value: (thresholds[value], value))
        state["threshold"] = threshold
        trials.append(({"weight_decay": decay, "threshold": threshold, "validation_macro_f1": thresholds[threshold],
                        "threshold_grid": thresholds}, state))
        print(f"Baxter cue head | decay {decay:g} | threshold {threshold:g} | "
              f"validation cue Macro-F1 {thresholds[threshold]:.2%}", flush=True)
    best = max(trials, key=lambda item: (item[0]["validation_macro_f1"], item[0]["weight_decay"]))
    return best[1], [row for row, _ in trials]
