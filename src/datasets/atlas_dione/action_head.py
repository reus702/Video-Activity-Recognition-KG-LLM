"""Fit supervised macro-action classifiers on frozen Atlas Dione RGB features."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.common.artifacts import file_digest, write_json
from src.common.evaluation import class_score_candidates, classification_metrics
from src.common.prototype_classifier import PrototypeClassifier
from src.datasets.atlas_dione.ablation import _intervene, previous_clips
from src.datasets.atlas_dione.annotations import ACTIONS
from src.datasets.atlas_dione.knowledge import load_rules
from src.datasets.atlas_dione.rule_replay import PULL_ACTIONS, proposal_metrics, pull_targets, rerank_proposals


EPOCHS = (10, 20, 40, 80)
CLASS_WEIGHT_POWERS = (0.0, 0.5, 1.0)
LOGIT_SCALE = 16.0
SEED = 0
FUSION_FRACTIONS = (None, .25, .5, .75, 1.0)
GRAPH_BONUSES = (0., .01, .02, .04, .08, .12, .20)
PROTOCOL_BONUSES = (0., .02, .08, .20)


class CosineActionHead(nn.Module):
    """Keep predictions in cosine units so the existing rule bonuses can be replayed."""

    def __init__(self, feature_size, hidden_size):
        super().__init__()
        self.project = (nn.Sequential(nn.Linear(feature_size, hidden_size), nn.LayerNorm(hidden_size),
                                      nn.GELU(), nn.Dropout(.15)) if hidden_size else nn.Identity())
        self.weight = nn.Parameter(torch.empty(len(ACTIONS), hidden_size or feature_size))
        nn.init.normal_(self.weight, std=.05)

    def forward(self, vectors):
        return F.normalize(self.project(vectors)) @ F.normalize(self.weight).T


def _fit(train_x, train_y, validation_x, validation_rows):
    class_counts = torch.bincount(train_y, minlength=len(ACTIONS))
    if not class_counts.min():
        raise ValueError("The support split must cover all Atlas Dione action labels")
    trials = []
    best = None
    for hidden_size in (0, 128):
        for power in CLASS_WEIGHT_POWERS:
            torch.manual_seed(SEED)
            rng = torch.Generator().manual_seed(SEED)
            head = CosineActionHead(train_x.shape[1], hidden_size)
            optimiser = torch.optim.AdamW(head.parameters(), lr=.003, weight_decay=.01)
            weights = class_counts.float().pow(-power)
            for epoch in range(1, max(EPOCHS) + 1):
                head.train()
                for indices in torch.randperm(len(train_x), generator=rng).split(64):
                    logits = LOGIT_SCALE * head(train_x[indices])
                    loss = F.cross_entropy(logits, train_y[indices], weight=weights)
                    optimiser.zero_grad(set_to_none=True)
                    loss.backward()
                    optimiser.step()
                if epoch in EPOCHS:
                    head.eval()
                    with torch.inference_mode():
                        scores = head(validation_x).numpy()
                    ranked = [{**row, "candidates": class_score_candidates(values, ACTIONS)}
                              for row, values in zip(validation_rows, scores, strict=True)]
                    metrics = classification_metrics(ranked, ACTIONS)
                    trial = {"hidden_size": hidden_size, "class_weight_power": power, "epoch": epoch,
                             "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"]}
                    trials.append(trial)
                    key = (trial["macro_f1"], trial["accuracy"], -hidden_size, -epoch)
                    if best is None or key > best[0]:
                        best = (key, trial, {name: weight.detach().clone() for name, weight in head.state_dict().items()})
            print(f"12-action head | hidden {hidden_size} | class weighting {power:g} | {max(EPOCHS)} epochs",
                  flush=True)
    _, chosen, state = best
    head = CosineActionHead(train_x.shape[1], chosen["hidden_size"])
    head.load_state_dict(state)
    head.eval()
    return head, chosen, trials


def _prototype_scores(vectors, train, clips):
    classifier = PrototypeClassifier()
    classifier.fit(vectors[train], [clips[i]["ground_truth"] for i in train])
    prototypes = torch.tensor(np.stack([classifier.prototypes[label] for label in ACTIONS]), dtype=vectors.dtype)
    return (F.normalize(vectors) @ F.normalize(prototypes).T).numpy()


def _align_scores(head, prototype):
    """Express the supervised scores in the local spread of the prototype scores."""
    relative = (head - head.mean(axis=1, keepdims=True)) / np.maximum(head.std(axis=1, keepdims=True), 1e-8)
    return prototype.mean(axis=1, keepdims=True) + relative * prototype.std(axis=1, keepdims=True)


def _rank(clips, ids, scores):
    return [{**clips[i], "candidates": class_score_candidates(scores[i], ACTIONS)} for i in ids]


def _graph_replay(ranked, graph, previous, recordings, measurements, bonus, protocol):
    raw = {row["clip_id"]: row["candidates"] for row in ranked}
    weighted = {**graph, "transitions": [{**rule, "bonus": bonus} for rule in graph["transitions"]],
                "motion_rules": [{**rule, "bonus": bonus} for rule in graph["motion_rules"]]}
    with_graph, trace = _intervene(ranked, "all_support", raw, previous, True, rules=weighted, motion=measurements)
    targets = pull_targets(recordings, {cid: candidates[0]["action"] for cid, candidates in raw.items()})
    proposals = {row["clip_id"]: ("pull_protocol", targets[row["clip_id"]]) for row in with_graph
                 if row["clip_id"] in targets and {c["action"] for c in row["candidates"][:2]} == PULL_ACTIONS}
    protocol_rank, edits, matched = rerank_proposals(with_graph, proposals, {"pull_protocol": protocol})
    return with_graph, trace, proposal_metrics(protocol_rank, edits, matched), protocol_rank


def train_action_head(baseline, motion_file, kg_file, output):
    if output.exists():
        raise FileExistsError(output)
    report_file = baseline / "result.json"
    clip_file, vectors_file = baseline / "clips.json", baseline / "embeddings.npz"
    report = json.loads(report_file.read_bytes())
    clips = json.loads(clip_file.read_bytes())
    measured = json.loads(motion_file.read_bytes())
    graph = load_rules(kg_file)
    if (report["dataset"] != "ATLAS Dione" or report["class_order"] != list(ACTIONS)
            or report["clips_sha256"] != file_digest(clip_file)
            or report["embeddings_sha256"] != file_digest(vectors_file)
            or measured["clip_manifest_sha256"] != report["clips_sha256"]):
        raise ValueError("Expected matching RGB and motion artifacts for Atlas Dione")
    indices = {row["clip_id"]: i for i, row in enumerate(clips)}
    with np.load(vectors_file) as data:
        if data["clip_ids"].tolist() != list(indices):
            raise ValueError("Clip and embedding manifests differ")
        vectors = torch.from_numpy(data["embeddings"])
    split = report["split_by_subject"]
    groups = {part: [i for i, row in enumerate(clips) if row["subject_id"] in subjects]
              for part, subjects in split.items()}
    if sum(map(len, groups.values())) != len(clips) or len({i for group in groups.values() for i in group}) != len(clips):
        raise ValueError("The RGB report must cover each clip in exactly one partition")
    train = groups["support"]
    prototypes = _prototype_scores(vectors, train, clips)
    centre = vectors[train].mean(dim=0)
    vectors = F.normalize(vectors - centre)
    encoded_labels = torch.tensor([ACTIONS.index(clips[i]["ground_truth"]) for i in train])
    validation = groups["validation"]
    head, chosen, trials = _fit(vectors[train], encoded_labels, vectors[validation], [clips[i] for i in validation])

    clips_and_barriers = [*clips, *report["excluded_annotations"]]
    previous = previous_clips(clips_and_barriers)
    recordings = defaultdict(list)
    for row in clips_and_barriers:
        recordings[row["recording_id"]].append(row)
    for rows in recordings.values():
        rows.sort(key=lambda row: (row["start_seconds"], row["end_seconds"], row["segment_id"]))
    with torch.inference_mode():
        head_scores = head(vectors).numpy()
    aligned = _align_scores(head_scores, prototypes)
    score_sets = {None: head_scores, **{portion: portion * aligned + (1 - portion) * prototypes
                                      for portion in FUSION_FRACTIONS if portion is not None}}
    validation_grid = []
    for portion, scores in score_sets.items():
        ranked = _rank(clips, validation, scores)
        for bonus in GRAPH_BONUSES:
            for protocol in PROTOCOL_BONUSES:
                _, _, applied, _ = _graph_replay(ranked, graph, previous, recordings, measured["clips"], bonus, protocol)
                metrics = applied["metrics"]
                validation_grid.append({"head_fraction": portion, "kg_bonus": bonus, "pull_protocol_bonus": protocol,
                                        "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"]})
    selected = max(validation_grid, key=lambda row: (row["macro_f1"], row["accuracy"],
                                                     -row["kg_bonus"], -row["pull_protocol_bonus"]))
    selected_scores = score_sets[selected["head_fraction"]]
    results = {}
    for partition in ("validation", "test"):
        ids = groups[partition]
        ranked = _rank(clips, ids, head_scores)
        with_graph, trace, protocol, _ = _graph_replay(ranked, graph, previous, recordings, measured["clips"], .02, .02)
        fusion = _rank(clips, ids, selected_scores)
        with_calibrated_graph, calibrated_trace, full, _ = _graph_replay(fusion, graph, previous, recordings,
                                                                      measured["clips"], selected["kg_bonus"],
                                                                      selected["pull_protocol_bonus"])
        results[partition] = {
            "supervised_rgb": {"metrics": classification_metrics(ranked, ACTIONS)},
            "supervised_rgb_kg": {"metrics": classification_metrics(with_graph, ACTIONS), "interventions": trace},
            "supervised_rgb_kg_protocol": protocol,
            "selected_rgb": {"metrics": classification_metrics(fusion, ACTIONS)},
            "selected_rgb_kg": {"metrics": classification_metrics(with_calibrated_graph, ACTIONS),
                                "interventions": calibrated_trace},
            "selected_rgb_kg_protocol": full,
        }
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = output / "head.pt"
    with checkpoint.open("xb") as stream:
        torch.save({"classes": ACTIONS, "centre": centre, "parameters": head.state_dict(), "calibration": chosen,
                    "score_fusion": selected}, stream)
    write_json(output / "result.json", {
        "head_checkpoint_sha256": file_digest(checkpoint), "embedding_sha256": report["embeddings_sha256"],
        "rgb_report_sha256": file_digest(report_file), "encoder": report["weights"],
        "knowledge_source": graph["source"], "ontology_sha256": graph["ontology_sha256"],
        "motion_sha256": file_digest(motion_file), "split_by_subject": split,
        "train_clip_ids": [clips[i]["clip_id"] for i in train],
        "train_counts": Counter(clips[i]["ground_truth"] for i in train), "seed": SEED,
        "selected_on_validation_rgb": chosen, "validation_grid": trials,
        "selected_fusion": selected, "fusion_validation_grid": validation_grid, "results": results,
    })
    return results
