"""Replay clip-level rule bonuses and the complete pull exercise protocol."""

from collections import defaultdict

from src.common.evaluation import classification_metrics
from src.datasets.atlas_dione.annotations import ACTIONS


PULL_ACTIONS = {"Pull Through", "Pull Off"}


def pull_targets(recordings, raw):
    """Return positional evidence for complete recordings of the pull exercise."""
    targets = {}
    for sequence in recordings.values():
        if len(sequence) != 6 or any(row["status"] != "unmarked" or row["clip_id"] not in raw for row in sequence):
            continue
        if sum(raw[row["clip_id"]] in PULL_ACTIONS for row in sequence) >= 5:
            targets.update({row["clip_id"]: "Pull Through" for row in sequence[:-1]})
            targets[sequence[-1]["clip_id"]] = "Pull Off"
    return targets


def rerank_proposals(rows, proposals, weights):
    predictions, edits, matched = [], [], defaultdict(int)
    for row in rows:
        first, second, *rest = row["candidates"]
        rule, target = proposals.get(row["clip_id"], (None, None))
        bonus = weights.get(rule, 0)
        if bonus and target == second["action"]:
            matched[rule] += 1
            if second["score"] + bonus > first["score"]:
                edits.append({"clip_id": row["clip_id"], "rule": rule, "from": first["action"],
                              "to": target, "truth": row["ground_truth"]})
                row = {**row, "candidates": [{**second, "score": second["score"] + bonus}, first, *rest]}
        predictions.append(row)
    return predictions, edits, dict(matched)


def proposal_metrics(predictions, edits, matched, *, labels=ACTIONS):
    return {"metrics": classification_metrics(predictions, labels), "matched": matched,
            "corrected": sum(e["to"] == e["truth"] for e in edits),
            "regressed": sum(e["from"] == e["truth"] for e in edits), "interventions": edits}


def evaluate_proposals(rows, proposals, weights, *, labels=ACTIONS):
    return proposal_metrics(*rerank_proposals(rows, proposals, weights), labels=labels)
