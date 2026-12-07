import json
import random
from pathlib import Path

from src.common.artifacts import file_digest
from src.common.evaluation import aggregate_f1_by_class, aggregate_metrics, classification_metrics
from src.common.prototype_classifier import PrototypeClassifier


CLASSES = ("grasp", "pick", "hold", "shake", "lower", "drop", "push-fast")


def load_pilot(path):
    """Load the historical clip manifest and check the fixed object split."""
    path = Path(path)
    report = json.loads(path.read_text(encoding="utf-8"))
    manifest = path.with_name("clips.json")
    if file_digest(manifest) != report["clips_sha256"]:
        raise ValueError("RGB clip manifest differs from the original pilot")
    clips = json.loads(manifest.read_text(encoding="utf-8"))
    objects = report["split_by_object"]
    assigned = [item for group in objects.values() for item in group]
    ids = {row["clip_id"] for row in clips}
    if (set(objects) != {"support", "validation", "test"} or len(ids) != len(clips)
            or len(set(assigned)) != len(assigned)
            or {row["object_id"] for row in clips} != set(assigned)):
        raise ValueError("Invalid pilot clip IDs or object split")
    indices = {part: [i for i, row in enumerate(clips) if row["object_id"] in set(group)]
               for part, group in objects.items()}
    return report, clips, indices


def choose_support(clips, indices, classes, shots, seed):
    rng = random.Random(seed)
    selected = []
    for action in classes:
        examples = [clips[i]["clip_id"] for i in indices if clips[i]["ground_truth"] == action]
        selected.extend(rng.sample(examples, shots))
    return selected


def score_prototypes(clips, embeddings, classes, splits, seed_support):
    """Train and score both encoder variants with identical prototype support IDs."""
    by_id = {clip["clip_id"]: i for i, clip in enumerate(clips)}
    support_indices = set(splits["support"])
    results = {}
    for seed, clip_ids in seed_support.items():
        selected = [by_id[cid] for cid in clip_ids]
        if not set(selected) <= support_indices:
            raise ValueError("RGB prototype support uses clips from another partition")
        classifier = PrototypeClassifier()
        classifier.fit(embeddings[selected], [clips[i]["ground_truth"] for i in selected])
        entry = {"support_clip_ids": clip_ids,
                 "prototypes": {key: value.tolist() for key, value in classifier.prototypes.items()}}
        for part in ("validation", "test"):
            rows = [{**{key: clips[i][key] for key in ("clip_id", "trial_id", "object_id", "ground_truth")},
                     "candidates": classifier.predict(embeddings[i], top_k=len(classes))}
                    for i in splits[part]]
            entry[part] = {"metrics": classification_metrics(rows, classes), "predictions": rows}
        results[seed] = entry
    metrics = {}
    for part in ("validation", "test"):
        rows = [entry[part]["metrics"] for entry in results.values()]
        metrics[part] = {"metrics": aggregate_metrics(rows), "f1_by_class": aggregate_f1_by_class(rows)}
    return results, metrics
