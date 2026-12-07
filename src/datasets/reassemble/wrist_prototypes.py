import json
from pathlib import Path

import numpy as np

from src.common.artifacts import file_digest
from src.common.feature_extraction import VIDEO_WEIGHTS
from src.common.prototype_classifier import PrototypeClassifier
from src.datasets.reassemble.splitting import select_support
from src.datasets.reassemble.wrist_rgb import encode_wrist, frozen_wrist_encoder, load_wrist_clips


def load_prototype_embeddings(directory, plan_sha256, clip_ids):
    """Reuse byte-verified Kinetics vectors covering every requested clip."""
    directory = Path(directory)
    manifest_path = directory / "embedding_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    embeddings = directory / "embeddings.npz"
    digest = file_digest(embeddings)
    if (not manifest["complete"] or manifest["camera"] != "hand" or not manifest["frozen"]
            or manifest["source_plan_sha256"] != plan_sha256 or manifest["weights"] != str(VIDEO_WEIGHTS)
            or manifest["embedding_dim"] != 512 or manifest["embeddings_sha256"] != digest):
        raise ValueError("Prototype embeddings do not match the wrist plan or frozen encoder")
    with np.load(embeddings, allow_pickle=False) as archive:
        ids = archive["clip_ids"].tolist()
        vectors = archive["embeddings"]
    if (vectors.shape != (len(ids), 512) or len(set(ids)) != len(ids)
            or not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) == 0)):
        raise ValueError("Invalid or duplicated wrist embeddings in the archive")
    if not clip_ids.issubset(ids):
        raise ValueError("Prototype archive lacks requested clips. Omit --prototype-dir to extract them from RGB.")
    provenance = {"cache_sha256": digest, "cache_manifest_sha256": file_digest(manifest_path)}
    return dict(zip(ids, vectors, strict=True)), provenance


def build_prototype_rankings(plan_path, plan, recordings, query, shots, seeds, batch_size, device,
                             rgb_dir=None, prototype_dir=None):
    """Build four-class cosine rankings on a fixed support split."""
    _, support_recordings, support_clips = load_wrist_clips(plan_path, ("support",), rgb_dir)
    classes = plan["classes"]
    selected = {seed: select_support(support_clips, plan["split"]["support"], classes, shots, seed)
                for seed in seeds}
    all_clips = {row["clip_id"]: row for support in selected.values() for row in support}
    if set(all_clips).intersection(row["clip_id"] for row in query):
        raise ValueError("Prototype support and queries overlap")
    all_clips.update((row["clip_id"], row) for row in query)
    provenance = {"weights": str(VIDEO_WEIGHTS), "classifier": "mean_raw_embeddings_then_cosine",
                  "support_clip_ids": {seed: [row["clip_id"] for row in support] for seed, support in selected.items()},
                  "shots": shots, "seeds": list(seeds)}
    if prototype_dir is None:
        model = frozen_wrist_encoder(device)
        features = encode_wrist(list(all_clips.values()), {**support_recordings, **recordings}, model,
                                batch_size, device, "Prototype RGB").mean(dim=2).numpy()
        vectors = dict(zip(all_clips, features, strict=True))
    else:
        vectors, archive = load_prototype_embeddings(prototype_dir, file_digest(plan_path), set(all_clips))
        provenance.update(archive)
    rankings = {}
    for seed, support in selected.items():
        classifier = PrototypeClassifier()
        classifier.fit([vectors[row["clip_id"]] for row in support], [row["ground_truth"] for row in support])
        rankings[seed] = [{**row, "candidates": classifier.predict(vectors[row["clip_id"]], len(classes))}
                          for row in query]
    return rankings, provenance
