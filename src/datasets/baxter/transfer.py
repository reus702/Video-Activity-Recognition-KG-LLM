from copy import deepcopy
from pathlib import Path
from time import monotonic
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from torchvision.models.video import r2plus1d_18

from src.common.artifacts import file_digest, write_json
from src.common.evaluation import class_score_candidates, classification_metrics
from src.common.feature_extraction import VIDEO_WEIGHTS, checkpoint_video_model, preprocess_frames
from src.common.progress import print_progress
from src.common.training import train_classification_epoch
from src.datasets.baxter.media import read_cache_manifest, read_frames
from src.datasets.baxter.pilot import load_pilot, score_prototypes


def prediction(row, candidates):
    return {"clip_id": row["clip_id"], "recording_id": row["trial_id"], "segment_id": row["clip_id"],
            "ground_truth": row["ground_truth"], "candidates": candidates}


def compare_transfer(rgb_path, media_path, checkpoint_path, output_dir, *, epochs=3, batch_size=4, seed=0):
    """Compare frozen prototypes and matched layer4 fine-tuning from both initializations."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("Use positive epochs and batch size")
    report, clips, splits = load_pilot(rgb_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True)
    classes = report["class_order"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    kinetics = r2plus1d_18(weights=VIDEO_WEIGHTS).eval()
    checkpoint = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
    adapted = checkpoint_video_model(checkpoint["model_state_dict"], len(checkpoint["classes"])).eval()
    # REASSEMBLE updated the last block and classifier. Check before sharing intermediate activations.
    adapted_weights = adapted.state_dict()
    if any(not torch.equal(weight, adapted_weights[name]) for name, weight in kinetics.state_dict().items()
           if not name.startswith(("layer4.", "fc."))):
        raise ValueError("The source checkpoint differs before layer4")
    trunk = nn.Sequential(kinetics.stem, kinetics.layer1, kinetics.layer2, kinetics.layer3).to(device)
    transform = VIDEO_WEIGHTS.transforms()
    activations = []
    started = monotonic()
    with ZipFile(media_path) as cache, torch.no_grad():
        read_cache_manifest(cache, report)
        for start in range(0, len(clips), batch_size):
            batch = clips[start:start + batch_size]
            frames = torch.stack([preprocess_frames(read_frames(cache, row), transform) for row in batch])
            activations.append(trunk(frames.to(device)).cpu())
            print_progress("R(2+1)D shared frozen blocks", start + len(batch), len(clips), started, every=40)
    features = torch.cat(activations)
    del activations, trunk
    labels = torch.tensor([classes.index(row["ground_truth"]) for row in clips])
    held_out = ("validation", "test")
    result = {"classes": classes, "split_by_object": report["split_by_object"],
              "clips_sha256": report["clips_sha256"], "rgb_report_sha256": file_digest(rgb_path),
              "reassemble_checkpoint_sha256": file_digest(checkpoint_path), "seed": seed,
              "epochs": epochs, "batch_size": batch_size, "device": str(device), "models": {}}
    criterion = nn.CrossEntropyLoss()
    for name, encoder in (("kinetics", kinetics), ("reassemble_hand", adapted)):
        pool = nn.Sequential(encoder.layer4, encoder.avgpool, nn.Flatten(1)).to(device).eval()
        with torch.no_grad():
            embeddings = torch.cat([pool(batch.to(device)).cpu() for batch in features.split(batch_size)]).numpy()
        npz = output_dir / f"{name}_embeddings.npz"
        with npz.open("xb") as stream:
            np.savez_compressed(stream, clip_ids=[row["clip_id"] for row in clips], embeddings=embeddings)
        support = {key: entry["support_clip_ids"] for key, entry in report["seeds"].items()}
        frozen, frozen_summary = score_prototypes(clips, embeddings, classes, splits, support)
        frozen_metrics = {part: frozen_summary[part]["metrics"] for part in held_out}
        for part in held_out:
            rows = {support_seed: [prediction(row, row["candidates"]) for row in entry[part]["predictions"]]
                    for support_seed, entry in frozen.items()}
            write_json(output_dir / f"{name}_prototype_{part}.json", rows)
        torch.manual_seed(seed)
        head = nn.Linear(512, len(classes)).to(device)
        model = nn.Sequential(pool, head)
        optimizer = torch.optim.AdamW([{"params": pool.parameters(), "lr": 1e-4},
                                       {"params": head.parameters(), "lr": 1e-3}])
        generator = torch.Generator().manual_seed(seed)

        def score(part):
            model.eval()
            indices = torch.tensor(splits[part])
            with torch.no_grad():
                probabilities = torch.cat([model(features[batch].to(device)).softmax(1).cpu()
                                           for batch in indices.split(batch_size)]).numpy()
            rows = [prediction(clips[i], class_score_candidates(scores, classes))
                    for i, scores in zip(indices.tolist(), probabilities, strict=True)]
            return classification_metrics(rows, classes), rows

        best_state, best_f1, validation = None, -1.0, []
        train_indices = torch.tensor(splits["support"])
        for epoch in range(1, epochs + 1):
            model.train()
            batches = train_indices[torch.randperm(len(train_indices), generator=generator)].split(batch_size)
            samples = ((features[indices], labels[indices]) for indices in batches)
            train_classification_epoch(model, samples, len(batches), criterion, optimizer, device,
                                       f"{name} epoch {epoch}/{epochs}", every=25)
            metrics, _ = score("validation")
            validation.append(metrics)
            print(f"{name} epoch {epoch} | validation Macro-F1 {metrics['macro_f1']:.2%}", flush=True)
            if metrics["macro_f1"] > best_f1:
                best_epoch, best_f1, best_state = epoch, metrics["macro_f1"], deepcopy(model.state_dict())
        model.load_state_dict(best_state)
        fine_tuned = {}
        for part in held_out:
            fine_tuned[part], rows = score(part)
            write_json(output_dir / f"{name}_finetuned_{part}.json", rows)
        with (output_dir / f"{name}_finetuned.pt").open("xb") as stream:
            torch.save({"classes": classes, "epoch": best_epoch,
                        "layer4": pool[0].state_dict(), "head": head.state_dict(),
                        "initialization": name, "torchvision_weights": str(VIDEO_WEIGHTS)}, stream)
        result["models"][name] = {"frozen_prototypes": frozen_metrics, "fine_tuned": fine_tuned,
                                  "validation_epochs": validation, "best_epoch": best_epoch}
    write_json(output_dir / "result.json", result)
    return result
