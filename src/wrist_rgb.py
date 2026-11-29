import json
from pathlib import Path
from time import monotonic

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models.video import r2plus1d_18

from src.experiment import file_digest
from src.feature_extraction import VIDEO_WEIGHTS, VideoFeatureExtractor
from src.knowrob_queries import ACTIONS
from src.video_training import SavedVideoClips, load_training_clips, print_progress


def load_wrist_clips(plan_path, partitions, rgb_dir=None):
    """Use the saved recording split and verify metadata after relocation."""
    plan_path = Path(plan_path)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan.get("input_type") != "rgb" or plan.get("camera") != "hand":
        raise ValueError("Use a wrist RGB plan created by prepare-rgb --camera hand")
    plan["data_dir"] = str(Path(rgb_dir) if rgb_dir else plan_path.parent)
    recordings, clips = load_training_clips(plan, partitions=partitions)
    return plan, recordings, clips


def wrist_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def frozen_wrist_encoder(device):
    """Use pretrained Kinetics features with the temporal dimension preserved."""
    model = VideoFeatureExtractor(device=device).model
    model.fc = nn.Unflatten(1, (512, -1))
    model.avgpool = nn.AdaptiveAvgPool3d((None, 1, 1))
    return model


def load_action_encoder(run_dir, plan_path, plan, device):
    """Reuse exactly the wrist action checkpoint paired with the recording split."""
    run_dir = Path(run_dir)
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    classes = plan["classes"]
    if (not summary["complete"] or run["source_plan_sha256"] != file_digest(plan_path)
            or run["weights"] != str(VIDEO_WEIGHTS) or run["classes"] != classes or set(classes) != set(ACTIONS)):
        raise ValueError("Action run must be complete and use this wrist plan and preprocessing")
    path = run_dir / "checkpoint.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["classes"] != classes or checkpoint["epoch"] != summary["best_epoch"]:
        raise ValueError("Action checkpoint does not match the action run")
    encoder = r2plus1d_18(weights=None)
    encoder.fc = nn.Linear(encoder.fc.in_features, len(classes))
    encoder.load_state_dict(checkpoint["model_state_dict"])
    action_head = encoder.fc
    encoder.fc = nn.Unflatten(1, (action_head.in_features, -1))
    # Preserve the final feature map's temporal axis while pooling over space.
    encoder.avgpool = nn.AdaptiveAvgPool3d((None, 1, 1))
    return encoder.eval().requires_grad_(False).to(device), action_head.eval().requires_grad_(False).to(device)


@torch.no_grad()
def encode_wrist(clips, recordings, encoder, batch_size, device, stage):
    recording_ids = {clip["recording_id"] for clip in clips}
    videos = {rid: row["directory"] / f"{row['directory'].name}.mp4" for rid, row in recordings.items()
              if rid in recording_ids}
    loader = DataLoader(SavedVideoClips(clips, videos), batch_size=batch_size)
    encoded = []
    started = monotonic()
    for step, frames in enumerate(loader, start=1):
        encoded.append(encoder(frames.to(device)).cpu())
        print_progress(stage, step, len(loader), started)
    features = torch.cat(encoded)
    if features.shape[2] < 2 or not torch.isfinite(features).all():
        raise ValueError("Wrist windows must yield at least two finite temporal feature cells")
    return features
