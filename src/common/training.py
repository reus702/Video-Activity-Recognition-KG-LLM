from time import monotonic

import torch

from src.common.progress import print_progress


def train_classification_epoch(model, batches, total_batches, criterion, optimizer, device, stage, *, every=50):
    """Optimize one epoch using batches already selected by the dataset module."""
    started = monotonic()
    loss_sum = examples = 0
    for step, (inputs, labels) in enumerate(batches, start=1):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(inputs.to(device)), labels.to(device))
        if not torch.isfinite(loss):
            raise ValueError(f"{stage} produced a nonfinite loss")
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(labels)
        examples += len(labels)
        print_progress(stage, step, total_batches, started, every=every)
    if not examples:
        raise ValueError("A training epoch needs at least one sample")
    return loss_sum / examples
