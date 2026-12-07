from datetime import timedelta
from time import monotonic


def print_progress(stage, completed, total, started, every=50):
    """Report the first item, regular milestones and the end of each stage."""
    if completed != 1 and completed != total and completed % every != 0:
        return
    elapsed = monotonic() - started
    remaining = elapsed * (total - completed) / completed
    print(f"{stage} {completed}/{total} ({completed / total:.1%}) | "
          f"elapsed {timedelta(seconds=round(elapsed))} | ETA {timedelta(seconds=round(remaining))}",
          flush=True)
