import argparse
import json
from pathlib import Path

from src.common.artifacts import file_digest, write_json
from src.common.prototype_classifier import PrototypeClassifier
from src.datasets.reassemble.whole_clip import _catalog, _encode
from src.datasets.reassemble.wrist_rgb import frozen_wrist_encoder, load_wrist_clips, wrist_device


def export_prototypes(plan_path, raw_dir, report_path, output, seed=0):
    """Recreate one verified whole-clip prototype set for video-only inference."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    if report["plan_sha256"] != file_digest(plan_path) or report["unit"] != "segment":
        raise ValueError("Use the whole-clip evaluation report for this RGB plan")
    plan, recordings, _ = load_wrist_clips(plan_path, ("support",))
    selected = report["support_segments"][str(seed)]
    segments, _, _ = _catalog(raw_dir, recordings, plan["classes"])
    by_id = {row["clip_id"]: row for row in segments.values()}
    rows = [by_id[identifier] for identifier in selected]
    device = wrist_device()
    model = frozen_wrist_encoder(device)
    vectors, _ = _encode(recordings, rows, [], {"rgb": model}, None, device, 4, "demo support")
    classifier = PrototypeClassifier()
    classifier.fit([vectors[row["clip_id"]] for row in rows], [row["ground_truth"] for row in rows])
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, {"report_sha256": file_digest(report_path), "seed": seed,
                        "plan_sha256": report["plan_sha256"], "weights": report["encoder"],
                        "classes": plan["classes"], "support_segments": selected,
                        "prototypes": {action: vector.tolist() for action, vector in classifier.prototypes.items()}})
    print(f"Saved: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Export REASSEMBLE whole-clip prototypes for Streamlit")
    for flag in ("plan-file", "raw-dir", "report", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    export_prototypes(args.plan_file, args.raw_dir, args.report, args.output, args.seed)


if __name__ == "__main__":
    main()
