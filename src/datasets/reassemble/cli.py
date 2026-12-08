import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.common.artifacts import source_identity, write_json
from src.datasets.reassemble.batch import load_completed, pipeline_config
from src.datasets.reassemble.dataset import extract_video
from src.datasets.reassemble.dataset_report import summarize_dataset
from src.datasets.reassemble.labeling import label_clips, load_annotations, validate_video
from src.datasets.reassemble.dataset_plan import load_reassemble_plan, prepare_reassemble, recording_paths
from src.common.video_processing import iter_clips

ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = ROOT / "data/raw/reassemble"
OUTPUT_DIR = ROOT / "outputs/visual_baseline"
CAMERA = "hama1"
WINDOW_SEC = 3.0
STRIDE_SEC = 1.5
NUM_FRAMES = 16


def prepare_visual_main(argv=None):
    parser = argparse.ArgumentParser(
        description="Prepare the visual baseline dataset")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    inputs.add_argument("--dataset-plan", type=Path, help="Read only the selected REASSEMBLE recordings")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)
    output_dir = args.output_dir.resolve()
    if args.dataset_plan is None:
        raw_dir = args.raw_dir.resolve()
        h5_files = sorted(raw_dir.rglob("*.h5"))
    else:
        plan = load_reassemble_plan(args.dataset_plan)
        if plan["camera"] != CAMERA:
            raise ValueError(f"Dataset plan must use camera {CAMERA}")
        raw_dir = Path(plan["raw_dir"])
        h5_files = recording_paths(raw_dir, plan["split"])
    if not h5_files:
        raise FileNotFoundError(f"No HDF5 recordings found in {raw_dir}")

    # Check all IDs before creating any recording outputs.
    ids = [path.stem for path in h5_files]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate recording names in input folders")
    config = pipeline_config(WINDOW_SEC, STRIDE_SEC, NUM_FRAMES, use_yolo=False)
    extractor = None
    all_clips = []
    output_dir.mkdir(parents=True, exist_ok=True)
    for h5_path in h5_files:
        source = source_identity(h5_path)
        source["relative_path"] = str(h5_path.relative_to(raw_dir))
        video_id = f"{h5_path.stem}_{CAMERA}"
        directory = output_dir / video_id
        if directory.exists():
            all_clips.extend(load_completed(directory, source, config, CAMERA))
            print(f"Reused: {video_id}")
            continue

        # Validate annotations before extracting video or loading model weights.
        _, timestamps = load_annotations(h5_path, CAMERA)
        directory.mkdir()  # Claim this recording without replacing existing files.
        video_path = extract_video(h5_path, directory, CAMERA)
        fps, n_frames = validate_video(video_path, timestamps)
        window, stride = round(WINDOW_SEC * fps), round(STRIDE_SEC * fps)
        expected_count = max(0, (n_frames - window) // stride + 1)
        if expected_count == 0:
            raise ValueError(f"Recording too short: {h5_path.name}")
        if extractor is None:
            from src.common.feature_extraction import VideoFeatureExtractor
            extractor = VideoFeatureExtractor()
        (directory / "embeddings").mkdir()
        metadata = []
        for i, clip in enumerate(iter_clips(video_path, WINDOW_SEC, STRIDE_SEC, NUM_FRAMES)):
            clip_id = f"{video_id}_clip_{i:04d}"
            embedding = extractor.extract(clip["frames"])
            if (embedding.shape != (512,) or not np.isfinite(embedding).all()
                    or np.linalg.norm(embedding) == 0):
                raise ValueError(f"Invalid embedding: {clip_id}")
            embedding_path = Path("embeddings") / f"{clip_id}.npy"
            with (directory / embedding_path).open("xb") as stream:
                np.save(stream, embedding, allow_pickle=False)
            metadata.append({
                **{key: value for key, value in clip.items() if key != "frames"},
                "clip_id": clip_id, "video_id": video_id,
                "recording_id": h5_path.stem, "camera": CAMERA,
                "embedding_path": str(embedding_path), "detections": []
            })
            print(clip_id)
        if len(metadata) != expected_count:
            raise ValueError("Some expected windows could not be decoded")
        labeled = label_clips(h5_path, video_path, metadata, CAMERA)
        if source_identity(h5_path) != {k: v for k, v in source.items() if k != "relative_path"}:
            raise ValueError("Source changed during processing; wait for download completion")
        write_json(directory / "clips.json", labeled)
        # Write completion last, so interrupted runs cannot be mistaken for complete runs.
        write_json(directory / "manifest.json", {
            "complete": True, "recording_id": h5_path.stem, "camera": CAMERA,
            "source": source, "config": config, "clip_count": len(labeled),
            "video_fps": fps, "video_frame_count": n_frames,
            "embedding_paths_relative_to": "recording directory"
        })
        all_clips.extend(labeled)
        print(f"Completed: {video_id}")

    # Each report is a new snapshot; earlier reports remain available.
    report = summarize_dataset(all_clips)
    report["input_root"] = str(raw_dir)
    if args.dataset_plan is not None:
        report["dataset_plan"] = str(args.dataset_plan.resolve())
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report_path = output_dir / f"dataset_report_{stamp}.json"
    write_json(report_path, report)
    print(f"Report: {report_path} ({report['recording_count']} recordings, {report['clip_count']} clips)")


def train_visual_main(argv):
    '''Start a supervised RGB fine-tuning run on an existing recording split.'''
    def clip_selection(value):
        if value == "all":
            return value
        try:
            count = int(value)
        except ValueError:
            raise argparse.ArgumentTypeError("Expected a positive integer or 'all'") from None
        if count < 1:
            raise argparse.ArgumentTypeError("Expected a positive integer or 'all'")
        return count

    parser = argparse.ArgumentParser(description="Fine-tune the last R(2+1)D block on REASSEMBLE RGB clips")
    parser.add_argument("--plan-file", type=Path, required=True, help="Existing visual experiment plan")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-shots", type=clip_selection, default=32,
                        help="Training segments per class, or 'all' to use every labeled window")
    parser.add_argument("--validation-shots", type=clip_selection, default=16,
                        help="Validation segments per class, or 'all' to use every labeled window")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--skip-prototype", action="store_true",
                        help="Train on RGB without reading embeddings or fitting prototypes")
    args = parser.parse_args(argv)

    print("Starting train-visual | loading PyTorch and training modules...", flush=True)
    from src.datasets.reassemble.video_training import train_visual

    summary = train_visual(args.plan_file, args.output_dir, args.train_shots, args.validation_shots,
                           args.epochs, args.batch_size, args.seed, args.learning_rate,
                           skip_prototype=args.skip_prototype)
    print("Best validation Macro-F1:", summary["metrics"]["macro_f1"])
    if summary["frozen_prototype_metrics"] is not None:
        print("Frozen prototype Macro-F1:", summary["frozen_prototype_metrics"]["macro_f1"])
    print("Saved:", args.output_dir / "summary.json")


def evaluate_llm_main(argv):
    from src.datasets.reassemble.llm_reasoner import MODEL, replay_reasoner

    parser = argparse.ArgumentParser(description="Review saved wrist phase predictions with a local LLM")
    parser.add_argument("--report", type=Path, required=True, help="Report from evaluate-hybrid-phases")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--partition", choices=("validation", "test"), default="validation")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--phase-rules", type=Path, help="Compare the shared-phase guard using the saved KnowRob export")
    parser.add_argument("--phase-cache", type=Path, help="Reconstruct single and ordered evidence for older reports")
    parser.add_argument("--guard-only", action="store_true", help="Score only the guarded decisions and skip fixed windows")
    parser.add_argument("--margin", type=float, default=0.02, help="Review if the top two KG scores are this close")
    parser.add_argument("--limit", type=int, default=120, help="Maximum number of review requests")
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--dry-run", action="store_true", help="Export review inputs without contacting Ollama")
    args = parser.parse_args(argv)
    if (args.guard_only or args.phase_cache) and not args.phase_rules:
        parser.error("--guard-only and --phase-cache require --phase-rules")
    try:
        result = replay_reasoner(args.report, args.output, partition=args.partition, model=args.model,
                                 margin=args.margin, limit=args.limit, timeout=args.timeout, dry_run=args.dry_run,
                                 phase_rules_path=args.phase_rules, guard_only=args.guard_only,
                                 phase_cache_path=args.phase_cache)
    except RuntimeError as error:
        parser.exit(1, f"{error}\n")
    if not args.dry_run:
        name = "Qwen + shared-phase guard" if args.guard_only else "Qwen review"
        print(f"Ordered KG baseline | accuracy {result['baseline']['accuracy']:.2%} | "
              f"Macro-F1 {result['baseline']['macro_f1']:.2%}")
        print(f"{name} | accuracy {result['metrics']['accuracy']:.2%} | "
              f"Macro-F1 {result['metrics']['macro_f1']:.2%} | "
              f"{result['corrected']} corrected, {result['regressed']} regressed")
        if args.guard_only:
            print(f"Overrides blocked after Qwen | {len(result['blocked_overrides'])}")
        if guard := result.get("shared_phase_guard"):
            print(f"Shared-phase guard Macro-F1 {guard['metrics']['macro_f1']:.2%} | "
                  f"{guard['corrected']} corrected, {guard['regressed']} regressed | "
                  f"{len(guard['blocked_overrides'])} overrides blocked")
    print(f"Saved: {args.output}")


def evaluate_whole_clips_main(argv):
    from src.datasets.reassemble.whole_clip import evaluate_whole_clips

    parser = argparse.ArgumentParser(description="Evaluate one REASSEMBLE action per complete annotated RGB clip")
    parser.add_argument("--plan-file", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--action-run", type=Path, required=True)
    parser.add_argument("--phase-run", type=Path, required=True)
    parser.add_argument("--phase-rules", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rgb-dir", type=Path)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args(argv)
    evaluate_whole_clips(args.plan_file, args.raw_dir, args.action_run, args.phase_run, args.phase_rules,
                         args.output_dir, batch_size=args.batch_size, rgb_dir=args.rgb_dir)
    print(f"Saved: {args.output_dir / 'result.json'}", flush=True)


def evaluate_telemetry_main(argv):
    from src.datasets.reassemble.telemetry_evaluation import evaluate_telemetry

    parser = argparse.ArgumentParser(description="Add verified telemetry rule bonuses to saved REASSEMBLE KG scores")
    parser.add_argument("--plan-file", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True, help="Directory containing the raw HDF5 recordings")
    parser.add_argument("--rgb-dir", type=Path, help="Saved wrist metadata root, defaults to the plan's directory")
    parser.add_argument("--validation-report", type=Path, required=True)
    parser.add_argument("--test-report", type=Path, required=True)
    parser.add_argument("--evidence-file", type=Path, required=True,
                        help="KnowRob export with --telemetry or --telemetry-remove")
    parser.add_argument("--freeze-bonuses-from", type=Path, help="Keep the selected bonuses of a prior comparison")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    evaluate_telemetry(args.plan_file, args.raw_dir, args.validation_report, args.test_report,
                       args.evidence_file, args.output, rgb_dir=args.rgb_dir,
                       freeze_bonuses_from=args.freeze_bonuses_from)
    print(f"Saved: {args.output}", flush=True)


def phases_main(command, argv):
    descriptions = {
        "prepare-phases": "Extract low-level REASSEMBLE annotations for the wrist split",
        "train-phases": "Train a phase head on the frozen wrist action encoder",
        "evaluate-hybrid-phases": "Evaluate wrist prototypes with single and ordered RGB phase rules",
    }
    parser = argparse.ArgumentParser(prog=f"main.py {command}", description=descriptions[command])
    parser.add_argument("--plan-file", type=Path, required=True, help="Plan from prepare-rgb --camera hand")
    parser.add_argument("--rgb-dir", type=Path, help="RGB root, defaults to the plan's directory")
    if command == "prepare-phases":
        parser.add_argument("--raw-dir", type=Path, required=True, help="REASSEMBLE data folder with .h5 files")
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args(argv)
        from src.datasets.reassemble.phase_data import prepare_phases

        report = prepare_phases(args.plan_file, args.raw_dir, args.output, args.rgb_dir)
        for partition, counts in report["counts_by_partition"].items():
            print(f"{partition} | {report['usable_clips'][partition]} usable clips | {counts}")
        print(f"Saved {args.output} | {report['omitted_intervals']} invalid intervals omitted")
        return

    parser.add_argument("--action-run", type=Path, required=True, help="Completed wrist action training run")
    if command == "train-phases":
        parser.add_argument("--targets", type=Path, required=True)
        parser.add_argument("--output-dir", type=Path, required=True)
        parser.add_argument("--epochs", type=int, default=12)
        parser.add_argument("--batch-size", type=int, default=4)
        parser.add_argument("--train-per-phase", type=int, default=256, help="Sample per phase, 0 for all clips")
        parser.add_argument("--validation-per-phase", type=int, default=128, help="Sample per phase, 0 for all clips")
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--learning-rate", type=float, default=1e-3)
        parser.add_argument("--dry-run", action="store_true", help="Verify inputs and run only a frozen RGB forward pass")
        args = parser.parse_args(argv)
        from src.datasets.reassemble.phase_training import train_phases

        result = train_phases(args.plan_file, args.action_run, args.targets, args.output_dir,
                              epochs=args.epochs, batch_size=args.batch_size, train_per_phase=args.train_per_phase,
                              validation_per_phase=args.validation_per_phase, seed=args.seed,
                              learning_rate=args.learning_rate, dry_run=args.dry_run, rgb_dir=args.rgb_dir)
        if not args.dry_run:
            print(f"Saved phase head from epoch {result['epoch']} to {args.output_dir}")
        return

    parser.add_argument("--evidence-file", type=Path, required=True, help="Verified KnowRob export with --phases")
    parser.add_argument("--history-seconds", type=float, default=6.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase-run", type=Path, required=True)
    parser.add_argument("--partition", choices=("validation", "test"), default="validation")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--confidence", type=float, default=0.65)
    parser.add_argument("--bonus", type=float, default=0.2)
    parser.add_argument("--shots", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--prototype-dir", type=Path, help="Optional verified cache of Kinetics prototype embeddings")
    args = parser.parse_args(argv)
    from src.datasets.reassemble.phase_training import evaluate_hybrid_phases

    result = evaluate_hybrid_phases(
        args.plan_file, args.action_run, args.phase_run, args.evidence_file, args.output,
        partition=args.partition, batch_size=args.batch_size, confidence=args.confidence, bonus=args.bonus,
        history_seconds=args.history_seconds, rgb_dir=args.rgb_dir, prototype_shots=args.shots,
        prototype_seeds=args.seeds, prototype_dir=args.prototype_dir,
    )
    video = result["video"]
    print(f"Video | {video['accuracy']['mean']:.4f} accuracy | {video['macro_f1']['mean']:.4f} Macro-F1")
    for variant in ("single_phases", "ordered_phases"):
        row = result[variant]
        metrics = row["metrics"]
        print(f"{variant} | {metrics['accuracy']['mean']:.4f} accuracy | "
              f"{metrics['macro_f1']['mean']:.4f} Macro-F1 | {row['corrected']} corrected, {row['regressed']} regressed")
    print(f"Saved: {args.output}")


def prepare_rgb_main(argv):
    """Prepare a camera-specific RGB training plan from the saved recording split."""
    from src.datasets.reassemble.rgb_preparation import RGB_CAMERAS, prepare_rgb

    parser = argparse.ArgumentParser(description="Extract REASSEMBLE RGB and prepare a training plan")
    parser.add_argument("--plan-file", type=Path, required=True, help="Existing REASSEMBLE experiment plan")
    parser.add_argument("--camera", choices=RGB_CAMERAS, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    plan = prepare_rgb(args.plan_file, args.output_dir, args.camera)
    for partition, counts in plan["clip_counts"].items():
        print(f"{partition}: {len(plan['split'][partition])} recordings, {sum(counts.values())} labeled clips",
              counts)
    print("Saved:", args.output_dir / "plan.json")


def prepare_reassemble_main(argv):
    '''Validate the official dataset selection and write its plan.'''
    parser = argparse.ArgumentParser(description="Prepare a plan from the official REASSEMBLE split")
    parser.add_argument("--dataset-root", type=Path, required=True, help="Folder containing data and splits")
    parser.add_argument("--plan-file", type=Path, required=True, help="New dataset plan JSON path")
    parser.add_argument("--exclude-overlaps", action="store_true",
                        help="Record and exclude HDF5 recordings with overlapping annotations")
    args = parser.parse_args(argv)
    plan = prepare_reassemble(args.dataset_root, args.plan_file, args.exclude_overlaps, CAMERA)
    print(f"Saved: {args.plan_file} ({len(plan['split']['train'])} train, "
          f"{len(plan['split']['test'])} test, {len(plan['excluded'])} excluded)")


def experiment_main(command, argv):
    '''
    Prepare reproducible few-shot experiments or evaluate one held-out partition.
    '''
    from src.datasets.reassemble.experiment import prepare_experiment, evaluate_experiment
    from src.datasets.reassemble.splitting import DEFAULT_CLASSES

    parser = argparse.ArgumentParser(description="Few-shot visual baseline experiments")
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare-experiment", help="Freeze split and support selections")
    prepare.add_argument("--data-dir", type=Path, default=OUTPUT_DIR)
    prepare.add_argument("--experiment-dir", type=Path, required=True)
    prepare.add_argument("--classes", nargs="+", default=list(DEFAULT_CLASSES))
    prepare.add_argument("--shots", type=int, default=5)
    prepare.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    prepare.add_argument("--normalize-support", action="store_true",
                         help="Normalize each support embedding to unit length before averaging")
    prepare.add_argument("--split-seed", type=int, default=42)
    prepare.add_argument("--validation-fraction", type=float, default=0.2)
    prepare.add_argument("--test-fraction", type=float, default=0.2, help="Fraction for automatic splitting")
    split = prepare.add_mutually_exclusive_group()
    split.add_argument("--split-file", type=Path, help="Manual JSON with support/validation/test recording IDs")
    split.add_argument("--dataset-plan", type=Path, help="Use the official test IDs from a REASSEMBLE plan")
    evaluate = subparsers.add_parser("evaluate-experiment", help="Predict and save top-k and metrics")
    evaluate.add_argument("--experiment-dir", type=Path, required=True)
    evaluate.add_argument("--partition", choices=["validation", "test"], default="validation")
    evaluate.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args([command, *argv])
    if args.command == "prepare-experiment":
        plan = prepare_experiment(args.data_dir, args.experiment_dir, args.classes, args.shots,
                                  args.seeds, args.split_seed, args.validation_fraction,
                                  args.test_fraction, args.split_file, dataset_plan_file=args.dataset_plan,
                                  normalize_support=args.normalize_support)
        print("Split:", plan["split"])
        print("Segments per class:", plan["segment_counts"])
        print("Saved:", args.experiment_dir / "plan.json")
    else:
        summary = evaluate_experiment(args.experiment_dir, args.partition, args.top_k)
        print("Partition:", summary["partition"], "Queries:", summary["query_count_per_seed"])
        print("Metrics:", summary["metrics"])
        print("F1 by class:", summary["f1_by_class"])
        print("Top-k predictions:", args.experiment_dir / args.partition / "seed_<seed>.json")


