import argparse
from pathlib import Path


def evaluate_rgb_main(argv):
    parser = argparse.ArgumentParser(description="Evaluate ATLAS Dione RGB prototypes on held-out subjects")
    parser.add_argument("--videos", type=Path, required=True, help="Full study MKV tar.gz archive")
    parser.add_argument("--timestamps", type=Path, required=True, help="XLSX annotation tar.gz archive")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--shots", type=int, default=10)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args(argv)

    from src.datasets.atlas_dione.experiment import evaluate_rgb

    metrics = evaluate_rgb(args.videos, args.timestamps, args.output_dir, shots=args.shots,
                           seeds=args.seeds, batch_size=args.batch_size)
    for partition, summary in metrics.items():
        score = summary["metrics"]
        print(f"{partition} | {summary['query_count']} clips | accuracy {score['accuracy']['mean']:.2%} | "
              f"Macro-F1 {score['macro_f1']['mean']:.2%}", flush=True)
    print(f"Saved: {args.output_dir / 'result.json'}", flush=True)


def compare_prototypes_main(argv):
    parser = argparse.ArgumentParser(description="Compare ATLAS Dione prototype support and action transitions")
    parser.add_argument("--baseline-dir", type=Path, required=True, help="Cached RGB scores, clips and embeddings")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-overlap", action="store_true", help="Apply bonuses only between non-overlapping clips")
    parser.add_argument("--kg-rules", type=Path, help="Atlas Dione rule export verified by KnowRob")
    parser.add_argument("--motion", type=Path, help="Optional aligned YOLO movement measurements")
    args = parser.parse_args(argv)

    from src.datasets.atlas_dione.ablation import evaluate_ablation

    reports = evaluate_ablation(args.baseline_dir, args.output_dir, no_overlap=args.no_overlap,
                                verified_export=args.kg_rules, motion_file=args.motion)
    for partition, result in reports.items():
        for variant, summary in result["variants"].items():
            score = summary["metrics"]
            print(f"{partition} | {variant} | accuracy {score['accuracy']['mean']:.2%} | "
                  f"Macro-F1 {score['macro_f1']['mean']:.2%}", flush=True)
    print(f"Saved: {args.output_dir / 'result.json'}", flush=True)


def train_tip_head_main(argv):
    parser = argparse.ArgumentParser(description="Train a UVA classifier from local instrument video features")
    parser.add_argument("--videos", type=Path, required=True, help="Full study MKV tar.gz archive")
    parser.add_argument("--baseline-dir", type=Path, required=True, help="Cached RGB scores, clips and embeddings")
    parser.add_argument("--motion", type=Path, required=True, help="Aligned YOLO boxes and movement measurements")
    parser.add_argument("--kg-rules", type=Path, required=True, help="Atlas Dione rule export verified by KnowRob")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--crop-cache", type=Path, help="Reuse a matching saved crop manifest and embeddings")
    parser.add_argument("--pick-pull-only", action="store_true", help="Fit only the UVA Pick Up and Pull Through pair")
    args = parser.parse_args(argv)

    from src.datasets.atlas_dione.tip_head import evaluate_tip_head

    results = evaluate_tip_head(args.videos, args.baseline_dir, args.motion, args.kg_rules, args.output_dir,
                                batch_size=args.batch_size, crop_cache=args.crop_cache, pick_pull_only=args.pick_pull_only)
    for partition, result in results.items():
        for variant in ("baseline", "crop_head"):
            metrics = result[variant]["metrics"]
            print(f"{partition} | {variant} | accuracy {metrics['accuracy']:.2%} | "
                  f"Macro-F1 {metrics['macro_f1']:.2%} | UVA Macro-F1 {result[variant]['uva_macro_f1']:.2%}", flush=True)
    print(f"Saved: {args.output_dir / 'result.json'}", flush=True)


def train_action_head_main(argv):
    parser = argparse.ArgumentParser(description="Train a supervised classifier for the 12 Atlas Dione actions")
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--kg-rules", type=Path, required=True)
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    import torch

    from src.datasets.atlas_dione.action_head import train_action_head

    torch.set_num_threads(1)
    results = train_action_head(args.baseline_dir, args.motion, args.kg_rules, args.output_dir)
    for partition, variants in results.items():
        for variant, summary in variants.items():
            score = summary["metrics"]
            print(f"{partition} | {variant} | accuracy {score['accuracy']:.2%} | "
                  f"Macro-F1 {score['macro_f1']:.2%}", flush=True)
    print(f"Saved: {args.output_dir / 'result.json'}", flush=True)


def replay_without_overlap_main(argv):
    parser = argparse.ArgumentParser(description="Replay the saved Atlas Dione classifier after removing overlapping test clips")
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--action-run", type=Path, required=True, help="Saved supervised action head and calibration")
    parser.add_argument("--kg-rules", type=Path, required=True)
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-overlap-seconds", type=float, default=0.0, help="Exclude pairs with overlap above this value")
    parser.add_argument("--export-timeline", action="store_true", help="Export prediction-only timelines for Atlas Dione Streamlit replay")
    parser.add_argument("--partition", choices=("validation", "test"), default="test")
    args = parser.parse_args(argv)

    import torch

    from src.datasets.atlas_dione.overlap_probe import replay_without_overlap

    torch.set_num_threads(1)
    results = replay_without_overlap(args.baseline_dir, args.action_run, args.kg_rules, args.motion,
                                     args.output_dir, minimum_seconds=args.min_overlap_seconds,
                                     export_timeline=args.export_timeline, partition=args.partition)
    for context in (f"full_{args.partition}", f"kept_{args.partition}_full_context", f"kept_{args.partition}_filtered_context"):
        for variant, score in results[context].items():
            print(f"{context} | {variant} | {score['query_count']} clips | accuracy {score['accuracy']:.2%} | "
                  f"Macro-F1 (present classes) {score['macro_f1_present_classes']:.2%}", flush=True)
    print(f"Saved: {args.output_dir / 'result.json'}", flush=True)


def evaluate_llm_main(argv):
    from src.common.ollama import MODEL
    from src.datasets.atlas_dione.llm_review import evaluate_review

    parser = argparse.ArgumentParser(description="Review Atlas Dione RGB and KG disagreements with Qwen")
    parser.add_argument("--replay", type=Path, required=True, help="Filtered replay report with prediction-only timelines")
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--tip-run", type=Path, required=True, help="Binary head trained on instrument crops")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--dry-run", action="store_true", help="Save eligible Qwen inputs without calling Ollama")
    args = parser.parse_args(argv)
    evaluate_review(args.replay, args.baseline_dir, args.tip_run, args.output_dir, model=args.model, dry_run=args.dry_run)
    print(f"Saved: {args.output_dir / 'result.json'}", flush=True)


def compare_sequence_rules_main(argv):
    parser = argparse.ArgumentParser(description="Compare additional Atlas Dione recording and motion rules")
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--kg-rules", type=Path, required=True)
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--tip-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    from src.datasets.atlas_dione.sequence_probe import evaluate_sequences

    report = evaluate_sequences(args.baseline_dir, args.motion, args.kg_rules, args.tip_report, args.output_dir)
    for partition, results in report["comparisons"].items():
        for variant, result in results.items():
            score = result["metrics"]
            print(f"{partition} | {variant} | accuracy {score['accuracy']:.2%} | Macro-F1 {score['macro_f1']:.2%} | "
                  f"corrected {result['corrected']} | regressed {result['regressed']}", flush=True)
    print(f"Saved: {args.output_dir / 'result.json'}", flush=True)


def train_tools_main(argv):
    parser = argparse.ArgumentParser(description="Train and test left/right ATLAS Dione tool detection")
    parser.add_argument("--voc", type=Path, required=True, help="ObjectDetection JPEG/VOC tar.gz")
    parser.add_argument("--action-clips", type=Path, required=True, help="ActionClips tar.gz with clip-to-subject encodings")
    parser.add_argument("--rgb-report", type=Path, required=True, help="RGB result.json supplying the held-out subjects")
    parser.add_argument("--weights", type=Path, required=True, help="Local pretrained YOLO detection checkpoint")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frames-per-clip", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--image-size", type=int, default=416)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="0")
    args = parser.parse_args(argv)

    from src.datasets.atlas_dione.tools import train_tools

    train_tools(args.voc, args.action_clips, args.rgb_report, args.weights, args.output_dir,
                frames_per_clip=args.frames_per_clip, epochs=args.epochs, image_size=args.image_size,
                batch_size=args.batch_size, device=args.device)
