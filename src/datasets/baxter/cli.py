import argparse
from pathlib import Path


def _pilot_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--rgb-report", type=Path, required=True, help="Original Baxter RGB pilot report")
    return parser


def prepare_pilot_main(argv):
    from src.datasets.baxter.rgb import prepare_rgb_pilot

    parser = argparse.ArgumentParser(description="Build a Baxter RGB prototype pilot directly from the SSD archive")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--object-limit", type=int, default=12)
    parser.add_argument("--shots", type=int, default=10)
    args = parser.parse_args(argv)
    result = prepare_rgb_pilot(args.archive, args.output_dir, object_limit=args.object_limit, shots=args.shots)
    for partition in ("validation", "test"):
        print(f"{partition} | Macro-F1 {result[partition]['metrics']['macro_f1']['mean']:.2%}", flush=True)
    print(f"Saved: {args.output_dir / 'result.json'}")


def evaluate_llm_main(argv):
    from src.datasets.baxter.reasoner import main

    main(argv)


def train_visual_cues_main(argv):
    from src.datasets.baxter.visual_cue_evaluation import train_and_evaluate

    parser = _pilot_parser("Train Baxter video cues from paired robot telemetry and evaluate KnowRob")
    parser.add_argument("--sensor-report", type=Path, required=True)
    parser.add_argument("--media", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    train_and_evaluate(args.rgb_report, args.sensor_report, args.media, args.output_dir)


def check_visual_cue_motion_main(argv):
    from src.datasets.baxter.visual_cue_evaluation import check_cue_motion

    parser = _pilot_parser("Probe whether Baxter vertical cues follow the direction of the video")
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--media", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    check_cue_motion(args.rgb_report, args.head, args.media, args.output)


def train_temporal_cues_main(argv):
    from src.datasets.baxter.temporal_cues import train_temporal_cues

    parser = _pilot_parser("Train local Baxter grip and vertical motion cues and test ordered KnowRob rules")
    parser.add_argument("--windows-report", type=Path, required=True)
    parser.add_argument("--clip-cue-report", type=Path, required=True)
    parser.add_argument("--media", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    train_temporal_cues(args.rgb_report, args.windows_report, args.clip_cue_report, args.media, args.output_dir)


def compare_windows_main(argv):
    from src.datasets.baxter.windows import compare_windows

    parser = _pilot_parser("Compare whole Baxter clips and three-second sliding RGB windows")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    compare_windows(args.rgb_report, args.archive, args.output_dir)
    print(f"Saved: {args.output_dir / 'result.json'}")


def prepare_media_main(argv):
    from src.datasets.baxter.media import prepare_media

    parser = _pilot_parser("Cache only the original pilot frames and robot streams from the SSD")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    prepare_media(args.rgb_report, args.archive, args.output)
    print(f"Saved: {args.output}")


def detect_objects_main(argv):
    from src.datasets.baxter.objects import detect_objects

    parser = _pilot_parser("Save YOLO detections on the Baxter pilot")
    parser.add_argument("--media", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    args = parser.parse_args(argv)
    detect_objects(args.rgb_report, args.media, args.weights, args.output, device=args.device)
    print(f"Saved: {args.output}")


def compare_transfer_main(argv):
    from src.datasets.baxter.transfer import compare_transfer

    parser = _pilot_parser("Compare Kinetics and REASSEMBLE initialization on the same Baxter split")
    parser.add_argument("--media", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    result = compare_transfer(args.rgb_report, args.media, args.checkpoint, args.output_dir,
                              epochs=args.epochs, batch_size=args.batch_size, seed=args.seed)
    for name, row in result["models"].items():
        frozen, trained = row["frozen_prototypes"]["test"], row["fine_tuned"]["test"]
        print(f"{name} | test frozen Macro-F1 {frozen['macro_f1']['mean']:.2%} | "
              f"fine-tuned Macro-F1 {trained['macro_f1']:.2%}", flush=True)
    print(f"Saved: {args.output_dir / 'result.json'}")


def evaluate_ablation_main(argv):
    from src.datasets.baxter.ablation import evaluate_ablation

    parser = _pilot_parser("Compare RGB, single and ordered KG rules, YOLO and audio on Baxter")
    parser.add_argument("--media", type=Path, required=True)
    parser.add_argument("--yolo-report", type=Path, required=True)
    parser.add_argument("--audio-report", type=Path, required=True)
    parser.add_argument("--phase-rules", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    evaluate_ablation(args.rgb_report, args.media, args.yolo_report, args.audio_report, args.phase_rules, args.output)
    print(f"Saved: {args.output}")


def evaluate_baxter_audio_main(argv):
    from src.datasets.baxter.audio_evaluation import evaluate_baxter_audio

    parser = argparse.ArgumentParser(description="Compare Baxter RGB with a drop cue from audio and the ontology")
    parser.add_argument("--rgb-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase-rules", type=Path, help="Optional verified Baxter export from KnowRob")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--archive", type=Path, help="Original Baxter Dataset.zip")
    inputs.add_argument("--audio-features", type=Path, help="Features already extracted for these clips")
    args = parser.parse_args(argv)
    result = evaluate_baxter_audio(args.rgb_report, args.output, archive_path=args.archive,
                                   audio_features_path=args.audio_features, phase_rules_path=args.phase_rules)
    print(f"Ontology source: {result['phase_rules']['source']} | "
          f"maximum audio score adjustment: {0.5 * result['bonus_before_single_phase_weight']:.3f}")
    for partition, summary in result["partitions"].items():
        print(f"{partition} | audio drop F1 {summary['audio']['f1']:.2%} | "
              f"RGB accuracy {summary['rgb']['accuracy']['mean']:.2%} | "
              f"RGB + audio accuracy {summary['rgb_kg_audio']['accuracy']['mean']:.2%}")
    print(f"Saved: {args.output}")


