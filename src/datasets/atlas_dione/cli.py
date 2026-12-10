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
