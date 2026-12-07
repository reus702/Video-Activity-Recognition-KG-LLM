import os
from pathlib import Path
from time import monotonic
from zipfile import ZipFile

from src.common.artifacts import file_digest, write_json
from src.common.object_detection import YoloDetector
from src.common.progress import print_progress
from src.datasets.baxter.media import read_cache_manifest, read_frames
from src.datasets.baxter.pilot import load_pilot


def detect_objects(rgb_path, media_path, weights, output, *, device="0"):
    """Run YOLO independently of the action classifier and retain frame-level boxes."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if not Path(weights).is_file():
        raise FileNotFoundError(weights)
    report, clips, _ = load_pilot(rgb_path)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(output.parent / "ultralytics"))
    detector = YoloDetector(weights)
    observations = {}
    started = monotonic()
    with ZipFile(media_path) as cache:
        read_cache_manifest(cache, report)
        for index, row in enumerate(clips, start=1):
            frames = read_frames(cache, row)[::2]
            times = row["sampled_frame_timestamps"][::2]
            boxes = detector.detect(frames, device=device)
            observations[row["clip_id"]] = {"width": frames[0].shape[1], "height": frames[0].shape[0],
                "frames": [{"time": time, "boxes": detected}
                           for time, detected in zip(times, boxes, strict=True)]}
            print_progress("Baxter YOLO", index, len(clips), started, every=35)
    write_json(output, {"weights_sha256": file_digest(weights), "weights_file": Path(weights).name,
                        "clips_sha256": report["clips_sha256"], "confidence": 0.25, "clips": observations})
