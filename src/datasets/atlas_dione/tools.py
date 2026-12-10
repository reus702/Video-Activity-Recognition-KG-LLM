"""Subject-disjoint left/right tool detection on the ATLAS Dione VOC subset."""

import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np

from src.common.artifacts import file_digest, source_identity, write_json
from src.datasets.atlas_dione.annotations import archive_members


SIDES = ("Left", "Right")
_FRAME_ID = re.compile(r"(set\d{2}V\d{3})I(\d{5})")
_ENCODING = re.compile(r"(\d{4})_.+?\s+setV?(\d{2})V(\d{3})(?:\s.*)?$", re.IGNORECASE)


def tool_subjects(path):
    """Resolve VOC clip IDs via the release's encoding tables, including the setV02 typo."""
    subjects = {}
    for member, content in archive_members(path, ".txt"):
        if member.name != "Encode.txt":
            continue
        for line in content.decode("utf-8-sig").splitlines():
            if not line.strip():
                continue
            hit = _ENCODING.fullmatch(line.strip())
            if hit is None:
                raise ValueError(f"Invalid ATLAS Dione clip mapping in {member}: {line}")
            subject, group, number = hit.groups()
            clip = f"set{group}V{number}"
            if clip in subjects:
                raise ValueError(f"Duplicate ATLAS Dione clip mapping: {clip}")
            subjects[clip] = subject
    return subjects


def _tool_boxes(xml):
    document = ET.fromstring(xml)
    boxes = []
    for obj in document.findall("object"):
        if obj.findtext("name") != "tool" or obj.findtext("pose") not in SIDES:
            raise ValueError("An ATLAS Dione box has an unknown tool or side")
        xyxy = [int(obj.findtext(f"bndbox/{key}")) for key in ("xmin", "ymin", "xmax", "ymax")]
        boxes.append((SIDES.index(obj.findtext("pose")), xyxy))
    return boxes


def yolo_rows(boxes, width, height):
    """Normalize VOC coordinates against the JPEG's dimensions, not the swapped XML fields."""
    lines = []
    for side, (left, top, right, bottom) in boxes:
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError(f"Tool box outside the decoded image: {(left, top, right, bottom)}")
        values = ((left + right) / (2 * width), (top + bottom) / (2 * height),
                  (right - left) / width, (bottom - top) / height)
        lines.append(f"{side} " + " ".join(f"{value:.8f}" for value in values) + "\n")
    return "".join(lines)


def prepare_tools(voc, action_clips, rgb_report, output, frames_per_clip):
    report = json.loads(rgb_report.read_bytes())
    if report["dataset"] != "ATLAS Dione":
        raise ValueError("Use the ATLAS Dione RGB baseline as the subject split")
    named_parts = {"support": "train", "validation": "val", "test": "test"}
    subject_parts = {subject: named_parts[part] for part, ids in report["split_by_subject"].items() for subject in ids}
    if len(subject_parts) != sum(map(len, report["split_by_subject"].values())):
        raise ValueError("Subject overlap in the RGB report")
    subjects = tool_subjects(action_clips)
    unknown = {clip: subject for clip, subject in subjects.items() if subject not in subject_parts}
    if unknown != {"set12V014": "0000"}:
        raise ValueError(f"Unexpected subjects outside the full-study split: {unknown}")

    by_clip = defaultdict(dict)
    for member, xml in archive_members(voc, ".xml"):
        match = _FRAME_ID.fullmatch(member.stem)
        if match is None or match[1] not in subjects or member.stem in by_clip[match[1]]:
            raise ValueError(f"Invalid or duplicate annotation frame: {member}")
        by_clip[match[1]][member.stem] = _tool_boxes(xml)
    if by_clip.keys() != subjects.keys():
        raise ValueError("VOC annotation clips do not match the encoding tables")

    samples = {}
    annotations = {}
    for clip, frames in sorted(by_clip.items()):
        if clip in unknown:
            continue
        subject = subjects[clip]
        partition = subject_parts[subject]
        names = sorted(frames)
        indices = np.linspace(0, len(names) - 1, min(frames_per_clip, len(names)), dtype=int)
        for i in indices:
            frame = names[i]
            samples[frame] = {"subject": subject, "partition": partition, "clip": clip,
                              "frame_index": int(_FRAME_ID.fullmatch(frame)[2])}
            annotations[frame] = frames[frame]

    output.mkdir(parents=True, exist_ok=False)
    for partition in named_parts.values():
        for folder in ("images", "labels"):
            (output / folder / partition).mkdir(parents=True)
    found = set()
    for member, data in archive_members(voc, ".jpg"):
        sample = samples.get(member.stem)
        if sample is None:
            continue
        if member.stem in found:
            raise ValueError(f"Duplicate image {member}")
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unreadable image {member}")
        height, width = image.shape[:2]
        partition = sample["partition"]
        (output / "images" / partition / member.name).write_bytes(data)
        lines = yolo_rows(annotations[member.stem], width, height)
        (output / "labels" / partition / (member.stem + ".txt")).write_text(lines, encoding="ascii")
        found.add(member.stem)
    if found != samples.keys():
        raise ValueError(f"Missing JPEGs: {sorted(samples.keys() - found)}")
    config = {"path": output.as_posix(), **{partition: f"images/{partition}" for partition in named_parts.values()},
              "names": ["LeftTool", "RightTool"]}
    dataset = output / "data.yaml"
    write_json(dataset, config)
    counts = dict(Counter(x["partition"] for x in samples.values()))
    clip_counts = {part: len({s["clip"] for s in samples.values() if s["partition"] == part}) for part in counts}
    write_json(output / "manifest.json", {"voc": source_identity(voc), "action_clips": source_identity(action_clips),
               "rgb_report_sha256": file_digest(rgb_report), "split_by_subject": report["split_by_subject"],
               "frames_per_clip": frames_per_clip, "image_counts": counts, "clip_counts": clip_counts,
               "excluded_clips": unknown, "samples": samples})
    print(f"ATLAS Dione tool dataset | images {counts} | clips {clip_counts}", flush=True)
    return dataset


def train_tools(voc, action_clips, rgb_report, weights, output, *, frames_per_clip=20,
                epochs=6, image_size=416, batch_size=8, device="0"):
    if min(frames_per_clip, epochs, image_size, batch_size) < 1:
        raise ValueError("Expected positive training limits")
    output = output.resolve()
    weights = weights.resolve(strict=True)
    output.mkdir(parents=True, exist_ok=False)
    dataset = prepare_tools(voc, action_clips, rgb_report, output / "dataset", frames_per_clip)

    os.environ.setdefault("YOLO_CONFIG_DIR", str(output / "ultralytics"))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("YOLO_OFFLINE", "true")
    from ultralytics import YOLO, settings

    settings.update(dict.fromkeys(("sync", "clearml", "comet", "dvc", "mlflow", "raytune", "wandb"), False))

    options = {"data": str(dataset), "imgsz": image_size, "batch": batch_size, "device": device,
               "workers": 0, "plots": False, "project": str(output), "verbose": False}
    model = YOLO(str(weights))
    model.train(**options, name="train", epochs=epochs, amp=False, seed=0, fliplr=0.0, flipud=0.0, mosaic=0.0)
    checkpoint = Path(model.trainer.best)
    evaluated = YOLO(str(checkpoint)).val(**options, split="test", name="test")
    box = evaluated.box
    result = {"checkpoint": str(checkpoint), "checkpoint_sha256": file_digest(checkpoint),
              "initial_weights_sha256": file_digest(weights), "epochs": epochs, "image_size": image_size,
              "map50": float(box.map50), "map50_95": float(box.map),
              "per_side": {SIDES[int(index)]: {"ap50": float(ap50), "ap50_95": float(ap)}
                           for index, ap50, ap in zip(box.ap_class_index, box.ap50, box.ap, strict=True)}}
    write_json(output / "result.json", result)
    print(f"ATLAS Dione test mAP50 {box.map50:.2%} | mAP50-95 {box.map:.2%}", flush=True)
