"""Measure tool displacement in uploaded clips after compensating camera motion."""

import cv2
import numpy as np

from src.common.uploaded_media import _open


def _background_mask(gray, boxes):
    mask = np.full(gray.shape, 255, dtype=np.uint8)
    for box in boxes:
        if box is None:
            continue
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(mask, (max(0, x1 - 10), max(0, y1 - 10)), (x2 + 10, y2 + 10), 0, -1)
    return mask


def _camera_transform(before, after, before_boxes, after_boxes):
    points = cv2.goodFeaturesToTrack(before, 100, .01, 8, mask=_background_mask(before, before_boxes))
    if points is None or len(points) < 10:
        return None
    settings = {"winSize": (31, 31), "maxLevel": 3}
    moved, status, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None, **settings)
    back, returned, _ = cv2.calcOpticalFlowPyrLK(after, before, moved, None, **settings)
    valid = (status.ravel() > 0) & (returned.ravel() > 0) & (np.linalg.norm(points - back, axis=2).ravel() < 1.5)
    x, y = np.rint(moved.reshape(-1, 2)).astype(int).T
    valid &= (x >= 0) & (x < after.shape[1]) & (y >= 0) & (y < after.shape[0])
    mask = _background_mask(after, after_boxes)
    valid[valid] &= mask[y[valid], x[valid]] > 0
    if valid.sum() < 10:
        return None
    transform, inliers = cv2.estimateAffinePartial2D(points[valid], moved[valid], ransacReprojThreshold=2.5)
    return transform if transform is not None and inliers.sum() >= max(8, .45 * valid.sum()) else None


def _movements(before, after, previous, current):
    camera = _camera_transform(before, after, previous, current)
    displacements = []
    for first, last in zip(previous, current, strict=True):
        if first is None or last is None:
            displacements.append(None)
            continue
        start = (np.array(first[:2]) + first[2:]) * .5
        end = (np.array(last[:2]) + last[2:]) * .5
        corrected = None if camera is None else float(np.linalg.norm(end - camera @ np.r_[start, 1]))
        displacements.append([float(np.linalg.norm(end - start)), corrected])
    return displacements


def measure_uploaded_tools(path, times, samples, detector, device):
    indices = {clip: np.searchsorted(times, stamps).tolist() for clip, stamps in samples.items()}
    needed = {index for group in indices.values() for index in group}
    frames = {}
    with _open(path) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index in needed:
                frames[index] = cv2.resize(frame.to_ndarray(format="bgr24"), (480, 320))
            if len(frames) == len(needed):
                break
    if frames.keys() != needed:
        raise ValueError("Mancano fotogrammi per osservare il movimento delle pinze.")
    gray = {index: cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for index, frame in frames.items()}
    boxes = {}
    keys = sorted(frames)
    for start in range(0, len(keys), 16):
        batch = keys[start:start + 16]
        predictions = detector.predict([frames[index] for index in batch], imgsz=416, conf=.25,
                                       device="0" if str(device).startswith("cuda") else "cpu", verbose=False)
        for index, prediction in zip(batch, predictions, strict=True):
            best = [None, None]
            for box, label, confidence in zip(prediction.boxes.xyxy.cpu().tolist(), prediction.boxes.cls.cpu().tolist(),
                                              prediction.boxes.conf.cpu().tolist(), strict=True):
                side = int(label)
                if np.isfinite([*box, confidence]).all() and (best[side] is None or confidence > best[side][1]):
                    best[side] = (box, confidence)
            boxes[index] = [d[0] if d is not None else None for d in best]
    return {clip: {"timestamps": samples[clip], "movement_pixels": [
        _movements(gray[a], gray[b], boxes[a], boxes[b]) for a, b in zip(group, group[1:])]}
        for clip, group in indices.items()}
