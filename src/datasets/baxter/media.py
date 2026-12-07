import json
from pathlib import Path
from zipfile import ZipFile

from src.datasets.baxter.archive import open_baxter_tar
from src.datasets.baxter.pilot import load_pilot


STATE_STREAMS = ("robot_end_effector_left_gripper_state", "robot_limb_left_endpoint_state")


def prepare_media(rgb_report, source, output):
    """Cache only the original frames and robot streams needed for the paired pilot."""
    report, clips, _ = load_pilot(rgb_report)
    source = Path(source)
    identity = source.stat()
    if (identity.st_size, identity.st_mtime_ns) != (report["archive_size"], report["archive_mtime_ns"]):
        raise ValueError("Use the archive from the original RGB pilot")
    pending_frames = {path for row in clips for path in row["sampled_frame_members"]}
    pending_states = {(row["clip_id"], name) for row in clips for name in STATE_STREAMS}
    states = {}
    with open_baxter_tar(source) as tar, ZipFile(output, "x") as cache:
        for member in tar:
            if not member.isfile():
                continue
            name = member.name
            clip, _, relative = name.rpartition("/")
            clip, _, sensor = clip.rpartition("/")
            key = (clip, sensor)
            if name in pending_frames:
                pending_frames.remove(name)
            elif key in pending_states and relative.endswith(".json"):
                pending_states.remove(key)
                states.setdefault(clip, {})[sensor] = name
                count = len(clips) * len(STATE_STREAMS) - len(pending_states)
                if count % 70 == 0:
                    print(f"Baxter robot streams | {count}/{len(clips) * len(STATE_STREAMS)}", flush=True)
            else:
                continue
            with tar.extractfile(member) as payload:
                cache.writestr(name, payload.read())
            if not pending_frames and not pending_states:
                break
        if pending_frames or pending_states:
            raise ValueError(f"Missing {len(pending_frames)} JPEG frames and {len(pending_states)} state streams")
        after = source.stat()
        if (after.st_size, after.st_mtime_ns) != (identity.st_size, identity.st_mtime_ns):
            raise ValueError("The archive changed during extraction")
        cache.writestr("manifest.json", json.dumps({"clips_sha256": report["clips_sha256"], "state_files": states}))


def read_frames(cache, row):
    """Decode the exact frames used by the original RGB pilot."""
    import cv2
    import numpy as np

    frames = [cv2.imdecode(np.frombuffer(cache.read(name), np.uint8), cv2.IMREAD_COLOR)
              for name in row["sampled_frame_members"]]
    if any(frame is None for frame in frames):
        raise ValueError(f"Invalid frame in {row['clip_id']}")
    return frames


def read_cache_manifest(cache, report):
    manifest = json.loads(cache.read("manifest.json"))
    if manifest["clips_sha256"] != report["clips_sha256"]:
        raise ValueError("The media cache belongs to another clip manifest")
    return manifest
