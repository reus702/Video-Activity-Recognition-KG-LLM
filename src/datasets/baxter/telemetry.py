import numpy as np


def _time(stamp):
    return stamp["secs"] + stamp["nsecs"] * 1e-9


def uploaded_telemetry_evidence(gripper, endpoint, video_duration):
    """Read a paired Baxter clip's original state streams, keeping their sensor clock."""
    try:
        if any(not isinstance(stream, list) or len(stream) < 10 for stream in (gripper, endpoint)):
            raise ValueError
        hand_times = [_time(row["timestamp"]) for row in gripper]
        arm_times = [_time(row["header"]["stamp"]) for row in endpoint]
        signals = [[row["position"], row["gripping"], row["force"]] for row in gripper]
        signals += [[row["pose"]["position"][axis] for axis in ("x", "y", "z")] for row in endpoint]
        if not (np.isfinite(hand_times).all() and np.isfinite(arm_times).all() and np.isfinite(signals).all()):
            raise ValueError
        events = telemetry_evidence(gripper, endpoint, "upload")
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError("Carica i due JSON originali Baxter dello stato della pinza e del braccio.") from error
    overlap = min(max(hand_times), max(arm_times)) - max(min(hand_times), min(arm_times))
    duration = max(max(hand_times), max(arm_times)) - min(min(hand_times), min(arm_times))
    if overlap <= 0 or abs(duration - video_duration) > max(1.0, 0.20 * video_duration):
        raise ValueError("La durata dei sensori non corrisponde alla clip. Carica i file della stessa azione.")
    return events


def telemetry_evidence(gripper, endpoint, clip_id):
    """Derive evidence on the robot clock from measured gripper and endpoint signals."""
    gripper = sorted(gripper, key=lambda row: _time(row["timestamp"]))
    endpoint = sorted(endpoint, key=lambda row: _time(row["header"]["stamp"]))
    if len(gripper) < 10 or len(endpoint) < 10:
        return []
    hand_time = np.array([_time(row["timestamp"]) for row in gripper])
    arm_time = np.array([_time(row["header"]["stamp"]) for row in endpoint])
    opening = np.array([row["position"] for row in gripper])
    gripping = np.array([row["gripping"] == 1 or row["force"] >= 8 for row in gripper])
    position = np.array([[row["pose"]["position"][axis] for axis in ("x", "y", "z")] for row in endpoint])
    if hand_time[-1] < arm_time[0] or arm_time[-1] < hand_time[0]:
        return []
    observations = []

    def observe(phase, time):
        observations.append({"phase": phase, "confidence": 1.0, "source": "robot_telemetry",
                             "start": float(time), "end": float(time), "clip_id": clip_id})

    change = np.median(opening[-5:]) - np.median(opening[:5])
    if abs(change) >= 15:
        direction = np.sign(change)
        crossings = np.flatnonzero(direction * (opening - np.median(opening[:5])) >= 0.5 * abs(change))
        if crossings.size:
            observe("GripperOpening" if change > 0 else "GripperClosing", hand_time[crossings[0]])
    if gripping.sum() >= 5:
        observe("ObjectHeld", hand_time[np.flatnonzero(gripping)[0]])

    early = max(5, len(gripper) // 5)
    if gripping[:early].mean() < 0.5 or np.ptp(opening) >= 15:
        return observations

    uniform = np.linspace(arm_time[0], arm_time[-1], 40)
    motion = np.column_stack([np.interp(uniform, arm_time, axis) for axis in position.T])
    delta = np.median(motion[-4:], axis=0) - np.median(motion[:4], axis=0)
    span = np.ptp(motion, axis=0)
    increments = np.diff(motion, axis=0)
    signs = [np.sign(axis[abs(axis) >= 0.008]) for axis in increments.T]
    reversals = max(int(np.count_nonzero(axis[1:] != axis[:-1])) for axis in signs)
    time = arm_time[-1]
    if reversals >= 2 and np.linalg.norm(span[:2]) >= 0.12:
        observe("OscillatingHeldObject", time)
    elif delta[2] >= 0.02 and np.linalg.norm(span[:2]) < 0.12:
        observe("HeldObjectRising", time)
    elif delta[2] <= -0.02 and np.linalg.norm(span[:2]) < 0.15:
        observe("HeldObjectDescending", time)
    elif np.linalg.norm(span) <= 0.012:
        observe("StableHeldObject", time)
    return observations
