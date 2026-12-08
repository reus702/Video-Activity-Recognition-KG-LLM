import h5py
import numpy as np


PERIOD = 0.05
OPEN_WIDTH = 0.074
MIN_HELD_WIDTH = 0.004


def _read_stream(recording, name):
    times = recording[f"timestamps/{name}"][:]
    samples = recording[f"robot_state/{name}"][:]
    if (times.ndim != 1 or samples.ndim != 2 or len(times) != len(samples) or len(times) < 2
            or not np.isfinite(times).all() or not np.isfinite(samples).all() or np.any(np.diff(times) <= 0)):
        raise ValueError(f"Invalid timestamps or samples for {name} in {recording.filename}")
    return times, samples


def extract_telemetry(path, clips, *, include_remove=False):
    """Derive observed motion and a grip proxy on the same clock as the wrist video."""
    with h5py.File(path, "r") as recording:
        camera = recording["timestamps/hand"][:]
        for clip in clips:
            indices = clip["sampled_frame_indices"]
            if not np.array_equal(camera[indices], clip["original_frame_times"]):
                raise ValueError(f"Wrist timestamps do not match {clip['clip_id']}")
        grip_times, grip = _read_stream(recording, "gripper_positions")
        pose_times, pose = _read_stream(recording, "pose")
        if include_remove:
            force_times, force = _read_stream(recording, "compensated_base_force")
    start = max(grip_times[0], pose_times[0], camera[0])
    stop = min(grip_times[-1], pose_times[-1], camera[-1])
    ticks = np.arange(start, stop, PERIOD)
    if not ticks.size:
        return []
    grip_idx = np.searchsorted(grip_times, ticks, side="right") - 1
    pose_idx = np.searchsorted(pose_times, ticks, side="right") - 1
    valid = (ticks - grip_times[grip_idx] <= 0.15) & (ticks - pose_times[pose_idx] <= 0.15)
    if not include_remove:
        return telemetry_events(ticks, grip[grip_idx].sum(axis=1), pose[pose_idx, 2], valid)
    force_idx = np.searchsorted(force_times, ticks, side="right") - 1
    available = (force_idx >= 0) & (ticks - force_times[force_idx] <= 0.15)
    forces = force[force_idx].copy()
    forces[~available] = np.nan
    return telemetry_events(ticks, grip[grip_idx].sum(axis=1), pose[pose_idx, 2], valid,
                            position=pose[pose_idx, :3], force=forces)


def telemetry_events(times, width, height, valid, *, position=None, force=None):
    """Emit causal events in meters. A stable intermediate aperture is a proxy for a grip."""
    events = []
    held = np.zeros(len(times), dtype=bool)
    last_open = -np.inf
    last_hold = -np.inf
    was_open = False
    for i, t in enumerate(times):
        if not valid[i]:
            last_open = last_hold = -np.inf
            was_open = False
            continue
        is_open = width[i] >= OPEN_WIDTH
        was_holding = i > 0 and held[i - 1]
        if is_open:
            last_open = t
            if not was_open and t - last_hold <= 0.8:
                events.append(_event("GripperOpening", t))
        elif MIN_HELD_WIDTH <= width[i] and (
            was_holding or (t - last_open <= 1.2 and i >= 4
                            and valid[i - 4:i + 1].all() and np.ptp(width[i - 4:i + 1]) <= 0.002)
        ):
            held[i] = True
            last_hold = t
            if not was_holding:
                events.append(_event("ObjectHeld", t))
        was_open = is_open

        # A half-second of held motion must precede the event. Use only samples at or before t.
        if i >= 10 and held[i - 10:i + 1].all():
            dz = height[i] - height[i - 10]
            if abs(dz) >= 0.015:
                phase = "HeldObjectRising" if dz > 0 else "HeldObjectDescending"
                events.append(_event(phase, t, dz))
    if force is not None:
        held_with_force = held & np.isfinite(force).all(axis=1)
        events.extend(resisted_pull_events(times, position, force, width, held_with_force))
        events.sort(key=lambda event: event["end"])
    return events


def resisted_pull_events(times, position, force, width, held):
    """Find a resisted pull, then continued motion with force relief during the same grip."""
    span = 12  # 0.60 seconds on the resampled timeline.
    if len(times) <= span:
        return []
    events = []
    displacement = position[span:] - position[:-span]
    distance = np.linalg.norm(displacement, axis=1)
    steady_grip = np.lib.stride_tricks.sliding_window_view(held, span + 1).all(axis=1)
    aperture_change = np.ptp(np.lib.stride_tricks.sliding_window_view(width, span + 1), axis=1)
    smoothed = (force[:-2] + force[1:-1] + force[2:]) / 3
    for offset in np.flatnonzero(steady_grip & (aperture_change <= 0.004) & (distance >= 0.008)):
        end = offset + span
        axis = displacement[offset] / distance[offset]
        # Compare force along one fixed axis. The first possible peak is three samples earlier.
        opposing = -(smoothed[offset:end - 1] @ axis)
        peak = int(np.argmax(opposing[:-3]))
        peak_index = offset + peak + 2
        peak_force = float(opposing[peak])
        force_drop = peak_force - float(opposing[-1])
        if peak_force < 1.2 or force_drop < max(0.8, 0.35 * peak_force):
            continue
        movement_after_peak = position[end] - position[peak_index]
        advance = float(movement_after_peak @ axis)
        if advance < max(0.005, 0.7 * np.linalg.norm(movement_after_peak)):
            continue
        pair = {"episode_id": int(end), "available_at": float(times[end])}
        events.append({**_event("PullAgainstResistance", times[peak_index]), **pair,
                       "opposing_force_n": peak_force})
        events.append({**_event("ContinuedPullAfterForceDrop", times[end]), **pair,
                       "force_drop_n": force_drop, "advance_m": advance})
    return events


def _event(phase, time, delta_z=None):
    event = {"phase": phase, "start": float(time), "end": float(time),
             "confidence": 1.0, "source": "robot_telemetry"}
    if delta_z is not None:
        event["vertical_displacement_m"] = float(delta_z)
    return event
