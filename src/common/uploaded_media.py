import io
import wave
from collections import Counter

import av
import numpy as np
import torch

from src.common.feature_extraction import VIDEO_WEIGHTS, preprocess_frames


def _open(media):
    return av.open(io.BytesIO(media) if isinstance(media, bytes) else str(media))


def video_times(path):
    with _open(path) as container:
        if not container.streams.video:
            raise ValueError("Il file non contiene una traccia video.")
        times = np.array([frame.time if frame.time is not None else np.nan
                          for frame in container.decode(video=0)])
    if len(times) < 16 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Servono almeno 16 fotogrammi con timestamp video crescenti.")
    duration = times[-1] - times[0] + np.median(np.diff(times))
    return times - times[0], float(duration), float(times[0])


@torch.inference_mode()
def encode_intervals(path, timestamps, intervals, model, device, batch_size=4):
    """Encode intervals with one sequential decode and a bounded sampled-frame buffer."""
    jobs = []
    for start, end in intervals:
        left, right = np.searchsorted(timestamps, [start, end])
        if right - left < 16:
            continue
        indices = np.rint(np.linspace(left, right - 1, 16)).astype(int).tolist()
        jobs.append((start, end, indices))
    jobs.sort(key=lambda job: job[2][-1])
    remaining = Counter(index for _, _, indices in jobs for index in indices)
    if not jobs:
        return []
    frames, batch, results = {}, [], []
    transform = VIDEO_WEIGHTS.transforms()

    def flush():
        features = model(torch.stack([tensor for _, tensor in batch]).to(device)).cpu()
        results.extend((row, feature) for (row, _), feature in zip(batch, features, strict=True))
        batch.clear()

    cursor = 0
    with _open(path) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index in remaining:
                frames[index] = frame.to_ndarray(format="bgr24")
            while cursor < len(jobs) and jobs[cursor][2][-1] == index:
                start, end, indices = jobs[cursor]
                tensor = preprocess_frames([frames[i] for i in indices], transform)
                batch.append(((start, end, timestamps[indices].tolist()), tensor))
                for i in indices:
                    remaining[i] -= 1
                    if not remaining[i]:
                        del frames[i]
                cursor += 1
                if len(batch) == batch_size:
                    flush()
            if cursor == len(jobs):
                break
    if cursor != len(jobs):
        raise ValueError("Mancano fotogrammi durante la decodifica del video.")
    if batch:
        flush()
    return results


def audio_track(path, video_origin):
    """Decode the first embedded audio track as 44.1 kHz PCM with video-relative time."""
    rate = 44100
    with _open(path) as container:
        if not container.streams.audio:
            return None
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="s16", layout="stereo", rate=rate)
        chunks = []
        first = stream.start_time * float(stream.time_base) if stream.start_time is not None else video_origin
        for frame in container.decode(audio=0):
            for pcm in resampler.resample(frame):
                if not chunks and pcm.time is not None:
                    first = pcm.time
                chunks.append(pcm.to_ndarray().reshape(-1, 2))
        chunks.extend(pcm.to_ndarray().reshape(-1, 2) for pcm in resampler.resample(None))
    return (np.concatenate(chunks), rate, float(first - video_origin)) if chunks else None


def wav_interval(track, start, end):
    if track is None:
        return None
    samples, rate, origin = track
    left = max(0, int(np.ceil((start - origin) * rate)))
    right = min(len(samples), int(np.floor((end - origin) * rate)))
    if right - left < rate // 5:
        return None
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setparams((2, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(samples[left:right].astype("<i2", copy=False).tobytes())
    return buffer.getvalue(), origin + left / rate
