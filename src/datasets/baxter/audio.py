import io
import wave

import numpy as np

from src.datasets.baxter.archive import open_baxter_tar


FRAME_SECONDS = 0.02
FEATURE_NAMES = ("peak_level", "peak_above_background", "peak_above_loud_frames",
                 "peak_onset", "peak_decay", "peak_low_band", "peak_mid_band",
                 "peak_high_band", "background_level")


def audio_features(wav_bytes):
    """Describe the strongest acoustic onset in one Baxter PCM recording."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as source:
        rate = source.getframerate()
        channels = source.getnchannels()
        if source.getsampwidth() != 2 or rate < 16000:
            raise ValueError("Expected 16-bit PCM sampled at 16 kHz or more")
        samples = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")

    frame_size = round(rate * FRAME_SECONDS)
    sample_count = len(samples) // (frame_size * channels) * frame_size * channels
    frames = samples[:sample_count].reshape(-1, frame_size, channels).astype(np.float32) / 32768
    if len(frames) < 8:
        raise ValueError("Audio clip is too short to measure an onset")
    levels = 10 * np.log10(np.maximum(np.mean(frames ** 2, axis=(1, 2)), 1e-10))
    background = float(np.median(levels))
    prior = np.maximum.reduce((levels[2:-2], levels[1:-3], levels[:-4]))
    prominence = levels[3:-1] - np.maximum(prior, background)
    peak = int(np.argmax(prominence)) + 3
    power = np.mean(np.abs(np.fft.rfft(frames[peak] * np.hanning(frame_size)[:, None], axis=0)) ** 2, axis=1)
    frequencies = np.fft.rfftfreq(frame_size, 1 / rate)
    total_power = max(float(power[frequencies >= 100].sum()), 1e-10)
    bands = [10 * np.log10(max(float(power[(frequencies >= low) & (frequencies < high)].sum())
                               / total_power, 1e-8))
             for low, high in ((100, 800), (800, 3000), (3000, rate / 2 + 1))]
    return {"features": [float(x) for x in (
        levels[peak], levels[peak] - background, levels[peak] - np.percentile(levels, 90),
        prominence[peak - 3], levels[peak] - levels[peak + 1], *bands, background,
    )], "onset_seconds": peak * frame_size / rate}


def extract_audio_features(archive_path, clip_ids):
    """Read matched WAV streams directly from the source archive."""
    selected = set(clip_ids)
    if len(selected) != len(clip_ids) or not selected:
        raise ValueError("Provide nonempty, unique Baxter clip IDs")
    results = {}
    with open_baxter_tar(archive_path) as tar:
        for member in tar:
            clip_id, separator, suffix = member.name.rpartition("/audio/")
            if not separator or clip_id not in selected or suffix != "audio.wav" or not member.isfile():
                continue
            if clip_id in results:
                raise ValueError(f"Duplicate Baxter WAV: {clip_id}")
            with tar.extractfile(member) as wav:
                results[clip_id] = audio_features(wav.read())
            if len(results) % 35 == 0:
                print(f"Baxter WAV | {len(results)}/{len(selected)}", flush=True)
            if len(results) == len(selected):
                return results
    raise ValueError(f"Missing Baxter WAV for {len(selected) - len(results)} requested clips")
