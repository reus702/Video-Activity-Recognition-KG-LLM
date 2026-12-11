import json
from pathlib import Path

import av
import numpy as np
import torch

from src.common.artifacts import file_digest
from src.common.clip_reasoner import build_payload, review_clip
from src.common.feature_extraction import VIDEO_WEIGHTS
from src.common.phase_rules import phase_support, rerank_phases
from src.common.prototype_classifier import PrototypeClassifier
from src.common.uploaded_media import audio_track, encode_intervals, video_times, wav_interval
from src.datasets.atlas_dione.demo import atlas_timeline, load_atlas_profile
from src.datasets.baxter.audio import FEATURE_NAMES, audio_features
from src.datasets.baxter.knowledge import graph_rules
from src.datasets.baxter.telemetry import uploaded_telemetry_evidence
from src.datasets.baxter.visual_cues import clip_observations, cue_scores
from src.datasets.reassemble.knowledge import PHASES
from src.datasets.reassemble.phase_evaluation import load_phase_rules, local_phase_evidence
from src.datasets.reassemble.phase_training import load_phase_inference, phase_logits
from src.datasets.reassemble.wrist_rgb import frozen_wrist_encoder, wrist_device


ROOT = Path(__file__).resolve().parents[1]
WINDOW_SECONDS = 3.0
STRIDE_SECONDS = 1.5
MIN_MARGIN = 0.015


def _read(path):
    return json.loads(path.read_bytes())


def _classifier(vectors):
    classifier = PrototypeClassifier()
    classifier.fit(list(vectors.values()), list(vectors))
    return classifier


def load_profile(dataset, root=ROOT):
    """Load dataset-specific prototypes and graph evidence adapters."""
    root = Path(root) / "outputs"
    if dataset == "Atlas Dione":
        return load_atlas_profile(root)
    if dataset == "Baxter":
        rgb_path = root / "baxter_rgb_pilot_20261206_141314/result.json"
        rgb = _read(rgb_path)
        audio = _read(root / "baxter_audio_kg_20261206_183913/result.json")
        if (audio["rgb_report_sha256"] != file_digest(rgb_path)
                or audio["audio_features"] != list(FEATURE_NAMES) or rgb["weights"] != str(VIDEO_WEIGHTS)):
            raise ValueError("I file RGB e audio Baxter non corrispondono.")
        profile = {"classifier": _classifier(rgb["seeds"]["0"]["prototypes"]),
                   "rules": graph_rules(audio["phase_rules"]), "audio": audio}
        cue_dir = root / "baxter_visual_cues_20261208"
        if (cue_dir / "result.json").is_file():
            head = _read(cue_dir / "head.json")
            validation = _read(cue_dir / "result.json")
            provenance = head["provenance"]
            if (provenance != validation["provenance"] or provenance["rgb_report_sha256"] != file_digest(rgb_path)
                    or provenance["encoder_weights"] != str(VIDEO_WEIGHTS)
                    or provenance["frames_per_clip"] != 16 or validation["phase_rules"] != audio["phase_rules"]
                    or head["threshold"] != validation["cue_threshold"]):
                raise ValueError("La testa Baxter non corrisponde al report di validazione.")
            weights = validation["results"]["validation"]["stages"]
            profile.update(cue_head=head, visual_weights=weights["rgb_kg_visual"]["weights"],
                           sensor_weights=weights["rgb_kg_sensor_ordered"]["weights"])
        return profile
    if dataset != "REASSEMBLE":
        raise ValueError(f"Dataset sconosciuto: {dataset}")
    report_path = root / "reassemble_whole_clip_20261208/result.json"
    report = _read(report_path)
    prototype = _read(root / "video_demo/reassemble_prototypes.json")
    plan_path = root / "visual_reassemble_hand/plan.json"
    rules_path = root / "phase_pilot_20261129/phase_rules.json"
    phase_run = root / "phase_pilot_20261129/phase_model_win"
    action_run = root / "experiments/reassemble_hand_finetune"
    if (prototype["report_sha256"] != file_digest(report_path)
            or prototype["weights"] != str(VIDEO_WEIGHTS)
            or report["plan_sha256"] != file_digest(plan_path) or report["rules_sha256"] != file_digest(rules_path)
            or report["phase_checkpoint_sha256"] != file_digest(phase_run / "checkpoint.pt")
            or report["action_checkpoint_sha256"] != file_digest(action_run / "checkpoint.pt")):
        raise ValueError("Gli artefatti REASSEMBLE non corrispondono al test sulle clip intere.")
    phase_model, head = load_phase_inference(plan_path, _read(plan_path), action_run, phase_run, wrist_device())
    return {"classifier": _classifier(prototype["prototypes"]), "rules": load_phase_rules(rules_path),
            "phase_model": phase_model, "phase_head": head, "confidence": report["confidence"],
            "bonus": report["selected_bonuses"]["ordered"], "history": report["history_seconds"]}


def sliding_intervals(start, end):
    if end - start <= WINDOW_SECONDS:
        return [(start, end)]
    last_start = end - WINDOW_SECONDS
    starts = start + STRIDE_SECONDS * np.arange(int((last_start - start) // STRIDE_SECONDS) + 1)
    if last_start - starts[-1] > 1e-6:
        starts = np.append(starts, last_start)
    return [(float(t), min(end, float(t) + WINDOW_SECONDS)) for t in starts]


def merge_predictions(window_predictions, duration):
    """Assign the interval between neighboring window centers, merging adjacent equal labels."""
    centers = [(start + end) / 2 for start, end, _ in window_predictions]
    cuts = [0.0, *((a + b) / 2 for a, b in zip(centers, centers[1:])), duration]
    merged = []
    for index, (_, _, candidates) in enumerate(window_predictions):
        margin = candidates[0]["score"] - candidates[1]["score"]
        label = candidates[0]["action"] if margin >= MIN_MARGIN else "INCERTA"
        if merged and merged[-1]["label"] == label:
            merged[-1]["end"] = cuts[index + 1]
        else:
            merged.append({"start": cuts[index], "end": cuts[index + 1], "label": label})
    return merged


def _ranking(profile, tensor):
    if "atlas_classifier" in profile:
        return profile["atlas_classifier"].rank(tensor)
    classifier = profile["classifier"]
    return classifier.predict(tensor.numpy(), len(classifier.prototypes))


@torch.inference_mode()
def _phase_events(profile, path, times, intervals, device):
    events = {interval: [] for interval in intervals}
    requests = {interval: sliding_intervals(*interval) for interval in intervals}
    jobs = set(window for windows in requests.values() for window in windows)
    # A short interval is attempted once as a whole; encode_intervals checks the frame count.
    decoded = encode_intervals(path, times, jobs, profile["phase_model"], device)
    by_window = {}
    for (start, end, frame_times), feature in decoded:
        scores = phase_logits(profile["phase_head"], feature.unsqueeze(0)).sigmoid()[0].tolist()
        cells = [{phase: score for phase, score in zip(PHASES, cell, strict=True)
                  if score >= profile["confidence"]} for cell in scores]
        observations = local_phase_evidence({"clip_id": "upload", "original_frame_times": frame_times}, cells)
        by_window[start, end] = [{**event, "source": "rgb"} for event in observations]
    for interval, windows in requests.items():
        events[interval] = [event for window in windows for event in by_window.get(window, ())]
    return events


def _audio_events(profile, track, start, end):
    clip = wav_interval(track, start, end)
    if clip is None:
        return []
    wav, origin = clip
    observed = audio_features(wav)
    model = profile["audio"]["audio_model"]
    standardized = (np.array(observed["features"]) - model["center"]) / np.array(model["scale"])
    score = float(np.r_[1.0, standardized] @ model["weights"])
    if score < profile["audio"]["audio_threshold"]:
        return []
    t = origin + observed["onset_seconds"]
    return [{"phase": "DropAcousticCue", "confidence": 1.0, "source": "audio",
             "start": t, "end": t, "detector_score": score}]


def _baxter_matches(profile, feature, track, start, end, measured, *, use_visual_cues):
    rules = profile["rules"]
    if measured is None:
        audio_matches, _ = phase_support(_audio_events(profile, track, start, end), (), rules, 1.0)
        if use_visual_cues:
            head = profile["cue_head"]
            events = clip_observations(cue_scores(feature.numpy(), head), head["threshold"], start, end)
            return phase_support(events, (), rules, 1.0), profile["visual_weights"], audio_matches
        return ({}, {}), (0.0, 0.0), audio_matches
    singles, ordered = phase_support(measured, (), rules, 15.0)
    for matches in (singles, ordered):
        for match in matches.values():
            match["observations"] = [{**event, "start": start, "end": end}
                                     for event in match["observations"]]
    return (singles, ordered), profile["sensor_weights"], {}


def analyze_video(path, dataset, profile, encoder, *, auto_segment=False, use_reasoner=True, progress=None,
                  baxter_cues=True, baxter_telemetry=None):
    """Classify a single uploaded clip or estimate a timeline from RGB sliding windows."""
    times, duration, origin = video_times(path)
    device = encoder.device
    if baxter_telemetry is not None and (dataset != "Baxter" or auto_segment or "sensor_weights" not in profile):
        raise ValueError("La telemetria Baxter è disponibile per una singola clip con il profilo addestrato.")
    measured = uploaded_telemetry_evidence(*baxter_telemetry, duration) if baxter_telemetry is not None else None
    use_visual_cues = dataset == "Baxter" and baxter_cues and measured is None and "cue_head" in profile
    if auto_segment:
        if progress:
            progress("Ricerca delle azioni nel video")
        windows = encode_intervals(path, times, sliding_intervals(0.0, duration), encoder.model, device)
        intervals = merge_predictions([(start, end, _ranking(profile, vector))
                                       for (start, end, _), vector in windows], duration)
        labels = {item["label"] for item in intervals} - {"INCERTA"}
        # A short clip needs evidence for two distinct actions before it is split.
        if not labels or (duration <= 2 * WINDOW_SECONDS + STRIDE_SECONDS and len(labels) == 1):
            intervals = [{"start": 0.0, "end": duration, "label": None}]
    else:
        intervals = [{"start": 0.0, "end": duration, "label": None}]
    spans = [(item["start"], item["end"]) for item in intervals if item["label"] != "INCERTA"]
    if progress:
        progress("Classificazione RGB e recupero delle evidenze")
    sampled = {(start, end): (timestamps, vector) for (start, end, timestamps), vector in
               encode_intervals(path, times, spans, encoder.model, device)}
    if dataset == "Atlas Dione":
        timeline, used_motion = atlas_timeline(path, times, intervals, sampled, profile, device, automatic=auto_segment)
        sources = ["video_rgb", "tool_motion"] if used_motion else ["video_rgb"]
        return {"dataset": dataset, "duration": duration, "inference_sources": sources,
                "automatic_segmentation": auto_segment, "timeline": timeline, "notes": []}
    vectors = {interval: vector for interval, (_, vector) in sampled.items()}
    events = _phase_events(profile, path, times, vectors.keys(), device) if "phase_model" in profile else {}
    notes = []
    track = None
    if measured is not None:
        notes.append("Gli indizi dei sensori si riferiscono alla clip intera. I loro orari non sono sincronizzati con il video.")
    elif "audio" in profile:
        try:
            track = audio_track(path, origin)
        except (av.error.FFmpegError, OSError, ValueError):
            notes.append("La traccia audio non è decodificabile.")
        if track is None and not notes:
            notes.append("Il file non contiene una traccia audio utilizzabile.")
    timeline = []
    for interval in intervals:
        start, end = interval["start"], interval["end"]
        if (start, end) not in vectors:
            timeline.append({"start": start, "end": end, "action": "INCERTA", "evidence": [],
                             "reasoner": {"status": "not_reviewed"}})
            continue
        vector = vectors[start, end]
        visual = _ranking(profile, vector)
        rules = profile["rules"]
        extra_evidence = ()
        if dataset == "Baxter":
            (single, ordered), (single_bonus, ordered_bonus), audio_matches = _baxter_matches(
                profile, vector, track, start, end, measured, use_visual_cues=use_visual_cues)
            ranked = rerank_phases(visual, single, ordered, single_bonus, True, ordered_bonus=ordered_bonus)
            extra_evidence = (audio_matches,)
        else:
            single, ordered = phase_support(events.get((start, end), ()), (), rules, profile["history"])
            ranked = rerank_phases(visual, single, ordered, profile["bonus"], True)
        payload = build_payload(visual, ranked, (single, ordered, *extra_evidence), rules, nonvoting_sources=("audio",))
        if progress and use_reasoner:
            progress(f"Qwen analizza l'intervallo {start:.1f}–{end:.1f} s")
        decision = review_clip(payload) if use_reasoner else {
            "action": payload["kg_top"], "status": "not_reviewed", "evidence_ids": [], "explanation": ""}
        evidence = [item for item in payload["evidence"] if item["supports"] == decision["action"]]
        if decision["evidence_ids"]:
            evidence = [item for item in evidence if item["id"] in decision["evidence_ids"]]
        timeline.append({"start": start, "end": end, "action": decision["action"], "evidence": evidence,
                         "rgb_top": payload["rgb_top"], "kg_top": payload["kg_top"],
                         "candidates": payload["candidates"], "reasoner": decision})
    sources = ["video_rgb"]
    if measured is not None:
        sources.append("robot_telemetry")
    if track is not None:
        sources.append("audio")
    return {"dataset": dataset, "duration": duration, "inference_sources": sources,
            "baxter_kg_evidence": ("robot_telemetry" if measured is not None else "rgb_predicted_cue"
                                   if use_visual_cues else None),
            "automatic_segmentation": auto_segment, "timeline": timeline, "notes": notes}
