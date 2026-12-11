"""Use the saved Atlas Dione visual classifier and graph on uploaded video."""

import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from src.common.artifacts import file_digest
from src.common.evaluation import class_score_candidates
from src.common.prototype_classifier import PrototypeClassifier
from src.datasets.atlas_dione.ablation import _intervene, previous_clips
from src.datasets.atlas_dione.action_head import CosineActionHead, _align_scores
from src.datasets.atlas_dione.annotations import ACTIONS
from src.datasets.atlas_dione.knowledge import load_rules
from src.datasets.atlas_dione.reasoner import export_timelines


class AtlasVisualClassifier:
    def __init__(self, state, embeddings, labels):
        classifier = PrototypeClassifier()
        classifier.fit(embeddings, labels)
        self.prototype_matrix = F.normalize(torch.tensor(
            np.asarray([classifier.prototypes[label] for label in ACTIONS]), dtype=torch.float32))
        self.head = CosineActionHead(self.prototype_matrix.shape[1], state["calibration"]["hidden_size"])
        self.head.load_state_dict(state["parameters"])
        self.head.eval()
        self.centre = state["centre"]
        self.fraction = state["score_fusion"]["head_fraction"]

    @torch.inference_mode()
    def rank(self, feature):
        vector = feature.to(dtype=torch.float32, device="cpu").reshape(1, -1)
        head = self.head(F.normalize(vector - self.centre)).numpy()
        if self.fraction is None:
            return class_score_candidates(head[0], ACTIONS)
        proto = (F.normalize(vector) @ self.prototype_matrix.T).numpy()
        fused = self.fraction * _align_scores(head, proto) + (1 - self.fraction) * proto
        return class_score_candidates(fused[0], ACTIONS)


def load_atlas_profile(outputs):
    baseline = outputs / "atlas_dione_rgb_baseline"
    run = outputs / "atlas_dione_supervised_fusion"
    rgb_report, clip_file, vectors_file = baseline / "result.json", baseline / "clips.json", baseline / "embeddings.npz"
    metadata = json.loads(rgb_report.read_bytes())
    report = json.loads((run / "result.json").read_bytes())
    checkpoint = run / "head.pt"
    rules = load_rules(outputs / "atlas_dione_kg/knowrob_rules.json")
    if (file_digest(checkpoint) != report["head_checkpoint_sha256"]
            or file_digest(rgb_report) != report["rgb_report_sha256"]
            or file_digest(clip_file) != metadata["clips_sha256"]
            or file_digest(vectors_file) != report["embedding_sha256"]
            or rules["ontology_sha256"] != report["ontology_sha256"]):
        raise ValueError("Gli artefatti Atlas Dione non corrispondono al modello verificato.")
    clips = json.loads(clip_file.read_bytes())
    support_ids = set(report["train_clip_ids"])
    indices = [index for index, row in enumerate(clips) if row["clip_id"] in support_ids]
    with np.load(vectors_file) as artifact:
        if artifact["clip_ids"].tolist() != [row["clip_id"] for row in clips] or len(indices) != len(support_ids):
            raise ValueError("Gli esempi di riferimento Atlas Dione non corrispondono.")
        support = artifact["embeddings"][indices]
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if tuple(state["classes"]) != ACTIONS or state["score_fusion"] != report["selected_fusion"]:
        raise ValueError("La testa Atlas Dione non corrisponde alla valutazione.")
    detector_run = outputs / "atlas_dione_tool_pilot_verified"
    return {
        "atlas_classifier": AtlasVisualClassifier(state, support, [clips[i]["ground_truth"] for i in indices]),
        "rules": rules, "fusion": state["score_fusion"],
        "detector_run": detector_run,
    }


def _detector(profile):
    if "motion_detector" not in profile:
        run = profile["detector_run"]
        weights = run / "train/weights/best.pt"
        if file_digest(weights) != json.loads((run / "result.json").read_bytes())["checkpoint_sha256"]:
            raise ValueError("Il rilevatore delle pinze Atlas Dione non corrisponde alla valutazione.")
        os.environ.setdefault("YOLO_CONFIG_DIR", str(run / "ultralytics"))
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        os.environ.setdefault("YOLO_OFFLINE", "true")
        from ultralytics import YOLO

        model = YOLO(str(weights))
        if model.names != {0: "LeftTool", 1: "RightTool"}:
            raise ValueError("Il rilevatore Atlas Dione deve distinguere le due pinze.")
        profile["motion_detector"] = model
    return profile["motion_detector"]


def atlas_timeline(path, times, intervals, vectors, profile, device, *, automatic):
    records, ranked, samples = [], [], {}
    for index, item in enumerate(intervals):
        start, end = item["start"], item["end"]
        key = (start, end)
        row = {"clip_id": f"upload:{index}", "recording_id": "upload", "segment_id": index,
               "start_seconds": start, "end_seconds": end,
               "status": "unmarked" if key in vectors else "unknown"}
        records.append(row)
        if key in vectors:
            sampled, vector = vectors[key]
            row = {**row, "candidates": profile["atlas_classifier"].rank(vector)}
            ranked.append(row)
            if [x["action"] for x in row["candidates"][:2]] == ["1 arm placing", "2 arms placing"]:
                samples[row["clip_id"]] = sampled
    sources = {"upload": records}
    motion = {}
    if samples:
        from src.datasets.atlas_dione.motion import measure_uploaded_tools

        motion = measure_uploaded_tools(path, times, samples, _detector(profile), device)
    graph = profile["rules"]
    bonus = profile["fusion"]["kg_bonus"]
    weighted = {**graph, "transitions": [{**rule, "bonus": bonus} for rule in graph["transitions"]],
                "motion_rules": [{**rule, "bonus": bonus} for rule in graph["motion_rules"]]}
    full = {row["clip_id"]: row["candidates"] for row in ranked}
    graph_rank, trace = _intervene(ranked, "all_support", full, previous_clips(records), automatic,
                                  rules=weighted, motion=motion)
    exported = export_timelines(ranked, graph_rank, graph_rank, trace, {"interventions": []}, sources,
                                graph, motion, profile["fusion"])
    timeline = {row["clip_id"]: row for row in exported["recordings"].get("upload", [])}
    return [timeline.get(row["clip_id"], {"start": row["start_seconds"], "end": row["end_seconds"],
                                        "action": "INCERTA", "evidence": []}) for row in records], bool(motion)
