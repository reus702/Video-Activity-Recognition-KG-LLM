"""Review Atlas Dione disagreements against a separately trained local head."""

import json
from collections import Counter

import numpy as np

from src.common.artifacts import file_digest, write_json
from src.common.clip_reasoner import PROMPT, review_clip
from src.common.evaluation import classification_metrics
from src.common.ollama import MODEL
from src.datasets.atlas_dione.annotations import ACTIONS


LOCAL_RULE = "local_crop_head"
LOCAL_CLASSES = ("UVA Pick Up", "UVA Pull Through")
MIN_LOCAL_MARGIN = .25
ATLAS_PROMPT = (
    PROMPT + " Nel campo kg_top trovi la scelta finale della pipeline. Il punteggio RGB valuta l'intera clip. "
    "Una sequenza KnowRob usa una predizione precedente, che puo' essere errata. "
    "La testa sui ritagli delle pinze valuta la clip corrente e fornisce un indizio specifico su presa e trazione. "
    "Il suo margine appartiene a una scala diversa. Per cambiare cita un'evidenza con can_revise=true "
    "che supporta l'alternativa. Per keep o uncertain, action deve essere kg_top. Per change, action deve essere "
    "l'altra candidata. Non dedurre l'apertura della pinza, il contatto o lo scorrimento del filo dai punteggi. "
    "Scrivi la spiegazione in una frase di massimo 30 parole."
)


def _read_tip_scores(path, rgb_report, clips, manifest):
    features_file, head_file, tip_report = path / "crop_features.npz", path / "head.npz", path / "result.json"
    tip = json.loads(tip_report.read_bytes())
    split = manifest["split_by_subject"]
    if (tip["rgb_report_sha256"] != file_digest(rgb_report) or tip["split_by_subject"] != split
            or tip["head_classes"] != list(LOCAL_CLASSES) or tip["crop_feature_sha256"] != file_digest(features_file)
            or any(clips[cid]["subject_id"] not in split["support"] for cid in tip["train_clip_ids"])):
        raise ValueError("Expected the matching binary tip head trained only on support operators")
    with np.load(head_file) as state:
        if state["classes"].tolist() != list(LOCAL_CLASSES) or state["max_bonus"].item() != tip["selected_max_bonus"]:
            raise ValueError("Tip head classes or calibration differ from the report")
        center, weights = state["center"], state["coefficients"]
    with np.load(features_file) as features:
        return {clip_id: (embedding.ravel() - center) @ weights
                for clip_id, embedding in zip(features["clip_ids"].tolist(), features["embeddings"], strict=True)
                if embedding.any()}


def _payload(row, logits):
    """Whitelisted input with neither labels nor recording identifiers."""
    candidate_actions = {item["action"] for item in row["candidates"]}
    graph_evidence = []
    details = ("gap_seconds", "both_active_steps", "paired_steps", "speed_px_per_second", "rgb_predictions_in_family")
    for item in row["evidence"]:
        observations = [{key: event[key] for key in ("phase", "source", "start_s", "end_s")}
                        for event in item["observations"]]
        graph_evidence.append({"id": item["id"], "supports": item["supports"], "phases": item["phases"],
                               "bonus": item["bonus"], "observations": observations, "can_revise": False,
                               "shared_with": [], **{key: item[key] for key in details if key in item}})
    evidence = list(graph_evidence)
    protected = any(item["id"] == "pull_protocol" for item in graph_evidence)
    if logits is not None and candidate_actions == set(LOCAL_CLASSES) and np.isfinite(logits).all():
        margin = abs(float(logits[1] - logits[0]))
        choice = LOCAL_CLASSES[int(np.argmax(logits))]
        evidence.append({
            "id": LOCAL_RULE, "supports": choice, "phases": ["Classificazione RGB sui ritagli delle pinze"],
            "can_revise": not protected and margin >= MIN_LOCAL_MARGIN and choice != row["action"],
            "shared_with": [], "score_margin": round(margin, 5),
            "observations": [{"phase": "Predizione locale sui ritagli", "source": "Testa RGB per presa e trazione",
                              "start_s": row["start"], "end_s": row["end"]}],
        })
    payload = {
        "start_s": row["start"], "end_s": row["end"], "rgb_top": row["rgb_top"], "kg_top": row["action"],
        "knowrob_top": row["kg_top"], "candidates": [
            {"action": item["action"], "rgb_score": round(item["rgb_score"], 6),
             "kg_score": round(item["kg_score"], 6), "final_score": round(item["score"], 6)}
            for item in row["candidates"]
        ], "evidence": evidence,
    }
    return payload, protected


def reviewed_timeline(exported, outcomes):
    """Keep the original pipeline choice and the actual evidence reviewed by Qwen."""
    recordings = {}
    for recording, timeline in exported["recordings"].items():
        revised = []
        for row in timeline:
            review = outcomes.get(row["clip_id"], {})
            action = review.get("action", row["action"])
            evidence = review.get("input", {}).get("evidence", row["evidence"])
            revised.append({**row, "action": action, "pipeline_action": row["action"], "evidence": evidence,
                            "candidates": sorted(row["candidates"], key=lambda item: item["action"] != action),
                            "review": {key: value for key, value in review.items() if key != "input"}})
        recordings[recording] = revised
    return {**exported, "recordings": recordings,
            "inference_sources": [*exported["inference_sources"], "Revisione Qwen con testa sui ritagli delle pinze"]}


def evaluate_review(replay, baseline, tip_run, output, *, model=MODEL, dry_run=False):
    if output.exists():
        raise FileExistsError(output)
    rgb_report, clips_file = baseline / "result.json", baseline / "clips.json"
    report_file, timeline_file = replay / "result.json", replay / "reasoner_replay.json"
    manifest = json.loads(rgb_report.read_bytes())
    report = json.loads(report_file.read_bytes())
    exported = json.loads(timeline_file.read_bytes())
    partition = exported["partition"]
    if (partition not in ("validation", "test") or exported["clip_manifest_sha256"] != manifest["clips_sha256"]
            or manifest["clips_sha256"] != file_digest(clips_file)
            or exported["action_report_sha256"] != report["action_report_sha256"]):
        raise ValueError("Expected a matching Atlas Dione replay and annotation manifest")
    clips = {row["clip_id"]: row for row in json.loads(clips_file.read_bytes())}
    split = manifest["split_by_subject"]
    local = _read_tip_scores(tip_run, rgb_report, clips, manifest)
    ready, rows, outcomes = [], {}, {}
    for recording, timeline in exported["recordings"].items():
        for row in timeline:
            cid = row["clip_id"]
            clip = clips[cid]
            if (cid in rows or clip["subject_id"] not in split[partition] or clip["recording_id"] != recording
                    or (row["start"], row["end"]) != (clip["start_seconds"], clip["end_seconds"])):
                raise ValueError(f"Unexpected clip in the {partition} replay")
            rows[cid] = row
            if row["rgb_top"] == row["action"]:
                continue
            payload, protected = _payload(row, local.get(cid))
            if protected:
                status = "protocol_protected"
            elif any(item["can_revise"] for item in payload["evidence"]):
                status = "eligible"
                ready.append(cid)
            else:
                status = "missing_alternative_evidence"
            outcomes[cid] = {"status": status, "action": row["action"], "input": payload}
    if rows.keys() != set(report["selection"]["kept_ids"]):
        raise ValueError("Review clips differ from the filtered evaluation split")

    def metrics(choices):
        scores = classification_metrics([{
            "ground_truth": clips[cid]["ground_truth"],
            "candidates": sorted(row["candidates"], key=lambda item: item["action"] != choices.get(cid, row["action"])),
        } for cid, row in rows.items()], ACTIONS)
        scores.pop("top_3_accuracy")
        return scores

    baseline_metrics = metrics({})
    expected = report[f"kept_{partition}_filtered_context"]["fusion_kg_protocol"]
    if baseline_metrics["confusion_matrix"] != expected["confusion_matrix"]:
        raise ValueError("Review baseline differs from the saved KnowRob and protocol evaluation")
    print(f"Atlas Dione Qwen | {partition} | {len(ready)} eligible of {len(outcomes)} disagreements | "
          f"{len(rows)} clips", flush=True)
    scores_only = {}
    for index, cid in enumerate(ready, start=1):
        payload = outcomes[cid]["input"]
        scores_only[cid] = next(e["supports"] for e in payload["evidence"] if e["can_revise"])
        if not dry_run:
            outcomes[cid].update(review_clip(payload, model, prompt=ATLAS_PROMPT, protect_ordered=False, max_tokens=512))
            print(f"Atlas Dione Qwen | {index}/{len(ready)} | {outcomes[cid]['status']}", flush=True)
    decisions = {cid: item["action"] for cid, item in outcomes.items()}
    corrected = sum(rows[cid]["action"] != clips[cid]["ground_truth"] == decided for cid, decided in decisions.items())
    regressed = sum(rows[cid]["action"] == clips[cid]["ground_truth"] != decided for cid, decided in decisions.items())
    result = {
        "partition": partition, "model": model, "dry_run": dry_run, "disagreements": len(outcomes),
        "eligible": len(ready), "reviewed": 0 if dry_run else len(ready), "min_local_score_margin": MIN_LOCAL_MARGIN,
        "replay_sha256": file_digest(timeline_file), "tip_head_sha256": file_digest(tip_run / "head.npz"),
        "baseline": baseline_metrics, "metrics": metrics(decisions), "always_follow_local_diagnostic": metrics(scores_only),
        "corrected": corrected, "regressed": regressed,
        "statuses": dict(Counter(item["status"] for item in outcomes.values())), "decisions": outcomes,
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "result.json", result)
    if not dry_run:
        write_json(output / "streamlit_timeline.json", reviewed_timeline(exported, outcomes))
    print(f"Accuracy {result['metrics']['accuracy']:.2%} | Macro-F1 {result['metrics']['macro_f1']:.2%} | "
          f"{corrected} corrected, {regressed} regressed", flush=True)
    return result
