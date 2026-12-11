"""Prepare Atlas Dione timelines and cited evidence for the shared Qwen interface."""

from collections import defaultdict

from src.datasets.atlas_dione.ablation import paired_motion_counts
from src.datasets.atlas_dione.rule_replay import PULL_ACTIONS


INFERENCE_SOURCES = ["Predizioni RGB", "Regole KnowRob", "Movimento delle pinze", "Protocollo Pull Off"]


def _observation(name, row, source):
    return {"phase": name, "source": source, "start_s": row["start_seconds"], "end_s": row["end_seconds"]}


def export_timelines(rgb, kg_rank, final_rank, graph_trace, protocol, recordings, graph, motion, selected):
    """Use only model predictions and matched rules in the input for Qwen."""
    graph_rows = {row["clip_id"]: row for row in kg_rank}
    rgb_rows = {row["clip_id"]: row for row in rgb}
    graph_events = {row["clip_id"]: row for row in graph_trace}
    protocol_events = {row["clip_id"]: row for row in protocol["interventions"]}
    rules = {rule["id"]: rule for rule in [*graph["transitions"], *graph["motion_rules"]]}
    timelines = defaultdict(list)
    for row in final_rank:
        cid = row["clip_id"]
        event = graph_events.get(cid, {})
        evidence = []
        graph_row = graph_rows[cid]
        for rule_id in event.get("rule_ids", ()):
            rule = rules[rule_id]
            if "previous" in rule:
                previous = rgb_rows[event["previous_clip_id"]]
                phases = [event["previous_rgb_action"], rule["action"]]
                observations = [_observation(phases[0], previous, "Predizione RGB precedente")]
                detail = {"gap_seconds": event["gap_seconds"]}
            else:
                both, paired = paired_motion_counts(motion[cid], rule["speed_threshold"])
                phases = ["Movimento di entrambe le pinze"]
                observations = [_observation(phases[0], row, "YOLO e compensazione della telecamera")]
                detail = {"both_active_steps": both, "paired_steps": paired, "speed_px_per_second": rule["speed_threshold"]}
            evidence.append({"id": rule_id, "supports": rule["action"], "phases": phases,
                             "bonus": selected["kg_bonus"], "observations": observations, **detail})
        if cid in protocol_events:
            sequence = recordings[row["recording_id"]]
            position = next(i for i, clip in enumerate(sequence, 1) if clip["clip_id"] == cid)
            supporting = sum(rgb_rows[clip["clip_id"]]["candidates"][0]["action"] in PULL_ACTIONS for clip in sequence)
            phase = f"Posizione {position} su {len(sequence)} nell'esercizio di passaggio del filo"
            evidence.append({"id": "pull_protocol", "supports": protocol_events[cid]["to"],
                             "phases": [phase], "bonus": selected["pull_protocol_bonus"],
                             "observations": [_observation(phase, row, "Protocollo offline")],
                             "rgb_predictions_in_family": supporting})
        rgb_scores = {candidate["action"]: candidate["score"] for candidate in rgb_rows[cid]["candidates"]}
        kg_scores = {candidate["action"]: candidate["score"] for candidate in graph_row["candidates"]}
        timelines[row["recording_id"]].append({
            "clip_id": cid, "start": row["start_seconds"], "end": row["end_seconds"],
            "action": row["candidates"][0]["action"], "rgb_top": rgb_rows[cid]["candidates"][0]["action"],
            "kg_top": graph_row["candidates"][0]["action"],
            "candidates": [{"action": candidate["action"], "score": candidate["score"], "rgb_score": rgb_scores[candidate["action"]],
                            "kg_score": kg_scores[candidate["action"]]} for candidate in row["candidates"][:2]],
            "evidence": evidence,
        })
    for timeline in timelines.values():
        timeline.sort(key=lambda row: (row["start"], row["end"]))
    return {"dataset": "Atlas Dione", "automatic_segmentation": False, "inference_sources": INFERENCE_SOURCES,
            "recordings": dict(timelines)}
