import argparse
import json
from collections import Counter
from pathlib import Path

from src.common.artifacts import file_digest, write_json
from src.common.clip_reasoner import build_payload, review_clip
from src.common.evaluation import classification_metrics
from src.common.ollama import MODEL
from src.common.phase_rules import phase_support
from src.datasets.baxter.knowledge import graph_rules


def replay(rgb_file, kg_file, output, *, partition="validation", limit=12, dry_run=False, model=MODEL):
    """Run Qwen against the verified seed-zero Baxter KG ranking without disclosing labels."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if limit < 1:
        raise ValueError("Choose a positive review limit")
    rgb = json.loads(Path(rgb_file).read_bytes())
    kg = json.loads(Path(kg_file).read_bytes())
    if kg["rgb_report_sha256"] != file_digest(rgb_file):
        raise ValueError("Baxter RGB and KG files belong to different runs")
    rules = graph_rules(kg["phase_rules"])
    stages = kg["results"][partition]["stages"]
    rows = stages["rgb_kg_single"]["detailed_seed_predictions"]
    visual = {row["clip_id"]: row for row in rgb["seeds"]["0"][partition]["predictions"]}
    if (len(rows) != len(visual) or {row["clip_id"] for row in rows} != visual.keys()
            or any(row["ground_truth"] != visual[row["clip_id"]]["ground_truth"] for row in rows)):
        raise ValueError("Baxter RGB and KG queries differ")
    comparisons = []
    for row in rows:
        cid = row["clip_id"]
        event_rows = kg["telemetry_evidence"][cid]
        start = min((event["start"] for event in event_rows), default=0.0)
        observations = [{**event, "start": event["start"] - start, "end": event["end"] - start}
                        for event in event_rows]
        matches = phase_support(observations, (), rules, 15.0)
        payload = build_payload(visual[cid]["candidates"], row["candidates"], matches, rules)
        gap = payload["candidates"][0]["kg_score"] - payload["candidates"][1]["kg_score"]
        comparisons.append((payload["rgb_top"] == payload["kg_top"], gap, cid, payload))
    eligible = [row for row in comparisons if not row[0] or row[1] <= 0.02]
    chosen = sorted(eligible, key=lambda row: row[:3])[:limit]
    outcomes = {}
    print(f"Baxter Qwen | {partition} | {len(chosen)} of {len(eligible)} eligible clips", flush=True)
    for index, (_, _, cid, payload) in enumerate(chosen, start=1):
        outcomes[cid] = {"input": payload}
        if not dry_run:
            outcomes[cid].update(review_clip(payload, model))
            print(f"Baxter Qwen | {index}/{len(chosen)} | {outcomes[cid]['status']}", flush=True)
    baseline = classification_metrics(rows, rgb["class_order"])
    final = []
    corrected = regressed = 0
    for row in rows:
        before = row["candidates"][0]["action"]
        after = outcomes.get(row["clip_id"], {}).get("action", before)
        truth = row["ground_truth"]
        corrected += before != truth and after == truth
        regressed += before == truth and after != truth
        final.append({**row, "candidates": sorted(row["candidates"], key=lambda item: item["action"] != after)})
    result = {"partition": partition, "seed": 0, "source": "rgb_and_robot_telemetry",
              "observation_clock": "seconds_since_first_telemetry_evidence_in_clip", "model": model,
              "dry_run": dry_run, "eligible": len(eligible), "reviewed": len(chosen),
              "kg_report_sha256": file_digest(kg_file), "baseline": baseline,
              "metrics": classification_metrics(final, rgb["class_order"]),
              "corrected": corrected, "regressed": regressed,
              "statuses": dict(Counter(row["status"] for row in outcomes.values() if "status" in row)),
              "decisions": outcomes}
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result)
    print(f"Accuracy {result['metrics']['accuracy']:.2%} | Macro-F1 {result['metrics']['macro_f1']:.2%} "
          f"| {corrected} corrected, {regressed} regressed", flush=True)
    print(f"Saved: {output}", flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Review saved Baxter RGB and KnowRob predictions with Qwen")
    parser.add_argument("--rgb-report", type=Path, required=True)
    parser.add_argument("--kg-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--partition", choices=("validation", "test"), default="validation")
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args(argv)
    replay(args.rgb_report, args.kg_report, args.output, partition=args.partition, limit=args.limit,
           dry_run=args.dry_run, model=args.model)


if __name__ == "__main__":
    main()
