from src.common.evaluation import classification_metrics


def phase_support(current, history, rules, history_seconds):
    """Match only positive evidence with an ordered, non-overlapping prefix."""
    singles, sequences = {}, {}
    available_prefixes = (*history, *current)
    for (phases, action), queries in rules.items():
        for last in current:
            if last["phase"] != phases[-1]:
                continue
            observations = [last]
            weight = last["confidence"]
            if len(phases) == 2:
                earlier = [event for event in available_prefixes if event["phase"] == phases[0]
                           and event.get("episode_id") == last.get("episode_id")
                           and 0 < last["start"] - event["end"] <= history_seconds]
                if not earlier:
                    continue
                first = max(earlier, key=lambda event: (event["confidence"], event["end"]))
                observations.insert(0, first)
                weight = min(weight, first["confidence"])
            choice = singles if len(phases) == 1 else sequences
            if action not in choice or weight > choice[action]["weight"]:
                choice[action] = {"weight": weight, "phases": list(phases), "queries": queries,
                                  "observations": observations}
    return singles, sequences


def phase_adjustment(single, sequence, single_bonus, ordered_bonus):
    """Use the stronger of single and ordered evidence for a candidate."""
    single_weight = 0.5 * single["weight"] if single else 0.0
    sequence_weight = sequence["weight"] if sequence else 0.0
    single_score = single_bonus * single_weight
    sequence_score = ordered_bonus * sequence_weight
    # Keep the more informative match in reports even when both bonuses are zero.
    evidence = sequence if (sequence_score, sequence_weight) > (single_score, single_weight) else single
    return max(single_score, sequence_score), evidence


def rerank_phases(candidates, singles, sequences, bonus, use_order, *, ordered_bonus=None):
    ranked = []
    for candidate in candidates:
        action = candidate["action"]
        single, sequence = singles.get(action), sequences.get(action) if use_order else None
        adjustment, evidence = phase_adjustment(single, sequence, bonus, bonus if ordered_bonus is None else ordered_bonus)
        ranked.append({**candidate, "score": candidate["score"] + adjustment,
                       "phase_bonus": adjustment, "phase_evidence": evidence})
    return sorted(ranked, key=lambda candidate: candidate["score"], reverse=True)


def action_comparison(visual_rows, supports, classes, bonus, use_order=False):
    predictions = []
    counts = {"corrected": 0, "regressed": 0, "changed": 0, "rule_coverage": 0,
              "errors_favoring_true_action": 0}
    for row in visual_rows:
        cid = row["clip_id"]
        before = row["candidates"]
        ranked = rerank_phases(before, *supports[cid], bonus, use_order)
        old, new, truth = before[0]["action"], ranked[0]["action"], row["ground_truth"]
        counts["changed"] += old != new
        counts["corrected"] += old != truth and new == truth
        counts["regressed"] += old == truth and new != truth
        counts["rule_coverage"] += any(candidate["phase_bonus"] for candidate in ranked)
        adjustments = {candidate["action"]: candidate["phase_bonus"] for candidate in ranked}
        counts["errors_favoring_true_action"] += old != truth and adjustments[truth] > adjustments[old]
        predictions.append({"recording_id": row["recording_id"], "clip_id": cid, "segment_id": row["segment_id"],
                            "ground_truth": truth, "candidates": ranked, "visual_top1": old})
    return {"metrics": classification_metrics(predictions, classes), **counts}, predictions


