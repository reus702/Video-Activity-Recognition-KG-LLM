import json
import math
import random
from collections import Counter
from datetime import timedelta
from pathlib import Path
from time import monotonic
from urllib.error import URLError
from urllib.request import Request, urlopen

from src.common.artifacts import write_json
from src.common.evaluation import classification_metrics
from src.common.artifacts import file_digest
from src.datasets.reassemble.knowledge import ACTIONS, PHASES


MODEL = "qwen3:4b-instruct-2507-q4_K_M"
OLLAMA = "http://127.0.0.1:11434"
OPTIONS = {"temperature": 0, "seed": 0, "num_ctx": 2048, "num_predict": 128}
PROMPT = (
    "You are a robotic activity reasoning assistant. Review the current KG prediction for one wrist video window. "
    "Compare it with the most plausible alternative using the visual cosine scores, KG scores, predicted phases, "
    "and retrieved evidence. Times are relative to the end of the current window. "
    "Prefer a specific ordered pattern when its phases plausibly belong to the same activity. "
    "A single phase shared by the candidates is insufficient to overturn a specific ordered pattern. "
    "An earlier phase may belong to another movement. Missing evidence is unknown. "
    "Keep the KG prediction unless the supplied evidence clearly distinguishes and supports an alternative. "
    "Use uncertain if the evidence is inconclusive. For keep or uncertain, return the original KG top action. "
    "For change, cite at least one supplied evidence ID supporting the new action. "
    "Use only the supplied observations and return only the structured decision."
)
SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": list(ACTIONS)},
        "decision": {"type": "string", "enum": ["keep", "change", "uncertain"]},
        "evidence_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["action", "decision", "evidence_ids"],
    "additionalProperties": False,
}


def build_input(row, history_seconds, *, matches=(), rules=None):
    """Project a verified ranking into model input without annotation fields."""
    candidates = row["candidates"]
    actions = [candidate["action"] for candidate in candidates]
    if len(actions) != len(ACTIONS) or set(actions) != set(ACTIONS) or row["visual_top1"] not in actions:
        raise ValueError(f"Expected a four-action ranking for {row['clip_id']}")
    scores = [candidate["score"] for candidate in candidates]
    if not all(math.isfinite(score) for score in scores) or scores != sorted(scores, reverse=True):
        raise ValueError(f"Invalid candidate scores for {row['clip_id']}")

    evidence = []
    deadlines = set()
    seen = set()
    evidence_sources = [(candidate["action"], candidate["phase_evidence"]) for candidate in candidates]
    evidence_sources.extend((action, group[action]) for group in matches for action in actions if action in group)
    for action, rule in evidence_sources:
        if rule is None or (action, tuple(rule["phases"])) in seen:
            continue
        pattern = tuple(rule["phases"])
        seen.add((action, pattern))
        observations = rule["observations"]
        last = observations[-1]
        deadline = last["available_at"]
        deadlines.add(deadline)
        if (last["clip_id"] != row["clip_id"]
                or [event["phase"] for event in observations] != rule["phases"]
                or len(observations) not in (1, 2)
                or any(not event["clip_id"].startswith(f"{row['recording_id']}_hand_clip_")
                       or not event["start"] <= event["end"] <= event["available_at"] <= deadline
                       for event in observations)
                or (len(observations) == 2 and
                    not 0 < last["start"] - observations[0]["end"] <= history_seconds)):
            raise ValueError(f"Invalid temporal evidence for {row['clip_id']}")
        evidence.append({
            "id": f"e{len(evidence) + 1}", "supports": action, "phases": rule["phases"],
            "observations": [{
                "phase": event["phase"], "start_seconds": round(event["start"] - deadline, 3),
                "end_seconds": round(event["end"] - deadline, 3), "confidence": round(event["confidence"], 4),
                "window": "current" if event["clip_id"] == row["clip_id"] else "earlier",
            } for event in observations],
        })
        if rules is not None:
            if (pattern, action) not in rules:
                raise ValueError(f"Evidence rule is missing from the KnowRob export for {row['clip_id']}")
            evidence[-1]["shared_with"] = [other for other in ACTIONS if other != action and (pattern, other) in rules]
    if len(deadlines) > 1:
        raise ValueError(f"Inconsistent prediction deadline for {row['clip_id']}")
    return {
        "visual_top": row["visual_top1"], "kg_top": actions[0],
        "candidates": [{"action": candidate["action"],
                        "visual_score": round(candidate["score"] - candidate["phase_bonus"], 6),
                        "kg_score": round(candidate["score"], 6)} for candidate in candidates],
        "phase_evidence": evidence,
    }


def load_cached_phase_matches(cache_path, report, rules):
    """Reconstruct phase matches from the same RGB inference used by the report."""
    from src.datasets.reassemble.phase_evaluation import collect_phase_support
    from src.common.phase_rules import rerank_phases

    cache = json.loads(Path(cache_path).read_text(encoding="utf-8"))
    identity = ("partition", "phase_source", "source_plan_sha256", "action_checkpoint_sha256",
                "phase_checkpoint_sha256")
    if any(key not in report or cache.get(key) != report[key] for key in identity) or cache.get("phases") != list(PHASES):
        raise ValueError("Phase cache provenance does not match the hybrid report")
    clips = cache["clips"]
    if not clips or len({clip["clip_id"] for clip in clips}) != len(clips):
        raise ValueError("Expected distinct clips in the phase cache")
    cells = {}
    for clip in clips:
        probabilities = clip["probabilities"]
        if len(probabilities) != 2 or any(len(cell) != len(PHASES) or any(not 0 <= score <= 1 for score in cell)
                                          for cell in probabilities):
            raise ValueError(f"Invalid phase probabilities for {clip['clip_id']}")
        cells[clip["clip_id"]] = [{phase: score for phase, score in zip(PHASES, cell, strict=True)
                                   if score >= report["confidence"]} for cell in probabilities]
    matches = collect_phase_support(clips, cells, rules, report["history_seconds"])
    for row in report["predictions"]:
        cid = row["clip_id"]
        if cid not in matches:
            raise ValueError(f"Phase cache lacks {cid}")
        original = {c["action"]: c for c in row["candidates"]}
        visual = [{"action": c["action"], "score": c["score"] - c["phase_bonus"]} for c in original.values()]
        ranked = rerank_phases(visual, *matches[cid], report["bonus"], use_order=True)
        for candidate in ranked:
            saved = original[candidate["action"]]
            actual_evidence, saved_evidence = candidate["phase_evidence"], saved["phase_evidence"]
            if (not math.isclose(candidate["phase_bonus"], saved["phase_bonus"], abs_tol=1e-6)
                    or (actual_evidence or {}).get("phases") != (saved_evidence or {}).get("phases")
                    or any(any(a[key] != b[key] for key in ("clip_id", "start", "end", "available_at"))
                           for a, b in zip((actual_evidence or {}).get("observations", ()),
                                           (saved_evidence or {}).get("observations", ()), strict=True))):
                raise ValueError(f"Phase cache did not reproduce saved KnowRob evidence for {cid}")
    return matches


def checked_decision(response, payload):
    """Accept an override only when it cites evidence for an eligible alternative."""
    baseline = payload["kg_top"]
    if not isinstance(response, dict) or set(response) != set(SCHEMA["required"]):
        return "invalid", baseline, []
    action, decision, ids = response["action"], response["decision"], response["evidence_ids"]
    evidence = {item["id"]: item for item in payload["phase_evidence"]}
    if (action not in ACTIONS or decision not in ("keep", "change", "uncertain")
            or not isinstance(ids, list) or any(not isinstance(key, str) or key not in evidence for key in ids)
            or len(ids) != len(set(ids)) or (decision == "change") != (action != baseline)):
        return "invalid", baseline, []
    supporting = [evidence[key] for key in ids if evidence[key]["supports"] == action]
    if decision == "change" and not supporting:
        return "invalid", baseline, []
    return decision, action, supporting


def blocks_shared_phase_override(decision, rules):
    """Protect an ordered baseline when the override cites only common single phases."""
    if decision["status"] != "change":
        return False
    payload = decision["input"]
    baseline, proposed = payload["kg_top"], decision["action"]
    baseline_patterns = [tuple(item["phases"]) for item in payload["phase_evidence"]
                         if item["supports"] == baseline and len(item["phases"]) == 2]
    if not any((pattern, baseline) in rules and (pattern, proposed) not in rules
               for pattern in baseline_patterns):
        return False
    cited = [tuple(item["phases"]) for item in payload["phase_evidence"]
             if item["id"] in decision["evidence_ids"] and item["supports"] == proposed]
    return bool(cited) and all(
        len(phases) == 1 and (phases, baseline) in rules and (phases, proposed) in rules for phases in cited
    )


def can_change_with_guard(payload, rules):
    """Return whether any supplied evidence could support an accepted override."""
    for evidence in payload["phase_evidence"]:
        action = evidence["supports"]
        if action == payload["kg_top"]:
            continue
        proposal = {"status": "change", "action": action, "input": payload, "evidence_ids": [evidence["id"]]}
        if not blocks_shared_phase_override(proposal, rules):
            return True
    return False


def review_metrics(rows, decisions, classes):
    predictions = []
    corrected = regressed = 0
    for row in rows:
        before = row["candidates"][0]["action"]
        action = decisions.get(row["clip_id"], before)
        truth = row["ground_truth"]
        corrected += before != truth and action == truth
        regressed += before == truth and action != truth
        candidates = sorted(row["candidates"], key=lambda candidate: candidate["action"] != action)
        predictions.append({"ground_truth": truth, "candidates": candidates})
    return {"metrics": classification_metrics(predictions, classes), "corrected": corrected, "regressed": regressed}


def compare_shared_phase_guard(rows, decisions, classes, rules):
    """Score the same recorded decisions after blocking shared-phase overrides."""
    blocked = {item["clip_id"]: {"proposed_action": item["action"], "kept_action": item["input"]["kg_top"]}
               for item in decisions if blocks_shared_phase_override(item, rules)}
    accepted = {item["clip_id"]: item["action"] for item in decisions if item["clip_id"] not in blocked}
    return {**review_metrics(rows, accepted, classes), "blocked_overrides": blocked}


def render_decision(action, decision, evidence):
    if decision == "uncertain":
        return f"Evidenza ambigua. Mantengo {action}, prima scelta della variante 4."
    if evidence:
        phases = " → ".join(evidence[0]["phases"])
        return f"La macroazione più plausibile è {action}. Le fasi predette {phases} la sostengono."
    return f"Mantengo {action}, prima scelta della variante 4."


def _request(path, timeout, body=None):
    request = Request(OLLAMA + path, data=None if body is None else json.dumps(body).encode("utf-8"),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _model_digest(model, timeout):
    try:
        models = _request("/api/tags", min(timeout, 5))["models"]
    except (OSError, URLError, ValueError, KeyError) as error:
        raise RuntimeError("Ollama is unavailable at 127.0.0.1:11434. Start it or use --dry-run.") from error
    for item in models:
        if item["name"] == model:
            return item["digest"]
    raise RuntimeError(f"Ollama is running but {model} is missing. Pull the model or use --dry-run.")


def _chat(model, payload, timeout):
    body = {"model": model, "stream": False, "format": SCHEMA, "options": OPTIONS,
            "messages": [{"role": "system", "content": PROMPT},
                         {"role": "user", "content": json.dumps(payload, allow_nan=False)}]}
    response = _request("/api/chat", timeout, body)
    return json.loads(response["message"]["content"])


def replay_reasoner(report_path, output_path, *, partition="validation", model=MODEL, margin=0.02,
                    limit=120, timeout=60, dry_run=False, phase_rules_path=None, guard_only=False,
                    phase_cache_path=None):
    """Review ambiguous windows from the detailed seed of a hybrid report."""
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(output_path)
    if not math.isfinite(margin) or margin < 0 or limit < 1 or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Use a nonnegative finite margin and positive limit and timeout")
    if (guard_only or phase_cache_path is not None) and phase_rules_path is None:
        raise ValueError("Guard-only replay and phase cache reconstruction require the matching --phase-rules export")
    report_path = Path(report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if (report.get("partition") != partition or report.get("primary_variant") != "ordered_phases"
            or report.get("phase_source") != "wrist_rgb" or "prediction_seed" not in report):
        raise ValueError("Use a hybrid variant 4 report from the requested partition with RGB phase predictions")
    rules = None
    if phase_rules_path is not None:
        from src.datasets.reassemble.phase_evaluation import load_phase_rules

        rules_digest = file_digest(phase_rules_path)
        if rules_digest != report.get("phase_rules_sha256"):
            raise ValueError("The phase rule export does not match the hybrid report")
        rules = load_phase_rules(phase_rules_path)
    rows = report["predictions"]
    if not rows or len({row["clip_id"] for row in rows}) != len(rows):
        raise ValueError("Expected distinct detailed predictions")
    seed = report["prediction_seed"]
    baseline = report["by_seed"][str(seed)]["ordered_phases"]["metrics"]
    classes = baseline["class_order"]
    if classification_metrics(rows, classes) != baseline:
        raise ValueError("Detailed predictions do not match the baseline metrics")
    if phase_cache_path is not None:
        matches = load_cached_phase_matches(phase_cache_path, report, rules)
    elif rules is not None:
        matches = {row["clip_id"]: (row["phase_rule_matches"]["single"], row["phase_rule_matches"]["ordered"])
                   for row in rows if "phase_rule_matches" in row}
    else:
        matches = {}
    eligible = [row for row in rows if row["visual_top1"] != row["candidates"][0]["action"]
                or row["candidates"][0]["score"] - row["candidates"][1]["score"] <= margin]
    selected = random.Random(0).sample(eligible, min(limit, len(eligible)))
    planned = [{"clip_id": row["clip_id"], "recording_id": row["recording_id"],
                "segment_id": row["segment_id"],
                "input": build_input(row, report["history_seconds"], matches=matches.get(row["clip_id"], ()),
                                     rules=rules if row["clip_id"] in matches else None)}
               for row in selected]
    if guard_only:
        planned = [request for request in planned if can_change_with_guard(request["input"], rules)]
    result = {"partition": partition, "prediction_seed": seed, "source_report_sha256": file_digest(report_path),
              "scope": "single_and_ordered_phase_evidence" if matches else "saved_phase_evidence",
              "model": model, "options": OPTIONS, "prompt": PROMPT, "prompt_version": "revised",
              "schema": SCHEMA, "dry_run": dry_run, "margin": margin, "limit": limit,
              "eligible_count": len(eligible), "selected_count": len(selected), "baseline": baseline}
    if phase_rules_path is not None:
        result["phase_rules_sha256"] = rules_digest
    if phase_cache_path is not None:
        result["phase_cache_sha256"] = file_digest(phase_cache_path)
    if guard_only:
        fixed_count = len(selected) - len(planned)
        result.update(guard_only=True, llm_request_count=len(planned), fixed_by_guard_count=fixed_count)
        print(f"Guarded replay | {partition} | {len(rows)} windows | {len(planned)} Qwen requests | "
              f"{fixed_count} eligible windows keep the baseline by construction", flush=True)
    else:
        print(f"LLM replay | {partition} | seed {seed} | {len(planned)} of {len(eligible)} eligible windows", flush=True)
    if dry_run:
        result["requests"] = planned
    else:
        result["model_digest"] = _model_digest(model, timeout) if planned else None
        decisions = []
        replay_started = monotonic()
        for index, request in enumerate(planned, 1):
            payload = request["input"]
            started = monotonic()
            try:
                status, action, evidence = checked_decision(_chat(model, payload, timeout), payload)
            except (OSError, URLError, KeyError, TypeError):
                status, action, evidence = "backend_error", payload["kg_top"], []
            except ValueError:
                status, action, evidence = "invalid", payload["kg_top"], []
            decisions.append({**request, "status": status, "action": action,
                              "evidence_ids": [item["id"] for item in evidence],
                              "explanation": render_decision(action, status, evidence),
                              "latency_seconds": monotonic() - started})
            if index == 1 or index % 20 == 0 or index == len(planned):
                elapsed = monotonic() - replay_started
                remaining = timedelta(seconds=round(elapsed * (len(planned) - index) / index))
                print(f"LLM decisions | {index}/{len(planned)} | ETA {remaining}", flush=True)
        result.update(decisions=decisions, statuses=dict(Counter(d["status"] for d in decisions)))
        if guard_only:
            result.update(compare_shared_phase_guard(rows, decisions, classes, rules))
        else:
            actions = {decision["clip_id"]: decision["action"] for decision in decisions}
            result.update(review_metrics(rows, actions, classes))
        if phase_rules_path is not None and not guard_only:
            result["shared_phase_guard"] = compare_shared_phase_guard(rows, decisions, classes, rules)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_path, result)
    return result
