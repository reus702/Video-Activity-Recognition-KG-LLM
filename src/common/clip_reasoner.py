import json

from src.common.ollama import MODEL, request


PROMPT = (
    "Sei il revisore di un classificatore di azioni robotiche. Usa esclusivamente il ranking e gli indizi forniti. "
    "Confronta le azioni candidate. Mantieni la prima scelta a meno che un indizio specifico "
    "sostenga chiaramente una classe alternativa. Una evidenza mancante e' sconosciuta. "
    "Per un cambio cita almeno un ID a favore della nuova azione. Non inventare osservazioni, "
    "timestamp, regole o misure. Rispondi nel formato richiesto, con una spiegazione breve in italiano."
)
SUMMARY_PROMPT = (
    "Rispondi in italiano alla richiesta sull'analisi di un video di manipolazione. "
    "Usa solo gli intervalli, le azioni e gli indizi forniti. Riporta i tempi come sono indicati. "
    "Se il dato richiesto manca, dichiaralo. I punteggi non sono probabilita'."
)


def build_payload(visual, ranking, matches, rules, *, nonvoting_sources=()):
    rgb_scores = {candidate["action"]: candidate["score"] for candidate in visual}
    evidence = []
    for group in matches:
        for action, match in group.items():
            phases = tuple(match["phases"])
            if (phases, action) not in rules:
                raise ValueError(f"Evidence is not in this graph: {phases}, {action}")
            observations = [
                {"phase": event["phase"], "source": event.get("source", "rgb"),
                 "start_s": round(event["start"], 3), "end_s": round(event["end"], 3),
                 "confidence": round(event["confidence"], 4)}
                for event in match["observations"]]
            evidence.append({
                "id": f"e{len(evidence) + 1}", "supports": action, "phases": list(phases),
                "shared_with": sorted(other for pattern, other in rules if pattern == phases and other != action),
                "can_revise": all(event["source"] not in nonvoting_sources for event in observations),
                "observations": observations,
            })
    return {"rgb_top": visual[0]["action"], "kg_top": ranking[0]["action"],
            "candidates": [{"action": row["action"], "rgb_score": round(rgb_scores[row["action"]], 6),
                            "kg_score": round(row["score"], 6)} for row in ranking],
            "evidence": evidence}


def decision_from_response(response, payload):
    baseline = payload["kg_top"]
    fallback = {"status": "invalid", "action": baseline, "evidence_ids": [], "explanation": ""}
    if not isinstance(response, dict) or set(response) != {"decision", "action", "evidence_ids", "explanation"}:
        return fallback
    status, action = response["decision"], response["action"]
    ids, explanation = response["evidence_ids"], response["explanation"]
    evidence = {item["id"]: item for item in payload["evidence"]}
    if (status not in ("keep", "change", "uncertain") or action not in [row["action"] for row in payload["candidates"]]
            or (status == "change") != (action != baseline) or not isinstance(ids, list)
            or any(not isinstance(key, str) or key not in evidence for key in ids)
            or len(ids) != len(set(ids)) or not isinstance(explanation, str)):
        return fallback
    supports = [key for key in ids if evidence[key]["supports"] == action]
    specific = [key for key in supports if evidence[key]["can_revise"] and baseline not in evidence[key]["shared_with"]]
    baseline_ordered = any(item["supports"] == baseline and len(item["phases"]) == 2 and action not in item["shared_with"]
                           for item in evidence.values())
    if status == "change" and (not specific or (baseline_ordered and
                                                not any(len(evidence[key]["phases"]) == 2 for key in specific))):
        return {**fallback, "status": "blocked"}
    return {"status": status, "action": action, "evidence_ids": supports, "explanation": explanation}


def review_clip(payload, model=MODEL, timeout=60):
    schema = {"type": "object", "additionalProperties": False,
              "required": ["decision", "action", "evidence_ids", "explanation"],
              "properties": {"decision": {"enum": ["keep", "change", "uncertain"]},
                             "action": {"enum": [row["action"] for row in payload["candidates"]]},
                             "evidence_ids": {"type": "array", "items": {"type": "string"}},
                             "explanation": {"type": "string"}}}
    try:
        raw = _chat(model, PROMPT, payload, timeout, schema, 192)
    except (OSError, KeyError, TypeError, ValueError):
        return {"status": "backend_error", "action": payload["kg_top"], "evidence_ids": [], "explanation": ""}
    return decision_from_response(raw, payload)


def answer_video(question, timeline, model=MODEL, timeout=90, *, inference_sources=(), automatic=False):
    compact = [{"start": round(row["start"], 3), "end": round(row["end"], 3), "action": row["action"],
                "evidence": row.get("evidence", [])} for row in timeline]
    payload = {"domanda": question, "fonti": list(inference_sources),
               "confini_stimati": automatic, "intervalli": compact}
    response = _chat(model, SUMMARY_PROMPT, payload, timeout,
                     {"type": "object", "required": ["answer"], "properties": {"answer": {"type": "string"}}}, 420)
    if not isinstance(response["answer"], str) or not response["answer"].strip():
        raise ValueError("Ollama returned an empty answer")
    return response["answer"]


def _chat(model, system_prompt, payload, timeout, schema, max_tokens):
    body = {"model": model, "stream": False, "format": schema, "options": {
        "temperature": 0, "seed": 0, "num_ctx": 4096, "num_predict": max_tokens},
        "messages": [{"role": "system", "content": system_prompt},
                     {"role": "user", "content": json.dumps(payload, allow_nan=False, ensure_ascii=False)}]}
    return json.loads(request("/api/chat", timeout, body)["message"]["content"])
