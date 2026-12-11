import json
import re

from src.common.ollama import MODEL, request


PROMPT = (
    "Sei il revisore di un classificatore di azioni robotiche. Usa esclusivamente il ranking e gli indizi forniti. "
    "Confronta le azioni candidate. Mantieni la prima scelta a meno che un indizio specifico "
    "sostenga chiaramente una classe alternativa. Una evidenza mancante e' sconosciuta. "
    "Per un cambio cita almeno un ID a favore della nuova azione. Non inventare osservazioni, "
    "timestamp, regole o misure. Rispondi nel formato richiesto, con una spiegazione breve in italiano."
)
SUMMARY_PROMPT = (
    "Descrivi in italiano, con frasi brevi e naturali, che cosa succede nel video. Se la domanda riguarda l'intero "
    "video, riporta tutte le azioni riconosciute nell'ordine in cui avvengono. Per ogni azione che descrivi, "
    "riporta sempre l'etichetta esatta del campo `nome`, rispettando maiuscole e minuscole, accanto alla descrizione. "
    "Per esempio, scrivi «Il robot solleva l'oggetto (`pick`)». Usa gli indizi disponibili per i dettagli pertinenti "
    "alla domanda. Riporta i tempi solo se la domanda li chiede. Usa i valori forniti in secondi dall'inizio del video "
    "e presentali come stime se `tempi_approssimativi` è vero. "
    "Parla del robot o della pinza se il soggetto non e' specificato. "
    "Evita punteggi, probabilita', nomi di modelli e dettagli della pipeline. "
    "Usa esclusivamente le informazioni fornite. Indica `INCERTA` come un tratto in cui l'azione resta incerta."
)

ACTION_NAMES = {
    "PICK": "Prende l'oggetto", "PLACE": "Appoggia l'oggetto", "INSERT": "Inserisce il componente",
    "REMOVE": "Rimuove il componente", "look": "Osserva l'oggetto", "grasp": "Afferra l'oggetto",
    "pick": "Solleva l'oggetto", "hold": "Tiene fermo l'oggetto", "shake": "Scuote l'oggetto",
    "lower": "Abbassa l'oggetto", "drop": "Lascia cadere l'oggetto", "push-fast": "Spinge l'oggetto rapidamente",
    "1 arm placing": "Posiziona con un braccio", "2 arms placing": "Posiziona con due bracci",
    "Placing Rings": "Posiziona gli anelli", "Placing Rings 2 arms": "Posiziona gli anelli con due bracci",
    "Pull Off": "Conclude l'esercizio di passaggio del filo", "Pull Through": "Tira il filo attraverso il passaggio",
    "Suture Pick Up": "Afferra l'ago o il filo", "UVA Pick Up": "Afferra l'ago o il filo",
    "Suture Pull Through": "Fa passare il filo tirandolo", "UVA Pull Through": "Fa passare il filo tirandolo",
    "Suture Tie": "Annoda il filo", "UVA Tie": "Annoda il filo", "INCERTA": "Azione incerta",
}
OBSERVATION_NAMES = {
    "Grasp": "La pinza afferra l'oggetto", "Approach": "La pinza si avvicina",
    "Align": "La pinza allinea il componente", "Lift": "L'oggetto si solleva",
    "Release": "La pinza rilascia l'oggetto", "Pull": "La pinza tira il componente",
    "Push": "La pinza spinge il componente", "Twist": "La pinza ruota il componente",
    "Nudge": "La pinza sposta leggermente il componente",
    "GripperClosing": "La pinza si chiude", "GripperOpening": "La pinza si apre",
    "HeldObjectRising": "L'oggetto tenuto dalla pinza sale", "StableHeldObject": "L'oggetto resta fermo nella pinza",
    "OscillatingHeldObject": "L'oggetto tenuto dalla pinza oscilla",
    "HeldObjectDescending": "L'oggetto tenuto dalla pinza scende",
    "ObjectSeparating": "L'oggetto si separa dalla pinza", "ObjectHeld": "La pinza tiene l'oggetto",
    "DropAcousticCue": "Si sente un suono compatibile con una caduta",
    "RapidLateralDisplacement": "L'oggetto si sposta rapidamente di lato",
    "ApproachObject": "La pinza si avvicina all'oggetto", "SideContact": "La pinza tocca l'oggetto di lato",
    "InspectionPause": "Il robot si ferma a osservare l'oggetto", "ViewDirectedAtObject": "La vista è orientata verso l'oggetto",
    "Movimento di entrambe le pinze": "Entrambe le pinze si muovono",
}
TIME_REQUEST = re.compile(r"\b(?:timestamp\w*|orar[io]|quand[oa]|temp[oi]|second[oi]|minut[oi]|durat[ae]|"
                          r"intervall[oi]|inizia\w*|finisce|termina\w*|a che punto|da che momento)\b|\d+:\d+", re.I)


def display_action(label):
    return ACTION_NAMES.get(label, label.replace("_", " "))


def requests_timestamps(question):
    return bool(TIME_REQUEST.search(question))


def _plain_observations(row):
    cues = []
    for evidence in row.get("evidence", ()):
        if evidence["supports"] != row["action"]:
            continue
        for item in evidence.get("observations", ()):
            phase = item["phase"]
            if item.get("source") == "Predizione RGB precedente" and phase in ACTION_NAMES:
                plain = f"Nella parte precedente era stata riconosciuta questa azione: {display_action(phase).lower()}"
            elif evidence.get("id") == "pull_protocol":
                plain = phase
            else:
                plain = OBSERVATION_NAMES.get(phase)
            if plain and plain not in cues:
                cues.append(plain)
    return cues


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


def decision_from_response(response, payload, *, protect_ordered=True):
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
    if status == "change" and (not specific or (protect_ordered and baseline_ordered and
                                                not any(len(evidence[key]["phases"]) == 2 for key in specific))):
        return {**fallback, "status": "blocked"}
    return {"status": status, "action": action, "evidence_ids": supports, "explanation": explanation}


def review_clip(payload, model=MODEL, timeout=60, *, prompt=PROMPT, protect_ordered=True, max_tokens=192):
    schema = {"type": "object", "additionalProperties": False,
              "required": ["decision", "action", "evidence_ids", "explanation"],
              "properties": {"decision": {"enum": ["keep", "change", "uncertain"]},
                             "action": {"enum": [row["action"] for row in payload["candidates"]]},
                             "evidence_ids": {"type": "array", "items": {"type": "string"}},
                             "explanation": {"type": "string"}}}
    try:
        raw = _chat(model, prompt, payload, timeout, schema, max_tokens)
    except (OSError, KeyError, TypeError, ValueError):
        return {"status": "backend_error", "action": payload["kg_top"], "evidence_ids": [], "explanation": ""}
    return decision_from_response(raw, payload, protect_ordered=protect_ordered)


def answer_video(question, timeline, model=MODEL, timeout=90, *, inference_sources=(), automatic=False):
    include_times = requests_timestamps(question)
    compact = [{"azione": display_action(row["action"]), "nome": row["action"], "indizi": _plain_observations(row),
                **({"inizio_s": round(row["start"], 3), "fine_s": round(row["end"], 3)} if include_times else {})}
               for row in timeline]
    payload = {"domanda": question, "audio_disponibile": "audio" in inference_sources,
               "tempi_approssimativi": include_times and automatic, "sequenza": compact}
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
