import hashlib
from pathlib import Path

from src.common.knowrob import _positive_answers


ACTIONS = ("PICK", "INSERT", "REMOVE", "PLACE")
NAMESPACE = "https://example.org/reassemble/actions#"
ONTOLOGY = Path(__file__).with_name("ontology") / "reassemble_actions.ttl"
PHASE_ONTOLOGY = ONTOLOGY.with_name("reassemble_phases.ttl")
TELEMETRY_ONTOLOGY = ONTOLOGY.with_name("reassemble_telemetry.ttl")
REMOVE_TELEMETRY_ONTOLOGY = ONTOLOGY.with_name("reassemble_telemetry_remove.ttl")
PHASES = ("Grasp", "Approach", "Align", "Lift", "Release", "Pull", "Push", "Twist", "Nudge")
PHASE_PATTERNS = ("graspThenLift", "graspThenPull", "alignThenPush", "alignThenRelease")
TELEMETRY_PHASES = ("ObjectHeld", "HeldObjectRising", "HeldObjectDescending", "GripperOpening")
TELEMETRY_PATTERNS = ("heldThenRise", "descendThenOpen")
REMOVE_TELEMETRY_PHASES = ("PullAgainstResistance", "ContinuedPullAfterForceDrop")


def phase_ontology_digest(path=PHASE_ONTOLOGY, *extensions):
    # Git may check out the same Turtle with different line endings on Windows.
    text = "\n".join(source.read_text(encoding="utf-8") for source in (path, *extensions))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def query_phase_rules(*, telemetry=False, include_remove=False):
    """Export graph associations for an observed phase or an ordered phase pair."""
    source_ontologies = (TELEMETRY_ONTOLOGY,) if telemetry else (PHASE_ONTOLOGY,)
    vocabulary, patterns = (TELEMETRY_PHASES, TELEMETRY_PATTERNS) if telemetry else (PHASES, PHASE_PATTERNS)
    if include_remove:
        if not telemetry:
            raise ValueError("The REMOVE extension requires a telemetry export")
        source_ontologies += (REMOVE_TELEMETRY_ONTOLOGY,)
        vocabulary += REMOVE_TELEMETRY_PHASES
        patterns += ("resistedThenFreePull",)
    sources = (ONTOLOGY, PHASE_ONTOLOGY, *source_ontologies) if telemetry else (ONTOLOGY, *source_ontologies)
    answer_yes = _positive_answers(sources, prefix=("reassemble", NAMESPACE))
    rules = []
    for phase in vocabulary:
        for action in ACTIONS:
            query = f"reassemble:phaseSupportsAction(reassemble:phase{phase}, reassemble:{action.lower()})"
            if answer_yes(query):
                rules.append({"phases": [phase], "action": action, "queries": [query]})
    for pattern in patterns:
        phases, queries = [], []
        for property_name in ("earlierPhase", "laterPhase"):
            found = []
            for phase in vocabulary:
                query = f"reassemble:{property_name}(reassemble:{pattern}, reassemble:phase{phase})"
                if answer_yes(query):
                    found.append(phase)
                    queries.append(query)
            if len(found) != 1:
                raise RuntimeError(f"KnowRob must return one {property_name} for {pattern}")
            phases.extend(found)
        matched = 0
        for action in ACTIONS:
            query = f"reassemble:patternSupportsAction(reassemble:{pattern}, reassemble:{action.lower()})"
            if answer_yes(query):
                rules.append({"phases": phases, "action": action, "queries": queries + [query]})
                matched += 1
        if not matched:
            raise RuntimeError(f"KnowRob returned no action for {pattern}")
    if not telemetry and not any(len(rule["phases"]) == 1 for rule in rules):
        raise RuntimeError("KnowRob returned no single-phase evidence")
    return {"schema_version": 1, "source": "KnowRob", "ontology_sha256": phase_ontology_digest(*source_ontologies),
            "phase_rules": rules}


