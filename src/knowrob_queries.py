import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


ACTIONS = ("PICK", "INSERT", "REMOVE", "PLACE")
NAMESPACE = "https://example.org/reassemble/actions#"
ONTOLOGY = Path(__file__).resolve().parents[1] / "knowledge/reassemble_actions.ttl"
PHASE_ONTOLOGY = ONTOLOGY.with_name("reassemble_phases.ttl")
PHASES = ("Grasp", "Approach", "Align", "Lift", "Release", "Pull", "Push", "Twist", "Nudge")
PHASE_PATTERNS = ("graspThenLift", "graspThenPull", "alignThenPush", "alignThenRelease")


def _positive_answers(ontologies):
    """Create a simple lookup for ground queries in one KnowRob knowledge base."""
    flags = sys.getdlopenflags() if hasattr(sys, "getdlopenflags") and hasattr(os, "RTLD_GLOBAL") else None
    try:
        if flags is not None:
            # SWI-Prolog loads RDF and socket extensions after KnowRob has been imported.
            sys.setdlopenflags(flags | os.RTLD_GLOBAL)
        import knowrob
    except ImportError as exc:
        raise RuntimeError("Run the exporter with a Python interpreter that can import KnowRob 2") from exc
    finally:
        if flags is not None:
            sys.setdlopenflags(flags)

    settings = {
        "semantic-web": {"prefixes": [{"alias": "reassemble", "uri": NAMESPACE.rstrip("#")}]},
        "data-sources": [{"path": str(path), "format": "turtle"} for path in ontologies],
        "data-backends": [{"name": "pl", "type": "Prolog:rdf_db"}],
        "reasoner": [{"name": "pl", "type": "Prolog", "data-backend": "pl"}],
    }
    knowledge_base = knowrob.KnowledgeBase(json.dumps(settings))

    def answer_yes(query):
        formula = knowrob.QueryParser.parse(query)
        context = knowrob.QueryContext(knowrob.QueryFlag.QUERY_FLAG_ALL_SOLUTIONS)
        stream = knowledge_base.submitQuery(formula, context)
        answer = stream.createQueue().pop_front()
        return isinstance(answer, knowrob.AnswerYes)

    return answer_yes


def query_transitions():
    '''Collect positive KnowRob answers for the four actions.'''
    answer_yes = _positive_answers((ONTOLOGY,))
    transitions = []
    for previous in ACTIONS:
        for candidate in ACTIONS:
            query = (f"reassemble:preferredSuccessor(reassemble:{previous.lower()}, "
                     f"reassemble:{candidate.lower()})")
            if answer_yes(query):
                transitions.append({"previous": previous, "candidate": candidate, "query": query})
    if not transitions:
        raise RuntimeError("KnowRob returned no positive transitions. Check that it loaded the ontology.")
    return {"schema_version": 1, "source": "KnowRob",
            "ontology_sha256": hashlib.sha256(ONTOLOGY.read_bytes()).hexdigest(),
            "transitions": transitions}


def phase_ontology_digest():
    # Git may check out the same Turtle with different line endings on Windows.
    return hashlib.sha256(PHASE_ONTOLOGY.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def query_phase_rules():
    """Export graph associations for an observed phase or an ordered phase pair."""
    answer_yes = _positive_answers((ONTOLOGY, PHASE_ONTOLOGY))
    rules = []
    for phase in PHASES:
        for action in ACTIONS:
            query = f"reassemble:phaseSupportsAction(reassemble:phase{phase}, reassemble:{action.lower()})"
            if answer_yes(query):
                rules.append({"phases": [phase], "action": action, "queries": [query]})
    for pattern in PHASE_PATTERNS:
        phases, queries = [], []
        for property_name in ("earlierPhase", "laterPhase"):
            found = []
            for phase in PHASES:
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
    if not any(len(rule["phases"]) == 1 for rule in rules):
        raise RuntimeError("KnowRob returned no single-phase evidence")
    return {"schema_version": 1, "source": "KnowRob", "ontology_sha256": phase_ontology_digest(),
            "phase_rules": rules}


def main():
    parser = argparse.ArgumentParser(description="Export transition evidence from KnowRob 2")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phases", action="store_true", help="Export subaction rules")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    try:
        evidence = query_phase_rules() if args.phases else query_transitions()
    except RuntimeError as exc:
        parser.exit(1, f"{exc}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(evidence, stream, indent=2)
    key = "phase_rules" if args.phases else "transitions"
    records = evidence[key]
    print(f"Saved {len(records)} KnowRob answers to {args.output}")


if __name__ == "__main__":
    main()
