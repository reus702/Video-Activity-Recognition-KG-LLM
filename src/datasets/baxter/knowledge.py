import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory


NAMESPACE = "https://example.org/baxter/actions#"
ONTOLOGY = Path(__file__).with_name("ontology") / "baxter_actions.owl"
RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
RDFS = "http://www.w3.org/2000/01/rdf-schema#"


def graph_rules(export):
    """Index a previously verified KnowRob export for this ontology."""
    if export != {**baxter_rule_export(), "source": "KnowRob"}:
        raise ValueError("Use the verified KnowRob export for this Baxter ontology")
    return {(tuple(row["phases"]), row["action"]): row["queries"] for row in export["phase_rules"]}


def _local_name(iri):
    if not iri.startswith(NAMESPACE) or not iri.removeprefix(NAMESPACE).isidentifier():
        raise ValueError(f"Invalid Baxter ontology resource: {iri}")
    return iri.removeprefix(NAMESPACE)


def baxter_rule_export(*, verify_with_knowrob=False):
    """Return the explicit single and ordered relations in the Baxter ontology."""
    xml = ONTOLOGY.read_text(encoding="utf-8")
    root = ET.fromstring(xml)
    if root.tag != f"{{{RDF}}}RDF":
        raise ValueError("Expected the Baxter RDF/XML ontology")
    nodes = {
        kind: {_local_name(node.attrib[f"{{{RDF}}}about"]): node for node in root.findall(f"{{{NAMESPACE}}}{kind}")}
        for kind in ("Action", "Observation", "OrderedPattern")
    }
    labels = {name: node.findtext(f"{{{RDFS}}}label") for name, node in nodes["Action"].items()}
    if any(not label for label in labels.values()) or len(set(labels.values())) != len(labels):
        raise ValueError("Expected distinct nonempty Baxter action labels")

    def targets(node, relation):
        return [_local_name(child.attrib[f"{{{RDF}}}resource"])
                for child in node.findall(f"{{{NAMESPACE}}}{relation}")]

    triples = set()

    def query(subject, relation, target):
        triples.add(f"baxter:{subject} baxter:{relation} baxter:{target} .")
        return f"baxter:{relation}(baxter:{subject}, baxter:{target})"

    rules = []
    for phase, node in nodes["Observation"].items():
        for action in targets(node, "phaseSupportsAction"):
            rules.append({"phases": [phase], "action": labels[action],
                          "queries": [query(phase, "phaseSupportsAction", action)]})
    for pattern, node in nodes["OrderedPattern"].items():
        first, = targets(node, "earlierPhase")
        last, = targets(node, "laterPhase")
        if first == last or not {first, last} <= nodes["Observation"].keys():
            raise ValueError(f"Invalid phase pair for {pattern}")
        for action in targets(node, "patternSupportsAction"):
            rules.append({"phases": [first, last], "action": labels[action],
                          "queries": [query(pattern, "earlierPhase", first), query(pattern, "laterPhase", last),
                                      query(pattern, "patternSupportsAction", action)]})
    if {rule["action"] for rule in rules} != set(labels.values()):
        raise ValueError("Every Baxter action must have supporting evidence")
    if len({(tuple(row["phases"]), row["action"]) for row in rules}) != len(rules):
        raise ValueError("Duplicate Baxter phase rule")
    if verify_with_knowrob:
        from src.common.knowrob import _positive_answers

        with TemporaryDirectory() as temporary:
            turtle = Path(temporary) / "baxter_actions.ttl"
            owl = "http://www.w3.org/2002/07/owl#"
            statements = [f"@prefix baxter: <{NAMESPACE}> .", f"@prefix owl: <{owl}> ."]
            ontology, = root.findall(f"{{{owl}}}Ontology")
            ontology_iri = ontology.attrib[f"{{{RDF}}}about"]
            statements.append(f"<{ontology_iri}> a owl:Ontology .")
            for node in root.findall(f"{{{owl}}}ObjectProperty"):
                name = _local_name(node.attrib[f"{{{RDF}}}about"])
                statements.append(f"baxter:{name} a owl:ObjectProperty .")
            turtle.write_text("\n".join(statements + sorted(triples)) + "\n", encoding="utf-8")
            answer_yes = _positive_answers((turtle,), prefix=("baxter", NAMESPACE))
            for rule in rules:
                for formula in rule["queries"]:
                    if not answer_yes(formula):
                        raise RuntimeError(f"KnowRob did not confirm {formula}")
    return {"schema_version": 1, "source": "KnowRob" if verify_with_knowrob else "RDF/XML",
            "ontology_sha256": hashlib.sha256(xml.encode("utf-8")).hexdigest(), "phase_rules": rules}
