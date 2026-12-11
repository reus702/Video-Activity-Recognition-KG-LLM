"""Export Atlas Dione graph facts used by the offline classifier."""

import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

from src.datasets.atlas_dione.annotations import ACTIONS


NAMESPACE = "https://example.org/atlas-dione/actions#"
ONTOLOGY = Path(__file__).with_name("ontology") / "atlas_actions.owl"
RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
RDFS = "{http://www.w3.org/2000/01/rdf-schema#}"
OWL = "{http://www.w3.org/2002/07/owl#}"
ATLAS = "{" + NAMESPACE + "}"


def _name(value):
    name = value.removeprefix("#")
    if name == value or not name.isidentifier():
        raise ValueError(f"Invalid atlas resource: {value}")
    return name


def atlas_rule_export(*, verify_with_knowrob=False):
    text = ONTOLOGY.read_text(encoding="utf-8")
    root = ET.fromstring(text)
    if root.tag != RDF + "RDF":
        raise ValueError("Expected the Atlas Dione RDF/XML ontology")
    labels = {_name(node.attrib[RDF + "about"]): node.findtext(RDFS + "label")
              for node in root.findall(ATLAS + "Action")}
    if not set(labels.values()) <= set(ACTIONS) or len(set(labels.values())) != len(labels):
        raise ValueError("Unexpected action labels in the Atlas Dione ontology")
    cues = {_name(node.attrib[RDF + "about"]) for node in root.findall(ATLAS + "VisualCue")}
    triples = set()

    def relation(node, rule_id, name):
        target_node, = node.findall(ATLAS + name)
        target = _name(target_node.attrib[RDF + "resource"])
        triples.add(f"atlas:{rule_id} atlas:{name} atlas:{target} .")
        return target, f"atlas:{name}(atlas:{rule_id}, atlas:{target})"

    def number(node, name):
        value = float(node.findtext(ATLAS + name))
        if not math.isfinite(value):
            raise ValueError(f"Nonfinite {name} in the Atlas Dione ontology")
        return value

    transitions, motion_rules = [], []
    for node in root.findall(ATLAS + "Transition"):
        rule_id = _name(node.attrib[RDF + "about"])
        previous, previous_query = relation(node, rule_id, "previousAction")
        action, action_query = relation(node, rule_id, "supportsAction")
        lower, upper = number(node, "minGapSeconds"), number(node, "maxGapSeconds")
        bonus = number(node, "bonus")
        if lower >= upper or bonus < 0:
            raise ValueError(f"Invalid gap or bonus for {rule_id}")
        if any(r["previous"] == labels[previous] and max(lower, r["min_gap"]) < min(upper, r["max_gap"])
               for r in transitions):
            raise ValueError(f"Ambiguous Atlas Dione transitions for {rule_id}")
        transitions.append({"id": rule_id, "previous": labels[previous], "action": labels[action],
                            "min_gap": lower, "max_gap": upper, "bonus": bonus,
                            "queries": [previous_query, action_query]})
    for node in root.findall(ATLAS + "MotionRule"):
        rule_id = _name(node.attrib[RDF + "about"])
        cue, cue_query = relation(node, rule_id, "observedCue")
        action, action_query = relation(node, rule_id, "supportsAction")
        alternative, alt_query = relation(node, rule_id, "alternativeAction")
        fraction, speed = number(node, "minFraction"), number(node, "speedThreshold")
        min_steps = int(node.findtext(ATLAS + "minPairedSteps"))
        bonus = number(node, "bonus")
        if cue not in cues or action == alternative or not 0 <= fraction <= 1 or min(speed, min_steps) <= 0 or bonus < 0:
            raise ValueError(f"Invalid movement condition for {rule_id}")
        motion_rules.append({"id": rule_id, "cue": cue, "action": labels[action], "alternative": labels[alternative],
                             "min_fraction": fraction, "min_paired_steps": min_steps, "speed_threshold": speed,
                             "bonus": bonus, "queries": [cue_query, action_query, alt_query]})
    rules = [*transitions, *motion_rules]
    if not transitions or not motion_rules or len({rule["id"] for rule in rules}) != len(rules):
        raise ValueError("Expected distinct Atlas Dione transition and movement rules")
    if verify_with_knowrob:
        from src.common.knowrob import _positive_answers

        with TemporaryDirectory() as temporary:
            turtle = Path(temporary) / "atlas_actions.ttl"
            statements = [f"@prefix atlas: <{NAMESPACE}> .", "@prefix owl: <http://www.w3.org/2002/07/owl#> .",
                          f"<{NAMESPACE.rstrip('#')}> a owl:Ontology ."]
            statements.extend(f"atlas:{_name(node.attrib[RDF + 'about'])} a owl:ObjectProperty ."
                              for node in root.findall(OWL + "ObjectProperty"))
            turtle.write_text("\n".join([*statements, *sorted(triples)]) + "\n", encoding="utf-8")
            answer_yes = _positive_answers((turtle,), prefix=("atlas", NAMESPACE))
            for rule in rules:
                for query in rule["queries"]:
                    if not answer_yes(query):
                        raise RuntimeError(f"KnowRob did not confirm {query}")
    return {"source": "KnowRob" if verify_with_knowrob else "RDF/XML",
            "ontology_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "transitions": transitions, "motion_rules": motion_rules}


def load_rules(verified_export=None):
    rules = atlas_rule_export()
    if verified_export is None:
        return rules
    verified = json.loads(Path(verified_export).read_bytes())
    if verified != {**rules, "source": "KnowRob"}:
        raise ValueError("Expected the KnowRob export for the current Atlas Dione ontology")
    return verified
