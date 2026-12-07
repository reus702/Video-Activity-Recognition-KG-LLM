import json
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

from src.datasets.reassemble.knowledge import ONTOLOGY, PHASE_ONTOLOGY, phase_ontology_digest, query_phase_rules


class KnowRobTests(unittest.TestCase):
    def test_export_queries_knowrob(self):
        '''Export only positive answers returned by the KnowRob binding.'''
        class PositiveAnswer:
            pass

        queries = []
        single = "reassemble:phaseSupportsAction(reassemble:phaseGrasp, reassemble:pick)"
        expected = [{"phases": ["Grasp"], "action": "PICK", "queries": [single]}]
        for pattern, first, last, action in (
            ("graspThenLift", "Grasp", "Lift", "PICK"),
            ("graspThenPull", "Grasp", "Pull", "REMOVE"),
            ("alignThenPush", "Align", "Push", "INSERT"),
            ("alignThenRelease", "Align", "Release", "INSERT"),
        ):
            expected.append({
                "phases": [first, last],
                "action": action,
                "queries": [
                    f"reassemble:earlierPhase(reassemble:{pattern}, reassemble:phase{first})",
                    f"reassemble:laterPhase(reassemble:{pattern}, reassemble:phase{last})",
                    f"reassemble:patternSupportsAction(reassemble:{pattern}, reassemble:{action.lower()})",
                ],
            })
        positive = {query for rule in expected for query in rule["queries"]}

        def submit(query, context):
            queries.append(query)
            answer = PositiveAnswer() if query in positive else object()
            return SimpleNamespace(createQueue=lambda: SimpleNamespace(pop_front=lambda: answer))

        def knowledge_base(settings):
            sources = json.loads(settings)["data-sources"]
            self.assertEqual([source["path"] for source in sources], [str(ONTOLOGY), str(PHASE_ONTOLOGY)])
            return SimpleNamespace(submitQuery=submit)

        binding = SimpleNamespace(
            KnowledgeBase=knowledge_base,
            QueryParser=SimpleNamespace(parse=lambda query: query),
            QueryContext=lambda flag: flag,
            QueryFlag=SimpleNamespace(QUERY_FLAG_ALL_SOLUTIONS=1),
            AnswerYes=PositiveAnswer,
        )
        with (patch.dict(sys.modules, {"knowrob": binding}),
              patch.object(sys, "getdlopenflags", return_value=2, create=True),
              patch.object(sys, "setdlopenflags", create=True) as set_dlopen_flags,
              patch("src.common.knowrob.os.RTLD_GLOBAL", 256, create=True)):
            evidence = query_phase_rules()
        self.assertEqual(set_dlopen_flags.call_args_list, [call(258), call(2)])
        self.assertTrue(positive <= set(queries))
        self.assertFalse(any("preferredSuccessor" in query for query in queries))
        self.assertEqual(evidence["phase_rules"], expected)
        self.assertEqual(evidence["ontology_sha256"], phase_ontology_digest())
