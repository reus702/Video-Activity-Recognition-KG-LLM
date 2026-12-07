import json
import os
import sys


def _positive_answers(ontologies, *, prefix):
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
        "semantic-web": {"prefixes": [{"alias": prefix[0], "uri": prefix[1].rstrip("#")}]},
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


