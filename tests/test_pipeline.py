import unittest
from unittest.mock import PropertyMock, patch
from pathlib import Path
from tempfile import TemporaryDirectory

from cqas.engine import Engine, answer_messages, citations, rank
from cqas.prompts import DIALOGUE, rewrite_question
from cqas.run_retrieval_pilot import BM25, corpus, evaluate, word_tokens
from cqas.score import f1s, paired_bootstrap


class FakeGenerator:
    def __init__(self):
        self.prompts = []

    def run(self, messages, limit):
        self.prompts.append(messages[0])
        return (["Search query: named study subgroup"] if limit == 40 else ["ANSWER: 38 [P1] [P8]"]), 0.2


class PipelineTests(unittest.TestCase):
    def test_filter_and_ids(self):
        record = {"LABELS": ["METHODS", "CONCLUSIONS", "RESULTS"],
                  "CONTEXTS": ["Sample count 38.", "Hidden reference label.", "Sample count 38."]}
        self.assertEqual(corpus({"2": record, "1": record}, lambda t: len(word_tokens(t)), 3),
                         [("1-01", "1", "Sample count 38."), ("2-01", "2", "Sample count 38.")])

    def test_ranking(self):
        index = BM25([("1-01", "1", "control group"), ("2-01", "2", "trial group"),
                      ("3-01", "3", "trial group")])
        self.assertEqual(rank(index.score("trial"), 5, True), [1, 2])

    def test_pair_uses_same_question_and_history(self):
        generator = FakeGenerator()
        history = [{"role": "user", "content": "The reading study"}]
        engine = Engine()
        with patch.object(Engine, "generator", new_callable=PropertyMock, return_value=generator):
            with patch.object(engine, "search", return_value=[]) as search:
                direct = engine.run("C2", "How many?", history)
                contextual = engine.run("C3", "How many?", history)
        self.assertEqual(generator.prompts[0], generator.prompts[2])
        self.assertEqual(generator.prompts[0], answer_messages(DIALOGUE, "How many?", history, []))
        self.assertEqual(direct["history"], contextual["history"])
        self.assertEqual([call.args[0] for call in search.call_args_list],
                         ["How many?", "named study subgroup"])

    def test_fallback(self):
        with patch.object(FakeGenerator, "run", return_value=(["Query: study"], 0.2)):
            self.assertEqual(rewrite_question(FakeGenerator(), {"question": "How many?", "history": []}),
                             ("How many?", "Query: study", 0.2, True))

    def test_citation_resolution(self):
        resolved = citations("ANSWER: 38 [P1] [P8]", [
            {"prompt_id": "P1", "passage_id": "1-02", "source_pmid": "1"}])
        self.assertEqual(resolved, [{"id": "P1", "passage_id": "1-02", "pmid": "1"},
                                    {"id": "P8", "passage_id": None, "pmid": None}])

    def test_metrics(self):
        self.assertEqual(f1s([("yes", "maybe"), ("maybe", "maybe"), ("no", None)]),
                         {"yes": 0, "no": 0, "maybe": 2/3})
        self.assertEqual(paired_bootstrap([-1, -1], [2, 2]), [-0.5, -0.5])
        index = BM25([("1-01", "1", "control group"), ("2-01", "2", "trial group")])
        with TemporaryDirectory() as output:
            result = evaluate("bm25", ["1", "2"], [("1-01", "1", ""), ("2-01", "2", "")],
                              [index.score("trial"), index.score("trial")], Path(output))
        self.assertEqual(result["hits"][5], 1)
        self.assertEqual(result["mrr_at_10"], 0.5)


if __name__ == "__main__":
    unittest.main()
