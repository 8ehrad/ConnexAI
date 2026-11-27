from pathlib import Path
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
import numpy as np

from evaluation.annotation import Distribution, Jev, freeze, with_retry
from evaluation.audit import agreement, validate
from evaluation.dataset import notebook_literals
from evaluation.io import ROOT, read
from evaluation.metrics import (
    interval,
    ndcg,
    ranking_metrics,
    rejection,
    select_threshold,
)
from evaluation.retrieval import BM25, rrf, top_k


class RankingTests(unittest.TestCase):
    def test_perfect_and_incorrect(self):
        grades = {"a": 3, "b": 2, "c": 0}
        self.assertEqual(
            ranking_metrics(["a", "b"], grades, 2),
            dict(hit=1, recall=1, precision=1, mrr=1, ndcg=1),
        )
        self.assertEqual(
            ranking_metrics(["c"], grades, 1),
            dict(hit=0, recall=0, precision=0, mrr=0, ndcg=0),
        )

    def test_empty_and_oversize(self):
        self.assertEqual(
            ranking_metrics(["a"], {"a": 0}, 10),
            dict(hit=None, recall=None, precision=None, mrr=None, ndcg=None),
        )
        self.assertEqual(
            ranking_metrics(["a", "b"], {"a": 2, "b": 0}, 10)["precision"], 0.5
        )
        self.assertIsNone(ranking_metrics(["a"], {"a": 1}, 1)["hit"])
        self.assertEqual(ranking_metrics(["a"], {"a": 1}, 1)["ndcg"], 1)

    def test_grades_and_soft(self):
        self.assertLess(ndcg(["b", "a"], {"a": 5.6, "b": 1.2}, 2), 1)
        self.assertEqual(ndcg(["a", "b"], {"a": 5.6, "b": 1.2}, 2), 1)
        self.assertEqual(ranking_metrics(["b", "a"], {"a": 3, "b": 0}, 2)["mrr"], 0.5)
        with self.assertRaises(ValueError):
            ranking_metrics(["a", "a"], {"a": 3}, 2)


class RetrievalTests(unittest.TestCase):
    def test_dot_order_and_ties(self):
        v = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
        self.assertEqual(top_k(v @ np.array([0.0, 1.0]), list("xyz"), 2), ["y", "z"])
        self.assertEqual(top_k(np.array([]), [], 2), [])

    def test_bm25_and_empty(self):
        m = BM25(["voice mail", "voice caller"], 1.2, 0.75)
        self.assertGreater(m.search("MAIL")[0], m.search("MAIL")[1])
        np.testing.assert_equal(m.search(""), [0.0, 0.0])
        np.testing.assert_equal(BM25([], 1.2, 0.75).search(""), [])

    def test_fusion_omits_missing(self):
        np.testing.assert_allclose(
            rrf(np.array([0, 4]), np.array([5, 1]), 60), [1 / 61, 1 / 61 + 1 / 62]
        )
        with self.assertRaises(ValueError):
            rrf(np.array([1]), np.array([1, 2]), 60)

    def test_rejection(self):
        t = select_threshold([0.2, 0.4, 0.5], [True, True, False], 0.5)
        self.assertEqual(t, 0.4)
        self.assertEqual(
            rejection([0.2, 0.4, 0.5], [True, True, False], [0, 0.9, 0.1], t)["far"], 1
        )
        self.assertEqual(
            rejection([0.2, 0.4, 0.5], [True, True, False], [0, 0.9, 0.1], t)[
                "accepted_precision"
            ],
            0.5,
        )


class AnnotationTests(unittest.TestCase):
    def test_probability_math(self):
        d = Distribution.parse(dict.fromkeys("0123", 0.25))
        self.assertEqual(
            (d.grade, d.expected_grade, d.probability_relevant, d.entropy_bits),
            (0, 1.5, 0.5, 2),
        )
        for invalid in (
            dict.fromkeys("0123", 0.3),
            dict.fromkeys("012", 0.3),
            dict.fromkeys("0123", float("nan")),
        ):
            with self.assertRaises(ValueError):
                Distribution.parse(invalid)

    def test_judge_and_cache(self):
        cfg = read(ROOT / "config.json")["jev"]
        q = {"query": "A", "conversation_history": []}

        def transport(url, body, timeout, key):
            return {
                "model": cfg["model"],
                "usage": {"input_tokens": 12},
                "answers": {
                    "relevance": {
                        "type": "score",
                        "probabilities": dict.fromkeys("0123", 0.25),
                    }
                },
            }

        import tempfile

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("evaluation.annotation.ROOT", Path(tmp)),
            patch.dict("os.environ", {"TYPESAFE_API_KEY": "test"}),
        ):
            a = Jev(cfg, transport).assess(q, "B")

            def no_network(*args):
                self.fail("cache miss")

            self.assertEqual(a, Jev(cfg, no_network).assess(q, "B"))
            self.assertNotEqual(
                a["request_hash"], Jev(cfg, transport).assess(q, "C")["request_hash"]
            )
            self.assertNotEqual(
                a["request_hash"],
                Jev(cfg, transport).assess(
                    {**q, "conversation_history": ["context"]}, "B"
                )["request_hash"],
            )

    def test_bounded_retry(self):
        tries = []

        def flaky():
            tries.append(1)
            if len(tries) < 3:
                raise HTTPError("fake", 429, "", {"Retry-After": "1"}, None)
            return "ok"

        delays = []
        self.assertEqual(with_retry(flaky, 2, delays.append), "ok")
        self.assertEqual(delays, [1, 1])
        with self.assertRaises(HTTPError):
            with_retry(
                lambda: (_ for _ in ()).throw(HTTPError("fake", 401, "", {}, None)),
                4,
                delays.append,
            )

    def test_secondary_evidence_and_agreement(self):
        item = dict(
            grade=2, uncertain=True, intent="a", rationale="b", evidence="quote"
        )
        self.assertTrue(validate(item, "A quote."))
        self.assertFalse(validate(item, "No evidence."))
        with self.assertRaises(ValueError):
            validate(dict(item, grade=True), "")
        self.assertEqual(agreement([0, 3], [3, 0])["weighted_kappa"], -1)

    def test_missing_duplicate_and_bad_grade(self):
        configs = read(ROOT / "data/judgments/jev.json")
        invalid = [
            configs["pairs"][1:],
            configs["pairs"] + [configs["pairs"][0]],
            [dict(configs["pairs"][0], grade=7), *configs["pairs"][1:]],
        ]
        for pairs in invalid:

            def fake(path):
                return (
                    dict(configs, pairs=pairs)
                    if path.name == "jev.json"
                    else read(path)
                )

            with (
                patch("evaluation.annotation.read", fake),
                self.assertRaises(ValueError),
            ):
                freeze()


class StatisticsAndDatasetTests(unittest.TestCase):
    def test_paired_cluster_bootstrap(self):
        base = {"q1": 0.0, "q2": 0.0, "q3": 1.0}
        groups = dict(q1="a", q2="a", q3="b")
        self.assertEqual(interval(base, groups, 1000, 8, base)["estimate"], 0)
        a = interval(base, groups, 1000, 8)
        self.assertEqual(a, interval(base, groups, 1000, 8))
        self.assertEqual((a["lower95"], a["upper95"], a["intents"]), (0, 1, 2))
        with self.assertRaises(ValueError):
            interval(base, groups, 1000, 8, {"q1": 0})

    def test_originals_and_split_integrity(self):
        starter = notebook_literals(ROOT / "notebooks/original.ipynb")
        queries = read(ROOT / "data/queries.json")
        docs = read(ROOT / "data/documents.json")
        self.assertEqual(list(docs.values()), starter["docs"])
        self.assertEqual(
            [q["query"] for q in queries if q["source"] == "original"],
            starter["customer_utterances"],
        )
        self.assertEqual(len(set(q["query_id"] for q in queries)), len(queries))
        cal = {q["intent_id"] for q in queries if q["split"] == "calibration"}
        test = {q["intent_id"] for q in queries if q["split"] == "test"}
        self.assertFalse(cal & test)
