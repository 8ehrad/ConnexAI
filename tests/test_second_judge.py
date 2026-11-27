import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from io import BytesIO
from evaluation.io import digest
from evaluation.judge_comparison import validate_qrels
from evaluation.openai_judge import batch_payload, parse, validate, throttled_call


class SecondJudgeTests(unittest.TestCase):
    def setUp(self):
        self.docs = {
            "d1": "Call 121 to activate voicemail.",
            "d2": "Open Monday to Friday.",
        }
        self.queries = [
            {
                "query_id": "q1",
                "query": "How do I set up voicemail?",
                "conversation_history": [],
            },
            {"query_id": "q2", "query": "Weather today?", "conversation_history": []},
        ]
        self.value = {
            "queries": [
                {
                    "query_id": "q1",
                    "intent": "activate voicemail",
                    "documents": [
                        {
                            "document_id": "d1",
                            "grade": 3,
                            "reason": "Gives activation number",
                            "evidence": "Call 121 to activate voicemail.",
                            "uncertain": False,
                        },
                        {
                            "document_id": "d2",
                            "grade": 0,
                            "reason": "Hours are unrelated",
                            "evidence": "",
                            "uncertain": False,
                        },
                    ],
                },
                {
                    "query_id": "q2",
                    "intent": "weather",
                    "documents": [
                        {
                            "document_id": "d1",
                            "grade": 0,
                            "reason": "Voicemail",
                            "evidence": "",
                            "uncertain": False,
                        },
                        {
                            "document_id": "d2",
                            "grade": 0,
                            "reason": "Hours",
                            "evidence": "",
                            "uncertain": False,
                        },
                    ],
                },
            ]
        }

    def test_complete_batch_and_quotes(self):
        validate(self.value, self.queries, self.docs)
        self.value["queries"][0]["documents"][0]["evidence"] = "Dial 999"
        with self.assertRaises(ValueError):
            validate(self.value, self.queries, self.docs)

    def test_missing_and_duplicate_documents(self):
        for mutation in ("missing", "duplicate"):
            docs = self.value["queries"][0]["documents"]
            original = list(docs)
            if mutation == "missing":
                docs.pop()
            else:
                docs[1] = docs[0]
            with self.assertRaises(ValueError):
                validate(self.value, self.queries, self.docs)
            self.value["queries"][0]["documents"] = original

    def test_missing_and_duplicate_queries(self):
        self.value["queries"][1] = self.value["queries"][0]
        with self.assertRaises(ValueError):
            validate(self.value, self.queries, self.docs)

    def test_payload_excludes_retriever_information(self):
        payload = batch_payload(self.queries, self.docs)
        self.assertFalse(payload["store"])
        self.assertNotIn("OPENAI_API_KEY", str(payload))
        import json

        inputs = json.loads(payload["input"])
        self.assertEqual(set(inputs), {"articles", "queries"})
        self.assertEqual(len(inputs["articles"]), 2)
        self.assertEqual(len(inputs["queries"]), 2)
        self.assertEqual(
            set(inputs["queries"][0]), {"query_id", "utterance", "history"}
        )

    def test_incomplete_response_and_qrels_rejected(self):
        with self.assertRaises(ValueError):
            parse(
                {
                    "status": "incomplete",
                    "incomplete_details": {"reason": "max_output_tokens"},
                }
            )
        fingerprint = digest([self.docs, self.queries])
        with self.assertRaises(ValueError):
            validate_qrels(
                {"dataset": fingerprint, "grades": {"q1": {"d1": 3}}},
                fingerprint,
                {q["query_id"]: q for q in self.queries},
                self.docs,
            )

    def test_all_grades_zero_is_valid(self):
        self.value["queries"][0]["documents"][0].update(grade=0, evidence="")
        validate(self.value, self.queries, self.docs)


class BillingAndRateLimitTests(unittest.TestCase):
    def test_exhausted_credit_stops_without_retries(self):
        error = HTTPError(
            "https://api.openai.com/v1/responses",
            429,
            "quota",
            {},
            BytesIO(b'{"error":{"code":"credit_balance_exhausted"}}'),
        )
        with (
            patch("evaluation.openai_judge.call", side_effect=error) as call,
            patch("evaluation.openai_judge.sleep") as wait,
        ):
            with self.assertRaisesRegex(RuntimeError, "credit_balance_exhausted"):
                throttled_call({})
        self.assertEqual(call.call_count, 1)
        wait.assert_not_called()

    def test_temporary_rate_limit_retries(self):
        error = HTTPError(
            "https://api.openai.com/v1/responses",
            429,
            "tokens",
            {},
            BytesIO(b'{"error":{"code":"rate_limit_exceeded"}}'),
        )
        with (
            patch(
                "evaluation.openai_judge.call",
                side_effect=[error, {"status": "completed"}],
            ) as call,
            patch("evaluation.openai_judge.sleep") as wait,
        ):
            self.assertEqual(throttled_call({}), {"status": "completed"})
        self.assertEqual(call.call_count, 2)
        wait.assert_called_once_with(60)


class EvidenceFormattingTests(unittest.TestCase):
    def test_quote_delimiters_preserve_literal_evidence(self):
        from evaluation.openai_judge import quote_matches_source

        self.assertTrue(quote_matches_source('"Call 121."', "Call 121."))
        self.assertTrue(quote_matches_source("“Call 121.”", "Call 121."))
        self.assertFalse(quote_matches_source('"Call 999."', "Call 121."))
        self.assertFalse(quote_matches_source('""', "Call 121."))
