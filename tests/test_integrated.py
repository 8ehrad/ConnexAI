"""Validate the delivered evidence across the two annotation sets and new runtimes."""

import hashlib
import math
import unittest
import tempfile
from pathlib import Path
import numpy as np
from evaluation.io import ROOT, digest, read, write
from evaluation.retrieval import top_k


class IntegratedEvidenceTests(unittest.TestCase):
    def test_nonfinite_scores_never_form_a_ranking(self):
        with self.assertRaises(ValueError):
            top_k(np.array([float("nan"), 1.0]), ["d1", "d2"], 2)

    def test_failed_json_write_preserves_prior_artifact_and_cleans_temporary(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "artifact.json"
            write(path, {"score": 1.0})
            with self.assertRaises(ValueError):
                write(path, {"score": float("nan")})
            self.assertEqual(read(path), {"score": 1.0})
            self.assertEqual(list(Path(folder).iterdir()), [path])

    def test_original_evidence_is_preserved(self):
        for name, expected in read(ROOT / "comparison/original_sha256.json").items():
            with self.subTest(path=name):
                self.assertEqual(
                    hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), expected
                )

    def test_secondary_labels_stay_separate_and_complete_per_query(self):
        docs = read(ROOT / "data/documents.json")
        original = read(ROOT / "data/judgments/qrels.json")["grades"]
        secondary = read(
            ROOT / "data/judgments/openai_gpt55_batched/qrels_subset.json"
        )["grades"]
        self.assertEqual(len(original), 125)
        self.assertEqual(len(secondary), 110)
        self.assertTrue(set(secondary) < set(original))
        self.assertTrue(any(secondary[q] != original[q] for q in secondary))
        for row in secondary.values():
            self.assertEqual(set(row), set(docs))
            self.assertTrue(all(g in range(4) for g in row.values()))

    def test_new_runs_match_original_inputs_and_timing_protocol(self):
        docs, queries = (
            read(ROOT / "data/documents.json"),
            read(ROOT / "data/queries.json"),
        )
        ids = {q["query_id"] for q in queries}
        paths = list((ROOT / "results/strong_models/runs").glob("*.json"))
        self.assertGreaterEqual(len(paths), 5)
        for path in paths:
            run = read(path)
            with self.subTest(model=path.stem):
                self.assertEqual(run["dataset"], digest([docs, queries]))
                snapshot = (
                    ROOT
                    / "results/strong_models/configurations"
                    / (run["configuration"] + ".json")
                )
                self.assertEqual(digest(read(snapshot)), run["configuration"])
                self.assertEqual(set(run["rows"]), ids)
                self.assertEqual(run["document_ids"], list(docs))
                for row in run["rows"].values():
                    self.assertEqual(set(row["ranking"]), set(docs))
                    self.assertEqual(len(row["ranking"]), len(docs))
                    self.assertEqual(len(row["ms"]), 3)
                    self.assertEqual(len(row["scores"]), len(docs))
                    self.assertTrue(all(math.isfinite(s) for s in row["scores"]))
                    self.assertTrue(all(m["total"] > 0 for m in row["ms"]))

    def test_actual_jina_precision_matches_declared_configuration(self):
        run = read(ROOT / "results/strong_models/runs/jina5_mps.json")
        self.assertEqual(run["dense_metadata"]["parameter_dtypes"], ["torch.float16"])
        self.assertTrue(run["dense_metadata"]["spec"]["enforce_dtype"])

    def test_target_verdict_uses_primary_depth_and_two_judges(self):
        verdict = read(ROOT / "results/integrated/target_verdict.json")
        self.assertEqual(verdict["primary_k"], 5)
        self.assertEqual(set(verdict["judges"]), {"jev_frozen", "secondary_llm"})
        self.assertEqual(verdict["target"], 0.9)
        for row in verdict["judges"].values():
            self.assertEqual(row["target_met"], row["ndcg"] > 0.9)


if __name__ == "__main__":
    unittest.main()
