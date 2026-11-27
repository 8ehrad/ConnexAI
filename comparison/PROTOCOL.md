# Independent secondary annotation comparison

The original evidence snapshot is recorded in original_sha256.json. Files under the original results folder, Jev annotations and frozen qrels retain their existing meaning.

The new annotation set is stored under data/judgments/openai_gpt55_batched. Its model is GPT-5.5, pinned to gpt-5.5-2026-04-23, with medium reasoning. Each request contains five randomly grouped queries and all 20 articles. It returns a list of all 20 document labels per query, sorted by the same four-level relevance rubric used for the original evaluation. Article and query orders are seeded.

The GPT model receives article text, query text and the supplied conversation history. It receives no embedding scores, retrieval rankings, Jev labels, synthetic categories, generation source articles or human corrections. Grade 1–3 judgments require verbatim evidence. Evidence matching permits whitespace normalisation only. Duplicate or missing query and article IDs cause validation failure. Raw attempts, response usage and validated batches are retained separately.

The original Jev evaluation scored one query–article pair per request. Corpus context and batching can affect GPT's judgments, so the comparison measures sensitivity to both the judge and this protocol change. A stronger model's labels remain judgments requiring independent review.

The evaluation reuses the exact saved rankings of all eight existing retrieval configurations and the original query split. It retains original hybrid selection, RRF constant, rejection thresholds and timing samples. The original benchmark includes its three signed human corrections. The GPT dataset contains independently assigned grades, with no human overrides applied.

The report includes two complementary metric aggregations. The first uses each annotation set's own eligible queries, showing both denominators. The second restricts each metric to the intersection of eligible queries and computes paired intent-cluster bootstrap intervals for GPT-minus-Jev score changes. Metrics are evaluated at K=1,3,5,10, with K=5 as primary.

Document ranks within a relevance grade are tied for qrel-based evaluation. Higher-grade labels receive larger nDCG gains. No arbitrary total-order tie break is used as ground truth.

After the second qrels file is validated, the comparison writes into comparison/jev_vs_gpt55. It includes per-query scores, model scores, paired intervals, judge agreement matrices, query answerability changes and disagreement examples. It records model-order Kendall correlation and tests each retriever against the starter under each label set.

## Reproduce

From the project directory, run the annotation module with OPENAI_API_KEY configured in the environment. Completed batches replay from the cache.

    python -m evaluation.openai_judge

Once annotation is complete, score and report it with the same environment used for the original evaluation.

    python -m evaluation.judge_comparison --qrels data/judgments/openai_gpt55_batched/qrels.json --output comparison/jev_vs_gpt55
    python -m evaluation.comparison_report --output comparison/jev_vs_gpt55

Comparison requires an empty output directory and validates full qrel coverage and input identity. The original result files are checksummed before and after scoring. Each run should use a new output folder.
