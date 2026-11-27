# Two independent annotation sets

The finished comparison is [jev_vs_gpt55_110_queries/REPORT.md](jev_vs_gpt55_110_queries/REPORT.md).

| Artifact | Meaning |
|---|---|
| data/judgments/jev.json | Original raw Jev probability judgments for 125 queries |
| data/judgments/qrels.json | Original frozen labels, including three signed human corrections |
| results/ | Original full-test benchmark results |
| data/judgments/openai_gpt55_batched/qrels_subset.json | Independent GPT-5.5 labels for the 110 fully annotated queries |
| data/judgments/openai_gpt55_batched/annotations.json | GPT grades, reasons and supporting quotes for 2,200 pairs |
| data/judgments/openai_gpt55_batched/rankings_subset.json | Per-query article lists sorted by GPT grade |
| comparison/jev_vs_gpt55_110_queries/ | Both judges scored on the same available held-out query subset |
| data/judgments/secondary.json | Earlier small local Llama audit; this is distinct from the GPT dataset |
| comparison/original_sha256.json | Checksums of the original evidence files |

The comparison uses 76 held-out queries from the 110-query annotation subset. nDCG uses 74 queries under either judge. Recall uses 68 under Jev and 70 under GPT. The shared-query recall table restricts both judges to the same 68 queries.

The annotation stopped at the user's requested spending limit. Its 22 validated batches are final for this analysis. The remaining 15 queries are explicitly excluded. The source corpus, original labels, model predictions, split, hybrid selection and deployed thresholds retain their original values.

Reproduction uses only local files.

    python -m evaluation.freeze_openai_subset
    python -m evaluation.judge_comparison --qrels data/judgments/openai_gpt55_batched/qrels_subset.json --output comparison/new_local_replay --allow-subset
    python -m evaluation.comparison_report --output comparison/new_local_replay

The comparison command requires a new output directory. It refuses a partial qrels file without the explicit subset flag. No API call occurs in the three commands above.
