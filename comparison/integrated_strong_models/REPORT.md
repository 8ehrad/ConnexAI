# Retrieval results under a second relevance judge

This comparison uses the 110 fully annotated queries available from the 125-query dataset. It contains 76 of the original 89 held-out queries. The remaining queries have no secondary labels and are excluded from both sides of this comparison. The original full-test results remain separately available.

GPT-5.5 supplied 2,200 validated query–document labels in this subset. The same saved retrieval rankings were evaluated against the original frozen Jev labels and the GPT-5.5 labels. At K=5, the leading model was Qwen3 0.6B reranker GPU BF16 under the original annotations and Qwen3 0.6B reranker GPU BF16 under GPT-5.5. Qwen's nDCG@5 changed by +0.025.

## Annotation and comparison protocol

The secondary model was gpt-5.5-2026-04-23 with medium reasoning. Each request contained five queries and all 20 articles. Each query received a 0–3 label and short reason for every article. Positive labels required a supporting quote, verified against that article after whitespace normalisation. No retrieval rankings, scores, model identities, original Jev labels, or signed corrections were supplied to GPT-5.5. Query and article order used seeded shuffles.

Original article/query text, split, retrieval outputs, original calibration choices and latency observations were held fixed. The original benchmark uses three signed human overrides. The secondary dataset contains GPT-5.5 labels only. Full-corpus batched context differs from Jev's single-pair context, so changes reflect both the judge and the annotation protocol.

The run used 42 completed requests, including validation retries. Estimated successful-response cost was $ 7.73 at the recorded list rates.
Some validation retries were triggered by quote-formatting delimiters around literal evidence. After annotation ended, the validator was corrected to accept those delimiters only when the inner text matches the source. The saved labels and scores were not changed by that fix.

## Primary results

Each metric is a macro-average over its eligible held-out queries. nDCG includes queries with any positive ideal gain. Recall, hit rate, precision and MRR include queries with at least one grade 2–3 article. Eligibility can differ between judges.

| Retriever | Jev nDCG@5 | GPT nDCG@5 | Jev Recall@5 | GPT Recall@5 |
|---|---:|---:|---:|---:|
| BGE-base | 0.800 | 0.817 | 0.754 | 0.858 |
| BGE-small + prefix | 0.785 | 0.809 | 0.788 | 0.877 |
| BM25 | 0.706 | 0.737 | 0.764 | 0.814 |
| RRF hybrid | 0.797 | 0.823 | 0.796 | 0.867 |
| MiniLM | 0.752 | 0.789 | 0.787 | 0.885 |
| Qwen3 0.6B | 0.826 | 0.851 | 0.798 | 0.885 |
| Starter BGE-small | 0.792 | 0.817 | 0.798 | 0.887 |
| Starter BGE-small INT8 | 0.787 | 0.818 | 0.798 | 0.889 |
| Jina v5 small GPU FP16 | 0.839 | 0.851 | 0.825 | 0.889 |
| Qwen3 0.6B GPU FP16 | 0.826 | 0.851 | 0.798 | 0.885 |
| Qwen3 0.6B reranker GPU BF16 | 0.878 | 0.901 | 0.885 | 0.935 |
| Qwen3 4B GPU FP16 | 0.857 | 0.855 | 0.825 | 0.883 |
| Qwen3 8B GPU Q4 | 0.872 | 0.879 | 0.836 | 0.905 |

nDCG denominators are 74 for the original benchmark and 74 for GPT-5.5. Recall denominators are 68 and 70 respectively.

The original labels mark 150 held-out query–article pairs as substantially relevant, compared with 105 under GPT-5.5. The number of held-out queries with no grade 2–3 article is 8 and 6 respectively. Changing the relevant-document sets changes recall denominators as well as relevance gains.

![Quality by judge](quality_by_judge.png)

## Comparing identical eligible queries

The table below restricts each metric to queries eligible under both judges. Intervals use 5,000 paired bootstrap draws of the original intent families. Differences are GPT minus original Jev.

| Retriever | Metric | Original | GPT | Difference | 95% interval | Queries |
|---|---|---:|---:|---:|---|---:|
| BGE-base | ndcg@5 | 0.800 | 0.817 | +0.017 | [-0.033, +0.048] | 74 |
| BGE-base | recall@5 | 0.754 | 0.869 | +0.115 | [+0.043, +0.162] | 68 |
| BGE-small + prefix | ndcg@5 | 0.785 | 0.809 | +0.025 | [-0.001, +0.044] | 74 |
| BGE-small + prefix | recall@5 | 0.788 | 0.888 | +0.101 | [+0.043, +0.134] | 68 |
| BM25 | ndcg@5 | 0.706 | 0.737 | +0.031 | [+0.011, +0.051] | 74 |
| BM25 | recall@5 | 0.764 | 0.838 | +0.074 | [+0.019, +0.120] | 68 |
| RRF hybrid | ndcg@5 | 0.797 | 0.823 | +0.027 | [-0.000, +0.045] | 74 |
| RRF hybrid | recall@5 | 0.796 | 0.877 | +0.081 | [+0.022, +0.118] | 68 |
| MiniLM | ndcg@5 | 0.752 | 0.789 | +0.037 | [+0.009, +0.065] | 74 |
| MiniLM | recall@5 | 0.787 | 0.888 | +0.101 | [+0.050, +0.139] | 68 |
| Qwen3 0.6B | ndcg@5 | 0.826 | 0.851 | +0.025 | [-0.017, +0.055] | 74 |
| Qwen3 0.6B | recall@5 | 0.798 | 0.896 | +0.098 | [+0.046, +0.140] | 68 |
| Starter BGE-small | ndcg@5 | 0.792 | 0.817 | +0.025 | [+0.003, +0.042] | 74 |
| Starter BGE-small | recall@5 | 0.798 | 0.898 | +0.101 | [+0.057, +0.132] | 68 |
| Starter BGE-small INT8 | ndcg@5 | 0.787 | 0.818 | +0.031 | [+0.011, +0.049] | 74 |
| Starter BGE-small INT8 | recall@5 | 0.798 | 0.901 | +0.103 | [+0.053, +0.137] | 68 |
| Jina v5 small GPU FP16 | ndcg@5 | 0.839 | 0.851 | +0.012 | [-0.017, +0.035] | 74 |
| Jina v5 small GPU FP16 | recall@5 | 0.825 | 0.901 | +0.076 | [+0.030, +0.110] | 68 |
| Qwen3 0.6B GPU FP16 | ndcg@5 | 0.826 | 0.851 | +0.025 | [-0.017, +0.055] | 74 |
| Qwen3 0.6B GPU FP16 | recall@5 | 0.798 | 0.896 | +0.098 | [+0.046, +0.140] | 68 |
| Qwen3 0.6B reranker GPU BF16 | ndcg@5 | 0.878 | 0.901 | +0.023 | [-0.006, +0.048] | 74 |
| Qwen3 0.6B reranker GPU BF16 | recall@5 | 0.885 | 0.947 | +0.062 | [+0.015, +0.100] | 68 |
| Qwen3 4B GPU FP16 | ndcg@5 | 0.857 | 0.855 | -0.002 | [-0.053, +0.031] | 74 |
| Qwen3 4B GPU FP16 | recall@5 | 0.825 | 0.895 | +0.069 | [+0.026, +0.105] | 68 |
| Qwen3 8B GPU Q4 | ndcg@5 | 0.872 | 0.879 | +0.007 | [-0.041, +0.035] | 74 |
| Qwen3 8B GPU Q4 | recall@5 | 0.836 | 0.917 | +0.081 | [+0.037, +0.120] | 68 |

## Agreement and interpretation

On all held-out query–document pairs, the judges agreed on exact grade for 83.8% and the grade 2–3 relevance boundary for 95.9%. Quadratic-weighted Cohen's kappa was 0.793.

Among the 159 held-out pairs considered relevant by either judge, binary agreement was 60.4%. This focuses on pairs with positive evidence rather than pairs both judges call irrelevant.

![Grade confusion](judge_confusion.png)

A higher score under GPT-5.5 shows sensitivity to the labels. It does not by itself establish that either annotation set is correct. Review disagreements crossing the grade 1/2 boundary against the original article and customer intent. The three prior human checks are too few for a general judge-accuracy estimate.

The second dataset's document lists are sorted by grade. Within-grade ordering is treated as tied relevance for retrieval metrics. They are reference labels, while the saved encoder rankings remain the predictions being scored.

## Concrete policy disagreement

For q069, “Unlimited fair use cap?”, both judges graded d005 (Unlimited Data Fair Use Policy) as 3. Jev also graded d007 (EU Roaming) and d016 (Data Add-ons and Boosters) as 3, while GPT graded them 0. The source articles describe different conditions: the domestic Unlimited policy discusses a 650GB monthly threshold; the EU article discusses a 25GB roaming allowance; the booster article lists add-on sizes and validity. Qwen ranked those three articles first, second and third respectively. This example supports reviewing Jev's overly broad relevance assignments, while keeping the model's actual retrieval mistakes visible.

## Scope limits

The run ended after 22 of the 25 seeded batches because API credit was exhausted. The user chose to complete the analysis on the 110 available queries. All 20 articles have validated labels for every included query. Fifteen queries remain unannotated by GPT and are absent from both sides of this comparison. The subset is the completed prefix of the planned shuffled batches and can change estimates relative to the original full test set. Intervals are conditional on this available subset and the two sets of judgments.

Jev's marginal labels and GPT's exclusions can both require review. The inspected policy example identifies a relevance problem, while the full 2,200 pairs have not been independently human-adjudicated. The secondary model and full-corpus batching are two changes in the annotation method, which prevents attributing every difference to the model alone.

## Evidence files

- primary_side_by_side.csv contains primary metrics and both query denominators.
- summary.csv and per_query.csv contain all metrics at K=1,3,5,10.
- common_query_comparison.csv contains paired changes on shared eligible queries.
- model_vs_starter.csv tests each existing model against the starter under each judge.
- system_ranking.csv records Kendall's tau-b between model orderings.
- grade_disagreements.csv and review_priority.json provide evidence for human review.
- rejection_frozen_thresholds.csv re-scores the original acceptance decisions.
- manifest.json records annotation paths and original file checksums.

The original results remain in the results folder. This comparison and all secondary annotations have their own paths recorded in the manifest.
