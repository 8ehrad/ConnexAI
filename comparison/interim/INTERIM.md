# Interim judge comparison — incomplete annotation

OpenAI returned credit_balance_exhausted after 7 batches passed validation. These cover 35 of 125 queries and 700 of 2,500 pairs. Only 24 held-out queries have complete secondary labels so far.

The figures below evaluate the same saved retrieval rankings and the same completed held-out queries under both judges. Each metric uses the intersection of queries eligible under both annotation sets. They are preliminary subset results and should not replace the original full-test scores or be treated as a complete independent evaluation.

| Retriever | Jev subset nDCG@5 | GPT subset nDCG@5 | Jev subset Recall@5 | GPT subset Recall@5 |
|---|---:|---:|---:|---:|
| bge-base | 0.766 | 0.803 | 0.670 | 0.797 |
| bge-small | 0.774 | 0.797 | 0.699 | 0.812 |
| bm25 | 0.753 | 0.786 | 0.736 | 0.830 |
| hybrid | 0.814 | 0.853 | 0.732 | 0.848 |
| minilm | 0.771 | 0.814 | 0.721 | 0.833 |
| qwen | 0.826 | 0.837 | 0.736 | 0.812 |
| starter | 0.793 | 0.829 | 0.736 | 0.862 |
| starter_int8 | 0.783 | 0.823 | 0.710 | 0.848 |

Shared eligible query counts are 24 for nDCG and 23 for recall. Full denominators and own-eligible results are in same_query_subset.csv.

On this completed held-out subset, exact grade agreement is 82.7% and binary relevance agreement is 96.0%. Quadratic-weighted kappa is 0.811.

GPT-5.5 received five queries and all 20 articles per request, with the same 0–3 rubric and verified supporting quotes for positive grades. It received no original judgments or retrieval outputs. Full-corpus context differs from Jev's single-pair context. This is an additional methodological difference when interpreting disagreement.

There are 12 recorded completed responses, including validation retries, with an estimated list-price token cost of $ 2.17. This estimate uses reported token usage and can differ from the account's billing balance.

Completed validated batches and raw attempts are preserved for resumption. The original Jev data and full-test result files retain their original checksums.
