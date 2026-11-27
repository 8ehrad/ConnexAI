# Stronger retrieval models and latency optimisation

The target is held-out nDCG@5 above 0.90. The two frozen annotation sets are evaluated independently. This extension retains the original corpus, query split and graded relevance definition. The main comparison uses the 76 held-out queries with GPT annotations. The original full-test evaluation remains in the results folder. Both judges use the same 76 test IDs; nDCG has 74 eligible queries under each. Recall eligibility is 68 for Jev and 70 for GPT.

| Configuration | Jev nDCG@5 | GPT nDCG@5 | GPT Recall@5 | p95 ms | Device |
|---|---:|---:|---:|---:|---|
| Qwen3 0.6B reranker GPU BF16 | 0.8775 | 0.9008 | 0.9345 | 2488.0 | mps |
| Qwen3 8B GPU Q4 | 0.8717 | 0.8786 | 0.9048 | 222.5 | Metal |
| Qwen3 4B GPU FP16 | 0.8569 | 0.8552 | 0.8833 | 180.7 | mps |
| Jina v5 small GPU FP16 | 0.8393 | 0.8513 | 0.8893 | 124.4 | mps |
| Qwen3 0.6B | 0.8260 | 0.8507 | 0.8845 | 270.8 | cpu |
| Qwen3 0.6B GPU FP16 | 0.8260 | 0.8507 | 0.8845 | 85.1 | mps |
| RRF hybrid | 0.7965 | 0.8233 | 0.8667 | 38.5 | cpu |
| Starter BGE-small INT8 | 0.7874 | 0.8182 | 0.8893 | 13.6 | cpu |
| Starter BGE-small | 0.7923 | 0.8172 | 0.8869 | 17.5 | cpu |
| BGE-base | 0.8001 | 0.8166 | 0.8583 | 42.9 | cpu |
| BGE-small + prefix | 0.7847 | 0.8095 | 0.8774 | 17.1 | cpu |
| MiniLM | 0.7524 | 0.7891 | 0.8845 | 8.5 | cpu |
| BM25 | 0.7062 | 0.7371 | 0.8143 | 0.1 | cpu |

## Target outcome

Under Jev, the highest nDCG@5 was 0.8775, from Qwen3 0.6B reranker GPU BF16. The 0.90 mean target was not reached. The 95% intent-bootstrap interval was [0.8255, 0.9191].
Under GPT-5.5, the highest nDCG@5 was 0.9008, from Qwen3 0.6B reranker GPU BF16. The 0.90 mean target was achieved. The 95% intent-bootstrap interval was [0.8473, 0.9406].

On the full original Jev test scope (89 queries; 87 with positive ideal gain), the best model was Qwen3 0.6B reranker GPU BF16, with nDCG@5 0.877 (95% intent-bootstrap interval 0.832–0.916). See all_scope_metrics.csv for each model and cutoff, and paired_vs_qwen06.csv for paired changes against the original quality leader.

![Independent judge frontiers](two_judge_pareto.png)

## Method and interpretation

Public checkpoints were pinned before evaluation. Model-specific task prefixes, pooling and normalisation follow the model cards. Embedding MPS configurations use the Mac GPU and FP16; the cross-encoder uses BF16 after an invalid FP16 run was excluded. The quantized 8B arm uses official Q4_K_M GGUF weights through a local Metal runtime; its latency includes the loopback transport and vector decoding. The reranker, if present, scores each query against all 20 articles with a cross-encoder and includes pair tokenisation and inference in latency. This is a different retrieval strategy from single-vector search.

CPU and GPU points represent different deployment configurations on the same Mac. The code records inference library versions, checkpoint revisions, precision and runtime. Latency uses all 89 original held-out queries, three serial shuffled passes (267 samples), with warm models and document indices. Quality uses the frozen annotation subset. The configurations are serially measured; no claim of serving concurrency is made.

The 8B Q4 result has no corresponding full-precision 8B control, so this experiment does not isolate quantization quality loss. The 0.6B acceleration control changes both precision and device, from FP32 CPU to FP16 MPS, while preserving all 89 held-out top-five rankings.

A follow-up checked reranking shortlist sizes 0, 5, 10 and 20 on only the 36 Jev calibration queries. K=0: mean nDCG@5 0.8781; K=5: mean nDCG@5 0.8677; K=10: mean nDCG@5 0.8630; K=20: mean nDCG@5 0.8521. K=0 means embedding-only ranking. The maximum calibration mean selected the shortlist, with smaller K breaking ties. Shortlist alternatives were not selected for test claims or a new end-to-end benchmark. See results/strong_models/shortlist_calibration.json. Paired reranker-versus-8B intervals are in reranker_vs_8b_embedding.csv.

The expanded shortlist was tested after earlier test results were observed. These results therefore describe an exploratory extension. Reaching the target on this dataset does not establish the same quality on fresh customer traffic. Labels, eligibility rules and evaluation K=5 were held fixed throughout the extension. The original Jev and GPT annotations remain separate.

## Evidence

The paired intent-bootstrap comparisons, per-query scores, judging differences and rejection analyses are in comparison/integrated_strong_models. New raw model runs are in results/strong_models/runs, and original runs are in results/runs. strong_config.json records the model configurations. The target verdict and budget table are saved beside this report.
