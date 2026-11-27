Stronger model extension
Primary objective: held-out nDCG@5 > 0.90, reported independently for the original Jev labels and frozen GPT subset.
Fixed data: unchanged 20 articles, unchanged 125 queries, original split and qrels.
Candidate shortlist: Qwen3 Embedding 4B FP16 MPS, Qwen3 Embedding 8B Q4_K_M Metal, Jina v5 small retrieval adapter FP16 MPS.
Acceleration control: Qwen3 Embedding 0.6B FP16 MPS versus existing FP32 CPU run.
Additional quality experiment if embeddings fall short: Qwen3 Reranker 0.6B on the same article corpus.
All revisions are pinned. Query instructions follow model cards. No new judge calls.
Quality and throughput settings will not be tuned against held-out query labels.
Calibration summaries can select a practical deployment candidate. Test targets will be reported as achieved or missed.
Different precisions and runtimes will appear explicitly in result names and metadata.
The original result tables and two annotation sets are preserved.

Execution amendment, 27 November 2026: The reranker produced non-finite scores under FP16 and under the initial BF16 left-padded configuration. Both attempts are excluded. The valid retry uses a BF16 backbone, right padding, last-valid-token pooling, and FP32 yes-minus-no head scoring. Batch size 10 was selected by median latency on four calibration queries, with no relevance labels. Immediate finite-score validation guards every request. The target, labels, article texts, test query IDs and K remain fixed.
