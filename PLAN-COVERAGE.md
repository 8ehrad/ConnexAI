# Plan coverage

[PLAN.md](PLAN.md) is the unedited plan as pasted. This table identifies how each workstream was implemented and where the evidence lives.

| Plan sections | Implementation and saved evidence |
|---|---|
| 1–4 · Objective, candidates and data | Original notebook retained byte for byte. Extraction preserves 20 articles and 42 utterances. Corpus notes document policy overlaps. The independent dataset adds 83 new questions, assigns provenance and intent families, and records the 36/89 split. See `data/`, `notebooks/original.ipynb` and `config.json`. |
| 5–7 · Jev, audit and judging pipeline | Fresh, exhaustive Jev run of 2,500 pairs, validated probabilities, bounded concurrency, timeout/retry policy, cache, frozen qrels and explicit human overrides. Separate random and targeted local audit strata, literal evidence verification and confusion matrices. See `data/judgments/` and `results/judge_agreement.csv`. |
| 8–10 · Retrieval, metrics and robustness | Four distinct dense checkpoints, original starter scoring, BM25, calibration-selected RRF and optional INT8. Exact rankings and raw scores, Hit, Recall, Precision, MRR and graded nDCG at four cutoffs. See `results/runs/`, `per_query_results.csv`, `category_summary.csv`, `paraphrases.csv` and `hard_negatives.csv` in `results/`. |
| 11–12 · Rejection and operational performance | Frozen threshold and coverage curves, false accepts and rejects, AUROC and AUPRC, author answerability sensitivity, offline index/setup metrics and per-stage online timing. The matched hybrid experiment reduces run-order timing drift. See `results/rejection_results.csv`, `latency_results.csv`, `matched_hybrid_summary.json` and `experiment_metadata.json`. |
| 13–16 · Uncertainty, optimisation and decision | 5,000 paired intent-family bootstrap draws, BGE-small CPU INT8, serialised weights and float32 index sizes, decision table and concrete failure cases. See `results/bootstrap_results.csv`, `budgets.csv`, `pareto_frontier.csv` and `failure_cases.json`. |
| 17–20 · Engineering, reproducibility and testing | Typed data structures, configuration-driven modules, CLI stages, pinned environment, offline replay, and 30 tests of ranking, retrieval, judging, statistics, separate annotation datasets, finite scores, atomic writes and input integrity. |
| 21–25 · Notebook, figures and final deliverables | Executed analysis notebook, 11 generated figures, README and exactly three slides in the prescribed sequence. The dominant plot on slide 2 is the quality–latency frontier. |
| 26–29 · Priorities and recorded limits | Essential experiments completed with measured outputs. The issues and optional experiments below delimit the recommendation. |

## Scope and verification limits

- The starter and prompted BGE-small use the same pinned weights. Each appears because the original and recommended query preprocessing differ.
- The 50 ms dense selection ceiling for RRF is an illustrative calibration choice. Separate held-out budget scenarios describe measured alternatives.
- A broad intent grouping kept explicit missing-context cases together in calibration. Their analysis is descriptive. The test set includes ambiguous utterances with the same single-turn input interface.
- Three existing blinded human grades were reused as authoritative on identical pairs. Twelve additional pairs remain ready for independent review. This sample is below the plan's target and cannot establish population reliability.
- The local secondary judge showed poor evidence fidelity. Its outputs are preserved for audit, and it contributed no gold overrides. The local pair sample does not support complete alternative qrels. A later independent GPT-5.5 run supplies all 20 article labels for 110 queries (76 test), enabling a separate matched judge comparison; 15 queries remain unannotated by GPT.
- CPU INT8 used the available QNNPACK backend. The extension adds measured MPS FP16 embedding configurations, official 8B Q4 Metal inference and a BF16 full-corpus cross-encoder. ONNX deployment, peak process memory, concurrent serving, parallel BM25/embedding, context-aware retrieval and reduced embedding dimensions remain outside the measured scope.
- The submission retains separately timed online stages and offline quantities. It does not include downstream generation timing or production load claims.

## Integrated extension

- `results/integrated/` combines the original eight configurations with a same-checkpoint GPU control, Qwen3 4B, official Qwen3 8B Q4, Jina v5 small and a Qwen3 0.6B cross-encoder. Original raw results and the initial 110-query judge comparison remain unchanged.
- Jev and GPT labels remain separate. The main side-by-side table uses the same 76 test queries under both judges, with metric eligibility recorded. Full original Jev scores use all 89 test queries in a separate table.
- `comparison/integrated_strong_models/` contains paired bootstrap results, independent judge agreement, per-query metrics and rejection sensitivity. New cutoffs use only the original 36 Jev calibration queries and stay fixed across judges.
- `STRONG-MODELS-PROTOCOL.md` records the candidate shortlist and numerical-stability amendment. Invalid reranker attempts are excluded and documented. The accepted implementation uses BF16, right padding, last-valid-token pooling and FP32 yes/no scoring.
- `results/strong_models/shortlist_calibration.json` compares candidate reranking depths using only Jev calibration labels. The unreranked 8B embedding won that comparison; unselected shortlist strategies receive no test-performance claims.
- The extended candidate shortlist follows inspection of earlier held-out results, so it is exploratory. Its mean target verdict is conditional on the frozen judge and small corpus, not a population-quality guarantee.
- `STRONG-MODELS-REPRO.md`, two environment locks, pinned checkpoint checksums and per-run configuration snapshots support replay and fresh measurements. The package contains no model weights or API credentials. Jina's source model uses CC-BY-NC-4.0.
