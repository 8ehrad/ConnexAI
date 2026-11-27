# Embedding evaluation for live customer calls

Start with [the final three-slide presentation](presentation/findings.pptx), then [the executed analysis notebook](notebooks/evaluation_analysis.ipynb). The presentation covers the data, quality versus measured retrieval latency, and a conditional model recommendation with limitations.

The slide deck uses the complete original Jev test scope. Qwen3 8B Q4 led the embedding models at 0.875 nDCG@5 and 0.844 Recall@5, with 223 ms warm p95 latency. The independent second-judge analysis is documented in the notebook and separate result files.

The package contains the original notebook and data, evaluation code, frozen annotations, recorded rankings and timings, tests, pinned requirements and the supplied plan. Historical presentations under `presentation/archive/` accompany the preserved earlier experiments. Use `presentation/findings.pptx` for the final presentation.

For setup and replay instructions see [STRONG-MODELS-REPRO.md](STRONG-MODELS-REPRO.md). Model weights require a separate download. Replaying the saved evidence requires no judge API calls.

The **Jev-only presentation** introduces the evaluation data, compares six selected configurations on a quality-versus-latency line graph with an illustrative Pareto area, and closes with the model choice and limitations. It uses the original 89 test queries (87 eligible for nDCG and 80 for Recall). The independent judge comparison remains in the notebook.

**The stronger-model extension reaches 0.9008 nDCG@5 under GPT-5.5, and 0.8775 under Jev.** Both are from the Qwen3 0.6B cross-encoder scoring all 20 articles, at **2,488 ms p95**. The GPT 95% intent-bootstrap interval is **0.8473–0.9406**, so the narrow mean exceedance is exploratory. The paired gain over the 8B embedding includes zero under both judges.

Among embeddings, **Qwen3 8B Q4_K_M** leads at **0.8786 GPT / 0.8717 Jev nDCG@5 and 223 ms p95**. Calibration favors that embedding without reranking. The original 0.6B checkpoint's GPU FP16 control preserves every test top-five ranking and lowers p95 from 271 ms to 85 ms.

- **[Current integrated report](results/integrated/REPORT.md)** and [all-model results](results/integrated/model_summary.csv).
- **[Final three-slide presentation](presentation/findings.pptx)**, with nDCG@5 and Recall@5 on one Jev line graph. The reviewed export is `presentation/findings.pptx`.
- **[Executed analysis notebook](notebooks/evaluation_analysis.ipynb)**, with the extension first and initial results preserved below.
- **[Reproduction guide](STRONG-MODELS-REPRO.md)**; `python -m evaluation.cli integrated-report` rebuilds the integrated evidence without model inference or API calls.
- **[Original plan](PLAN.md)** and [coverage](PLAN-COVERAGE.md).

The primary comparison uses the **same 76 test query IDs** under each frozen judge (74 eligible for nDCG; Recall uses 68 Jev / 70 GPT queries). Full original Jev results use all 89 test queries in a separate table. Neither annotation set replaces the other. The extension adds three embedding checkpoints, a GPU control and a cross-encoder to the original eight configurations. All **30 tests pass**, the analysis notebook executes, and the original 36 protected evidence files and supplied plan remain unchanged. No additional paid judge calls were made.

The candidate expansion followed inspection of earlier test results. Use these findings to choose a fresh validation experiment, rather than claiming production quality above 0.90. Public weight revisions, environment versions, invalid-run exclusions and source checksums are recorded. Jina's source model carries CC-BY-NC-4.0; weights and API credentials are excluded from the submission archive.

## Initial CPU experiment, preserved

**Independent judge comparison.** See [the separate 110-query comparison](comparison/jev_vs_gpt55_110_queries/REPORT.md) for GPT-5.5 versus the original Jev annotations. The original benchmark below retains its full-test results.

**A BGE-small INT8 pilot is the best latency-first candidate to validate on serving hardware.** In this run it scored **0.797 nDCG@5 at 13.6 ms p95**, against **0.801 at 17.5 ms** for the starter. The paired difference was −0.004 (95% interval −0.022 to +0.010). Qwen delivered the highest nDCG@5, **0.832 at 270.8 ms**. The starter and Qwen each found a grade 2–3 article in the top five on 79 of 80 eligible held-out queries.

The actual constraints for a production pilot are still open. Use the measured budget table below as a starting point and validate answerability before supplying evidence to the conversational model.

- **[PLAN.md](PLAN.md)** is the exact plan supplied for this rebuild.
- **[Evaluation notebook](notebooks/evaluation_analysis.ipynb)** examines the saved measurements, failure cases and conclusions.
- **[Initial CPU decision brief](presentation/archive/initial-cpu-findings.pptx)** covers the method, frontier and pilot decision.
- **[Plan coverage](PLAN-COVERAGE.md)** maps requirements to artifacts and records scope limits.

## How the evaluation works

`prepare-data` → `annotate` → `audit` → `freeze` → `benchmark` → `evaluate` → `report`

`evaluation/` holds reusable modules and the command-line entry point. `config.json` records model revisions, prompt prefixes, precision, lexical and fusion parameters, timing settings, the calibration objective, ranking depth, judge settings and random seeds. `data/` holds inputs and annotation artifacts. `results/` contains complete rankings, timing samples and derived tables. `figures/` contains rendered plots. Inputs were sent only to the authorised TypeSafe Jev and OpenAI annotation services. Embedding and cross-encoder inference runs locally; public model downloads contain no evaluation inputs.

### Dataset

The original notebook is retained byte for byte. The preparation command extracts the 20 document strings and 42 utterance strings from Python literals without executing notebook cells. It keeps their order, assigns stable IDs and retains the original notebook outputs. The articles contain 186–204 whitespace-delimited words (median 198). They cover support hours, contracts and billing, voicemail and account security, roaming, plans, number porting, device loss, coverage and complaints. See [corpus notes](data/corpus_notes.md).

I authored 83 additional customer utterances for this rebuild using the corpus and policy contrasts. Voicemail, early termination, domestic fair use and pausing each have controlled variants. Extra queries cover precise product identifiers, abbreviated codes, near-miss policies, off-topic requests, corrections, partial requests, ASR-style text and multilingual wording. Each row records provenance, one intent family, categories, author-assessed answerability and conversation history. History is empty because the starter takes a single turn. The author assessment is about answerability of the turn. The independent Jev rubric is about the usefulness of an article.

There are **36 calibration and 89 held-out queries**. Families are disjoint, so alternative phrasings of the same intent stay together. Related policies and compound queries can share topics across splits. The broad context-dependent group landed in calibration. Its separate descriptive table shows missing-context behaviour, and the held-out ambiguous category remains available. A deliberate challenge mix does not represent production frequencies.

### Relevance annotation and audit

Jev 1.14.0 scored every one of the 2,500 pairs independently using its ordered Score primitive. Grade 0 means irrelevant. Grade 1 means topical with little evidence. Grade 2 means substantial but incomplete. Grade 3 means sufficient. The judge receives utterance, empty conversation history and article. Retriever ranks, scores and synthetic source information are absent from requests. TypeSafe responses record the full distribution, grade mode, expected grade, substantial-relevance probability, max probability, entropy, uncertainty flags, token usage and latency. Lower grade breaks an exact probability tie. The run reported 1.85 million input tokens and an estimated **$0.0775** at list price. Its 113-second annotation wall time includes network and bounded parallelism. These costs are offline. [TypeSafe Score documentation](https://docs.typesafe.ai/primitives/score) · [TypeSafe pricing](https://docs.typesafe.ai/models)

The cache hashes input text, history, provider, endpoint, model and rubric. Each record is validated before atomic write. The adapter uses a fixed endpoint, bounded timeouts, exponential backoff and retryable status handling. Incomplete or stale annotations fail freeze. Gold grades use Jev's highest-probability grade with authoritative signed human overrides. Three previously blinded user judgments were tied to the identical original query–article pairs and applied as signed grades. Keep the machine probabilities and the frozen relevance labels as separate evidence.

The independent Llama 3.2 audit used a local Ollama model with cloud features disabled. It returned an intent, grade, rationale, quote and uncertainty for each pair in a 24-pair uniform random sample, a 24-pair difficult sample and 12 additional prespecified pairs. The random audit matched Jev on binary relevance for **5/24**, and only **4/24** evidence fields passed validation. The difficult sample matched on **2/24**. Treat that model as an unreliable verifier for this corpus. Reports include confusion matrices and weighted kappa by stratum. The signed human grades agree with the fresh Jev run on all three binary decisions and two exact grades. That sample supports individual corrections and leaves population-level judge reliability unresolved. A representative multi-reviewer audit is the highest-priority follow-up. The secondary sample leaves whole query rankings incomplete, so system-rank agreement against that judge was deferred.

### Retrieval and timing

Three pinned English checkpoints, Qwen and BM25 all use the same full articles and exact search. The two BGE-small arms share weights but differ in query preprocessing and score policy. The starter arm runs plain encode and dot product. The challenger uses the BGE retrieval instruction with normalised cosine. MiniLM uses packaged mean pooling and normalisation. BGE uses packaged CLS pooling and normalisation. Qwen uses the task instruction, last-token pooling and normalisation. All documents omit query instructions and use the shipped token limits. Model parameters, dimensionality, weight bytes, serialised state size, index bytes, maximum length and observed query lengths appear in the saved metadata. Any longer input is truncated by its packaged tokenizer. [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [BGE-small model card](https://huggingface.co/BAAI/bge-small-en-v1.5) · [BGE-base model card](https://huggingface.co/BAAI/bge-base-en-v1.5) · [Qwen model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)

BM25 uses case-folded Unicode word tokens, positive IDF, k1 = 1.2 and b = 0.75. Ties in all rankings follow document order. RRF accepts the full dense ranking and the BM25 ranking of lexical matches. The dense candidate maximises calibration nDCG@5 under an illustrative 50 ms calibration p95. Calibration selected **BGE-base** and RRF constant **5** from `{60, 20, 5}`. Exact search is appropriate for 20 full articles. A larger corpus warrants a recall-versus-latency check of an approximate index.

Each arm preloads its model, builds or loads its document index, warms on 12 queries and measures three seeded shuffled passes at batch size one. No query cache is used. The main summary contains 267 held-out timing observations per arm on a 12-core Apple M4 Pro with 24 GB RAM and four PyTorch threads. Stages are preprocessing, query embedding, dense search, BM25, fusion and rank materialisation. Offline indexing and model loading have their own timings. P99 has only a few observations in its tail. These are warm local retrieval measurements. Speech transcription, networking, model startup, downstream generation and load effects are outside the online figures.

### Metrics and decision

nDCG@5 is primary, with gains 0, 1, 3, 7 and logarithmic discounts. Its test denominator is 87 (positive ideal gain). The binary metrics use grades 2–3 and 80 eligible test counts. Reported retrieval metrics include Hit, Recall, Precision, MRR truncated at K, and nDCG at K = 1, 3, 5 and 10. Precision divides by the requested depth capped at corpus size. Retrieved word counts estimate context size. The sensitivity tables show strict, standard, lenient and experimental expected-gain nDCG. Soft nDCG is a normalised expected-gain ranking score and is distinct from the expectation of discrete nDCG.

The 5,000-replicate paired bootstrap samples whole intent families, preserving query alignment and weighting by the sampled query count. Intervals are conditional on this corpus and frozen judgments. Multiple comparisons and small categories are exploratory.

| Illustrative envelope | Best measured nDCG@5 under the budget | Practical implication |
|---|---|---|
| 1 ms | BM25 | Lexical floor and lowest latency |
| 10 ms | MiniLM | Lightweight dense option |
| 25 ms | Starter BGE-small | INT8 reaches within 0.004 of the starter while cutting 3.9 ms from measured p95 |
| 50–200 ms | BGE-base | Gain over the starter is small relative to its paired interval |
| 350 ms | Qwen3 0.6B | Best quality in this experiment, with a larger runtime cost |

BGE-base + BM25 scored 0.797 nDCG@5, a −0.010 change against BGE-base (95% interval −0.049 to +0.027). The interleaved timing check measured 39.9 ms dense p95 and 41.1 ms hybrid p95, using shared weights and 267 observations per arm. Fusion helped on the explicit PAC variant by promoting another useful article and hurt the paraphrased transfer-code variant by mixing in inferior sources. Keep the dense path for this pilot. Revisit lexical fusion if a larger corpus and more exact-identifier traffic change the value of lexical hits.

Rejection uses the highest per-model cutoff accepting at least 90% of calibration queries with a grade 2–3 article. Dense uses the strongest similarity, BM25 its top score and hybrid its dense component’s score. The INT8 threshold accepted **7 of 9** held-out queries without substantial evidence. It also rejected 9 of 80 with substantial evidence. Author-assessed unanswerable cases are shown separately, along with partial and ambiguous categories. The limited separation warrants a clarification or supported-answer check before generation.

The INT8 arm uses CPU QNNPACK dynamic quantisation for linear layers, then separately embeds the corpus. It reduced the saved state from about 134 MB to 69 MB and retained a float32 index. This is a serialised-weight comparison. Process peak memory and ONNX timing were outside the run. QNNPACK emitted a reduce-range warning, so measure the export and backend on the target stack.

### Reproduce locally

Run from the extracted project directory. Python 3.11 and the macOS arm64 dependency versions are in the lock file.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m evaluation.cli prepare-data
python -m unittest discover -s tests -v
python -m evaluation.cli freeze
python -m evaluation.cli audit
python -m evaluation.cli evaluate --replay
python -m evaluation.cli report
```

The replay path rebuilds reports from the frozen labels and raw runs without contacting any provider or loading an embedding model. For a new measurement, copy the project and run the following. The public weight downloads are pinned in configuration.

```sh
python -m evaluation.cli download
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=1
python -m evaluation.cli benchmark
python -m evaluation.cli benchmark --model starter --int8
python -m evaluation.cli evaluate
python -m evaluation.compare_latency
python -m evaluation.cli report
```

Set `TYPESAFE_API_KEY` in the environment only for new, authorised TypeSafe calls, then run `python -m evaluation.cli annotate`. The delivered Jev cache is populated and can replay without a credential. To repeat the local audit, run `OLLAMA_HOST=127.0.0.1:11438 OLLAMA_NO_CLOUD=1 ollama serve` with the configured model installed and run `python -m evaluation.cli audit --local-audit`. Signed grades belong in `data/judgments/human_review.csv`. To use them in the primary evaluation, record the authorisation and reason in `human_overrides.json`, freeze, and regenerate reports. A changed calibration choice requires a fresh hybrid run.

### Production validation

Benchmark the shortlisted model on serving hardware with representative concurrency. Sample real customer transcripts and expand independent human review, especially around grade 1 versus 2 and absent context. Test an explicit fallback gate using downstream answer support and track model errors, latency and clarification rate.
