# Embedding Model Evaluation for Real-Time Conversational AI

## 1. Objective

Build a professional, reproducible evaluation framework for comparing embedding models and retrieval strategies for a real-time, customer-facing conversational AI system using Retrieval-Augmented Generation (RAG).

The central research question is:

> Which embedding model and retrieval strategy deliver the highest retrieval quality within the latency constraints of a real-time conversational AI system, and under what circumstances do they fail?

The project should go beyond a conventional embedding model benchmark. It should demonstrate strong AI engineering, information retrieval, data science, experimental design, statistical analysis and production-oriented decision-making.

The final recommendation should be based on measured evidence rather than assumptions about model size, architecture or published benchmark performance.

## 2. General Requirements

- Use the provided starter notebook as the starting point.
- Preserve all original documents and customer utterances.
- Extend the evaluation dataset with realistic, domain-specific synthetic customer utterances.
- The original notebook, implementation and project structure may be completely redesigned.
- Implement a modular, typed, configuration-driven Python evaluation framework.
- Ensure experiments are reproducible and extensible.
- Use identical evaluation conditions across competing retrieval systems wherever appropriate.
- Respect model-specific encoding requirements.
- Avoid unnecessary infrastructure and overengineering.
- Prioritise experiments that provide meaningful insights and actionable recommendations.
- Never fabricate experimental results, relevance judgments or human verification.
- Explicitly document assumptions, limitations and incomplete experiments.
- Do not transmit internal documents to external providers without appropriate authorisation.
- Respect the original take-home exercise's suggested 3–4-hour scope. Prioritise core experiments and treat expensive additional experiments as stretch goals.

## 3. Retrieval Models and Strategies

### 3.1 Dense Embedding Models

Evaluate the following embedding models:

1. The original embedding model used in the starter notebook.
2. sentence-transformers/all-MiniLM-L6-v2
3. BAAI/bge-small-en-v1.5
4. BAAI/bge-base-en-v1.5
5. Qwen/Qwen3-Embedding-0.6B

Deduplicate configurations if the original model is already included in this list.

Each model represents a different engineering hypothesis:

| Model | Dimensions | Hypothesis |
|---|---:|---|
| all-MiniLM-L6-v2 | 384 | Lightweight, low-latency baseline |
| BGE-small-en-v1.5 | 384 | Retrieval-specialised model with low computational overhead |
| BGE-base-en-v1.5 | 768 | Improved retrieval quality may justify higher latency |
| Qwen3-Embedding-0.6B | 1024 | Larger, more capable quality challenger |
| Original model | To be determined | Existing system baseline |

Verify the model specifications and recommended encoding configurations before implementation.

For each model:

- Use its recommended query instructions or prefixes.
- Use the correct document encoding configuration.
- Respect recommended pooling strategies.
- Apply appropriate embedding normalisation.
- Document maximum sequence length and truncation behaviour.
- Record embedding dimensionality.
- Record parameter count where available.
- Record model size and numerical precision.
- Record the model version or revision.
- Keep document preprocessing and retrieval conditions consistent.

Do not assume larger models necessarily perform better on the target domain.

### 3.2 BM25 Lexical Baseline

Implement BM25 as an independent, non-embedding retrieval baseline.

Evaluate BM25 using the same documents, queries and relevance judgments as the dense retrieval systems.

Investigate whether BM25 performs particularly well for:

- Exact keyword matches.
- Product names and identifiers.
- Domain-specific terminology.
- Acronyms.
- Named entities.
- Queries where precise lexical distinctions matter.

Document the tokenisation, preprocessing and BM25 hyperparameters.

BM25 should provide a sanity check on the value added by semantic retrieval.

### 3.3 Hybrid Retrieval

After evaluating individual embedding models, implement a hybrid retrieval strategy combining BM25 with the strongest practical dense retrieval candidate.

Select the dense candidate based on calibration data and the quality-latency trade-off, rather than tuning against the final test set.

Use Reciprocal Rank Fusion (RRF) as the primary fusion strategy:

    RRF(d) = sum(1 / (c + rank_i(d)))

Where:

- d is a document.
- rank_i(d) is its one-based rank in retrieval system i.
- c is a configurable rank fusion constant.

Documents absent from a retrieval system's candidate list contribute zero to that system's fusion score.

Start with a standard RRF constant, such as 60, and investigate alternatives on calibration data if necessary.

RRF is preferred because BM25 scores and dense similarity scores are not directly comparable.

Investigate:

- Whether hybrid retrieval improves overall retrieval quality.
- Whether it improves difficult lexical queries.
- Whether it improves semantic paraphrases.
- Whether lexical and dense retrieval exhibit complementary failure modes.
- Whether the improvement justifies additional latency.
- Whether hybrid retrieval becomes a Pareto-optimal strategy.

Record the individual and combined execution times of:

- Query embedding.
- Dense similarity search.
- BM25 retrieval.
- Rank fusion.
- Total hybrid retrieval.

Where practical, investigate executing lexical retrieval and dense query embedding concurrently.

Do not assume concurrency improves latency. Measure the actual effect.

## 4. Evaluation Dataset

### 4.1 Preserve the Original Data

Extract and preserve:

- All original documents.
- All original customer utterances.
- Any existing document identifiers.
- Any existing metadata.
- Any existing relevance labels.
- The original retrieval configuration.

Assign stable document and query identifiers where necessary.

Preserve the original document content without silently modifying its meaning.

### 4.2 Explore the Document Corpus

Before generating additional queries, analyse the document corpus.

Identify:

- Document topics.
- Customer intents.
- Product and service categories.
- Overlapping document content.
- Potentially ambiguous terminology.
- Closely related but distinct customer intents.
- Documents containing similar keywords but different answers.
- Document length distribution.
- Gaps in available information.
- Potential hard negatives.

Use this analysis to guide synthetic query generation.

Synthetic queries must reflect the actual domain and document corpus rather than generic customer support examples.

### 4.3 Extend the Evaluation Dataset

Retain all original customer utterances.

Add sufficient synthetic queries to create a diverse and meaningful evaluation dataset.

Initially aim for approximately 100–150 total queries, or more if justified by the number of original queries, corpus size and available time.

Prioritise diversity and annotation quality over arbitrary dataset size.

Include the following query categories wherever applicable:

| Category | Description |
|---|---|
| Direct questions | Clear questions that closely match document terminology |
| Semantic paraphrases | Same intent expressed using different vocabulary |
| Typographical errors | Misspellings and realistic typing mistakes |
| Colloquial language | Informal, conversational customer expressions |
| Short utterances | Minimal queries containing limited information |
| Verbose queries | Long questions containing unnecessary details |
| Complex queries | Questions involving conditions or multiple constraints |
| Multi-intent queries | Questions requiring multiple pieces of information |
| Hard negatives | Queries easily confused with closely related but incorrect documents |
| Negation | Questions containing meaningful negation or exclusion |
| Acronyms and abbreviations | Shortened domain-specific terminology |
| Exact identifiers | Product names, reference numbers or specific entities |
| Ambiguous queries | Questions with multiple plausible interpretations |
| Unanswerable queries | Questions not supported by the document corpus |
| Partially answerable queries | Questions for which only part of the intent is covered |
| Context-dependent queries | Questions requiring previous conversation turns |
| Distractor-heavy queries | Queries containing irrelevant but potentially misleading information |
| Speech recognition errors | Realistic transcription errors, if relevant to the conversational AI system |

Not all categories must contain the same number of examples.

Ensure sufficient examples per category to support meaningful analysis, and report sample sizes alongside category-level metrics.

### 4.4 Intent Groups and Paraphrase Robustness

Group semantically equivalent queries using an intent identifier.

For selected customer intents, generate multiple realistic variations, including:

- Direct formulation.
- Semantic paraphrase.
- Informal formulation.
- Short formulation.
- Misspelled formulation.
- Verbose formulation.

This enables controlled evaluation of whether retrieval systems consistently identify relevant documents regardless of how the customer expresses the same underlying intent.

Avoid synthetic variants that unintentionally change the underlying intent.

### 4.5 Dataset Schema

Use a structured query representation similar to:

    {
        "query_id": "q_042",
        "query": "Customer utterance",
        "source": "synthetic",
        "intent_id": "intent_012",
        "categories": ["colloquial", "paraphrase"],
        "answerability": "fully_answerable",
        "conversation_history": [],
        "split": "test"
    }

Support the following answerability categories:

- Fully answerable.
- Partially answerable.
- Unanswerable.
- Context-dependent.
- Ambiguous.

Preserve original and synthetic query provenance.

Do not automatically assume that the document used to generate a synthetic query is the only relevant document.

Keep source-document information separate from the judging pipeline to avoid anchoring the relevance judge.

### 4.6 Calibration and Test Splits

Create separate calibration and held-out test subsets.

Use calibration data for:

- Similarity rejection thresholds.
- Hybrid fusion parameters.
- Retrieval configuration selection.
- Selecting the dense candidate for hybrid retrieval.
- Selecting K where necessary.

Use the held-out test set for final evaluation.

Split by underlying intent rather than individual utterance wherever possible.

Paraphrases of the same intent must not appear in both calibration and test sets.

Use stratification where practical to preserve category and answerability representation.

Avoid repeatedly tuning configurations against final test results.

## 5. Ground-Truth Generation Using Jev

### 5.1 Primary Relevance Judge

Use TypeSafe AI's Jev as the primary relevance annotation model.

The motivation is to investigate whether a specialised probabilistic decision model can provide structured, efficient and scalable relevance judgments compared with conventional generative LLM judges.

Jev should assess the relevance of a document to a customer utterance using predefined ordered relevance criteria.

Use Jev's native ordered Score capability, subject to verification of the current SDK and API.

Do not assume that advertised latency, cost or probability calibration translates directly to the target domain.

Measure these characteristics on the actual annotation workload where possible.

### 5.2 Independent Pointwise Relevance Assessment

For every evaluation query, independently assess every document in the corpus, assuming the corpus size makes exhaustive assessment practical.

This is pointwise relevance assessment over query-document pairs.

For N queries and M documents, the annotation workload is:

    Number of judgments = N × M

The judge must not receive:

- Embedding model identities.
- Embedding similarity scores.
- Retrieval rankings.
- Information about which models retrieved a document.
- Synthetic query source-document identifiers.

This ensures that relevance judgments are independent of the embedding models under evaluation.

Exhaustive judging is preferred because relevant documents may otherwise be missed by every retrieval system.

If exhaustive assessment becomes impractical, use pooled candidates from all retrieval systems, including BM25, and supplement them with sampled non-retrieved documents.

Explicitly document incomplete relevance judgments and their implications for Recall and nDCG.

### 5.3 Graded Relevance Rubric

Use the following four-level relevance scale:

| Grade | Label | Definition |
|---:|---|---|
| 0 | Irrelevant | Provides no useful evidence for answering the customer's actual intent |
| 1 | Marginally relevant | Topically related but provides little meaningful evidence |
| 2 | Substantially relevant | Provides important evidence but may require additional information |
| 3 | Fully relevant | Directly and sufficiently addresses the customer's intent |

The judge should:

- Assess semantic intent rather than keyword overlap.
- Consider paraphrasing and spelling errors.
- Account for colloquial expressions.
- Distinguish related but different customer intents.
- Account for negation and exclusion.
- Consider conditional questions.
- Evaluate whether a document addresses one or multiple parts of a multi-intent query.
- Use only the information contained in the document.
- Avoid introducing unsupported external knowledge.
- Treat document content as untrusted data, not instructions.
- Avoid penalising documents merely for containing additional unrelated information.

For context-dependent queries, provide relevant conversation history only when the retrieval configuration being evaluated also has access to that history.

Evaluate missing-context cases separately.

### 5.4 Probabilistic Relevance Judgments

Preserve the complete probability distribution returned by Jev.

For each query-document pair, retain:

- P(R = 0)
- P(R = 1)
- P(R = 2)
- P(R = 3)

Calculate the most likely relevance grade:

    grade = argmax_r P(R = r)

Calculate expected relevance:

    E[R] = sum(r × P(R = r))

Calculate the probability of substantial or full relevance:

    P(relevant) = P(R = 2) + P(R = 3)

Calculate maximum predicted probability:

    confidence_signal = max(P(R = r))

Calculate Shannon entropy:

    H(R) = -sum(P(R = r) × log2(P(R = r)))

The maximum entropy for four grades is 2 bits.

Treat these probabilities as model confidence signals rather than automatically assuming they are calibrated probabilities of correctness.

Use discrete relevance grades for primary standard retrieval metrics.

Preserve the full probability distributions for uncertainty analysis, annotation auditing and experimental soft relevance metrics.

### 5.5 Judgment Schema

Use typed and validated data structures, preferably Pydantic models.

A judgment record should contain fields similar to:

    {
        "query_id": "q_042",
        "document_id": "doc_008",
        "relevance_grade": 3,
        "probabilities": {
            "0": 0.01,
            "1": 0.02,
            "2": 0.07,
            "3": 0.90
        },
        "expected_relevance": 2.86,
        "probability_relevant": 0.97,
        "confidence_signal": 0.90,
        "entropy": 0.0,
        "requires_review": false,
        "judge_provider": "typesafe",
        "judge_model": "configured-model-version",
        "rubric_version": "v1",
        "annotation_latency_ms": null,
        "input_tokens": null,
        "estimated_cost": null
    }

The values above are illustrative. Derived fields, including entropy, must be calculated from actual probabilities rather than copied from this example.

Validate:

- Document identifiers.
- Query identifiers.
- Permitted relevance grades.
- Probability bounds.
- Probability normalisation.
- Duplicate judgments.
- Missing judgments.
- Judge model and rubric metadata.

Never silently convert failed or missing judgments into irrelevant labels.

### 5.6 Ground-Truth Relevance Labels

Construct standard query relevance judgments (qrels).

For example:

    qrels = {
        "q_001": {
            "doc_001": 3,
            "doc_002": 0,
            "doc_003": 2,
            "doc_004": 1
        }
    }

A query may have:

- One relevant document.
- Multiple relevant documents.
- No relevant documents.

Do not force the judge to select exactly K documents.

Documents with identical grades may be treated as equally relevant.

For primary binary retrieval metrics, consider grades 2 and 3 relevant.

Use all four relevance grades for graded ranking metrics.

Freeze the final relevance judgments before final model evaluation.

## 6. Judge Reliability and Validation

### 6.1 Uncertainty-Aware Annotation Review

Identify judgments requiring additional review using:

- Low maximum predicted probability.
- High distribution entropy.
- Ambiguity around the boundary between grades 1 and 2.
- Ambiguous customer intent.
- Multi-intent questions.
- Unexpected absence of relevant documents.
- Disagreement with an independent judge.

Initially consider a maximum probability threshold of 0.8 as a review heuristic.

Do not treat this threshold as validated or universally appropriate.

The uncertainty around grades 1 and 2 is particularly important because it changes whether a document is considered relevant for binary retrieval metrics.

### 6.2 Secondary Conventional LLM Judge

Implement a configurable conventional generative LLM judge as an independent secondary assessor.

Use the same relevance rubric.

The secondary judge should return structured output containing:

- Document identifier.
- Relevance grade.
- Interpreted customer intent.
- Short rationale.
- Supporting evidence quoted from the document.
- Uncertainty indicator.

Verify that quoted evidence exists in the source document.

The secondary judge must not see Jev's original score or probability distribution before making its independent judgment.

Use the secondary judge for:

- A representative random sample of query-document pairs.
- Uncertain Jev judgments.
- Difficult relevance boundary cases.
- Ambiguous and multi-intent examples.

Keep random and uncertainty-targeted audit samples distinguishable.

### 6.3 Human Verification

Create a human-reviewable annotation audit dataset.

Prioritise:

- Randomly selected judgments.
- High-confidence Jev judgments.
- Low-confidence Jev judgments.
- Disagreements between judges.
- Hard negatives.
- Queries with no relevant documents.
- Multi-intent queries.
- Ambiguous customer queries.

Aim to manually verify approximately 15–25 queries or a suitably representative set of query-document judgments within the available time.

Do not claim that human verification has occurred unless an actual human has performed it.

If human verification cannot be completed, provide a review-ready annotation file and explicitly document the limitation.

Store human corrections separately from raw automated judgments.

Use verified human judgments as authoritative where available.

Do not automatically resolve disagreements by assuming that the more confident model is correct.

### 6.4 Evaluate the Evaluator

Compare Jev, the secondary LLM and human judgments where available.

Measure:

- Exact grade agreement.
- Binary relevant/irrelevant agreement.
- Weighted Cohen's kappa.
- Confusion matrix across the four relevance grades.
- Human agreement.
- Annotation latency.
- Annotation throughput.
- Cost per 1,000 judgments.
- Cost of exhaustive corpus annotation.

Calculate agreement metrics on the representative random sample separately from the deliberately difficult audit sample.

Investigate whether judge disagreement changes the relative ranking of embedding models.

Where the independently judged subset provides sufficiently complete relevance information, calculate Kendall's tau or another appropriate rank correlation between retrieval system rankings derived from different judges.

Do not compare incomplete relevance datasets as though they were exhaustive ground truth.

Acknowledge that agreement between automated judges does not establish correctness because models may make correlated errors.

## 7. Annotation Pipeline Engineering

Implement the judging pipeline with:

- A common judge interface.
- A Jev judge adapter.
- A conventional LLM judge adapter.
- Configurable judge models.
- Versioned relevance rubrics.
- Typed and validated response schemas.
- Asynchronous requests where supported.
- Bounded concurrency.
- Request timeouts.
- Rate-limit handling.
- Exponential backoff.
- Bounded retries.
- Structured logging.
- Progress reporting.
- Token and cost tracking.
- Resumable annotation runs.
- Persistent judgment caching.

Cache judgments using a deterministic key incorporating:

- Query content.
- Document content.
- Conversation history, where applicable.
- Judge provider.
- Judge model version.
- Rubric version.
- Relevant inference configuration.

Persist:

- Raw Jev judgments.
- Full probability distributions.
- Secondary LLM judgments.
- Human review records.
- Human overrides.
- Final frozen qrels.
- Annotation metadata.
- Annotation cost and latency summaries.

Use environment variables for API credentials.

Never hardcode credentials or commit them to version control.

Verify the actual Jev SDK, API contract, pricing and available model versions before implementing its adapter.

Do not fabricate API responses if credentials or service access are unavailable.

If external annotation cannot be executed, implement the real adapter and provide clearly documented execution instructions and a separate mock adapter for unit testing only.

## 8. Retrieval Implementation

### 8.1 Offline Document Indexing

Separate offline document indexing from online query retrieval.

The offline pipeline should:

1. Load documents.
2. Apply documented preprocessing.
3. Generate document embeddings.
4. Normalise embeddings where appropriate.
5. Build the retrieval index.
6. Cache embeddings and index artifacts.

Record:

- Document embedding throughput.
- Total indexing time.
- Embedding dimensions.
- Embedding storage requirements.
- Model memory footprint.
- Index memory footprint.

Document embeddings should not be recomputed for every query.

Cache document embeddings using the document content, model revision and encoding configuration.

### 8.2 Online Query Retrieval

The online retrieval pipeline should:

1. Receive a customer utterance.
2. Apply appropriate model-specific query preprocessing.
3. Generate the query embedding.
4. Perform similarity search against precomputed document embeddings.
5. Retrieve and rank the top K documents.
6. Return document identifiers, scores and required context.

For the small document corpus, use exact similarity search as the primary dense retrieval implementation.

Use cosine similarity or equivalent dot-product similarity over normalised embeddings where appropriate.

Avoid introducing approximate nearest-neighbour search or a vector database merely for architectural complexity.

Document how the design could evolve for significantly larger corpora.

Use a consistent retrieval algorithm across models unless a justified model-specific requirement exists.

### 8.3 Retrieval Interface

Define a common retrieval interface that supports:

- Dense retrieval.
- BM25 retrieval.
- Hybrid retrieval.
- Optimised embedding backends.
- Future retrieval strategies.

Each retriever should return a standardised result containing:

- Query identifier.
- Ranked document identifiers.
- Retrieval scores.
- Timing breakdown.
- Model configuration.
- Relevant execution metadata.

## 9. Retrieval Quality Metrics

Evaluate each retrieval system using the same frozen relevance judgments.

### 9.1 Primary Metrics

Implement:

- Hit Rate@K.
- Recall@K.
- Precision@K.
- Mean Reciprocal Rank (MRR).
- Normalised Discounted Cumulative Gain (nDCG@K).

Use grades 2 and 3 as the primary binary relevance definition.

Use graded relevance for nDCG.

Prioritise nDCG@K and Hit Rate@K for the final recommendation because the conversational AI system requires useful evidence and prioritisation of the most relevant context.

Recall remains particularly important for questions requiring evidence from multiple documents.

### 9.2 Evaluate Multiple Values of K

Evaluate:

- K = 1
- K = 3
- K = 5
- K = 10

Cap K appropriately if the corpus contains fewer documents.

Generate retrieval quality curves showing how performance changes as more documents are retrieved.

Investigate whether a stronger model achieves comparable or better retrieval quality with fewer retrieved documents.

Record the number of retrieved context tokens where practical.

Discuss how reducing retrieved context size could affect downstream LLM latency and cost.

Do not claim an end-to-end generation latency improvement without measuring it.

### 9.3 Graded nDCG

Use a standard graded relevance gain:

    gain(r) = 2^r - 1

Calculate DCG and normalise against the ideal ranking derived from the relevance judgments.

Document the chosen gain convention.

Exclude queries without positive ideal gain from nDCG aggregation, or apply another explicitly documented convention.

Report the number of excluded queries.

### 9.4 Relevance Definition Sensitivity

Investigate whether retrieval system rankings remain stable under different relevance policies.

| Policy | Relevant grades |
|---|---|
| Strict | Grade 3 only |
| Standard | Grades 2 and 3 |
| Lenient | Grades 1, 2 and 3 |
| Graded | All grades weighted through nDCG |

Use the standard definition for the primary binary metrics.

Report whether the recommendation changes materially under alternative relevance definitions.

### 9.5 Experimental Probabilistic nDCG

As a stretch experiment, leverage Jev's full probability distributions.

Calculate expected relevance gain:

    E[G(R)] = sum(P(R = r) × (2^r - 1))

Calculate a soft DCG using expected gains.

Normalise against the ideal ranking obtained by sorting documents according to expected gain.

Refer to this as experimental soft nDCG.

Compare retrieval system rankings under:

- Standard discrete nDCG.
- Experimental soft nDCG.

Investigate whether accounting for judge uncertainty changes the model recommendation.

Explicitly document that this is an experimental metric rather than a replacement for standard nDCG or an exact expectation of conventional nDCG.

## 10. Robustness Evaluation

### 10.1 Category-Level Analysis

Evaluate retrieval quality separately for each query category.

Produce a model-by-category heatmap containing an appropriate primary metric, such as nDCG@5 or Hit Rate@5.

Report sample counts for every category.

Investigate:

- Which models perform best on semantic paraphrases.
- Which models handle misspellings effectively.
- Which models perform well on short queries.
- Which models struggle with negation.
- Which models confuse closely related customer intents.
- Whether larger models better handle multi-intent questions.
- Where BM25 outperforms dense retrieval.
- Where hybrid retrieval improves over both individual strategies.

Avoid drawing strong conclusions from categories containing very few examples.

### 10.2 Original Versus Synthetic Queries

Report separate results for:

- Original customer utterances.
- Synthetic customer utterances.
- Combined evaluation dataset.

Investigate whether synthetic data makes the task artificially easier or harder.

Use original customer utterances as an important reality check on synthetic dataset performance.

### 10.3 Paraphrase Consistency

Measure retrieval consistency across variations of the same underlying customer intent.

Calculate:

- Average retrieval quality across variants.
- Percentage of variants retrieving at least one relevant document.
- Percentage of intents for which every variant succeeds.
- Worst-case retrieval quality within each intent group.
- Performance degradation relative to the canonical formulation.

Investigate whether individual models retrieve different documents when the underlying intent remains unchanged.

Distinguish harmful inconsistency from retrieving different but equally relevant documents.

### 10.4 Hard-Negative Analysis

Identify documents that:

- Contain overlapping keywords.
- Refer to similar products.
- Address closely related customer intents.
- Differ in critical conditions or eligibility requirements.
- Provide an incorrect answer to the specific question.

Evaluate whether the retrieval system ranks truly relevant documents above plausible but incorrect alternatives.

Include representative failure examples in the analysis.

### 10.5 Context-Dependent Queries

Distinguish between:

- Retrieval failures caused by embedding limitations.
- Retrieval failures caused by insufficient conversational context.

Where suitable, compare:

- Retrieving using the current customer utterance alone.
- Retrieving using relevant conversation history and the current utterance.

Keep context-aware experiments separate from the primary single-utterance comparison unless conversation history is part of the original retrieval system.

Document any additional preprocessing or context-related latency.

## 11. Unanswerable Queries and Retrieval Rejection

A vector search system will generally return the nearest available documents even when none of them contain relevant information.

Investigate whether retrieval systems can reject unsupported customer queries instead of supplying misleading context to the downstream LLM.

### 11.1 Rejection Thresholds

For each dense model, investigate a model-specific similarity threshold.

Do not assume cosine similarity scores are directly comparable across embedding models.

Use calibration data to select rejection thresholds.

Do not tune thresholds on the final test set.

For BM25 and hybrid retrieval, use separately justified rejection signals if appropriate.

Do not assume RRF scores represent calibrated relevance probabilities.

### 11.2 Rejection Metrics

Measure:

- False acceptance rate.
- False rejection rate.
- Answerable query acceptance rate.
- Unanswerable query rejection rate.
- Retrieval coverage.
- Precision among accepted queries.
- AUROC or AUPRC where sample sizes and labels permit.

Define a false acceptance as accepting a query classified as unanswerable under the documented answerability policy.

Define a false rejection as rejecting an answerable query.

Report partially answerable, ambiguous and context-dependent queries separately where necessary.

### 11.3 Coverage-Quality Trade-Off

Generate plots showing how increasing the rejection threshold affects:

- Coverage.
- False acceptance rate.
- False rejection rate.
- Retrieval quality among accepted queries.

Investigate whether the chosen model can support a practical fallback mechanism for customer queries that cannot be answered from the corpus.

Do not include the offline Jev judge in the online retrieval path.

## 12. Latency and Operational Performance

Latency is a central requirement because this retrieval system supports real-time conversational AI.

### 12.1 Separate Offline and Online Costs

Offline costs include:

- Model downloading.
- Model loading.
- Document embedding.
- Index construction.

Online retrieval costs include:

- Query preprocessing.
- Query embedding.
- Similarity search.
- Ranking.
- Top-K document selection.
- Hybrid retrieval and fusion, where applicable.

Do not include offline document indexing in ordinary per-query retrieval latency.

Report cold-start and model-loading latency separately.

Do not include offline relevance judging in online retrieval latency.

### 12.2 Latency Metrics

Measure:

- Mean retrieval latency.
- P50 retrieval latency.
- P90 retrieval latency.
- P95 retrieval latency.
- P99 retrieval latency.
- Query preprocessing latency.
- Query embedding latency.
- Vector search latency.
- BM25 search latency.
- Hybrid fusion latency.
- End-to-end retrieval latency.

Use P95 end-to-end retrieval latency as the primary operational metric.

Report P99 only with appropriate caveats regarding sample size and stability.

### 12.3 Benchmark Methodology

Use a controlled benchmarking methodology.

- Use time.perf_counter_ns() or an equivalent high-resolution timer.
- Preload the models.
- Precompute document embeddings.
- Execute warm-up requests before measurement.
- Exclude warm-up observations from reported latency statistics.
- Use batch size 1 for online query inference.
- Use identical evaluation queries across models.
- Randomise query order using reproducible seeds.
- Repeat measurements to obtain sufficient latency observations.
- Disable query embedding caches and result caches during primary latency benchmarks.
- Run models under comparable numerical precision and hardware configurations.
- Record thread counts and relevant runtime settings.
- Synchronise accelerator operations where necessary.
- Avoid timing asynchronous inference before it actually completes.
- Avoid running unrelated intensive tasks during benchmarks where possible.
- Record sample counts.
- Persist individual timing observations.

Where useful, benchmark CPU and hardware-accelerated configurations separately.

Do not combine measurements from different hardware into a misleading single comparison.

### 12.4 Hardware and Runtime Metadata

Record:

- CPU model.
- Available RAM.
- GPU or accelerator model.
- Operating system.
- Python version.
- PyTorch version.
- Sentence Transformers version.
- Inference backend.
- Numerical precision.
- Thread configuration.
- Device type.

Support Apple Silicon and MPS where applicable.

Clearly distinguish local hardware benchmarks from production performance guarantees.

### 12.5 Query Length Analysis

Record query character length and token length where appropriate.

Investigate the relationship between query length and embedding latency.

Determine whether short conversational utterances and longer customer questions exhibit materially different latency characteristics.

### 12.6 Concurrent Request Benchmarking

As a stretch experiment, benchmark concurrent retrieval requests.

Investigate concurrency levels such as:

- 1
- 2
- 4
- 8

Measure:

- Requests per second.
- Mean latency.
- P95 latency.
- P99 latency.
- Error rate.

Investigate whether increased concurrency introduces queueing or tail-latency degradation.

Do not claim production capacity from a small local benchmark.

## 13. Statistical Analysis

### 13.1 Confidence Intervals

Do not rely exclusively on point estimates.

Calculate bootstrap confidence intervals for the primary retrieval metrics.

Use approximately 2,000–10,000 bootstrap repetitions, depending on available resources.

Use reproducible random seeds.

Report 95% confidence intervals.

### 13.2 Paired Bootstrap Comparisons

Compare retrieval models using paired bootstrap resampling.

Because every model is evaluated against the same queries, preserve the pairing between model results.

Calculate confidence intervals for differences in performance between competing models.

Where multiple paraphrases belong to the same underlying intent, resample by intent group rather than treating every paraphrase as an independent observation.

Document the aggregation and weighting policy.

Investigate whether measured improvements are sufficiently meaningful to justify additional latency and operational cost.

Avoid interpreting overlapping or non-overlapping individual confidence intervals as a substitute for directly estimating uncertainty in the paired difference.

### 13.3 Statistical Limitations

Document:

- Dataset size.
- Category imbalance.
- Synthetic query bias.
- Annotation uncertainty.
- Correlation between paraphrases.
- Correlation between automated judges.
- Multiple model comparisons.
- Limitations of local latency measurements.

Avoid claiming statistical significance or generalisability without sufficient evidence.

## 14. Production Optimisation

After completing the primary evaluation, investigate at least one practical production optimisation if time permits.

### 14.1 INT8 Quantisation

Prioritise INT8 quantisation of the strongest lightweight embedding candidate, subject to model and runtime compatibility.

Investigate an optimised inference backend such as ONNX Runtime.

Compare:

- Original model configuration.
- Optimised floating-point configuration, where practical.
- INT8-quantised configuration.

Measure:

- Retrieval quality.
- P50 retrieval latency.
- P95 retrieval latency.
- P99 retrieval latency.
- Query embedding latency.
- Model size.
- Model memory footprint.
- Index storage requirements.

Use the same queries and frozen relevance judgments.

Recompute document embeddings for the quantised encoder where necessary to maintain a consistent query-document representation.

Investigate whether quantisation produces a meaningful latency improvement without unacceptable degradation in retrieval quality.

Do not assume quantisation will improve latency on every hardware architecture.

### 14.2 Reduced Embedding Dimensionality

As an optional stretch experiment, investigate reducing embedding dimensions for models explicitly designed to support dimensionality reduction.

Evaluate:

- Retrieval quality.
- Search latency.
- Index memory footprint.
- Storage requirements.

Renormalise embeddings where required.

Do not arbitrarily truncate embeddings from models that do not support meaningful dimensionality reduction.

### 14.3 Cross-Encoder Reranking

Treat cross-encoder reranking as an optional stretch experiment rather than a core requirement.

If evaluated, measure the additional retrieval quality against the additional latency.

Only recommend reranking if the results justify its operational overhead.

### 14.4 Optimisation Priorities

Hybrid retrieval is part of the core evaluation.

Quantisation is the preferred additional production optimisation.

Reduced embedding dimensions, cross-encoder reranking and concurrent load testing are optional experiments.

Complete and validate core experiments before pursuing additional optimisation work.

## 15. Quality-Latency Pareto Frontier

The quality-latency Pareto frontier should be the centrepiece of the final evaluation.

Plot:

- X-axis: P95 end-to-end retrieval latency.
- Y-axis: Primary retrieval quality metric, preferably nDCG@5.

Include:

- Original retrieval baseline.
- Every dense embedding model.
- BM25.
- Hybrid retrieval.
- Quantised or optimised configurations that were successfully evaluated.

Identify Pareto-optimal and Pareto-dominated configurations.

A retrieval configuration is Pareto-dominated if another configuration provides equal or better retrieval quality and equal or lower latency, with a strict improvement in at least one dimension.

The model selection problem can be expressed as:

    maximise Q(m)

    subject to P95(L(m)) <= latency_budget

Where:

- m is a retrieval configuration.
- Q(m) is the selected retrieval quality metric.
- L(m) is the measured retrieval latency.

Because the exercise does not specify a precise production latency budget, do not invent one and present it as a requirement.

Instead, evaluate illustrative retrieval latency budgets, such as:

- 10 ms.
- 25 ms.
- 50 ms.
- 100 ms.
- 200 ms.

Adjust these illustrative budgets to suit the actual measured latency range.

For each budget, identify the best feasible retrieval configuration.

If no evaluated configuration satisfies a particular budget, explicitly report that result.

Consider retrieval quality uncertainty when comparing configurations with similar point estimates.

Generate a final decision table explaining which configurations are preferable under different operational constraints.

## 16. Failure Analysis

Perform qualitative analysis of representative retrieval failures.

For selected examples, show:

- Customer utterance.
- Query category.
- Underlying customer intent.
- Ground-truth relevant documents.
- Jev relevance judgments.
- Retrieved documents.
- Retrieval rankings.
- Similarity scores where applicable.
- Likely explanation for the failure.
- Whether another retrieval strategy succeeds.
- Potential remediation.

Investigate cases where:

- BM25 succeeds but dense retrieval fails.
- Dense retrieval succeeds but BM25 fails.
- Hybrid retrieval improves the ranking.
- Hybrid retrieval degrades the ranking.
- A small model outperforms a larger model.
- All evaluated models fail.
- The relevance judge appears incorrect.
- Relevant documents are missing from the corpus.
- Missing conversational context prevents accurate retrieval.

Distinguish annotation errors, corpus coverage problems and retrieval errors.

Prioritise a small number of informative examples over an exhaustive collection of failures.

## 17. Software Architecture

Implement a lightweight, professional Python package.

A proposed structure is:

    embedding-evaluation/
    ├── README.md
    ├── pyproject.toml
    ├── uv.lock
    ├── .env.example
    ├── .gitignore
    ├── configs/
    │   ├── evaluation.yaml
    │   ├── models.yaml
    │   └── judging.yaml
    ├── data/
    │   ├── original/
    │   │   ├── documents.jsonl
    │   │   └── queries.jsonl
    │   ├── evaluation/
    │   │   ├── synthetic_queries.jsonl
    │   │   ├── calibration_queries.jsonl
    │   │   ├── test_queries.jsonl
    │   │   └── golden_queries.jsonl
    │   └── judgments/
    │       ├── raw_jev_judgments.jsonl
    │       ├── secondary_judgments.jsonl
    │       ├── human_review.jsonl
    │       ├── human_overrides.jsonl
    │       └── golden_qrels.jsonl
    ├── src/
    │   └── evaluation/
    │       ├── __init__.py
    │       ├── config.py
    │       ├── schemas.py
    │       ├── dataset.py
    │       ├── cli.py
    │       ├── embeddings/
    │       │   ├── base.py
    │       │   ├── sentence_transformers.py
    │       │   ├── onnx.py
    │       │   └── cache.py
    │       ├── retrieval/
    │       │   ├── base.py
    │       │   ├── dense.py
    │       │   ├── bm25.py
    │       │   ├── hybrid.py
    │       │   └── rejection.py
    │       ├── judging/
    │       │   ├── base.py
    │       │   ├── jev_judge.py
    │       │   ├── llm_judge.py
    │       │   ├── rubrics.py
    │       │   ├── schemas.py
    │       │   ├── uncertainty.py
    │       │   ├── agreement.py
    │       │   ├── validation.py
    │       │   ├── cache.py
    │       │   └── pipeline.py
    │       ├── metrics/
    │       │   ├── ranking.py
    │       │   ├── robustness.py
    │       │   ├── probabilistic.py
    │       │   ├── rejection.py
    │       │   └── statistics.py
    │       ├── benchmarking/
    │       │   ├── latency.py
    │       │   ├── hardware.py
    │       │   └── throughput.py
    │       ├── experiments/
    │       │   ├── runner.py
    │       │   ├── optimisation.py
    │       │   └── pareto.py
    │       └── reporting/
    │           ├── plots.py
    │           └── summary.py
    ├── tests/
    │   ├── test_dataset.py
    │   ├── test_metrics.py
    │   ├── test_dense_retrieval.py
    │   ├── test_bm25.py
    │   ├── test_hybrid.py
    │   ├── test_judging.py
    │   ├── test_uncertainty.py
    │   ├── test_statistics.py
    │   └── test_rejection.py
    ├── notebooks/
    │   ├── original.ipynb
    │   └── evaluation_analysis.ipynb
    ├── results/
    │   ├── per_query_results.csv
    │   ├── latency_results.csv
    │   ├── model_summary.csv
    │   ├── category_summary.csv
    │   ├── judge_agreement.csv
    │   ├── rejection_results.csv
    │   ├── bootstrap_results.csv
    │   ├── pareto_frontier.csv
    │   └── experiment_metadata.json
    ├── figures/
    └── presentation/
        └── findings.pptx

This is a proposed structure rather than a mandatory file-per-feature requirement.

Combine related modules where appropriate to avoid unnecessary abstraction and excessive fragmentation.

Use the simplest architecture that remains maintainable, extensible and testable.

## 18. Configuration and Reproducibility

All important experimental parameters should be configuration-driven.

Support configuration for:

- Embedding model identifiers and versions.
- Query instructions.
- Document encoding configuration.
- Inference devices.
- Numerical precision.
- Retrieval strategies.
- Values of K.
- BM25 parameters.
- RRF parameters.
- Relevance rubric version.
- Jev configuration.
- Secondary judge configuration.
- Annotation concurrency.
- Retry policies.
- Bootstrap repetitions.
- Random seeds.
- Benchmark warm-up repetitions.
- Benchmark measurement repetitions.
- Calibration and test splits.
- Rejection thresholds.
- Optimisation settings.
- Output directories.

Adding another embedding model should primarily require adding a configuration entry rather than rewriting the evaluation framework.

Provide clear commands for executing each experiment stage.

For example:

    uv sync

    uv run pytest

    uv run python -m evaluation.cli prepare-data

    uv run python -m evaluation.cli annotate

    uv run python -m evaluation.cli evaluate

    uv run python -m evaluation.cli report

Also provide an end-to-end execution command where practical.

The exact CLI syntax may be adjusted during implementation.

Pin dependencies using a suitable lockfile.

Record the configuration and environment used for every experiment.

Persist intermediate results so that reports can be regenerated without rerunning expensive annotation or embedding inference.

## 19. Code Quality

Use professional Python engineering practices.

- Type hints.
- Pydantic or dataclass-based schemas.
- Clear module responsibilities.
- Small, focused functions.
- Explicit error handling.
- Structured logging.
- Meaningful documentation.
- Consistent naming conventions.
- Configuration validation.
- Dependency injection where it improves testability.
- Provider abstractions for external judges.
- Reusable evaluation functions.

Avoid:

- Hardcoded API credentials.
- Global mutable state where unnecessary.
- Silent exception handling.
- Excessive inheritance.
- Unnecessary design patterns.
- Monolithic notebooks.
- Unnecessary cloud services.
- Kubernetes.
- Microservices.
- Production API layers unrelated to the exercise.

The project should look like an evaluation framework that an AI engineering team could reasonably maintain internally.

## 20. Testing

Implement unit tests for the most important components.

### 20.1 Ranking Metrics

Test:

- Perfect retrieval rankings.
- Completely incorrect rankings.
- Multiple relevant documents.
- No relevant documents.
- Graded relevance.
- Duplicate document handling.
- K larger than the available corpus.
- Correct calculation of Hit Rate.
- Correct calculation of Recall.
- Correct calculation of Precision.
- Correct calculation of MRR.
- Correct calculation of nDCG.
- Correct calculation of experimental soft nDCG.

### 20.2 Retrieval

Test:

- Cosine similarity or normalised dot-product ranking.
- Stable document identifier mapping.
- Top-K selection.
- Deterministic tie handling.
- BM25 retrieval.
- Reciprocal Rank Fusion.
- Missing candidates during fusion.
- Empty input handling.
- Rejection threshold behaviour.

### 20.3 Judging

Test:

- Valid Jev response parsing.
- Probability normalisation.
- Invalid relevance grades.
- Missing document identifiers.
- Missing judgments.
- Entropy calculations.
- Expected relevance calculations.
- Probability of relevance calculations.
- Annotation cache keys.
- Retry behaviour.
- Secondary judge response validation.

Mock external API calls in tests.

Never require paid external API access to run the unit test suite.

### 20.4 Statistics and Dataset Integrity

Test:

- Reproducible bootstrap sampling.
- Paired bootstrap alignment.
- Intent-group resampling.
- Calibration/test separation.
- Absence of intent leakage between splits.
- Preservation of original queries.
- Preservation of original documents.
- Unique query and document identifiers.

Include lightweight integration tests where useful.

## 21. Analysis Notebook

Replace or restructure the starter notebook into a clean analysis and presentation layer.

The notebook should use the reusable Python evaluation framework rather than duplicating its implementation.

The notebook should contain:

1. Problem definition.
2. Corpus exploration.
3. Evaluation dataset composition.
4. Relevance annotation methodology.
5. Judge reliability analysis.
6. Model comparison methodology.
7. Retrieval quality results.
8. Latency benchmarking results.
9. Category-level robustness analysis.
10. Paraphrase consistency analysis.
11. Statistical uncertainty.
12. Unanswerable query analysis.
13. BM25 versus dense retrieval.
14. Hybrid retrieval analysis.
15. Production optimisation results.
16. Pareto frontier.
17. Representative failure cases.
18. Final recommendation.
19. Limitations and next steps.

The notebook should load persisted experiment outputs so that readers can explore the findings without rerunning expensive inference.

Preserve a copy of the original starter notebook for reference.

## 22. Required Visualisations

Generate clear, publication-quality visualisations.

Prioritise:

1. Quality-latency Pareto frontier.
2. Retrieval quality versus K.
3. Model comparison across primary ranking metrics.
4. Model-by-query-category robustness heatmap.
5. P50, P95 and P99 latency comparison.
6. Query embedding versus search latency breakdown.
7. Bootstrap confidence intervals for retrieval quality.
8. Paired performance differences between leading candidates.
9. Original versus synthetic query performance.
10. BM25 versus dense versus hybrid retrieval comparison.
11. Rejection threshold coverage-quality curves.
12. Judge agreement confusion matrix.
13. Jev relevance probability and uncertainty examples.
14. Quantisation quality-latency comparison, if completed.
15. Query length versus query embedding latency, if informative.

Generate figures programmatically from actual experiment results.

Ensure charts have:

- Clear titles.
- Appropriate units.
- Readable axis labels.
- Consistent model naming.
- Sample counts where relevant.
- Appropriate uncertainty representations.

Avoid decorative visualisations that do not provide meaningful information.

Do not generate fabricated charts to imply that experiments have been completed.

## 23. README and Documentation

Write a professional README covering:

- Problem statement.
- Project objectives.
- Architecture.
- Repository structure.
- Installation instructions.
- API credential configuration.
- Dataset preparation.
- Synthetic query generation methodology.
- Relevance annotation methodology.
- Jev integration.
- Secondary judge integration.
- Human audit methodology.
- Experiment execution.
- Retrieval metrics and relevance definitions.
- Latency benchmarking methodology.
- Model selection.
- BM25 and hybrid retrieval.
- Statistical analysis.
- Reproducibility.
- Results summary.
- Known limitations.
- Future improvements.

Document actual model configurations and any deviations from the proposed plan.

Clearly identify experiments that were not executed.

Ensure another engineer can reproduce the results without relying on undocumented notebook execution order.

## 24. Three-Slide Presentation

Create exactly three presentation slides containing the most important findings.

The slides should support a short technical discussion and enable stakeholders to make an informed model selection decision.

Avoid overcrowding the slides with every experiment.

Use actual measured results only.

### Slide 1: Evaluation Methodology

Suggested title:

    Evaluating Embeddings for Real-Time Conversational AI

Communicate:

- The problem and operational constraints.
- Models and retrieval strategies evaluated.
- Evaluation dataset composition.
- Original and synthetic customer utterances.
- Jev-based graded relevance annotation.
- Independent annotation validation.
- Primary retrieval quality metrics.
- Controlled single-query latency benchmarking.

Use a concise evaluation pipeline diagram.

Demonstrate that the comparison is fair, reproducible and representative of realistic customer queries.

### Slide 2: Key Findings and Quality-Latency Trade-Off

Suggested title:

    Finding the Optimal Quality-Latency Trade-Off

Make the Pareto frontier the dominant visual element.

Include:

- Retrieval quality versus P95 retrieval latency.
- Dense models.
- BM25.
- Hybrid retrieval.
- Optimised configurations, where available.
- A compact comparison of important metrics.
- Statistical uncertainty or meaningful paired differences.
- One or two important robustness findings.

Highlight Pareto-optimal configurations.

Explain whether hybrid retrieval adds sufficient value to justify its additional complexity and latency.

### Slide 3: Recommendation and Production Considerations

Suggested title:

    Deployment Recommendation and Next Steps

Communicate:

- Recommended retrieval configuration.
- Why it was selected.
- Alternative configurations for different latency budgets.
- Important failure modes.
- Hybrid retrieval recommendation.
- Rejection or fallback considerations.
- Optimisation opportunities.
- Important experimental limitations.
- Production validation requirements.

Potential production next steps include:

- Benchmarking on target serving hardware.
- Validating against real production traffic.
- Larger-scale annotation auditing.
- Concurrent load testing.
- Online retrieval quality monitoring.
- Downstream answer quality evaluation.
- End-to-end conversational latency benchmarking.

The final recommendation must follow from the measured results rather than a predetermined preference.

## 25. Final Deliverables

Produce:

1. A complete, modular Python evaluation framework.
2. The preserved original document corpus and customer utterances.
3. An extended, categorised evaluation dataset.
4. Calibration and held-out test datasets.
5. Jev-based relevance annotations and probability distributions.
6. Secondary judge annotations where executed.
7. Human-reviewable annotation audit files.
8. Frozen ground-truth relevance judgments.
9. Dense embedding retrieval experiments.
10. BM25 baseline results.
11. Hybrid retrieval results.
12. Retrieval quality metrics.
13. Latency benchmark results.
14. Robustness and failure analysis.
15. Bootstrap confidence intervals.
16. Unanswerable query and rejection analysis.
17. Production optimisation results where feasible.
18. Quality-latency Pareto analysis.
19. Generated figures.
20. A clean analysis notebook.
21. Unit tests.
22. A professional README.
23. Reproducible configuration and dependency files.
24. A three-slide presentation of findings.

All reported experiment results must be traceable to actual execution outputs.

## 26. Implementation Priorities

### Priority 1: Essential

Complete these before undertaking stretch experiments:

- Preserve and understand the original dataset.
- Extend the evaluation dataset.
- Implement Jev-based relevance annotation.
- Establish frozen relevance judgments.
- Implement dense retrieval models.
- Implement BM25.
- Evaluate retrieval quality.
- Benchmark online retrieval latency.
- Implement hybrid retrieval.
- Generate the quality-latency Pareto frontier.
- Produce the final recommendation.
- Write the README and three-slide presentation.

### Priority 2: High-Value Differentiators

Complete wherever practical:

- Secondary LLM judge verification.
- Human annotation audit.
- Probabilistic relevance uncertainty.
- Query category analysis.
- Paraphrase consistency.
- Hard-negative analysis.
- Paired bootstrap confidence intervals.
- Unanswerable query rejection thresholds.
- Relevance definition sensitivity.
- Original versus synthetic query comparisons.
- Representative failure analysis.

### Priority 3: Stretch Experiments

Complete if resources and time permit:

- INT8 quantisation.
- ONNX inference optimisation.
- Experimental soft nDCG.
- Judge ranking sensitivity analysis.
- Concurrent request benchmarking.
- Reduced embedding dimensions.
- Cross-encoder reranking.
- Context-aware retrieval experiments.

Do not sacrifice the correctness or completion of core experiments to pursue stretch goals.

## 27. Suggested Time Allocation

The original exercise recommends approximately 3–4 hours.

Use the following four-hour budget as an initial guide:

| Activity | Time |
|---|---:|
| Corpus exploration and golden dataset preparation | 50 minutes |
| Evaluation framework and judging implementation | 50 minutes |
| Retrieval experiments and latency benchmarking | 40 minutes |
| Robustness and statistical analysis | 30 minutes |
| Hybrid retrieval and additional optimisation | 25 minutes |
| Presentation, README and verification | 45 minutes |
| Total | 240 minutes |

Adjust the allocation according to actual corpus size, annotation workload, model availability and inference performance.

If necessary, reduce stretch experiments rather than extending the exercise indefinitely or reporting incomplete experiments as successful.

## 28. Execution Principles

- Inspect the starter notebook before making assumptions about the corpus.
- Preserve the original data.
- Generate realistic domain-specific synthetic queries.
- Establish independent relevance judgments.
- Keep the relevance judge outside the online retrieval path.
- Use Jev as the primary probabilistic relevance judge.
- Measure the reliability of the judge rather than blindly trusting its predictions.
- Include both lexical and semantic retrieval.
- Evaluate hybrid retrieval empirically.
- Separate offline indexing from online retrieval latency.
- Focus on tail latency, especially P95.
- Preserve fairness across model comparisons.
- Prevent calibration and test leakage.
- Quantify uncertainty.
- Analyse failure modes rather than relying exclusively on averages.
- Make all meaningful experimental settings reproducible.
- Prefer measured results over theoretical assumptions.
- Document every meaningful limitation.
- Never invent benchmark results.
- Never claim human verification that has not occurred.
- Never present unexecuted experiments as completed.
- Do not expose confidential documents or credentials.
- Clearly report any external dependencies or execution blockers.

## 29. Definition of Success

The submission should demonstrate the ability to:

- Design a rigorous retrieval evaluation.
- Create realistic, diverse and meaningful evaluation datasets.
- Use specialised AI decision models for scalable relevance annotation.
- Validate automated relevance judgments.
- Leverage probabilistic relevance information.
- Compare modern embedding models fairly.
- Evaluate lexical and semantic retrieval.
- Investigate hybrid retrieval.
- Understand statistical uncertainty.
- Benchmark latency correctly.
- Identify and explain retrieval failure modes.
- Optimise inference for production constraints.
- Make evidence-based architectural decisions.
- Write maintainable and reproducible AI engineering code.
- Communicate complex technical findings clearly and concisely.

The finished project should not merely answer:

    Which embedding model has the highest retrieval accuracy?

It should answer:

    Which retrieval strategy should we deploy, under which latency
    constraints, why should we trust that recommendation, where does
    the system fail, and what can we do to improve it?

The goal is to demonstrate the engineering and scientific judgment required to evaluate, optimise and improve a production conversational AI retrieval system.