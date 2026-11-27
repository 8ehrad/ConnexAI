# Embedding model comparison

[Open the final three-slide presentation](findings.pptx). The packaged PowerPoint is `findings.pptx`.

1. The opening slide identifies the original corpus and queries, the authored challenges, the relevance rubric and the intent-disjoint test split.
2. Slide two plots nDCG@5 and Recall@5 against measured warm p95 latency for six selected configurations. Color and marker shape identify models. A green upper-left rectangle marks an illustrative preference for p95 up to 250 ms and a score of at least 0.84.
3. A conditional Qwen3 8B pilot and a faster 0.6B option are discussed alongside the unsupported-query failures, limited human review and warm local timing.

All three slides use the original Jev test scope of 89 queries, with 87 eligible for nDCG and 80 for Recall. The speaker notes contain the evaluation protocol, model configuration details and limitations. The independent judge comparison remains in the analysis notebook.

The integrated replay command rebuilds `source/input.json` from frozen results. The three authoring functions in `source/author.mjs` accept that JSON as input. The PowerPoint includes an editable XY chart with connected quality scores and model markers. The x coordinates use log10(milliseconds) with axis labels in milliseconds.
