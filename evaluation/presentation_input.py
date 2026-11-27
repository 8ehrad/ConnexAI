"""Derive a concise Jev-only presentation from the full original test scope."""

import pandas as pd
from .io import ROOT, read, write


def build():
    metrics = pd.read_csv(ROOT / "results/integrated/all_scope_metrics.csv")
    metrics = metrics[(metrics.judge == "jev_full_test") & (metrics.k == 5)]
    timing = pd.read_csv(ROOT / "results/integrated/model_summary.csv").set_index(
        "model"
    )
    rows = []
    for model in timing.index:
        frame = metrics[metrics.model == model].set_index("metric")
        rows.append(
            dict(
                model=model,
                ndcg=float(frame.loc["ndcg", "estimate"]),
                recall=float(frame.loc["recall", "estimate"]),
                p95_ms=float(timing.loc[model, "p95_ms"]),
            )
        )
    pair = pd.read_csv(ROOT / "results/integrated/reranker_vs_8b_embedding.csv")
    pair = pair[(pair.scope == "jev_full_test") & (pair.metric == "ndcg")].iloc[0]
    thresholds = pd.read_csv(
        ROOT / "comparison/integrated_strong_models/rejection_frozen_thresholds.csv"
    )
    threshold = float(
        thresholds[
            (thresholds.judge == "jev_frozen") & (thresholds.model == "qwen8_q4_metal")
        ]
        .iloc[0]
        .threshold
    )
    queries, labels = (
        read(ROOT / "data/queries.json"),
        read(ROOT / "data/judgments/qrels.json")["grades"],
    )
    run = read(ROOT / "results/strong_models/runs/qwen8_q4_metal.json")
    test = [q["query_id"] for q in queries if q["split"] == "test"]
    unsupported = [q for q in test if max(labels[q].values()) < 2]
    gate = dict(
        threshold=threshold,
        unsupported=len(unsupported),
        false_accept=sum(run["rows"][q]["gate"] >= threshold for q in unsupported),
        test_queries=len(test),
    )
    by = {r["model"]: r for r in rows}
    value = dict(
        judge="Jev frozen labels with existing human-reviewed grades",
        scope=dict(test_queries=len(test), ndcg_queries=87, recall_queries=80),
        rows=rows,
        paired=dict(
            estimate=float(pair.estimate),
            lower95=float(pair.lower95),
            upper95=float(pair.upper95),
        ),
        latency_ratio=by["qwen06_reranker"]["p95_ms"] / by["qwen8_q4_metal"]["p95_ms"],
        gate=gate,
        sectioning=[
            "Evaluation data",
            "Quality scores versus measured latency",
            "Model choice and limitations",
        ],
        source="results/integrated/all_scope_metrics.csv: jev_full_test, k=5",
    )
    write(ROOT / "presentation/source/input.json", value)
    return value


if __name__ == "__main__":
    build()
