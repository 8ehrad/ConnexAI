"""Evaluate frozen retriever runs against two complete, independently stored qrels.

The second qrels file must identify its provider/model and reference the exact
dataset fingerprint. This module never invokes or modifies a retriever or judge.
"""

import argparse
import csv
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

from .audit import agreement
from .io import ROOT, digest, read, table, write
from .metrics import interval, mean, ranking_metrics, rejection, select_threshold


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_qrels(
    record: dict, fingerprint: str, queries: dict, documents: dict
) -> dict:
    if record["dataset"] != fingerprint:
        raise ValueError("Qrels refer to a different query/document dataset")
    grades = record["grades"]
    if set(grades) != set(queries):
        raise ValueError("Qrels must include every query, with no unknown query IDs")
    for query_id, row in grades.items():
        if set(row) != set(documents):
            raise ValueError(f"Incomplete document judgments for {query_id}")
        if any(
            type(value) is not int or value not in range(4) for value in row.values()
        ):
            raise ValueError(f"Invalid relevance grade for {query_id}")
    return grades


def compare(
    second_path: Path,
    output: Path,
    allow_subset: bool = False,
    additional_run_dir: Path | None = None,
) -> None:
    """Re-score identical ranks under each judge, preserving all original outputs."""
    config = read(ROOT / "config.json")
    docs_path = ROOT / "data/documents.json"
    queries_path = ROOT / "data/queries.json"
    first_path = ROOT / "data/judgments/qrels.json"
    documents = read(docs_path)
    query_list = read(queries_path)
    queries = {query["query_id"]: query for query in query_list}
    fingerprint = digest([documents, query_list])
    first = read(first_path)
    second = read(second_path)
    if not second.get("provider") or not second.get("model"):
        raise ValueError("The second annotation set must name its provider and model")
    if second_path.resolve() == first_path.resolve():
        raise ValueError("Comparison requires independently stored qrels")
    original_paths = [first_path, docs_path, queries_path, ROOT / "config.json"]
    run_paths = sorted((ROOT / config["results"] / "runs").glob("*.json"))
    if additional_run_dir is not None:
        run_paths += sorted(additional_run_dir.glob("*.json"))
    if len({p.stem for p in run_paths}) != len(run_paths):
        raise ValueError(
            "Run names must be unique across the original and additional folders"
        )
    if not run_paths:
        raise ValueError("No saved retriever runs")
    original_paths += run_paths
    baseline_hashes = {
        str(path.relative_to(ROOT)): sha256(path) for path in original_paths
    }
    original_grades = validate_qrels(first, fingerprint, queries, documents)
    scope = second.get("query_scope", list(queries))
    if len(scope) != len(set(scope)) or not scope or not set(scope) <= set(queries):
        raise ValueError("Invalid annotation query scope")
    if set(scope) != set(queries) and not allow_subset:
        raise ValueError("Incomplete annotation requires explicit --allow-subset")
    scoped_queries = {q: queries[q] for q in queries if q in scope}
    qrels = {
        "jev_frozen": {q: original_grades[q] for q in scoped_queries},
        "secondary_llm": validate_qrels(second, fingerprint, scoped_queries, documents),
    }
    runs = {}
    for path in run_paths:
        run = read(path)
        if run["dataset"] != fingerprint or run["document_ids"] != list(documents):
            raise ValueError(f"Run inputs do not match: {path.name}")
        if set(run["rows"]) != set(queries):
            raise ValueError(f"Run omits queries: {path.name}")
        for q, row in run["rows"].items():
            if len(row["ranking"]) != len(documents) or set(row["ranking"]) != set(
                documents
            ):
                raise ValueError(f"Invalid saved ranking: {path.name}/{q}")
        runs[path.stem] = run

    full_queries = queries
    full_query_count = len(queries)
    queries = scoped_queries
    test = [q for q in queries if queries[q]["split"] == "test"]
    groups = {q: row["intent_id"] for q, row in queries.items()}
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use an empty output folder for a new comparison")
    per_query = []
    summaries = []
    paired = []
    gate_rows = []
    metrics_by_judge = {}
    primary = config["primary_k"]
    metrics = ("ndcg", "recall", "precision", "hit", "mrr")
    with (ROOT / config["results"] / "rejection_results.csv").open() as stream:
        thresholds = {
            row["model"]: float(row["threshold"])
            for row in csv.DictReader(stream)
            if row["group"] == "all"
        }
    threshold_policies = {name: "original_frozen" for name in thresholds}
    calibration_ids = [
        q for q in full_queries if full_queries[q]["split"] == "calibration"
    ]
    for name, run in runs.items():
        if name not in thresholds:
            thresholds[name] = select_threshold(
                [run["rows"][q]["gate"] for q in calibration_ids],
                [max(original_grades[q].values()) >= 2 for q in calibration_ids],
                config["rejection"]["min_useful_acceptance"],
            )
            threshold_policies[name] = "original_Jev_calibration_for_added_model"
    for judge, grades in qrels.items():
        for name, run in runs.items():
            for k in config["k"]:
                values = {}
                for q in test:
                    result = ranking_metrics(run["rows"][q]["ranking"], grades[q], k)
                    values[q] = result
                    per_query.append(
                        dict(
                            judge=judge,
                            model=name,
                            query_id=q,
                            k=k,
                            source=queries[q]["source"],
                            intent=groups[q],
                            answerability=queries[q]["answerability"],
                            **result,
                        )
                    )
                for metric in metrics:
                    eligible = {
                        q: row[metric]
                        for q, row in values.items()
                        if row[metric] is not None
                    }
                    metrics_by_judge[judge, name, k, metric] = eligible
                    ci = (
                        interval(eligible, groups, config["bootstrap"], config["seed"])
                        if eligible
                        else {}
                    )
                    summaries.append(
                        dict(judge=judge, model=name, k=k, metric=metric, **ci)
                    )
            # Keep the original deployment threshold fixed to expose label sensitivity.
            quality = [
                ranking_metrics(run["rows"][q]["ranking"], grades[q], primary)["ndcg"]
                or 0
                for q in test
            ]
            gate_rows.append(
                dict(
                    judge=judge,
                    model=name,
                    threshold_policy=threshold_policies[name],
                    threshold=thresholds[name],
                    **rejection(
                        [run["rows"][q]["gate"] for q in test],
                        [max(grades[q].values()) >= 2 for q in test],
                        quality,
                        thresholds[name],
                    ),
                )
            )

    for name in runs:
        for k in config["k"]:
            for metric in metrics:
                a = metrics_by_judge["jev_frozen", name, k, metric]
                b = metrics_by_judge["secondary_llm", name, k, metric]
                common = sorted(a.keys() & b.keys())
                if not common:
                    continue
                base = {q: a[q] for q in common}
                alternate = {q: b[q] for q in common}
                paired.append(
                    dict(
                        model=name,
                        k=k,
                        metric=metric,
                        jev_common_mean=mean(base.values()),
                        secondary_common_mean=mean(alternate.values()),
                        direction="secondary_minus_jev",
                        **interval(
                            alternate, groups, config["bootstrap"], config["seed"], base
                        ),
                    )
                )
    model_comparisons = []
    for judge in qrels:
        for name in runs:
            if name == "starter":
                continue
            for metric in ("ndcg", "recall"):
                a = metrics_by_judge[judge, name, primary, metric]
                b = metrics_by_judge[judge, "starter", primary, metric]
                if a.keys() != b.keys():
                    raise ValueError(
                        "A judge's metric eligibility should be independent of retriever"
                    )
                if a:
                    model_comparisons.append(
                        dict(
                            judge=judge,
                            model=name,
                            baseline="starter",
                            metric=metric,
                            **interval(
                                a, groups, config["bootstrap"], config["seed"], b
                            ),
                        )
                    )

    # Judge agreement is reported for all pairs and held-out pairs separately.
    agreements = []
    for group, ids in (("all_queries", list(queries)), ("held_out", test)):
        a = [qrels["jev_frozen"][q][d] for q in ids for d in documents]
        b = [qrels["secondary_llm"][q][d] for q in ids for d in documents]
        agreements.append(dict(group=group, **agreement(a, b)))
    salient = [
        (q, d)
        for q in test
        for d in documents
        if qrels["jev_frozen"][q][d] >= 2 or qrels["secondary_llm"][q][d] >= 2
    ]
    if salient:
        agreements.append(
            dict(
                group="held_out_either_judge_relevant",
                **agreement(
                    [qrels["jev_frozen"][q][d] for q, d in salient],
                    [qrels["secondary_llm"][q][d] for q, d in salient],
                ),
            )
        )
    changes = []
    for q in queries:
        a, b = qrels["jev_frozen"][q], qrels["secondary_llm"][q]
        changes.append(
            dict(
                query_id=q,
                split=queries[q]["split"],
                query=queries[q]["query"],
                jev_relevant=sum(g >= 2 for g in a.values()),
                secondary_relevant=sum(g >= 2 for g in b.values()),
                changed_pairs=sum(a[d] != b[d] for d in documents),
                binary_boundary_changes=sum(
                    (a[d] >= 2) != (b[d] >= 2) for d in documents
                ),
            )
        )
    system_ranking = []
    for metric in ("ndcg", "recall"):
        first_scores = [
            mean(metrics_by_judge["jev_frozen", name, primary, metric].values())
            for name in runs
        ]
        second_scores = [
            mean(metrics_by_judge["secondary_llm", name, primary, metric].values())
            for name in runs
        ]
        if any(value is None for value in first_scores + second_scores):
            continue
        value = kendalltau(first_scores, second_scores).statistic
        system_ranking.append(
            dict(
                metric=metric,
                k=primary,
                systems=len(runs),
                kendall_tau_b=float(value) if np.isfinite(value) else None,
            )
        )
    for filename, rows in (
        ("per_query", per_query),
        ("summary", summaries),
        ("common_query_comparison", paired),
        ("model_vs_starter", model_comparisons),
        ("rejection_frozen_thresholds", gate_rows),
        ("query_label_changes", changes),
        ("system_ranking", system_ranking),
    ):
        table(output / f"{filename}.csv", rows)
    write(output / "judge_agreement.json", agreements)
    write(
        output / "manifest.json",
        dict(
            dataset=fingerprint,
            annotations={
                "jev_frozen": {
                    "path": str(first_path.relative_to(ROOT)),
                    "sha256": sha256(first_path),
                    "human_override_count": first.get("human_overrides"),
                },
                "secondary_llm": {
                    "path": str(second_path.resolve().relative_to(ROOT)),
                    "sha256": sha256(second_path),
                    "provider": second["provider"],
                    "model": second["model"],
                },
            },
            preserved_inputs=baseline_hashes,
            primary_k=primary,
            query_scope=list(queries),
            complete_annotation=len(queries) == full_query_count,
            annotated_queries=len(queries),
            original_queries=full_query_count,
            held_out_queries=len(test),
            query_split="original_frozen",
            retriever_selection=(
                "exploratory_expanded_candidates"
                if additional_run_dir
                else "original_frozen"
            ),
            threshold_selection=(
                "original_frozen_plus_Jev_calibration_for_added_models"
                if additional_run_dir
                else "original_frozen"
            ),
            grade_distributions={
                name: dict(Counter(g for row in grades.values() for g in row.values()))
                for name, grades in qrels.items()
            },
        ),
    )
    if any(
        sha256(ROOT / name) != expected for name, expected in baseline_hashes.items()
    ):
        raise RuntimeError("An original input changed while comparison was running")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qrels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-subset", action="store_true")
    parser.add_argument("--additional-runs", type=Path)
    args = parser.parse_args()
    compare(args.qrels, args.output, args.allow_subset, args.additional_runs)
