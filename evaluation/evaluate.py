"""Calibrate configurations, measure hybrid retrieval, and derive offline reports."""

from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from .benchmark import run
from .io import ROOT, digest, read, table, write
from .metrics import interval, mean, ndcg, ranking_metrics, rejection, select_threshold
from .retrieval import rrf, top_k, words


def p95(samples):
    return float(np.percentile(samples, 95))


def pareto(summary):
    return [
        r["model"]
        for r in summary
        if not any(
            s["p95_ms"] <= r["p95_ms"]
            and s["ndcg"] >= r["ndcg"]
            and (s["p95_ms"] < r["p95_ms"] or s["ndcg"] > r["ndcg"])
            for s in summary
        )
    ]


def evaluate(config: dict, model_dir: Path | None, replay: bool):
    docs = read(ROOT / "data/documents.json")
    query_list = read(ROOT / "data/queries.json")
    qrels = read(ROOT / "data/judgments/qrels.json")
    dataset = digest([docs, query_list])
    if qrels["dataset"] != dataset:
        raise ValueError("Qrels do not match the dataset")
    grades = qrels["grades"]
    qs = {q["query_id"]: q for q in query_list}
    cal = [q for q in qs if qs[q]["split"] == "calibration"]
    test = [q for q in qs if qs[q]["split"] == "test"]
    groups = {q: r["intent_id"] for q, r in qs.items()}
    if {groups[q] for q in cal} & {groups[q] for q in test}:
        raise ValueError("Intent leakage")
    ids = list(docs)
    primary = config["primary_k"]
    out = ROOT / config["results"]

    def load(model):
        result = read(out / "runs" / f"{model}.json")
        if (result["dataset"], result["configuration"], result["document_ids"]) != (
            dataset,
            digest(config),
            ids,
        ):
            raise ValueError(f"Stale run {model}")
        return result

    names = [*config["models"], "bm25"]
    names.extend(
        m + "_int8"
        for m in config["models"]
        if (out / "runs" / (m + "_int8.json")).exists()
    )
    runs = {name: load(name) for name in names}

    def sample_times(run, group):
        return [r["total"] for q in group for r in run["rows"][q]["ms"]]

    def quality(q, rank):
        return ranking_metrics(rank, grades[q], primary)["ndcg"]

    candidates = [
        dict(
            model=m,
            ndcg=mean(quality(q, runs[m]["rows"][q]["ranking"]) for q in cal),
            p95_ms=p95(sample_times(runs[m], cal)),
        )
        for m in config["models"]
    ]
    feasible = [r for r in candidates if r["p95_ms"] <= config["hybrid_budget_ms"]]
    dense = (
        max(feasible, key=lambda r: r["ndcg"])
        if feasible
        else min(candidates, key=lambda r: r["p95_ms"])
    )["model"]

    def fused(q, c):
        lex_scores = np.asarray(runs["bm25"]["rows"][q]["scores"])
        d = np.asarray(runs[dense]["rows"][q]["scores"])
        return top_k(rrf(lex_scores, d, c), ids, len(ids))

    fusion_scores = [
        dict(constant=c, ndcg=mean(quality(q, fused(q, c)) for q in cal))
        for c in config["rrf"]
    ]
    constant = max(fusion_scores, key=lambda row: row["ndcg"])["constant"]
    if not replay:
        run("hybrid", config, model_dir, component=dense, constant=constant)
    hybrid = load("hybrid")
    if hybrid["component"] != dense or hybrid["constant"] != constant:
        raise ValueError("Stale hybrid selection")
    for q in qs:
        if hybrid["rows"][q]["ranking"] != fused(q, constant):
            raise ValueError("Recomputed hybrid does not reproduce cached ranks")
    runs["hybrid"] = hybrid
    write(
        out / "calibration.json",
        dict(
            dense=candidates,
            budget_ms=config["hybrid_budget_ms"],
            selected=dense,
            constant=constant,
            rrf=fusion_scores,
            calibration_ids=cal,
            test_ids=test,
        ),
    )
    distributions = {}
    annotations = read(ROOT / "data/judgments/jev.json")
    if qrels["annotation"] != digest(annotations):
        raise ValueError("The frozen qrels point to a different annotation run")
    for p in annotations["pairs"]:
        q, d = p["query_id"], p["document_id"]
        distributions.setdefault(q, {})[d] = sum(
            x * g for x, g in zip(p["probabilities"], [0, 1, 3, 7], strict=True)
        )
    foil_pairs = read(ROOT / "data/hard_negatives.json")
    hard_negatives = []
    context_cases = []
    summary = []
    long = []
    latency = []
    slices = []
    robustness = []
    gates = []
    curves = []
    sensitivity = []
    stats = []
    quality_map = {}
    policies = []
    for model, r in runs.items():
        rows = r["rows"]
        by_q = {}
        for q in test:
            row = rows[q]
            ranking = row["ranking"]
            by_q[q] = {}
            for k in config["k"]:
                values = ranking_metrics(ranking, grades[q], k)
                by_q[q][k] = values
                long.append(
                    dict(
                        model=model,
                        query_id=q,
                        k=k,
                        intent=groups[q],
                        source=qs[q]["source"],
                        answerability=qs[q]["answerability"],
                        context_words=sum(len(words(docs[d])) for d in ranking[:k]),
                        **values,
                    )
                )
            for rep, ms in enumerate(row["ms"]):
                latency.append(
                    dict(
                        model=model,
                        query_id=q,
                        repeat=rep,
                        tokens=row["tokens"],
                        characters=row["characters"],
                        **ms,
                    )
                )
        stats_by_name = {}
        for metric in ("ndcg", "hit", "precision", "recall", "mrr"):
            values = {
                q: by_q[q][primary][metric]
                for q in test
                if by_q[q][primary][metric] is not None
            }
            stats_by_name[metric] = values
            stats.append(
                dict(
                    model=model,
                    comparison="absolute",
                    metric=metric,
                    **interval(values, groups, config["bootstrap"], config["seed"]),
                )
            )
        quality_map[model] = stats_by_name["ndcg"]
        times = np.asarray(sample_times(r, test))
        entry = dict(
            model=model,
            test_queries=len(test),
            ndcg_n=len(stats_by_name["ndcg"]),
            binary_n=len(stats_by_name["hit"]),
            **{k: mean(v.values()) for k, v in stats_by_name.items()},
            mean_ms=float(times.mean()),
            samples=len(times),
        )
        for p in (50, 90, 95, 99):
            entry[f"p{p}_ms"] = float(np.percentile(times, p))
        for stage in ("preprocess", "embed", "dense", "bm25", "fusion", "rank"):
            entry[f"{stage}_p50_ms"] = float(
                np.median([s[stage] for q in test for s in rows[q]["ms"]])
            )
        summary.append(entry)
        for kind, values in (
            ("source", sorted({qs[q]["source"] for q in test})),
            ("answerability", sorted({qs[q]["answerability"] for q in test})),
            ("category", sorted({c for q in test for c in qs[q]["categories"]})),
        ):
            for value in values:
                members = (
                    [q for q in test if value in qs[q]["categories"]]
                    if kind == "category"
                    else [q for q in test if qs[q][kind] == value]
                )
                slices.append(
                    dict(
                        model=model,
                        kind=kind,
                        value=value,
                        n=len(members),
                        ndcg_n=sum(
                            by_q[q][primary]["ndcg"] is not None for q in members
                        ),
                        ndcg=mean(by_q[q][primary]["ndcg"] for q in members),
                        hit=mean(by_q[q][primary]["hit"] for q in members),
                    )
                )
        for family in sorted({groups[q] for q in test}):
            members = [
                q
                for q in test
                if groups[q] == family and by_q[q][primary]["hit"] is not None
            ]
            canonical = next(
                (q for q in members if "canonical" in qs[q]["categories"]), None
            )
            if len(members) > 1 and canonical:
                values = [by_q[q][primary]["ndcg"] for q in members]
                hits = [by_q[q][primary]["hit"] for q in members]
                top_ids = [rows[q]["ranking"][0] for q in members]
                robustness.append(
                    dict(
                        model=model,
                        intent=family,
                        variants=len(members),
                        mean_ndcg=mean(values),
                        variant_hit_rate=mean(hits),
                        all_variants_hit=all(hits),
                        worst_ndcg=min(values),
                        canonical_ndcg=by_q[canonical][primary]["ndcg"],
                        worst_drop=by_q[canonical][primary]["ndcg"] - min(values),
                        distinct_first=len(set(top_ids)),
                        all_first_relevant=all(
                            grades[q][d] >= 2 for q, d in zip(members, top_ids)
                        ),
                    )
                )
        for q, foils in foil_pairs.items():
            ranking = rows[q]["ranking"]
            truth = [
                i + 1
                for i, d in enumerate(ranking)
                if grades[q][d] >= 2 and d not in foils
            ]
            for foil in foils:
                foil_rank = ranking.index(foil) + 1
                rank_true = min(truth, default=None)
                hard_negatives.append(
                    dict(
                        model=model,
                        query_id=q,
                        split=qs[q]["split"],
                        foil=foil,
                        foil_grade=grades[q][foil],
                        foil_rank=foil_rank,
                        relevant_rank=rank_true,
                        relevant_above_foil=rank_true < foil_rank
                        if rank_true and grades[q][foil] < 2
                        else None,
                    )
                )
        scores = [rows[q]["gate"] for q in test]
        useful = {q: max(grades[q].values()) >= 2 for q in qs}
        cal_scores = [rows[q]["gate"] for q in cal]
        floor = config["rejection"]["min_useful_acceptance"]
        threshold = select_threshold(cal_scores, [useful[q] for q in cal], floor)
        for q in cal:
            if qs[q]["answerability"] == "context":
                top = rows[q]["ranking"][0]
                context_cases.append(
                    dict(
                        model=model,
                        query_id=q,
                        text=qs[q]["query"],
                        top_document=top,
                        top_grade=grades[q][top],
                        accepted=rows[q]["gate"] >= threshold,
                        split="calibration",
                    )
                )
        actual = [useful[q] for q in test]
        qvalues = [by_q[q][primary]["ndcg"] or 0.0 for q in test]
        outcome = rejection(scores, actual, qvalues, threshold)
        gates.append(
            dict(
                model=model,
                group="all",
                threshold=threshold,
                auroc=roc_auc_score(actual, scores),
                auprc=average_precision_score(actual, scores),
                **outcome,
            )
        )
        explicit = [
            i
            for i, q in enumerate(test)
            if qs[q]["answerability"] in {"full", "unanswerable"}
        ]
        gates.append(
            dict(
                model=model,
                group="author_full_vs_unanswerable",
                threshold=threshold,
                **rejection(
                    [scores[i] for i in explicit],
                    [qs[test[i]]["answerability"] == "full" for i in explicit],
                    [qvalues[i] for i in explicit],
                    threshold,
                ),
            )
        )
        for category in sorted({qs[q]["answerability"] for q in test}):
            members = [
                i for i, q in enumerate(test) if qs[q]["answerability"] == category
            ]
            gates.append(
                dict(
                    model=model,
                    group=category,
                    threshold=threshold,
                    **rejection(
                        [scores[i] for i in members],
                        [actual[i] for i in members],
                        [qvalues[i] for i in members],
                        threshold,
                    ),
                )
            )
        for t in sorted(set(cal_scores + [threshold])):
            curves.append(
                dict(
                    model=model,
                    threshold=t,
                    deployed=t == threshold,
                    **rejection(scores, actual, qvalues, t),
                )
            )
        for cutoff in (1, 2, 3):
            hits = [
                ranking_metrics(rows[q]["ranking"], grades[q], primary, cutoff)["hit"]
                for q in test
            ]
            policies.append(
                dict(
                    model=model,
                    relevant_grade_min=cutoff,
                    hit=mean(hits),
                    n=sum(h is not None for h in hits),
                )
            )
        soft = mean(
            ndcg(rows[q]["ranking"], distributions[q], primary)
            for q in test
            if by_q[q][primary]["ndcg"] is not None
        )
        sensitivity.append(dict(model=model, soft_ndcg=soft, graded_ndcg=entry["ndcg"]))
    for model, baseline in [(m, "starter") for m in runs if m != "starter"] + [
        ("hybrid", dense),
        ("hybrid", "bm25"),
    ]:
        stats.append(
            dict(
                model=model,
                comparison=baseline,
                metric="ndcg",
                **interval(
                    quality_map[model],
                    groups,
                    config["bootstrap"],
                    config["seed"],
                    quality_map[baseline],
                ),
            )
        )
    frontier = pareto(summary)
    for row in summary:
        row["pareto"] = row["model"] in frontier
    budget_rows = []
    for budget in config["budgets_ms"]:
        eligible = [r for r in summary if r["p95_ms"] <= budget]
        winner = max(eligible, key=lambda r: r["ndcg"], default={})
        budget_rows.append(
            dict(
                budget_ms=budget,
                model=winner.get("model", "none"),
                ndcg=winner.get("ndcg"),
                p95_ms=winner.get("p95_ms"),
            )
        )
    failures = []
    examples = {}
    for q in test:
        vals = {m: quality_map[m].get(q) for m in runs}
        v = vals[dense]
        b = vals["bm25"]
        h = vals["hybrid"]
        if qs[q]["answerability"] == "ambiguous":
            examples.setdefault("ambiguous_turn", []).append((0, q))
        if not any(grades[q][d] >= 2 for d in ids):
            examples.setdefault("no_substantial_article", []).append((0, q))
        if v is None:
            tag = (
                "missing_context"
                if qs[q]["answerability"] == "context"
                else "missing_article_evidence"
            )
            examples.setdefault(tag, []).append((0, q))
            continue
        for tag, delta in (
            ("lexical_advantage", b - v),
            ("dense_advantage", v - b),
            ("hybrid_gain", h - max(b, v)),
            ("hybrid_loss", min(b, v) - h),
            ("small_over_large", vals["minilm"] - vals["qwen"]),
        ):
            if delta > 0.01:
                examples.setdefault(tag, []).append((delta, q))
        if max(vals.values()) == 0:
            examples.setdefault("all_miss", []).append((0, q))
    for tag, cases in examples.items():
        _, q = max(cases)
        model_scores = {}
        for m, run_data in runs.items():
            row = run_data["rows"][q]
            model_scores[m] = [
                dict(
                    document_id=d,
                    title=docs[d].splitlines()[0],
                    score=row["scores"][ids.index(d)],
                    grade=grades[q][d],
                )
                for d in row["ranking"][:primary]
            ]
        failures.append(
            dict(
                scenario=tag,
                **qs[q],
                relevant={d: grades[q][d] for d in ids if grades[q][d] >= 2},
                rankings=model_scores,
            )
        )
    write(out / "failure_cases.json", failures)
    for filename, data in (
        ("model_summary", summary),
        ("per_query_results", long),
        ("latency_results", latency),
        ("category_summary", slices),
        ("paraphrases", robustness),
        ("rejection_results", gates),
        ("coverage_quality", curves),
        ("bootstrap_results", stats),
        ("budgets", budget_rows),
        ("hard_negatives", hard_negatives),
        ("missing_context_calibration", context_cases),
        ("probabilistic_sensitivity", sensitivity),
        ("relevance_sensitivity", policies),
        ("pareto_frontier", [r for r in summary if r["pareto"]]),
    ):
        table(out / (filename + ".csv"), data)
    write(
        out / "experiment_metadata.json",
        {m: {k: v for k, v in r.items() if k != "rows"} for m, r in runs.items()},
    )
    tokens = sum(p["input_tokens"] for p in annotations["pairs"])
    spent = sum(p["cost_usd"] for p in annotations["pairs"])
    write(
        out / "annotation_summary.json",
        dict(
            pairs=len(annotations["pairs"]),
            tokens=tokens,
            cost_estimate_usd=spent,
            estimated_cost_per_1000=1000 * spent / len(annotations["pairs"]),
            elapsed_seconds=annotations["elapsed_seconds"],
            judgments_per_second=len(annotations["pairs"])
            / annotations["elapsed_seconds"],
            pair_p95_ms=p95([p["latency_ms"] for p in annotations["pairs"]]),
            grades=dict(Counter(p["grade"] for p in annotations["pairs"])),
            needs_review=sum(p["requires_review"] for p in annotations["pairs"]),
        ),
    )
