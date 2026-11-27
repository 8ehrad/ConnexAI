"""Integrate frozen judges, stronger retrieval configurations and deployment trade-offs."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .io import ROOT, read, write, table
from .metrics import mean, ranking_metrics, interval
from .plots import label


def frontier(frame: pd.DataFrame, column: str) -> list[str]:
    return [
        name
        for name, r in frame.iterrows()
        if not any(
            x.p95_ms <= r.p95_ms
            and x[column] >= r[column]
            and (x.p95_ms < r.p95_ms or x[column] > r[column])
            for _, x in frame.iterrows()
        )
    ]


def report(comparison: Path):
    config = read(ROOT / "config.json")
    queries = read(ROOT / "data/queries.json")
    test = [q["query_id"] for q in queries if q["split"] == "test"]
    original = read(ROOT / "data/judgments/qrels.json")["grades"]
    secondary = read(ROOT / "data/judgments/openai_gpt55_batched/qrels_subset.json")[
        "grades"
    ]
    summary = pd.read_csv(comparison / "primary_side_by_side.csv").set_index("model")
    paths = {
        p.stem: p
        for folder in (ROOT / "results/runs", ROOT / "results/strong_models/runs")
        for p in folder.glob("*.json")
    }
    rows = []
    metric_rows, paired_rows, category_rows = [], [], []
    groups = {q["query_id"]: q["intent_id"] for q in queries}
    cal = [q["query_id"] for q in queries if q["split"] == "calibration"]
    shortlist = []
    if "qwen06_reranker" in paths and "qwen8_q4_metal" in paths:
        dense, reranker = read(paths["qwen8_q4_metal"]), read(paths["qwen06_reranker"])
        for candidate_k in (0, 5, 10, 20):
            values = []
            for q in cal:
                ranking = dense["rows"][q]["ranking"]
                candidates = set(ranking[:candidate_k])
                combined = (
                    (
                        [d for d in reranker["rows"][q]["ranking"] if d in candidates]
                        + ranking[candidate_k:]
                    )
                    if candidate_k
                    else ranking
                )
                values.append(ranking_metrics(combined, original[q], 5)["ndcg"])
            shortlist.append(
                dict(
                    candidate_k=candidate_k,
                    jev_calibration_ndcg5=mean(values),
                    queries=len(cal),
                )
            )
        write(
            ROOT / "results/strong_models/shortlist_calibration.json",
            dict(
                scope="original 36 Jev calibration queries only",
                query_ids=cal,
                baseline="qwen8_q4_metal",
                reranker="qwen06_reranker",
                candidates=shortlist,
                selected_k=max(
                    shortlist,
                    key=lambda r: (r["jev_calibration_ndcg5"], -r["candidate_k"]),
                )["candidate_k"],
                selection_policy="maximum mean Jev calibration nDCG@5; smaller K breaks ties",
                classification="exploratory follow-up; test labels not used in selection",
            ),
        )
    for judge, labels in (("jev_full_test", original), ("gpt_subset_test", secondary)):
        eligible_queries = [q for q in test if q in labels]
        for name, path in paths.items():
            run = read(path)
            baseline = read(paths["qwen"])
            for k in config["k"]:
                metrics = {
                    q: ranking_metrics(run["rows"][q]["ranking"], labels[q], k)
                    for q in eligible_queries
                }
                base = {
                    q: ranking_metrics(baseline["rows"][q]["ranking"], labels[q], k)
                    for q in eligible_queries
                }
                for metric in ("ndcg", "recall", "hit", "precision", "mrr"):
                    values = {
                        q: m[metric]
                        for q, m in metrics.items()
                        if m[metric] is not None
                    }
                    if not values:
                        continue
                    metric_rows.append(
                        dict(
                            judge=judge,
                            model=name,
                            k=k,
                            metric=metric,
                            **interval(
                                values, groups, config["bootstrap"], config["seed"]
                            ),
                        )
                    )
                    if k == 5 and metric in ("ndcg", "recall"):
                        paired_rows.append(
                            dict(
                                judge=judge,
                                model=name,
                                baseline="qwen",
                                metric=metric,
                                **interval(
                                    values,
                                    groups,
                                    config["bootstrap"],
                                    config["seed"],
                                    {q: base[q][metric] for q in values},
                                ),
                            )
                        )
            for category in sorted({c for q in queries for c in q["categories"]}):
                ids = [
                    q["query_id"]
                    for q in queries
                    if q["query_id"] in eligible_queries and category in q["categories"]
                ]
                for metric in ("ndcg", "recall", "hit"):
                    values = [
                        ranking_metrics(run["rows"][q]["ranking"], labels[q], 5)[metric]
                        for q in ids
                    ]
                    category_rows.append(
                        dict(
                            judge=judge,
                            model=name,
                            category=category,
                            metric=metric,
                            queries=sum(v is not None for v in values),
                            estimate=mean(values),
                        )
                    )
    dest = ROOT / "results/integrated"
    dest.mkdir(parents=True, exist_ok=True)
    table(dest / "all_scope_metrics.csv", metric_rows)
    table(dest / "paired_vs_qwen06.csv", paired_rows)
    table(dest / "robustness.csv", category_rows)
    rerank_pairs = []
    if "qwen06_reranker" in paths and "qwen8_q4_metal" in paths:
        candidate, baseline = (
            read(paths["qwen06_reranker"]),
            read(paths["qwen8_q4_metal"]),
        )
        for scope, labels, ids in (
            ("jev_full_test", original, test),
            ("jev_matched_test", original, [q for q in test if q in secondary]),
            ("gpt_subset_test", secondary, [q for q in test if q in secondary]),
        ):
            for metric in ("ndcg", "recall"):
                values = {
                    q: ranking_metrics(candidate["rows"][q]["ranking"], labels[q], 5)[
                        metric
                    ]
                    for q in ids
                }
                values = {q: v for q, v in values.items() if v is not None}
                base = {
                    q: ranking_metrics(baseline["rows"][q]["ranking"], labels[q], 5)[
                        metric
                    ]
                    for q in values
                }
                rerank_pairs.append(
                    dict(
                        scope=scope,
                        model="qwen06_reranker",
                        baseline="qwen8_q4_metal",
                        metric=metric,
                        **interval(
                            values, groups, config["bootstrap"], config["seed"], base
                        ),
                    )
                )
    table(dest / "reranker_vs_8b_embedding.csv", rerank_pairs)
    for name, values in summary.iterrows():
        run = read(paths[name])
        samples = [ms["total"] for q in test for ms in run["rows"][q]["ms"]]
        device = (
            run.get("dense_metadata", {}).get("spec", {}).get("device", "cpu")
            if run.get("dense_metadata")
            else "cpu"
        )
        if name == "qwen8_q4_metal":
            device = "Metal"
        if "reranker" in name:
            device = "mps"
        row = dict(
            model=name,
            **values.to_dict(),
            p50_ms=float(np.percentile(samples, 50)),
            p95_ms=float(np.percentile(samples, 95)),
            p99_ms=float(np.percentile(samples, 99)),
            latency_samples=len(samples),
            calibration_p95_ms=float(
                np.percentile(
                    [m["total"] for q in cal for m in run["rows"][q]["ms"]], 95
                )
            ),
            device=device,
            precision=(
                "INT8 linear weights / FP32 activations"
                if (run.get("dense_metadata") or {}).get("int8")
                else run.get("precision")
                or ((run.get("dense_metadata") or {}).get("spec") or {}).get(
                    "dtype", "FP32"
                )
            ),
            calibration_jev_ndcg=mean(
                ranking_metrics(run["rows"][q]["ranking"], original[q], 5)["ndcg"]
                for q in cal
            ),
            calibration_gpt_ndcg=mean(
                ranking_metrics(run["rows"][q]["ranking"], secondary[q], 5)["ndcg"]
                for q in cal
                if q in secondary
            ),
        )
        rows.append(row)
    data = pd.DataFrame(rows).set_index("model")
    for judge in ("jev_frozen", "secondary_llm"):
        members = frontier(data, judge + "_ndcg")
        data[judge + "_pareto"] = [m in members for m in data.index]
        data[judge + "_target_met"] = data[judge + "_ndcg"] > 0.9
    dest = ROOT / "results/integrated"
    dest.mkdir(parents=True, exist_ok=True)
    data.to_csv(dest / "model_summary.csv")
    budgets = []
    for budget in sorted(set(config["budgets_ms"] + [500, 1000, 2000, 5000])):
        for judge in ("jev_frozen", "secondary_llm"):
            fits = data[data.p95_ms <= budget]
            winner = fits[judge + "_ndcg"].idxmax() if len(fits) else None
            budgets.append(
                dict(
                    illustrative_budget_ms=budget,
                    judge=judge,
                    model=winner,
                    ndcg=float(data.loc[winner, judge + "_ndcg"]) if winner else None,
                )
            )
    pd.DataFrame(budgets).to_csv(dest / "budget_options.csv", index=False)
    verdict = {}
    uncertainty = pd.read_csv(comparison / "summary.csv")
    for judge in ("jev_frozen", "secondary_llm"):
        best = data[judge + "_ndcg"].idxmax()
        ci = uncertainty[
            (uncertainty.judge == judge)
            & (uncertainty.model == best)
            & (uncertainty.k == 5)
            & (uncertainty.metric == "ndcg")
        ].iloc[0]
        verdict[judge] = dict(
            best_model=best,
            ndcg=float(data.loc[best, judge + "_ndcg"]),
            recall=float(data.loc[best, judge + "_recall"]),
            p95_ms=float(data.loc[best, "p95_ms"]),
            target_met=bool(data.loc[best, judge + "_ndcg"] > 0.9),
            ndcg_ci95=[float(ci.lower95), float(ci.upper95)],
        )
    write(
        dest / "target_verdict.json",
        dict(
            primary_k=5,
            target=0.90,
            judges=verdict,
            annotation_scope="Frozen 110-query subset; 76 held-out queries",
            experiment_scope="Expanded candidate comparison after prior test results were observed; exploratory",
            full_original_jev_test=max(
                (
                    r
                    for r in metric_rows
                    if r["judge"] == "jev_full_test"
                    and r["k"] == 5
                    and r["metric"] == "ndcg"
                ),
                key=lambda r: r["estimate"],
            ),
        ),
    )
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )
    colors = dict(zip(data.index, plt.get_cmap("tab20").colors))
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), layout="constrained", sharey=True)
    for ax, judge, title in zip(
        axes, ("jev_frozen", "secondary_llm"), ("Original Jev labels", "GPT-5.5 labels")
    ):
        ax.axhline(0.9, color="#A75C39", linestyle=":", label="0.90 nDCG target")
        f = data[data[judge + "_pareto"]].sort_values("p95_ms")
        ax.plot(f.p95_ms, f[judge + "_ndcg"], color="#157A72", alpha=0.6, zorder=1)
        recall_front = data.loc[frontier(data, judge + "_recall")].sort_values("p95_ms")
        ax.plot(
            recall_front.p95_ms,
            recall_front[judge + "_recall"],
            color="#157A72",
            alpha=0.6,
            linestyle="--",
            zorder=1,
        )
        for name, r in data.iterrows():
            ax.scatter(
                r.p95_ms,
                r[judge + "_ndcg"],
                s=45,
                marker="o",
                color=colors[name],
                label=label(name),
            )
            ax.scatter(
                r.p95_ms,
                r[judge + "_recall"],
                s=45,
                marker="^",
                facecolors="none",
                edgecolors=[colors[name]],
            )
        ax.set(
            xscale="log",
            xlabel="Warm p95 retrieval latency (ms)",
            ylabel="nDCG@5 / Recall@5",
            title=title,
            ylim=(0.65, 1.01),
        )
        ax.grid(axis="y", alpha=0.2)
    handles, labels = axes[1].get_legend_handles_labels()
    handles += [
        Line2D([], [], color="#466472", marker="o", linestyle="none"),
        Line2D(
            [],
            [],
            color="#466472",
            marker="^",
            markerfacecolor="none",
            linestyle="none",
        ),
    ]
    labels += ["nDCG@5", "Recall@5"]
    fig.legend(handles, labels, loc="outside lower center", ncols=4, fontsize=8)
    fig.savefig(dest / "two_judge_pareto.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    header = [
        "# Stronger retrieval models and latency optimisation",
        "",
        "The target is held-out nDCG@5 above 0.90. The two frozen annotation sets are evaluated "
        "independently. This extension retains the original corpus, query split and graded relevance definition. "
        "The main comparison uses the 76 held-out queries with GPT annotations. "
        "The original full-test evaluation remains in the results folder. Both judges use the same 76 test IDs; nDCG has 74 eligible queries under each. Recall eligibility is 68 for Jev and 70 for GPT.",
        "",
        "| Configuration | Jev nDCG@5 | GPT nDCG@5 | GPT Recall@5 | p95 ms | Device |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for name, r in data.sort_values("secondary_llm_ndcg", ascending=False).iterrows():
        header.append(
            f"| {label(name)} | {r.jev_frozen_ndcg:.4f} | {r.secondary_llm_ndcg:.4f} | "
            f"{r.secondary_llm_recall:.4f} | {r.p95_ms:.1f} | {r.device} |"
        )
    header += ["", "## Target outcome", ""]
    for judge, title in (("jev_frozen", "Jev"), ("secondary_llm", "GPT-5.5")):
        v = verdict[judge]
        header.append(
            f"Under {title}, the highest nDCG@5 was {v['ndcg']:.4f}, from {label(v['best_model'])}. "
            f"The 0.90 mean target was {'achieved' if v['target_met'] else 'not reached'}. "
            f"The 95% intent-bootstrap interval was [{v['ndcg_ci95'][0]:.4f}, {v['ndcg_ci95'][1]:.4f}]."
        )
    full = [
        r
        for r in metric_rows
        if r["judge"] == "jev_full_test" and r["k"] == 5 and r["metric"] == "ndcg"
    ]
    best_full = max(full, key=lambda r: r["estimate"])
    header += [
        "",
        f"On the full original Jev test scope (89 queries; {best_full['queries']} with positive ideal gain), "
        f"the best model was {label(best_full['model'])}, with nDCG@5 {best_full['estimate']:.3f} "
        f"(95% intent-bootstrap interval {best_full['lower95']:.3f}–{best_full['upper95']:.3f}). "
        "See all_scope_metrics.csv for each model and cutoff, and paired_vs_qwen06.csv for paired changes against the original quality leader.",
    ]
    header += [
        "",
        "![Independent judge frontiers](two_judge_pareto.png)",
        "",
        "## Method and interpretation",
        "",
        "Public checkpoints were pinned before evaluation. Model-specific task prefixes, pooling and "
        "normalisation follow the model cards. Embedding MPS configurations use the Mac GPU and FP16; the cross-encoder uses BF16 after an invalid FP16 run was excluded. "
        "The quantized 8B arm uses official Q4_K_M GGUF weights through a local Metal runtime; "
        "its latency includes the loopback transport and vector decoding. The reranker, if present, "
        "scores each query against all 20 articles with a cross-encoder and includes pair tokenisation "
        "and inference in latency. This is a different retrieval strategy from single-vector search.",
        "",
        "CPU and GPU points represent different deployment configurations on the same Mac. "
        "The code records inference library versions, checkpoint revisions, precision and runtime. "
        "Latency uses all 89 original held-out queries, three serial shuffled passes (267 samples), "
        "with warm models and document indices. Quality uses the frozen annotation subset. "
        "The configurations are serially measured; no claim of serving concurrency is made.",
        "",
        "The 8B Q4 result has no corresponding full-precision 8B control, so this experiment does not isolate quantization quality loss. The 0.6B acceleration control changes both precision and device, from FP32 CPU to FP16 MPS, while preserving all 89 held-out top-five rankings.",
        "",
        "A follow-up checked reranking shortlist sizes 0, 5, 10 and 20 on only the 36 Jev calibration queries. "
        + "; ".join(
            f"K={r['candidate_k']}: mean nDCG@5 {r['jev_calibration_ndcg5']:.4f}"
            for r in shortlist
        )
        + ". K=0 means embedding-only ranking. The maximum calibration mean selected the shortlist, with smaller K breaking ties. Shortlist alternatives were not selected for test claims or a new end-to-end benchmark. See results/strong_models/shortlist_calibration.json. Paired reranker-versus-8B intervals are in reranker_vs_8b_embedding.csv.",
        "",
        "The expanded shortlist was tested after earlier test results were observed. "
        "These results therefore describe an exploratory extension. Reaching the target on this dataset "
        "does not establish the same quality on fresh customer traffic. Labels, eligibility rules and evaluation K=5 "
        "were held fixed throughout the extension. The original Jev and GPT annotations remain separate.",
        "",
        "## Evidence",
        "",
        "The paired intent-bootstrap comparisons, per-query scores, judging differences and rejection "
        "analyses are in " + str(comparison.relative_to(ROOT)) + ". "
        "New raw model runs are in results/strong_models/runs, and original runs are in results/runs. "
        "strong_config.json records the model configurations. The target verdict and budget table are "
        "saved beside this report.",
        "",
    ]
    (dest / "REPORT.md").write_text("\n".join(header), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparison", type=Path, required=True)
    report(parser.parse_args().comparison)
