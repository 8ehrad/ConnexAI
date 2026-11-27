"""Publication figures generated exclusively from persisted experiment artifacts."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .io import ROOT, read

NAMES = {
    "qwen06_mps": "Qwen3 0.6B GPU FP16",
    "qwen4_mps": "Qwen3 4B GPU FP16",
    "qwen8_q4_metal": "Qwen3 8B GPU Q4",
    "jina5_mps": "Jina v5 small GPU FP16",
    "qwen06_reranker": "Qwen3 0.6B reranker GPU BF16",
    "starter": "Starter BGE-small",
    "minilm": "MiniLM",
    "bge-small": "BGE-small + prefix",
    "bge-base": "BGE-base",
    "qwen": "Qwen3 0.6B",
    "bm25": "BM25",
    "hybrid": "RRF hybrid",
}


def label(model):
    return NAMES.get(model.removesuffix("_int8"), model) + (
        " INT8" if model.endswith("_int8") else ""
    )


def report(config):
    out = ROOT / config["results"]
    dest = ROOT / "figures"
    dest.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#233947",
            "text.color": "#233947",
            "axes.titlesize": 13,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )

    def load(name):
        return pd.read_csv(out / (name + ".csv"))

    def save(fig, name):
        fig.savefig(
            dest / (name + ".png"), dpi=185, bbox_inches="tight", pad_inches=0.22
        )
        plt.close(fig)

    summary = load("model_summary").set_index("model")
    per_query = load("per_query_results")
    k = config["primary_k"]
    ci = load("bootstrap_results")
    abs_ndcg = ci[(ci.comparison == "absolute") & (ci.metric == "ndcg")].set_index(
        "model"
    )
    colors = dict(zip(summary.index, plt.get_cmap("tab10").colors))
    fig, ax = plt.subplots(figsize=(10, 5.3), layout="constrained")
    front = summary[summary.pareto].sort_values("p95_ms")
    ax.plot(front.p95_ms, front.ndcg, color="#147F77", lw=1.5, alpha=0.7, zorder=1)
    for m, r in summary.iterrows():
        i = abs_ndcg.loc[m]
        ax.errorbar(
            r.p95_ms,
            r.ndcg,
            yerr=[[r.ndcg - i.lower95], [i.upper95 - r.ndcg]],
            fmt="o" if r.pareto else "D",
            color=colors[m],
            capsize=3,
            alpha=0.82,
            label=label(m),
        )
    ax.legend(ncols=2, loc="lower right", fontsize=8, title="Measured configurations")
    ax.set(
        xscale="log",
        xlabel="Warm p95 retrieval latency (ms, log scale)",
        ylabel=f"Held-out nDCG@{k}",
        title="Retrieval quality and latency",
    )
    ax.grid(axis="y", alpha=0.2)
    ax.margins(x=0.18, y=0.2)
    save(fig, "pareto")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    for m, df in per_query.groupby("model", sort=False):
        curve = df.groupby("k").ndcg.mean()
        axes[0].plot(
            curve.index, curve.values, marker="o", label=label(m), color=colors[m]
        )
    axes[0].set(
        xlabel="Retrieved articles (K)",
        ylabel="Mean nDCG",
        title="Graded retrieval quality by K",
        xticks=config["k"],
    )
    axes[0].legend(fontsize=7)
    for i, metric in enumerate(("hit", "recall", "precision", "mrr", "ndcg")):
        axes[1].scatter(
            np.full(len(summary), i),
            summary[metric],
            c=[colors[m] for m in summary.index],
            s=26,
        )
    axes[1].set(
        xticks=range(5),
        xticklabels=["Hit", "Recall", "Precision", "MRR", "nDCG"],
        title=f"Ranking metrics at K={k}",
        ylabel="Held-out score",
        ylim=(0, 1.03),
    )
    save(fig, "ranking")
    sl = load("category_summary")
    for kind in ("category", "source"):
        df = sl[sl.kind == kind]
        vals = df.pivot(index="model", columns="value", values="ndcg").reindex(
            summary.index
        )
        count = df.groupby("value").n.first()
        n = vals.shape[1]
        fig, ax = plt.subplots(figsize=(max(6, n * 0.70), 4.8), layout="constrained")
        heat = ax.imshow(vals, vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
        ax.set_xticks(
            range(n),
            [f"{c.replace('_', ' ')} ({count[c]})" for c in vals.columns],
            rotation=55,
            ha="right",
        )
        ax.set_yticks(range(len(vals)), [label(m) for m in vals.index])
        for i, row in enumerate(vals.to_numpy()):
            for j, v in enumerate(row):
                ax.text(
                    j,
                    i,
                    f"{v:.2f}" if np.isfinite(v) else "—",
                    ha="center",
                    va="center",
                    color="white" if v > 0.65 else "#233947",
                    fontsize=8,
                )
        fig.colorbar(heat, ax=ax, label=f"nDCG@{k}")
        ax.set_title(f"Retrieval quality by {kind}, with held-out query counts")
        save(fig, kind)
    y = np.arange(len(summary))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), layout="constrained")
    for p, marker in ((50, "o"), (95, "s"), (99, "^")):
        axes[0].scatter(summary[f"p{p}_ms"], y, label=f"P{p}", marker=marker)
    axes[0].set(
        xscale="log",
        xlabel="Latency (ms)",
        yticks=y,
        yticklabels=[label(m) for m in summary.index],
        title="Single-query latency percentiles",
    )
    axes[0].legend(fontsize=8)
    totals = np.zeros(len(summary))
    for stage in ("embed", "dense", "bm25", "fusion", "rank", "preprocess"):
        vals = summary[f"{stage}_p50_ms"].to_numpy()
        axes[1].barh(y, vals, left=totals, label=stage)
        totals += vals
    axes[1].set(
        xlabel="Component p50 latency (ms)",
        yticks=y,
        yticklabels=[],
        title="Median stage latency",
    )
    axes[1].legend(fontsize=7)
    save(fig, "latency")
    comparisons = ci[(ci.comparison != "absolute") & (ci.metric == "ndcg")]
    fig, ax = plt.subplots(
        figsize=(8, max(4, len(comparisons) * 0.43)), layout="constrained"
    )
    y = np.arange(len(comparisons))
    ax.errorbar(
        comparisons.estimate,
        y,
        xerr=[
            comparisons.estimate - comparisons.lower95,
            comparisons.upper95 - comparisons.estimate,
        ],
        fmt="o",
        capsize=3,
        color="#147F77",
    )
    ax.axvline(0, color="#64767B", lw=1)
    ax.set(
        yticks=y,
        yticklabels=[
            f"{label(x)} vs {label(b)}"
            for x, b in zip(comparisons.model, comparisons.comparison)
        ],
        xlabel=f"Paired difference in nDCG@{k}",
        title="95% intent-cluster bootstrap intervals",
    )
    ax.invert_yaxis()
    save(fig, "bootstrap")
    coverage = load("coverage_quality")
    fig, axes = plt.subplots(
        1, 3, figsize=(13, 4), sharex=True, sharey=True, layout="constrained"
    )
    selected = read(out / "calibration.json")["selected"]
    for m in dict.fromkeys(["bm25", "starter", selected, "qwen", "hybrid"]):
        df = coverage[coverage.model == m].sort_values("coverage")
        for ax, key, title in zip(
            axes,
            ["far", "frr", "accepted_quality"],
            ["False acceptance", "False rejection", f"Accepted nDCG@{k}"],
        ):
            ax.plot(df.coverage, df[key], label=label(m), lw=1.6, color=colors[m])
            row = df[df.deployed]
            ax.scatter(row.coverage, row[key], color=colors[m], s=14)
            ax.set(xlabel="Coverage", title=title, ylim=(0, 1.03))
    axes[2].legend(fontsize=7, loc="lower right")
    save(fig, "rejection")
    if (out / "judge_agreement.json").exists():
        audit = read(out / "judge_agreement.json")
        models = [r for r in audit if r["sample"] in ("random", "targeted")]
        if models:
            fig, axes = plt.subplots(
                1, len(models), figsize=(8.5, 3.7), layout="constrained", squeeze=False
            )
            for ax, r in zip(axes[0], models):
                mat = np.array(r["matrix"])
                ax.imshow(
                    mat,
                    cmap="YlGnBu",
                    vmin=0,
                    vmax=max(np.array(x["matrix"]).max() for x in models),
                )
                for j in range(4):
                    for i in range(4):
                        ax.text(
                            i,
                            j,
                            mat[j, i],
                            ha="center",
                            va="center",
                            color="white" if mat[j, i] > 8 else "#233947",
                        )
                ax.set(
                    xlabel="Local LLM grade",
                    ylabel="Jev grade",
                    xticks=range(4),
                    yticks=range(4),
                    title=f"{r['sample'].title()} audit (n={r['n']})",
                )
            save(fig, "judge_agreement")
    records = read(ROOT / "data/judgments/jev.json")["pairs"]
    examples = [
        max(records, key=lambda r: r["entropy_bits"]),
        max(records, key=lambda r: r["probabilities"][3]),
        max(records, key=lambda r: r["probabilities"][0]),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 4.1), layout="constrained")
    for i, r in enumerate(examples):
        ax.bar(
            np.arange(4) + 0.24 * (i - 1),
            r["probabilities"],
            width=0.23,
            label=f"{r['query_id']} / {r['document_id']} · {r['entropy_bits']:.2f} bits",
        )
    ax.set(
        xticks=range(4),
        xlabel="Relevance grade",
        ylabel="Jev probability",
        title="Examples of judge uncertainty",
    )
    ax.legend()
    save(fig, "judge_probabilities")
    data = load("latency_results")
    fig, ax = plt.subplots(figsize=(9, 4.7), layout="constrained")
    for m, group in data.dropna(subset=["tokens"]).groupby("model"):
        med = group.groupby("query_id").agg(
            tokens=("tokens", "first"), embed=("embed", "median")
        )
        ax.scatter(
            med.tokens, med.embed, s=11, alpha=0.35, color=colors[m], label=label(m)
        )
    ax.set(
        yscale="log",
        xlabel="Query tokens including instructions",
        ylabel="Median embedding latency (ms)",
        title="Input length and embedding latency",
    )
    ax.legend(fontsize=7, ncols=2)
    save(fig, "query_length")
    quantized = [m for m in summary.index if m.endswith("_int8")]
    if quantized:
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        for m in [x.removesuffix("_int8") for x in quantized] + quantized:
            r = summary.loc[m]
            ax.scatter(r.p95_ms, r.ndcg, label=label(m), s=75, color=colors[m])
        ax.set(
            xlabel="Warm p95 retrieval latency (ms)",
            ylabel=f"Held-out nDCG@{k}",
            title="Dynamic INT8 comparison",
        )
        ax.legend()
        save(fig, "int8")
