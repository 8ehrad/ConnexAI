"""Render judge sensitivity from a completed, separately stored comparison."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .io import ROOT, read, table, write
from .plots import label


def report(output: Path) -> None:
    summary = pd.read_csv(output / "summary.csv")
    paired = pd.read_csv(output / "common_query_comparison.csv")
    primary = read(output / "manifest.json")["primary_k"]
    names = list(summary.model.unique())
    main = summary[summary.k == primary]
    numeric = main.pivot(index=["model", "metric"], columns="judge", values="estimate")
    counts = main.pivot(index=["model", "metric"], columns="judge", values="queries")
    rows = []
    for model in names:
        row = {"model": model}
        for metric in ("ndcg", "recall", "hit", "precision", "mrr"):
            for judge in ("jev_frozen", "secondary_llm"):
                row[f"{judge}_{metric}"] = numeric.loc[(model, metric), judge]
                row[f"{judge}_{metric}_n"] = int(counts.loc[(model, metric), judge])
        rows.append(row)
    frame = pd.DataFrame(rows).set_index("model")
    frame.to_csv(output / "primary_side_by_side.csv")
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
        }
    )
    colors = {"jev_frozen": "#147F77", "secondary_llm": "#A24A6E"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.3), layout="constrained")
    for ax, metric in zip(axes, ("ndcg", "recall")):
        for offset, judge, title in (
            (-0.16, "jev_frozen", "Jev + signed corrections"),
            (0.16, "secondary_llm", "GPT-5.5"),
        ):
            ax.barh(
                np.arange(len(names)) + offset,
                [frame.loc[name, f"{judge}_{metric}"] for name in names],
                height=0.30,
                color=colors[judge],
                label=title,
            )
        ax.set(
            yticks=np.arange(len(names)),
            yticklabels=[label(name) for name in names],
            xlabel=f"{'nDCG' if metric == 'ndcg' else 'Recall'}@{primary}",
            xlim=(0, 1),
            title=(
                f"{'nDCG' if metric == 'ndcg' else 'Recall'}@{primary} "
                f"· eligible queries {int(frame.iloc[0][f'jev_frozen_{metric}_n'])} / "
                f"{int(frame.iloc[0][f'secondary_llm_{metric}_n'])}"
            ),
        )
        ax.invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, fontsize=9)
    fig.savefig(output / "quality_by_judge.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    agreement = read(output / "judge_agreement.json")
    matrix = np.asarray(
        next(row for row in agreement if row["group"] == "held_out")["matrix"]
    )
    fig, ax = plt.subplots(figsize=(5.2, 4.5), layout="constrained")
    image = ax.imshow(matrix, cmap="YlGnBu")
    for y in range(4):
        for x in range(4):
            ax.text(
                x,
                y,
                str(matrix[y, x]),
                va="center",
                ha="center",
                color="white" if matrix[y, x] > matrix.max() * 0.55 else "#17313E",
            )
    ax.set(
        xticks=range(4),
        yticks=range(4),
        xlabel="GPT-5.5 grade",
        ylabel="Original frozen Jev grade",
        title="Held-out relevance-grade agreement",
    )
    fig.colorbar(image, ax=ax, label="Query–document pairs")
    fig.savefig(output / "judge_confusion.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    original = read(ROOT / "data/judgments/qrels.json")["grades"]
    secondary_path = Path(
        read(output / "manifest.json")["annotations"]["secondary_llm"]["path"]
    )
    if not secondary_path.is_absolute():
        secondary_path = ROOT / secondary_path
    secondary = read(secondary_path)["grades"]
    query_data = {q["query_id"]: q for q in read(ROOT / "data/queries.json")}
    documents = read(ROOT / "data/documents.json")
    records = read(secondary_path.parent / "annotations.json")["labels"]
    evidence = {(r["query_id"], r["document_id"]): r for r in records}
    disagreements = []
    for q in secondary:
        for d in documents:
            a, b = original[q][d], secondary[q][d]
            if a != b:
                disagreements.append(
                    dict(
                        query_id=q,
                        split=query_data[q]["split"],
                        query=query_data[q]["query"],
                        document_id=d,
                        document_title=documents[d].splitlines()[0],
                        jev_grade=a,
                        gpt55_grade=b,
                        crosses_relevance_boundary=(a >= 2) != (b >= 2),
                        difference=b - a,
                        reason=evidence[q, d]["reason"],
                        evidence=evidence[q, d]["evidence"],
                    )
                )
    table(output / "grade_disagreements.csv", disagreements)
    examples = sorted(
        [r for r in disagreements if r["split"] == "test"],
        key=lambda r: (r["crosses_relevance_boundary"], abs(r["difference"])),
        reverse=True,
    )[:12]
    write(output / "review_priority.json", examples)
    query_changes = pd.read_csv(output / "query_label_changes.csv")
    test_changes = query_changes[query_changes.split == "test"]
    coverage = dict(
        held_out_queries=len(test_changes),
        jev_relevant_pairs=int(test_changes.jev_relevant.sum()),
        gpt55_relevant_pairs=int(test_changes.secondary_relevant.sum()),
        jev_queries_without_relevant=int((test_changes.jev_relevant == 0).sum()),
        gpt55_queries_without_relevant=int(
            (test_changes.secondary_relevant == 0).sum()
        ),
        newly_unsupported_ids=test_changes.loc[
            (test_changes.jev_relevant > 0) & (test_changes.secondary_relevant == 0),
            "query_id",
        ].tolist(),
        newly_supported_ids=test_changes.loc[
            (test_changes.jev_relevant == 0) & (test_changes.secondary_relevant > 0),
            "query_id",
        ].tolist(),
    )
    write(output / "relevance_coverage_changes.json", coverage)
    human_rows = []
    for r in read(ROOT / "data/judgments/human_overrides.json"):
        q, d, g = r["query_id"], r["document_id"], r["grade"]
        if q not in secondary:
            continue
        human_rows.append(
            dict(
                query_id=q,
                document_id=d,
                human_grade=g,
                original_frozen_grade=original[q][d],
                gpt55_grade=secondary[q][d],
            )
        )
    table(output / "signed_human_checks.csv", human_rows)
    usage = read(
        secondary_path.parent
        / ("usage_subset.json" if "subset" in secondary_path.stem else "usage.json")
    )
    matched = paired[(paired.k == primary) & paired.metric.isin(["ndcg", "recall"])]
    test = next(row for row in agreement if row["group"] == "held_out")
    winner = frame.secondary_llm_ndcg.idxmax()
    original_winner = frame.jev_frozen_ndcg.idxmax()
    salient = next(
        (r for r in agreement if r["group"] == "held_out_either_judge_relevant"), None
    )
    delta = (
        frame.loc["qwen", "secondary_llm_ndcg"] - frame.loc["qwen", "jev_frozen_ndcg"]
    )
    out = [
        "# Retrieval results under a second relevance judge",
        "",
        f"This comparison uses the {len(secondary)} fully annotated queries available from the "
        f"125-query dataset. It contains {coverage['held_out_queries']} of the original 89 held-out "
        "queries. The remaining queries have no secondary labels and are excluded from both sides "
        "of this comparison. The original full-test results remain separately available.",
        "",
        f"GPT-5.5 supplied {usage['pair_labels']:,} validated query–document labels in this subset. "
        f"The same saved retrieval rankings were evaluated against the original frozen Jev labels "
        f"and the GPT-5.5 labels. At K={primary}, the leading model was {label(original_winner)} under "
        f"the original annotations and {label(winner)} under GPT-5.5. "
        f"Qwen's nDCG@{primary} changed by {delta:+.3f}.",
        "",
        "## Annotation and comparison protocol",
        "",
        "The secondary model was gpt-5.5-2026-04-23 with medium reasoning. Each request contained "
        "five queries and all 20 articles. Each query received a 0–3 label and short reason for every "
        "article. Positive labels required a supporting quote, verified against that article after "
        "whitespace normalisation. No retrieval rankings, scores, model identities, original Jev labels, "
        "or signed corrections were supplied to GPT-5.5. Query and article order used seeded shuffles.",
        "",
        "Original article/query text, split, retrieval outputs, original calibration choices and "
        "latency observations were held fixed. The original benchmark uses three signed human overrides. "
        "The secondary dataset contains GPT-5.5 labels only. "
        "Full-corpus batched context differs from Jev's single-pair context, so changes reflect both "
        "the judge and the annotation protocol.",
        "",
        f"The run used {usage['completed_requests']} completed requests, including validation retries. "
        f"Estimated successful-response cost was $ {usage['cost_estimate_usd']:.2f} at the recorded list rates.",
        "Some validation retries were triggered by quote-formatting delimiters around literal evidence. "
        "After annotation ended, the validator was corrected to accept those delimiters only when "
        "the inner text matches the source. The saved labels and scores were not changed by that fix.",
        "",
        "## Primary results",
        "",
        "Each metric is a macro-average over its eligible held-out queries. nDCG includes queries "
        "with any positive ideal gain. Recall, hit rate, precision and MRR include queries with at least "
        "one grade 2–3 article. Eligibility can differ between judges.",
        "",
        "| Retriever | Jev nDCG@5 | GPT nDCG@5 | Jev Recall@5 | GPT Recall@5 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in names:
        r = frame.loc[name]
        out.append(
            f"| {label(name)} | {r.jev_frozen_ndcg:.3f} | {r.secondary_llm_ndcg:.3f} | "
            f"{r.jev_frozen_recall:.3f} | {r.secondary_llm_recall:.3f} |"
        )
    n = frame.loc[names[0]]
    out.extend(
        [
            "",
            f"nDCG denominators are {int(n.jev_frozen_ndcg_n)} for the original benchmark and "
            f"{int(n.secondary_llm_ndcg_n)} for GPT-5.5. Recall denominators are "
            f"{int(n.jev_frozen_recall_n)} and {int(n.secondary_llm_recall_n)} respectively.",
            "",
            f"The original labels mark {coverage['jev_relevant_pairs']} held-out query–article pairs as "
            f"substantially relevant, compared with {coverage['gpt55_relevant_pairs']} under GPT-5.5. "
            f"The number of held-out queries with no grade 2–3 article is "
            f"{coverage['jev_queries_without_relevant']} and {coverage['gpt55_queries_without_relevant']} respectively. "
            "Changing the relevant-document sets changes recall denominators as well as relevance gains.",
            "",
            "![Quality by judge](quality_by_judge.png)",
            "",
            "## Comparing identical eligible queries",
            "",
            "The table below restricts each metric to queries eligible under both judges. "
            "Intervals use 5,000 paired bootstrap draws of the original intent families. "
            "Differences are GPT minus original Jev.",
            "",
            "| Retriever | Metric | Original | GPT | Difference | 95% interval | Queries |",
            "|---|---|---:|---:|---:|---|---:|",
        ]
    )
    for _, r in matched.iterrows():
        out.append(
            f"| {label(r.model)} | {r.metric}@5 | {r.jev_common_mean:.3f} | "
            f"{r.secondary_common_mean:.3f} | {r.estimate:+.3f} | "
            f"[{r.lower95:+.3f}, {r.upper95:+.3f}] | {int(r.queries)} |"
        )
    out.extend(
        [
            "",
            "## Agreement and interpretation",
            "",
            f"On all held-out query–document pairs, the judges agreed on exact grade for {test['exact']:.1%} "
            f"and the grade 2–3 relevance boundary for {test['binary']:.1%}. "
            f"Quadratic-weighted Cohen's kappa was {test['weighted_kappa']:.3f}.",
            "",
            (
                f"Among the {salient['n']} held-out pairs considered relevant by either judge, "
                f"binary agreement was {salient['binary']:.1%}. "
                "This focuses on pairs with positive evidence rather than pairs both judges call irrelevant."
                if salient
                else "No pair was considered relevant by either judge."
            ),
            "",
            "![Grade confusion](judge_confusion.png)",
            "",
            "A higher score under GPT-5.5 shows sensitivity to the labels. It does not by itself establish "
            "that either annotation set is correct. Review disagreements crossing the grade 1/2 boundary "
            "against the original article and customer intent. The three prior "
            "human checks are too few for a general judge-accuracy estimate.",
            "",
            "The second dataset's document lists are sorted by grade. Within-grade ordering is treated "
            "as tied relevance for retrieval metrics. They are reference labels, while the saved encoder "
            "rankings remain the predictions being scored.",
            "",
            "## Concrete policy disagreement",
            "",
            "For q069, “Unlimited fair use cap?”, both judges graded d005 (Unlimited Data Fair Use Policy) "
            "as 3. Jev also graded d007 (EU Roaming) and d016 (Data Add-ons and Boosters) as 3, while GPT "
            "graded them 0. The source articles describe different conditions: the domestic Unlimited "
            "policy discusses a 650GB monthly threshold; the EU article discusses a 25GB roaming "
            "allowance; the booster article lists add-on sizes and validity. Qwen ranked those three "
            "articles first, second and third respectively. This example supports reviewing Jev's "
            "overly broad relevance assignments, while keeping the model's actual retrieval mistakes visible.",
            "",
            "## Scope limits",
            "",
            "The run ended after 22 of the 25 seeded batches because API credit was exhausted. The user "
            "chose to complete the analysis on the 110 available queries. All 20 articles have validated "
            "labels for every included query. Fifteen queries remain unannotated by GPT and are absent "
            "from both sides of this comparison. The subset is the completed prefix of the planned "
            "shuffled batches and can change estimates relative to the original full test set. "
            "Intervals are conditional on this available subset and the two sets of judgments.",
            "",
            "Jev's marginal labels and GPT's exclusions can both require review. The inspected policy "
            "example identifies a relevance problem, while the full 2,200 pairs have not been independently "
            "human-adjudicated. The secondary model and full-corpus batching are two changes in the "
            "annotation method, which prevents attributing every difference to the model alone.",
            "",
            "## Evidence files",
            "",
            "- primary_side_by_side.csv contains primary metrics and both query denominators.",
            "- summary.csv and per_query.csv contain all metrics at K=1,3,5,10.",
            "- common_query_comparison.csv contains paired changes on shared eligible queries.",
            "- model_vs_starter.csv tests each existing model against the starter under each judge.",
            "- system_ranking.csv records Kendall's tau-b between model orderings.",
            "- grade_disagreements.csv and review_priority.json provide evidence for human review.",
            "- rejection_frozen_thresholds.csv re-scores the original acceptance decisions.",
            "- manifest.json records annotation paths and original file checksums.",
            "",
            "The original results remain in the results folder. This comparison and all secondary annotations "
            "have their own paths recorded in the manifest.",
            "",
        ]
    )
    (output / "REPORT.md").write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    report(p.parse_args().output)
