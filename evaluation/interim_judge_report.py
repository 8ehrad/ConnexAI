"""Explicit partial comparison when OpenAI's credit limit interrupts annotation."""


from .audit import agreement
from .io import ROOT, read, table, write
from .metrics import mean, ranking_metrics


def report():
    source = ROOT / "data/judgments/openai_gpt55_batched"
    protocol = read(source / "protocol.json")
    records = [read(p) for p in (source / "cache").glob("*.json")]
    queries = {q["query_id"]: q for q in read(ROOT / "data/queries.json")}
    docs = read(ROOT / "data/documents.json")
    old = read(ROOT / "data/judgments/qrels.json")["grades"]
    new = {}
    for batch in records:
        for q in batch["labels"]["queries"]:
            if q["query_id"] in new:
                raise ValueError("Overlapping cached batches")
            labels = q["documents"]
            if {r["document_id"] for r in labels} != set(docs) or len(labels) != len(
                docs
            ):
                raise ValueError("Incomplete cached query")
            new[q["query_id"]] = {r["document_id"]: r["grade"] for r in labels}
    test = [q for q in new if queries[q]["split"] == "test"]
    if not test:
        raise ValueError("No validated held-out queries")
    output = ROOT / "comparison/interim"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in sorted((ROOT / "results/runs").glob("*.json")):
        run = read(p)
        for judge, grades in (("jev_frozen_same_subset", old), ("gpt55_partial", new)):
            scores = {
                q: ranking_metrics(run["rows"][q]["ranking"], grades[q], 5)
                for q in test
            }
            for scope in ("own_eligible", "common_eligible"):
                result = dict(
                    model=p.stem, judge=judge, scope=scope, test_queries=len(test)
                )
                for metric in ("ndcg", "recall", "hit", "precision", "mrr"):
                    available = [q for q in test if scores[q][metric] is not None]
                    if scope == "common_eligible":
                        other = new if grades is old else old
                        available = [
                            q
                            for q in available
                            if ranking_metrics(run["rows"][q]["ranking"], other[q], 5)[
                                metric
                            ]
                            is not None
                        ]
                    result[metric] = mean(scores[q][metric] for q in available)
                    result[metric + "_n"] = len(available)
                rows.append(result)
    table(output / "same_query_subset.csv", rows)
    grade_agreement = agreement(
        [old[q][d] for q in test for d in docs], [new[q][d] for q in test for d in docs]
    )
    raw = [read(p) for p in (source / "raw").glob("*.json")]
    from .openai_judge import estimate_cost

    costs = sum(estimate_cost(r["response"]["usage"]) for r in raw)
    write(
        output / "status.json",
        dict(
            status="blocked",
            reason="OpenAI returned credit_balance_exhausted",
            model=protocol["settings"]["model"],
            dataset=protocol["dataset"],
            complete_queries=len(new),
            planned_queries=len(queries),
            complete_pairs=len(new) * len(docs),
            complete_batches=len(records),
            planned_batches=len(protocol["batch_query_ids"]),
            completed_query_ids=sorted(new),
            held_out_query_ids=sorted(test),
            completed_raw_responses=len(raw),
            estimated_recorded_response_cost_usd=costs,
            held_out_agreement=grade_agreement,
            complete_annotation=False,
        ),
    )
    main = {
        (r["model"], r["judge"]): r for r in rows if r["scope"] == "common_eligible"
    }
    text = [
        "# Interim judge comparison — incomplete annotation",
        "",
        f"OpenAI returned credit_balance_exhausted after {len(records)} batches passed validation. "
        f"These cover {len(new)} of {len(queries)} queries and {len(new) * len(docs)} of 2,500 pairs. "
        f"Only {len(test)} held-out queries have complete secondary labels so far.",
        "",
        "The figures below evaluate the same saved retrieval rankings and the same completed held-out "
        "queries under both judges. Each metric uses the intersection of queries eligible under both "
        "annotation sets. They are preliminary subset results and should not replace the original "
        "full-test scores or be treated as a complete independent evaluation.",
        "",
        "| Retriever | Jev subset nDCG@5 | GPT subset nDCG@5 | Jev subset Recall@5 | GPT subset Recall@5 |",
        "|---|---:|---:|---:|---:|",
    ]
    for model in sorted({r["model"] for r in rows}):
        a = main[model, "jev_frozen_same_subset"]
        b = main[model, "gpt55_partial"]
        text.append(
            f"| {model} | {a['ndcg']:.3f} | {b['ndcg']:.3f} | {a['recall']:.3f} | {b['recall']:.3f} |"
        )
    exemplar = next(iter(main.values()))
    text += [
        "",
        f"Shared eligible query counts are {exemplar['ndcg_n']} for nDCG and "
        f"{exemplar['recall_n']} for recall. Full denominators and own-eligible results are "
        "in same_query_subset.csv.",
        "",
        f"On this completed held-out subset, exact grade agreement is {grade_agreement['exact']:.1%} "
        f"and binary relevance agreement is {grade_agreement['binary']:.1%}. "
        f"Quadratic-weighted kappa is {grade_agreement['weighted_kappa']:.3f}.",
        "",
        "GPT-5.5 received five queries and all 20 articles per request, with the same 0–3 rubric and "
        "verified supporting quotes for positive grades. It received no original judgments or retrieval "
        "outputs. Full-corpus context differs from Jev's single-pair context. This is an additional "
        "methodological difference when interpreting disagreement.",
        "",
        f"There are {len(raw)} recorded completed responses, including validation retries, with an "
        f"estimated list-price token cost of $ {costs:.2f}. This estimate uses reported token usage "
        "and can differ from the account's billing balance.",
        "",
        "Completed validated batches and raw attempts are preserved for resumption. "
        "The original Jev data and full-test result files retain their original checksums.",
        "",
    ]
    (output / "INTERIM.md").write_text("\n".join(text), encoding="utf-8")


if __name__ == "__main__":
    report()
