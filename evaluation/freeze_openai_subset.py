"""Freeze only cached, fully validated query batches, without making API calls."""

from .io import ROOT, digest, read, write
from .openai_judge import DIRECTORY, SETTINGS, estimate_cost, validate


def freeze_subset():
    docs = read(ROOT / "data/documents.json")
    queries = read(ROOT / "data/queries.json")
    query_map = {q["query_id"]: q for q in queries}
    protocol = read(DIRECTORY / "protocol.json")
    if protocol["dataset"] != digest([docs, queries]):
        raise ValueError("Dataset differs from cached annotation protocol")
    records = sorted(
        [read(path) for path in (DIRECTORY / "cache").glob("*.json")],
        key=lambda row: row["batch"],
    )
    grades = {}
    annotations = []
    ranks = {}
    for record in records:
        batch_ids = protocol["batch_query_ids"][record["batch"]]
        validate(record["labels"], [query_map[q] for q in batch_ids], docs)
        for row in record["labels"]["queries"]:
            q = row["query_id"]
            if q in grades:
                raise ValueError("Repeated query across batches")
            grades[q] = {d["document_id"]: d["grade"] for d in row["documents"]}
            ranks[q] = [d["document_id"] for d in row["documents"]]
            for doc in row["documents"]:
                annotations.append(
                    dict(query_id=q, intent=row["intent"], batch=record["batch"], **doc)
                )
    write(
        DIRECTORY / "qrels_subset.json",
        dict(
            provider="openai",
            model=SETTINGS["model"],
            dataset=protocol["dataset"],
            protocol=SETTINGS["protocol_version"],
            rubric=SETTINGS["rubric_version"],
            query_scope=sorted(grades),
            complete_annotation=False,
            original_queries=len(queries),
            grades=grades,
        ),
    )
    write(
        DIRECTORY / "annotations.json",
        dict(
            provider="openai",
            model=SETTINGS["model"],
            dataset=protocol["dataset"],
            complete_annotation=False,
            labels=annotations,
        ),
    )
    write(
        DIRECTORY / "rankings_subset.json",
        dict(
            rankings=ranks,
            note="All documents are graded for each included query. Within-grade order is tied.",
        ),
    )
    raws = [read(path) for path in (DIRECTORY / "raw").glob("*.json")]
    write(
        DIRECTORY / "usage_subset.json",
        dict(
            model=SETTINGS["model"],
            batches=len(records),
            completed_requests=len(raws),
            pair_labels=len(annotations),
            annotated_queries=len(grades),
            planned_queries=len(queries),
            complete_annotation=False,
            cost_estimate_usd=sum(estimate_cost(r["response"]["usage"]) for r in raws),
            usage=[r["response"]["usage"] for r in raws],
        ),
    )
    print(
        len(grades), "fully annotated queries frozen,", len(annotations), "pair labels"
    )


if __name__ == "__main__":
    freeze_subset()
