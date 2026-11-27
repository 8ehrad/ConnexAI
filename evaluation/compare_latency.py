"""Matched serial measurements for dense versus fusion overhead."""

import argparse
import random
from pathlib import Path
import numpy as np
from .io import ROOT, read, table, write
from .retrieval import BM25, Dense, request


def compare(model_dir: Path | None):
    import torch

    config = read(ROOT / "config.json")
    torch.set_num_threads(config["threads"])
    out = ROOT / config["results"]
    selected = read(out / "calibration.json")
    docs = read(ROOT / "data/documents.json")
    qs = read(ROOT / "data/test.json")
    ids = list(docs)
    dense = Dense(
        config["models"][selected["selected"]], list(docs.values()), model_dir
    )
    lexical = BM25(list(docs.values()), **config["bm25"])
    c = selected["constant"]
    arms = {"dense": (None, None), "hybrid": (lexical, c)}
    rng = random.Random(config["seed"])

    def timed(q, arm):
        return request(q["query"], ids, dense, *arms[arm])["ms"]["total"]

    for q in qs[: config["warmup"]]:
        for arm in arms:
            timed(q, arm)
    rows = []
    for rep in range(config["repeats"]):
        for q in rng.sample(qs, len(qs)):
            a = rng.sample(list(arms), 2)
            pair = {arm: timed(q, arm) for arm in a}
            rows.append(
                dict(
                    query_id=q["query_id"],
                    repeat=rep,
                    first=a[0],
                    **pair,
                    difference_ms=pair["hybrid"] - pair["dense"],
                )
            )
    table(out / "matched_hybrid_latency.csv", rows)
    stats = {
        f"{m}_p95_ms": float(np.percentile([r[m] for r in rows], 95)) for m in arms
    }
    write(
        out / "matched_hybrid_summary.json",
        dict(
            samples_per_arm=len(rows),
            **stats,
            median_paired_ms=float(np.median([r["difference_ms"] for r in rows])),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path)
    compare(p.parse_args().model_dir)
