"""Persist rankings and individual latency samples from local inference."""

from pathlib import Path
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
from time import perf_counter_ns

from .io import ROOT, digest, read, write
from .retrieval import BM25, Dense, request


def hardware() -> dict:
    result = {
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "python": sys.version,
    }
    if platform.system() == "Darwin":
        raw = subprocess.check_output(
            ["system_profiler", "SPHardwareDataType", "-json"], text=True
        )
        values = json.loads(raw)["SPHardwareDataType"][0]
        result.update(
            cpu=values.get("chip_type"),
            ram=values.get("physical_memory"),
            gpu=values.get("chip_type"),
        )
    return result


def run(
    name: str,
    config: dict,
    model_dir: Path | None,
    component: str | None = None,
    constant: float | None = None,
    quantized: bool = False,
) -> dict:
    import torch

    torch.set_num_threads(config["threads"])
    torch.manual_seed(config["seed"])
    docs = read(ROOT / "data/documents.json")
    queries = read(ROOT / "data/queries.json")
    ids = list(docs)
    texts = list(docs.values())
    t = perf_counter_ns()
    lexical = BM25(texts, **config["bm25"]) if name in {"bm25", "hybrid"} else None
    lexical_index_ms = (perf_counter_ns() - t) / 1e6 if lexical else None
    base = component or name
    dense = (
        Dense(config["models"][base], texts, model_dir, quantized)
        if base in config["models"]
        else None
    )
    rng = random.Random(config["seed"])
    for q in rng.sample(queries, min(config["warmup"], len(queries))):
        request(q["query"], ids, dense, lexical, constant)
    rows = {}
    for _ in range(config["repeats"]):
        for q in rng.sample(queries, len(queries)):
            record = request(q["query"], ids, dense, lexical, constant)
            samples = record.pop("ms")
            row = rows.setdefault(q["query_id"], dict(**record, ms=[]))
            if row["ranking"] != record["ranking"]:
                raise ValueError("A serial retrieval rank changed between repeats")
            row["ms"].append(samples)
    for q in queries:
        row = rows[q["query_id"]]
        row["characters"] = len(q["query"])
        row["tokens"] = (
            dense.token_length(dense.spec["query_prefix"] + q["query"])
            if dense
            else None
        )
    result = dict(
        name=name,
        component=component,
        constant=constant,
        dataset=digest([docs, queries]),
        configuration=digest(config),
        document_ids=ids,
        rows=rows,
        dense_metadata=dense.meta if dense else None,
        bm25_index_ms=lexical_index_ms,
        hardware=hardware(),
        torch=torch.__version__,
        sentence_transformers=importlib.metadata.version("sentence-transformers"),
        threads=torch.get_num_threads(),
        runtime={
            k: os.environ.get(k)
            for k in (
                "OMP_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "TOKENIZERS_PARALLELISM",
            )
        },
        warmup=config["warmup"],
        repeats=config["repeats"],
    )
    dest = (
        ROOT
        / config["results"]
        / "runs"
        / (name + ("_int8" if quantized else "") + ".json")
    )
    write(dest, result)
    print(f"{dest.stem}: {len(queries) * config['repeats']} timed requests", flush=True)
    return result
