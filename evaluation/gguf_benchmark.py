"""Quantized embedding inference through a workspace-local Ollama Metal runtime."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
from time import perf_counter_ns
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np

from .benchmark import hardware
from .io import ROOT, digest, read, write
from .retrieval import top_k

MODEL = "qwen3-embedding-8b-q4"
HOST = "http://127.0.0.1:11439/api/"


def api(endpoint: str, body: dict) -> dict:
    request = Request(
        HOST + endpoint, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with build_opener(ProxyHandler({})).open(request, timeout=600) as r:
        return json.load(r)


def create(gguf: Path, model_store: Path) -> str:
    sha = hashlib.file_digest(gguf.open("rb"), "sha256").hexdigest()
    blob = model_store / "blobs" / ("sha256-" + sha)
    blob.parent.mkdir(parents=True, exist_ok=True)
    if not blob.exists():
        os.link(gguf, blob)
    result = api(
        "create",
        dict(
            model=MODEL,
            files={gguf.name: "sha256:" + sha},
            stream=False,
            parameters={"num_ctx": 4096, "num_thread": 4},
        ),
    )
    if result.get("status") != "success":
        raise ValueError("GGUF model import failed")
    return sha


def embed(text: str) -> tuple[np.ndarray, dict]:
    response = api(
        "embed",
        dict(
            model=MODEL,
            input=text,
            truncate=False,
            keep_alive="10m",
            options={"num_ctx": 4096, "num_thread": 4},
        ),
    )
    vector = np.asarray(response["embeddings"][0], dtype=np.float32)
    norm = np.linalg.norm(vector)
    if not np.isfinite(vector).all() or norm <= 0:
        raise ValueError("Invalid embedding")
    return vector / norm, response


def run(gguf: Path, model_store: Path):
    config = read(ROOT / "strong_config.json")
    docs = read(ROOT / "data/documents.json")
    queries = read(ROOT / "data/queries.json")
    ids = list(docs)
    source = read(gguf.parent / "meta.json")
    sha = create(gguf, model_store)
    instruction = config["models"]["qwen06_mps"]["query_prefix"]
    show = api("show", {"model": MODEL})
    pooling = show.get("model_info", {}).get("qwen3.pooling_type")
    if pooling != 3:
        raise ValueError(f"Expected last-token pooling (3), received {pooling}")
    write(ROOT / config["results"] / "gguf_model_metadata.json", show)
    start = perf_counter_ns()
    embeddings = []
    for text in docs.values():
        vector, _ = embed(text)
        embeddings.append(vector)
    matrix = np.stack(embeddings)
    indexing = (perf_counter_ns() - start) / 1e6
    with build_opener(ProxyHandler({})).open(HOST + "ps", timeout=30) as response:
        residency = json.load(response)
    write(ROOT / config["results"] / "gguf_residency.json", residency)

    def request(text):
        start = perf_counter_ns()
        prepared = instruction + text
        t = perf_counter_ns()
        vector, response = embed(prepared)
        end = perf_counter_ns()
        scores = matrix @ vector
        ranking = top_k(scores, ids, len(ids))
        finish = perf_counter_ns()
        return dict(
            ranking=ranking,
            scores=scores.tolist(),
            gate=float(scores.max()),
            ms=dict(
                preprocess=(t - start) / 1e6,
                embed=(end - t) / 1e6,
                dense=(finish - end) / 1e6,
                bm25=0.0,
                fusion=0.0,
                rank=0.0,
                total=(finish - start) / 1e6,
            ),
            tokens=response.get("prompt_eval_count"),
        )

    rng = random.Random(config["seed"])
    for q in rng.sample(queries, config["warmup"]):
        request(q["query"])
    rows = {}
    for _ in range(config["repeats"]):
        for q in rng.sample(queries, len(queries)):
            item = request(q["query"])
            ms = item.pop("ms")
            item["characters"] = len(q["query"])
            row = rows.setdefault(q["query_id"], dict(**item, ms=[]))
            if row["ranking"] != item["ranking"]:
                raise ValueError("GGUF ranks differ across serial repeats")
            row["ms"].append(ms)
    name = "qwen8_q4_metal"
    result = dict(
        name=name,
        component=None,
        constant=None,
        dataset=digest([docs, queries]),
        configuration=digest(config),
        document_ids=ids,
        rows=rows,
        hardware=hardware(),
        runtime=dict(
            backend="ollama Metal",
            endpoint=HOST,
            note="Loopback serialization and transport included in online time",
            residency=residency,
        ),
        source=dict(
            repo=source["id"], revision=source["sha"], file=gguf.name, sha256=sha
        ),
        precision="Q4_K_M weights, float32 returned embeddings",
        threads=4,
        repeats=config["repeats"],
        warmup=config["warmup"],
        dense_metadata=dict(
            dimensions=int(matrix.shape[1]),
            index_bytes=matrix.nbytes,
            model_file_bytes=gguf.stat().st_size,
            index_ms=indexing,
        ),
    )
    write(ROOT / config["results"] / "runs" / f"{name}.json", result)
    api("embed", dict(model=MODEL, input="", keep_alive=0))
    print(
        name,
        "completed",
        len(queries) * config["repeats"],
        "timed requests",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gguf", type=Path, required=True)
    p.add_argument("--model-store", type=Path, required=True)
    a = p.parse_args()
    run(a.gguf.resolve(), a.model_store.resolve())
