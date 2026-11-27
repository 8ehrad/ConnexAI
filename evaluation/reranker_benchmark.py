"""Local Qwen cross-encoder retrieval over the full 20-article corpus."""

import argparse
from pathlib import Path
import random
from time import perf_counter_ns

import numpy as np
from .benchmark import hardware
from .io import ROOT, digest, read, write
from .retrieval import top_k

PREFIX = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
TASK = "Given a customer support utterance, retrieve articles that provide evidence for the requested intent."


def run(model_path: Path, batch_size: int, pilot: bool = False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(4)
    if not torch.backends.mps.is_available():
        raise RuntimeError("This configuration requires the Apple GPU")
    config = read(ROOT / "strong_config.json")
    docs = read(ROOT / "data/documents.json")
    queries = read(ROOT / "data/queries.json")
    ids = list(docs)
    meta = read(model_path / "meta.json")
    start = perf_counter_ns()
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, padding_side="right", local_files_only=True
    )
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        .to("mps")
        .eval()
    )
    torch.mps.synchronize()
    load_ms = (perf_counter_ns() - start) / 1e6
    prefix = tokenizer.encode(PREFIX, add_special_tokens=False)
    suffix = tokenizer.encode(SUFFIX, add_special_tokens=False)
    yes = tokenizer.convert_tokens_to_ids("yes")
    no = tokenizer.convert_tokens_to_ids("no")
    decision_vector = (
        model.lm_head.weight[yes].float() - model.lm_head.weight[no].float()
    ).detach()
    if model.lm_head.bias is not None:
        raise ValueError("This scoring implementation expects the Qwen bias-free head")

    def request(query):
        t0 = perf_counter_ns()
        pairs = [
            f"<Instruct>: {TASK}\n<Query>: {query}\n<Document>: {text}"
            for text in docs.values()
        ]
        tokens = tokenizer(
            pairs,
            padding=False,
            truncation=True,
            max_length=4096 - len(prefix) - len(suffix),
        )
        for i, sequence in enumerate(tokens["input_ids"]):
            tokens["input_ids"][i] = prefix + sequence + suffix
        lengths = [len(s) for s in tokens["input_ids"]]
        t1 = perf_counter_ns()
        scores = []
        with torch.inference_mode():
            for offset in range(0, len(ids), batch_size):
                inputs = tokenizer.pad(
                    {"input_ids": tokens["input_ids"][offset : offset + batch_size]},
                    padding=True,
                    return_tensors="pt",
                ).to("mps")
                hidden = model.model(**inputs, use_cache=False).last_hidden_state
                last = inputs["attention_mask"].sum(dim=1) - 1
                pooled = hidden[torch.arange(hidden.shape[0], device="mps"), last]
                scores.extend((pooled.float() @ decision_vector).cpu().tolist())
        torch.mps.synchronize()
        t2 = perf_counter_ns()
        values = np.asarray(scores)
        if not np.isfinite(values).all():
            raise ValueError("Reranker produced non-finite scores; run excluded")
        ranking = top_k(values, ids, len(ids))
        t3 = perf_counter_ns()
        return dict(
            ranking=ranking,
            scores=scores,
            gate=float(values.max()),
            tokens=max(lengths),
            characters=len(query),
            ms=dict(
                preprocess=(t1 - t0) / 1e6,
                embed=0.0,
                dense=0.0,
                bm25=0.0,
                fusion=0.0,
                rerank=(t2 - t1) / 1e6,
                rank=(t3 - t2) / 1e6,
                total=(t3 - t0) / 1e6,
            ),
        )

    if pilot:
        calibration = [q for q in queries if q["split"] == "calibration"]
        for q in calibration[:2]:
            request(q["query"])
        timings = []
        for size in (4, 10, 20):
            batch_size = size
            samples = [request(q["query"])["ms"]["total"] for q in calibration[:4]]
            timings.append(
                dict(
                    pair_batch_size=size,
                    samples_ms=samples,
                    median_ms=float(np.median(samples)),
                )
            )
            print(timings[-1], flush=True)
        write(
            ROOT / config["results"] / "reranker_batch_pilot.json",
            dict(
                scope="first four calibration queries; latency only", candidates=timings
            ),
        )
        return
    rng = random.Random(config["seed"])
    for q in rng.sample(queries, config["warmup"]):
        request(q["query"])
    rows = {}
    for repeat in range(config["repeats"]):
        for count, q in enumerate(rng.sample(queries, len(queries)), 1):
            item = request(q["query"])
            ms = item.pop("ms")
            row = rows.setdefault(q["query_id"], dict(**item, ms=[]))
            if row["ranking"] != item["ranking"]:
                raise ValueError("Reranker order changed across repeats")
            row["ms"].append(ms)
            if count % 25 == 0:
                print(f"reranker pass {repeat + 1}: {count}/{len(queries)}", flush=True)
        print("reranker pass", repeat + 1, flush=True)
        if repeat == 0:
            write(
                ROOT / config["results"] / "reranker_first_pass.json",
                dict(
                    rows=rows,
                    note="Quality checkpoint; final timings require all three passes",
                ),
            )
    result = dict(
        name="qwen06_reranker",
        dataset=digest([docs, queries]),
        configuration=digest(config),
        document_ids=ids,
        rows=rows,
        hardware=hardware(),
        backend="transformers MPS",
        precision="BF16 backbone / FP32 yes-no head",
        threads=4,
        repeats=config["repeats"],
        warmup=config["warmup"],
        source=dict(repo=meta["id"], revision=meta["sha"]),
        strategy="Full-corpus cross-encoder scoring",
        pair_batch_size=batch_size,
        model_load_ms=load_ms,
        task=TASK,
        prefix=PREFIX,
        suffix=SUFFIX,
        padding_side="right",
        pooling="last valid token",
        scoring="FP32 dot product with yes-minus-no output head weights",
        use_cache=False,
        note="Direct ranking of all 20 articles; preprocessing and pair tokenization included",
    )
    write(ROOT / config["results"] / "runs/qwen06_reranker.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    run(a.model_path, a.batch_size, a.pilot)
