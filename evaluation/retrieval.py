"""Exact dense, lexical and reciprocal-rank-fusion retrieval."""

from collections import Counter
from collections.abc import Sequence
from pathlib import Path
import importlib.metadata
import math
import re
import tempfile
from time import perf_counter_ns

import numpy as np
from .io import ROOT, digest


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def order(scores: np.ndarray) -> np.ndarray:
    if not np.isfinite(scores).all():
        raise ValueError("Ranking requires finite scores")
    return np.argsort(-scores, kind="stable")


def top_k(scores: np.ndarray, ids: Sequence[str], k: int) -> list[str]:
    return [ids[i] for i in order(scores)[: max(0, k)]]


class BM25:
    def __init__(self, texts: Sequence[str], k1: float, b: float):
        self.k1 = k1
        self.bags = [Counter(words(t)) for t in texts]
        lengths = np.array([sum(x.values()) for x in self.bags])
        self.norm = (
            k1 * (1 - b + b * lengths / max(1, lengths.mean()))
            if len(lengths)
            else lengths
        )
        df = Counter(w for bag in self.bags for w in bag)
        self.idf = {
            w: math.log1p((len(texts) - freq + 0.5) / (freq + 0.5))
            for w, freq in df.items()
        }

    def search(self, query: str) -> np.ndarray:
        terms = Counter(words(query))
        return np.array(
            [
                sum(
                    n * self.idf[w] * bag[w] * (self.k1 + 1) / (bag[w] + norm)
                    for w, n in terms.items()
                    if w in bag
                )
                for bag, norm in zip(self.bags, self.norm)
            ],
            dtype=float,
        )


def rrf(lexical: np.ndarray, dense: np.ndarray, constant: float) -> np.ndarray:
    if len(lexical) != len(dense) or constant <= 0:
        raise ValueError("Fusion requires aligned arrays and a positive rank constant")
    scores = np.zeros(len(dense))
    for candidate_order in (order(dense), order(lexical)[lexical[order(lexical)] > 0]):
        scores[candidate_order] += 1 / (
            constant + np.arange(1, len(candidate_order) + 1)
        )
    return scores


class Dense:
    def __init__(
        self, spec: dict, texts: list[str], model_dir: Path | None, int8: bool = False
    ):
        import torch
        from sentence_transformers import SentenceTransformer

        self.torch = torch
        self.spec = spec
        self.device = spec["device"]
        local = model_dir / spec["repo"].split("/")[-1] if model_dir else None
        source = str(local) if local and local.is_dir() else spec["repo"]
        t = perf_counter_ns()
        self.model = SentenceTransformer(
            source,
            revision=spec["revision"],
            device=self.device,
            local_files_only=True,
            trust_remote_code=spec.get("trust_remote_code", False),
            model_kwargs={
                "torch_dtype": getattr(torch, spec["dtype"]),
                **spec.get("model_kwargs", {}),
            },
        )
        if spec.get("enforce_dtype", False):
            self.model.to(dtype=getattr(torch, spec["dtype"]))
        parameter_count = sum(p.numel() for p in self.model.parameters())
        float_weight_bytes = sum(
            p.numel() * p.element_size() for p in self.model.parameters()
        )
        if int8:
            if self.device != "cpu":
                raise ValueError("Dynamic INT8 requires CPU")
            torch.backends.quantized.engine = "qnnpack"
            layer = self.model[0]
            layer.auto_model = torch.ao.quantization.quantize_dynamic(
                layer.auto_model, {torch.nn.Linear}, dtype=torch.qint8
            )
        self.sync()
        load = (perf_counter_ns() - t) / 1e6
        version = importlib.metadata.version("sentence-transformers")
        transformers_version = importlib.metadata.version("transformers")
        cache = (
            ROOT
            / ".cache"
            / (
                digest(
                    [
                        spec,
                        texts,
                        int8,
                        torch.__version__,
                        version,
                        transformers_version,
                    ]
                )
                + ".npy"
            )
        )
        cache_hit = cache.exists()
        t = perf_counter_ns()
        if cache_hit:
            self.vectors = np.load(cache, allow_pickle=False)
        else:
            passages = [spec["document_prefix"] + s for s in texts]
            options = dict(prompt="", **spec.get("document_encode", {}))
            if "prompt_name" in options:
                options.pop("prompt", None)
            self.vectors = self.model.encode(
                passages,
                normalize_embeddings=spec["normalize"],
                batch_size=spec.get("document_batch_size", 4),
                show_progress_bar=False,
                **options,
            )
        self.sync()
        index = (perf_counter_ns() - t) / 1e6
        if not cache_hit:
            cache.parent.mkdir(exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=cache.parent, delete=False) as f:
                np.save(f, self.vectors)
            Path(f.name).replace(cache)
        serialized_bytes = None
        if spec.get("measure_serialized_state", True):
            with tempfile.TemporaryFile() as f:
                torch.save(self.model.state_dict(), f)
                serialized_bytes = f.tell()
        self.meta = dict(
            spec=spec,
            int8=int8,
            parameters=parameter_count,
            max_tokens=self.model.max_seq_length,
            dimensions=int(self.vectors.shape[1]),
            float_weight_bytes=float_weight_bytes,
            parameter_dtypes=sorted({str(p.dtype) for p in self.model.parameters()}),
            state_dict_bytes=serialized_bytes,
            index_bytes=self.vectors.nbytes,
            cached_index=cache_hit,
            model_load_ms=load,
            index_ms=index,
            index_docs_per_second=None if cache_hit else len(texts) * 1000 / index,
            pool_modules=[type(m).__name__ for m in self.model],
            transformers=transformers_version,
        )

    def sync(self) -> None:
        if self.device.startswith("mps"):
            self.torch.mps.synchronize()
        elif self.device.startswith("cuda"):
            self.torch.cuda.synchronize(self.device)

    def encode(self, text: str) -> np.ndarray:
        options = dict(prompt="", **self.spec.get("query_encode", {}))
        if "prompt_name" in options:
            options.pop("prompt", None)
        vector = self.model.encode(
            text,
            normalize_embeddings=self.spec["normalize"],
            batch_size=1,
            show_progress_bar=False,
            **options,
        )
        self.sync()
        return vector

    def token_length(self, text: str) -> int:
        return len(
            self.model.tokenizer(text, add_special_tokens=True, truncation=False)[
                "input_ids"
            ]
        )


def request(
    text: str,
    ids: list[str],
    dense: Dense | None,
    lexical: BM25 | None,
    constant: float | None = None,
) -> dict:
    start = perf_counter_ns()
    prepared = dense.spec["query_prefix"] + text if dense else text
    t = perf_counter_ns()
    times = {
        "preprocess": (t - start) / 1e6,
        "embed": 0.0,
        "dense": 0.0,
        "bm25": 0.0,
        "fusion": 0.0,
    }
    if dense:
        vector = dense.encode(prepared)
        end = perf_counter_ns()
        times["embed"] = (end - t) / 1e6
        d = dense.vectors @ vector
        t = perf_counter_ns()
        times["dense"] = (t - end) / 1e6
    if lexical:
        lexical_scores = lexical.search(text)
        end = perf_counter_ns()
        times["bm25"] = (end - t) / 1e6
        t = end
    if constant is not None:
        scores = rrf(lexical_scores, d, constant)
        end = perf_counter_ns()
        times["fusion"] = (end - t) / 1e6
        t = end
        # RRF scores are ranks, so use the dense component's top score as rejection signal.
        gate = float(d.max())
    elif dense:
        scores = d
        gate = float(d.max())
    else:
        scores = lexical_scores
        gate = float(lexical_scores.max())
    ranking = top_k(scores, ids, len(ids))
    end = perf_counter_ns()
    times["rank"] = (end - t) / 1e6
    times["total"] = (end - start) / 1e6
    return dict(ranking=ranking, scores=scores.tolist(), gate=gate, ms=times)
