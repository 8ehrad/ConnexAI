"""Validate experiment settings before starting expensive work."""

from .io import ROOT, read


def load() -> dict:
    config = read(ROOT / "config.json")
    if (
        not config["models"]
        or config["primary_k"] not in config["k"]
        or min(config["k"]) < 1
        or config["bootstrap"] < 1
        or config["warmup"] < 0
        or config["repeats"] < 1
        or config["threads"] < 1
    ):
        raise ValueError("Invalid model, ranking, or benchmark settings")
    if (
        not 0 < config["rejection"]["min_useful_acceptance"] <= 1
        or not config["rrf"]
        or min(config["rrf"]) <= 0
        or config["hybrid_budget_ms"] <= 0
        or config["jev"]["concurrency"] < 1
        or config["jev"]["retries"] < 0
    ):
        raise ValueError("Invalid calibration, fusion, or judge settings")
    for name, model in config["models"].items():
        if (
            not model["revision"]
            or not model["repo"]
            or model["dtype"] not in {"float32", "float16", "bfloat16"}
        ):
            raise ValueError(f"Invalid configuration for {name}")
    return config
