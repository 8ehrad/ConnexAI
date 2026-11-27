"""Exercise entry points. Run from the project directory."""

import argparse
from pathlib import Path
from .config import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "prepare-data",
            "download",
            "annotate",
            "freeze",
            "audit",
            "benchmark",
            "evaluate",
            "report",
            "integrated-report",
        ],
    )
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--model", nargs="+")
    parser.add_argument("--local-audit", action="store_true")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--int8", action="store_true")
    args = parser.parse_args()
    config = load()
    if args.stage == "prepare-data":
        from .dataset import prepare

        prepare()
    elif args.stage == "download":
        from huggingface_hub import snapshot_download

        for repo, rev in dict.fromkeys(
            (m["repo"], m["revision"]) for m in config["models"].values()
        ):
            snapshot_download(
                repo,
                revision=rev,
                allow_patterns=["*.json", "*.txt", "model.safetensors"],
                ignore_patterns=["onnx/*", "openvino/*"],
            )
    elif args.stage == "annotate":
        from .annotation import exhaustive

        exhaustive(config["jev"])
    elif args.stage == "freeze":
        from .annotation import freeze

        freeze()
    elif args.stage == "audit":
        from .audit import audit

        audit(config, args.local_audit)
    elif args.stage == "benchmark":
        from .benchmark import run

        for model in args.model or ["bm25", *config["models"]]:
            if model not in [*config["models"], "bm25"]:
                parser.error(f"Unknown model {model}")
            if args.int8 and model == "bm25":
                parser.error("INT8 is available only for dense models")
            run(model, config, args.model_dir, quantized=args.int8)
    elif args.stage == "evaluate":
        from .evaluate import evaluate

        evaluate(config, args.model_dir, args.replay)
    elif args.stage == "integrated-report":
        from .integrated import replay

        replay()
    else:
        from .plots import report

        report(config)


if __name__ == "__main__":
    main()
