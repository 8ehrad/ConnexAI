"""Download public, pinned stronger checkpoints; no evaluation data is uploaded."""

import argparse
from pathlib import Path
from huggingface_hub import snapshot_download
from .io import ROOT, read, write

EXTRA = {
    "Qwen/Qwen3-Embedding-8B-GGUF": "69d0e58a13e463cd99a9b83e3f5fee7c10265fab",
    "Qwen/Qwen3-Reranker-0.6B": "e61197ed45024b0ed8a2d74b80b4d909f1255473",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    specs = read(ROOT / "strong_config.json")["models"]
    sources = {m["repo"]: m["revision"] for m in specs.values()} | EXTRA
    for repo, revision in sources.items():
        folder = args.model_dir / repo.split("/")[-1]
        snapshot_download(
            repo,
            revision=revision,
            local_dir=folder,
            allow_patterns=["*Q4_K_M.gguf"]
            if repo.endswith("GGUF")
            else ["*.json", "*.txt", "*.py", "*.safetensors", "*.model"],
            ignore_patterns=["onnx/*", "openvino/*"],
        )
        write(folder / "meta.json", {"id": repo, "sha": revision})


if __name__ == "__main__":
    main()
