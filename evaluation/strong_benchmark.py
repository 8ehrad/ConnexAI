"""Pre-registered stronger encoders and hardware optimisations, using frozen datasets."""

import argparse
from pathlib import Path

from .benchmark import run
from .io import ROOT, read


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+")
    p.add_argument("--model-dir", type=Path)
    a = p.parse_args()
    config = read(ROOT / "strong_config.json")
    for name in a.models or config["models"]:
        if name not in config["models"]:
            p.error("Unknown strong model")
        run(name, config, a.model_dir)


if __name__ == "__main__":
    main()
