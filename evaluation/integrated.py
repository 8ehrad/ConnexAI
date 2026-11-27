"""Replay the integrated two-judge comparison locally from recorded runs."""

from pathlib import Path
import shutil
import tempfile
from .io import ROOT
from .judge_comparison import compare
from .comparison_report import report as judge_report
from .strong_report import report as model_report

COMPARISON = ROOT / "comparison/integrated_strong_models"


def replay():
    with tempfile.TemporaryDirectory(
        prefix="integrated-", dir=ROOT / "comparison"
    ) as folder:
        output = Path(folder) / "comparison"
        compare(
            ROOT / "data/judgments/openai_gpt55_batched/qrels_subset.json",
            output,
            allow_subset=True,
            additional_run_dir=ROOT / "results/strong_models/runs",
        )
        judge_report(output)
        shutil.copytree(output, COMPARISON, dirs_exist_ok=True)
    model_report(COMPARISON)
    from .presentation_input import build

    build()
    print("Integrated comparison saved to", COMPARISON)
