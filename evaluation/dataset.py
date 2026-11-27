"""Extract the starter literals and join independently authored query variants."""

import ast
import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from .io import ROOT, digest, read, write

Answerability = Literal["full", "partial", "unanswerable", "context", "ambiguous"]
ORIGINAL = """
hours_general/f/d agent/f/d filler/u/short cancel_fee/f/multi_intent billing_help/f/multilingual
voicemail/f/multilingual cancel_fee/f/multilingual bill_specific/p/complex context/c/short fair_use/f/d
wait/f/colloquial filler/u/short weather/u/unanswerable voicemail/f/d eu_roam/f/complex context/c/short
pause/f/paraphrase filler/u/colloquial insurance_abroad/f/complex context/c/negation context/c/verbose
plan_cheapest/f/complex hours_sunday/f/d voicemail/f/d cancel_fee/f/d fair_use/f/paraphrase
eu_roam/f/d pause/f/d lost_phone/f/d insurance_price/f/exact_identifier port_in/f/d family/f/d
port_out/f/hard_negative rollover/a/ambiguous loyalty/u/unanswerable switch_plan/f/complex
missed_payment/f/d lite_5g/p/exact_identifier family_payg/u/complex move_abroad/u/unanswerable
contract_topup/a/ambiguous signal_address/p/partial
""".split()
CALIBRATION = set(
    """
hours_general hours_sunday context voicemail_pin billing_help bill_specific pause_eligibility
world_pass port_out insurance_price data_addon family_payg switch_plan delivery stores rollover filler
""".split()
)
ANSWER = dict(f="full", p="partial", u="unanswerable", c="context", a="ambiguous")


@dataclass(frozen=True)
class Query:
    query_id: str
    query: str
    source: Literal["original", "synthetic"]
    intent_id: str
    categories: list[str]
    answerability: Answerability
    conversation_history: list[str]
    split: Literal["calibration", "test"]


def notebook_literals(path: Path) -> dict:
    found = {}
    for cell in read(path)["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.parse("".join(cell["source"])).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                name = getattr(node.targets[0], "id", "")
                if name in {"docs", "customer_utterances"}:
                    if name in found:
                        raise ValueError(f"Duplicate notebook definition {name}")
                    found[name] = ast.literal_eval(node.value)
    return found


def prepare(root: Path = ROOT) -> None:
    original = notebook_literals(root / "notebooks/original.ipynb")
    docs = {f"d{i:03}": text for i, text in enumerate(original["docs"])}
    queries: list[Query] = []

    def add(text, source, family, status, categories):
        queries.append(
            Query(
                f"q{len(queries):03}",
                text,
                source,
                family,
                categories,
                status,
                [],
                "calibration" if family in CALIBRATION else "test",
            )
        )

    for text, metadata in zip(original["customer_utterances"], ORIGINAL, strict=True):
        family, status, category = metadata.split("/")
        add(
            text,
            "original",
            family,
            ANSWER[status],
            [{"d": "direct"}.get(category, category)],
        )
    with (root / "data/synthetic.tsv").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            add(
                row["text"],
                "synthetic",
                row["intent_id"],
                row["answerability"],
                row["categories"].split(","),
            )
    rows = [asdict(q) for q in queries]
    if len({q.query.casefold() for q in queries}) != len(queries):
        raise ValueError("Duplicate query texts")
    if any(q.answerability not in ANSWER.values() for q in queries):
        raise ValueError("Unknown answerability")
    write(root / "data/documents.json", docs)
    write(root / "data/queries.json", rows)
    write(
        root / "data/manifest.json",
        dict(
            documents=len(docs),
            original=len(ORIGINAL),
            synthetic=len(rows) - len(ORIGINAL),
            fingerprint=digest([docs, rows]),
            calibration=sum(q.split == "calibration" for q in queries),
            test=sum(q.split == "test" for q in queries),
        ),
    )
    for split in ("calibration", "test"):
        write(root / "data" / f"{split}.json", [q for q in rows if q["split"] == split])
