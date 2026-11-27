"""Sample blinded judgments, validate evidence and report agreement by stratum."""

import csv
import json
import random
from collections import Counter
from time import perf_counter
from .annotation import CRITERIA, INSTRUCTION, pair_state, post
from .io import ROOT, digest, read, table, write


def agreement(a: list[int], b: list[int]) -> dict:
    if not a or len(a) != len(b):
        raise ValueError("Agreement requires aligned pairs")
    matrix = [[0] * 4 for _ in range(4)]
    for x, y in zip(a, b, strict=True):
        matrix[x][y] += 1
    n = len(a)
    n_a, n_b = Counter(a), Counter(b)
    observed = sum((x - y) ** 2 * matrix[x][y] for x in range(4) for y in range(4)) / n
    expected = (
        sum((x - y) ** 2 * n_a[x] * n_b[y] for x in range(4) for y in range(4)) / n**2
    )
    return dict(
        n=n,
        exact=sum(x == y for x, y in zip(a, b)) / n,
        binary=sum((x >= 2) == (y >= 2) for x, y in zip(a, b)) / n,
        weighted_kappa=1 - observed / expected if expected else None,
        matrix=matrix,
    )


SCHEMA = {
    "type": "object",
    "properties": {
        "grade": {"type": "integer", "enum": [0, 1, 2, 3]},
        "intent": {"type": "string"},
        "rationale": {"type": "string"},
        "evidence": {"type": "string"},
        "uncertain": {"type": "boolean"},
    },
    "required": ["grade", "intent", "rationale", "evidence", "uncertain"],
}


def validate(raw: dict, article: str) -> bool:
    if (
        type(raw["grade"]) is not int
        or raw["grade"] not in range(4)
        or type(raw["uncertain"]) is not bool
    ):
        raise ValueError("Invalid secondary output")
    if not all(
        isinstance(raw[key], str) for key in ("intent", "rationale", "evidence")
    ):
        raise ValueError("Invalid secondary evidence fields")
    quote = raw["evidence"]
    return (bool(quote) and quote in article) or (raw["grade"] == 0 and not quote)


class LocalLLM:
    def __init__(self, settings: dict):
        self.settings = settings
        self.host = f"http://127.0.0.1:{int(settings['port'])}/api/"
        from urllib.request import urlopen

        with urlopen(self.host + "tags", timeout=10) as r:
            installed = {m["name"]: m["digest"] for m in json.load(r)["models"]}
        self.revision = installed[settings["model"]]

    def assess(self, query: dict, text: str) -> dict:
        body = dict(
            model=self.settings["model"],
            format=SCHEMA,
            stream=False,
            options={"temperature": 0},
            messages=[
                {
                    "role": "system",
                    "content": INSTRUCTION
                    + "\n"
                    + json.dumps(dict(enumerate(CRITERIA)))
                    + "\nReturn the grade, intended request, rationale, uncertainty and one verbatim evidence quote. If there is no evidence, use an empty quote.",
                },
                {"role": "user", "content": pair_state(query, text)},
            ],
        )
        key = digest(["local-ollama", self.revision, body])
        cache = ROOT / "data/judgments/local_cache" / f"{key}.json"
        if cache.exists():
            raw = read(cache)
        else:
            start = perf_counter()
            response = post(self.host + "chat", body, self.settings["timeout"])
            raw = dict(response=response, latency_ms=1000 * (perf_counter() - start))
            write(cache, raw)
        item = json.loads(raw["response"]["message"]["content"])
        return dict(
            **item,
            evidence_valid=validate(item, text),
            model=self.settings["model"],
            revision=self.revision,
            latency_ms=raw["latency_ms"],
            input_tokens=raw["response"].get("prompt_eval_count"),
            output_tokens=raw["response"].get("eval_count"),
            cost_usd=None,
        )


def audit(config: dict, execute: bool):
    base = ROOT / "data/judgments"
    data = read(base / "jev.json")
    qs = {q["query_id"]: q for q in read(ROOT / "data/queries.json")}
    docs = read(ROOT / "data/documents.json")

    def key(pair):
        return pair["query_id"], pair["document_id"]

    jev = {key(p): p for p in data["pairs"]}
    rng = random.Random(config["seed"])
    random_sample = rng.sample(list(jev), config["secondary"]["random"])
    eligible = [
        k
        for k, p in jev.items()
        if p["requires_review"]
        or {"ambiguous", "multi_intent", "hard_negative"} & set(qs[k[0]]["categories"])
    ]
    eligible = [k for k in eligible if k not in random_sample]
    targeted = rng.sample(eligible, config["secondary"]["targeted"])
    with (base / "human_review.csv").open() as f:
        human_rows = list(csv.DictReader(f))
    human = {
        (r["query_id"], r["document_id"]): int(r["grade"])
        for r in human_rows
        if r["grade"].strip() and r["reviewer"].strip()
    }
    samples = {
        "random": random_sample,
        "targeted": targeted,
        "human_cases": [key(r) for r in human_rows],
    }
    write(base / "audit_sample.json", samples)
    secondary = base / "secondary.json"
    if execute:
        judge = LocalLLM(config["secondary"])
        rows = []
        for q, d in dict.fromkeys(k for v in samples.values() for k in v):
            try:
                item = judge.assess(qs[q], docs[d])
            except (ValueError, KeyError) as exc:
                rows.append(dict(query_id=q, document_id=d, error=str(exc)))
            else:
                rows.append(dict(query_id=q, document_id=d, **item))
        write(secondary, rows)
    local = (
        {key(r): r for r in read(secondary) if "grade" in r}
        if secondary.exists()
        else {}
    )
    results = []
    for sample, pairs in samples.items():
        valid = [tuple(k) for k in pairs if tuple(k) in local]
        if valid:
            review = agreement(
                [jev[k]["grade"] for k in valid], [local[k]["grade"] for k in valid]
            )
            results.append(
                dict(
                    sample=sample,
                    comparison="Jev vs local LLM",
                    evidence_valid=sum(local[k]["evidence_valid"] for k in valid),
                    **review,
                )
            )
    if human:
        results.append(
            dict(
                sample="signed_human",
                comparison="Jev vs human",
                **agreement([jev[k]["grade"] for k in human], list(human.values())),
            )
        )
        valid = [k for k in human if k in local]
        if valid:
            results.append(
                dict(
                    sample="signed_human",
                    comparison="Local LLM vs human",
                    **agreement(
                        [local[k]["grade"] for k in valid], [human[k] for k in valid]
                    ),
                )
            )
    out = ROOT / config["results"]
    write(out / "judge_agreement.json", results)
    table(
        out / "judge_agreement.csv",
        [{**r, "matrix": json.dumps(r["matrix"])} for r in results],
    )
    rows = []
    for sample, pairs in samples.items():
        for q, d in pairs:
            p = jev[q, d]
            rows.append(
                dict(
                    sample=sample,
                    query_id=q,
                    document_id=d,
                    query=qs[q]["query"],
                    article=docs[d],
                    jev_grade=p["grade"],
                    confidence=p["max_probability"],
                    human_grade=human.get((q, d)),
                    local_grade=local.get((q, d), {}).get("grade"),
                )
            )
    table(base / "review_evidence.csv", rows)
