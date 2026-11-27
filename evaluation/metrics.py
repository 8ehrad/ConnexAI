"""Ranking, paired uncertainty and rejection measures."""

from collections.abc import Mapping, Sequence
import math
import numpy as np


def ndcg(ranking: Sequence[str], gains: Mapping[str, float], k: int) -> float | None:
    ideal = sorted(gains.values(), reverse=True)[:k]

    def dcg(values):
        return sum(g / math.log2(i + 2) for i, g in enumerate(values))

    normal = dcg(ideal)
    return dcg(gains[d] for d in ranking[:k]) / normal if normal else None


def ranking_metrics(
    ranking: Sequence[str], grades: Mapping[str, int], k: int, cutoff: int = 2
) -> dict:
    if len(set(ranking)) != len(ranking):
        raise ValueError("Duplicate documents in ranking")
    if k < 1:
        raise ValueError("Positive K is required")
    k = min(k, len(grades))
    positives = sum(g >= cutoff for g in grades.values())
    hits = [i for i, d in enumerate(ranking[:k], 1) if grades[d] >= cutoff]
    return dict(
        hit=float(bool(hits)) if positives else None,
        recall=len(hits) / positives if positives else None,
        precision=len(hits) / k if positives else None,
        mrr=1 / hits[0] if hits else 0.0 if positives else None,
        ndcg=ndcg(ranking, {d: 2**g - 1 for d, g in grades.items()}, k),
    )


def interval(
    values: dict[str, float],
    groups: Mapping[str, str],
    draws: int,
    seed: int,
    paired: dict[str, float] | None = None,
) -> dict:
    if paired is not None and values.keys() != paired.keys():
        raise ValueError("Paired bootstrap requires the same query IDs")
    grouped = {}
    for q in sorted(values):
        grouped.setdefault(groups[q], []).append(
            values[q] - (paired[q] if paired is not None else 0)
        )
    sums = np.array([sum(arr) for arr in grouped.values()])
    counts = np.array([len(arr) for arr in grouped.values()])
    sample = np.random.default_rng(seed).integers(
        len(counts), size=(draws, len(counts))
    )
    estimates = sums[sample].sum(axis=1) / counts[sample].sum(axis=1)
    lo, hi = np.quantile(estimates, [0.025, 0.975])
    return dict(
        estimate=float(sums.sum() / counts.sum()),
        lower95=float(lo),
        upper95=float(hi),
        queries=int(counts.sum()),
        intents=len(counts),
    )


def select_threshold(
    scores: Sequence[float], useful: Sequence[bool], floor: float
) -> float:
    pos = sorted([s for s, y in zip(scores, useful, strict=True) if y], reverse=True)
    if not pos or not 0 < floor <= 1:
        raise ValueError(
            "Threshold calibration requires positives and a valid sensitivity"
        )
    return pos[math.ceil(len(pos) * floor) - 1]


def rejection(
    scores: Sequence[float],
    useful: Sequence[bool],
    quality: Sequence[float],
    threshold: float,
) -> dict:
    s, y, q = np.asarray(scores), np.asarray(useful, dtype=bool), np.asarray(quality)
    accepted = s >= threshold
    tp = int((accepted & y).sum())
    fp = int((accepted & ~y).sum())
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos

    def ratio(a, b):
        return a / b if b else None

    return dict(
        accepted=tp + fp,
        answers=n_pos,
        insufficient=n_neg,
        true_accept=tp,
        false_accept=fp,
        far=ratio(fp, n_neg),
        frr=ratio(n_pos - tp, n_pos),
        answer_acceptance=ratio(tp, n_pos),
        unsupported_rejection=ratio(n_neg - fp, n_neg),
        coverage=ratio(tp + fp, len(y)),
        accepted_precision=ratio(tp, tp + fp),
        accepted_quality=float(q[accepted].mean()) if accepted.any() else None,
    )


def mean(values):
    present = [x for x in values if x is not None]
    return float(np.mean(present)) if present else None
