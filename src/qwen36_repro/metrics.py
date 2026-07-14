from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from statistics import fmean, median, pstdev

from .lockfile import ReferenceSpec


@dataclass(frozen=True)
class Evaluation:
    status: str
    medians: dict[str, float]
    cv: dict[str, float]
    ratios: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CandidateEvaluation:
    status: str
    medians: dict[str, float]
    cv: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _round_summary(
    rows: list[dict[str, float]],
) -> tuple[dict[str, float], dict[str, float]]:
    metric_names = ("ttft_ms", "prefill_tps", "decode_tps")
    by_round: dict[str, list[float]] = {}
    for metric in metric_names:
        round_values: list[float] = []
        for round_number in (1, 2, 3):
            samples = [
                float(row[metric])
                for row in rows
                if int(row["round"]) == round_number
            ]
            if not samples or not all(
                math.isfinite(value) and value >= 0
                for value in samples
            ):
                raise ValueError(
                    f"round {round_number} has invalid {metric} samples"
                )
            round_values.append(float(median(samples)))
        by_round[metric] = round_values
    medians = {
        metric: float(median(values))
        for metric, values in by_round.items()
    }
    cv = {
        metric: (
            pstdev(values) / fmean(values)
            if fmean(values)
            else float("inf")
        )
        for metric, values in by_round.items()
    }
    return medians, cv


def summarize_candidate(
    rows: list[dict[str, float]],
    cv_limit: float,
) -> CandidateEvaluation:
    if cv_limit <= 0:
        raise ValueError("cv_limit must be positive")
    medians, cv = _round_summary(rows)
    status = (
        "INVALID_RUN"
        if any(value > cv_limit for value in cv.values())
        else "PRIVATE_REFERENCE_VALIDATED"
    )
    return CandidateEvaluation(status, medians, cv)


def evaluate(
    rows: list[dict[str, float]],
    reference: ReferenceSpec,
    tolerance: float,
    cv_limit: float,
) -> Evaluation:
    medians, cv = _round_summary(rows)
    ratios = {
        "ttft_ms": medians["ttft_ms"] / reference.ttft_ms,
        "prefill_tps": medians["prefill_tps"] / reference.prefill_tps,
        "decode_tps": medians["decode_tps"] / reference.decode_tps,
    }

    if any(value > cv_limit for value in cv.values()):
        status = "INVALID_RUN"
    elif all(
        abs(value - 1.0) <= tolerance for value in ratios.values()
    ):
        status = "REPRODUCED"
    else:
        no_regression = (
            ratios["ttft_ms"] <= 1 + tolerance
            and ratios["prefill_tps"] >= 1 - tolerance
            and ratios["decode_tps"] >= 1 - tolerance
        )
        materially_better = (
            ratios["ttft_ms"] < 1 - tolerance
            or ratios["prefill_tps"] > 1 + tolerance
            or ratios["decode_tps"] > 1 + tolerance
        )
        status = (
            "PERFORMANCE_PASS_BASELINE_DIVERGENCE"
            if no_regression and materially_better
            else "NOT_REPRODUCED"
        )
    return Evaluation(status, medians, cv, ratios)
