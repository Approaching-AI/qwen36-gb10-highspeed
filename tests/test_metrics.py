from qwen36_repro.lockfile import ReferenceSpec
from qwen36_repro.metrics import evaluate, summarize_candidate


REFERENCE = ReferenceSpec(100.0, 200.0, 50.0)


def rows(ttft: float, prefill: float, decode: float):
    return [
        {
            "round": round_number,
            "ttft_ms": ttft,
            "prefill_tps": prefill,
            "decode_tps": decode,
        }
        for round_number in (1, 2, 3)
    ]


def test_reproduced_within_five_percent() -> None:
    result = evaluate(rows(102, 198, 49), REFERENCE, 0.05, 0.03)
    assert result.status == "REPRODUCED"


def test_regression_fails() -> None:
    result = evaluate(rows(110, 180, 45), REFERENCE, 0.05, 0.03)
    assert result.status == "NOT_REPRODUCED"


def test_all_better_divergence_is_not_strict_reproduction() -> None:
    result = evaluate(rows(90, 220, 56), REFERENCE, 0.05, 0.03)
    assert result.status == "PERFORMANCE_PASS_BASELINE_DIVERGENCE"


def test_high_round_variance_is_invalid() -> None:
    samples = [
        {
            "round": round_number,
            "ttft_ms": ttft,
            "prefill_tps": 200.0,
            "decode_tps": 50.0,
        }
        for round_number, ttft in ((1, 80.0), (2, 100.0), (3, 120.0))
    ]
    result = evaluate(samples, REFERENCE, 0.05, 0.03)
    assert result.status == "INVALID_RUN"


def test_candidate_summary_uses_three_rounds_without_reference() -> None:
    samples = [
        {
            "round": round_number,
            "ttft_ms": value,
            "prefill_tps": 10000.0 / value,
            "decode_tps": 70.0,
        }
        for round_number, value in (
            (1, 100.0),
            (2, 101.0),
            (3, 99.0),
        )
    ]

    result = summarize_candidate(samples, cv_limit=0.03)

    assert result.status == "PRIVATE_REFERENCE_VALIDATED"
    assert result.medians["ttft_ms"] == 100.0
    assert "ratios" not in result.to_dict()


def test_candidate_summary_rejects_unstable_rounds() -> None:
    samples = [
        {
            "round": round_number,
            "ttft_ms": value,
            "prefill_tps": 100.0,
            "decode_tps": 70.0,
        }
        for round_number, value in (
            (1, 100.0),
            (2, 130.0),
            (3, 70.0),
        )
    ]

    result = summarize_candidate(samples, cv_limit=0.03)

    assert result.status == "INVALID_RUN"
