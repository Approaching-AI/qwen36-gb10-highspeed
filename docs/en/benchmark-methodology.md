[English](benchmark-methodology.md) | [简体中文](../zh-CN/benchmark-methodology.md)

# Benchmark Methodology

## Frozen Scope

Every formal release locks the profile, container digest, main-model and DFlash files, request token IDs, sampling parameters, warmup requests, concurrency, three-round execution order, and reference values together. Changing any of them creates a new measurement contract that cannot be mixed with the ±5% result of an older release.

Both profiles use a `cold-cache` workload with the same semantics for core acceptance: each round begins by calling the service cache-flush endpoint, and warmup requests use a different token sequence from measured requests. The `cache-on` `cache-hit` workload is supplemental observation only and does not change core status. `cache-off` disables Radix Cache through its startup arguments.

## Client Timing and Formulas

The client records a monotonic clock immediately before sending the streaming HTTP request, records first-token time when the first nonempty token arrives, and records completion time when it receives the terminal event containing usage.

```text
ttft_s = first_token_time - request_start_time
decode_s = response_end_time - first_token_time
TTFT_ms = ttft_s * 1000
Prefill_tokens_per_second = prompt_tokens / ttft_s
Decode_tokens_per_second = (completion_tokens - 1) / decode_s
```

The frozen Prefill formula is therefore `prompt_tokens / ttft_s`, and the frozen Decode formula is `(completion_tokens - 1) / decode_s`. The first output token is already counted in TTFT, so one is subtracted from the Decode numerator. The service must return final token usage. A missing first token, missing usage, or invalid timing interval fails the request.

These are end-to-end client metrics that include HTTP and scheduling overhead; they are not server-side kernel-only metrics. Lower TTFT is better, while higher Prefill and Decode are better.

## Three Runs and Stability

Each profile runs three independent measurement rounds. The fixed order within each round is cache flush, fixed warmup, then measured requests. Samples are first reduced to a median within each round, and the three round medians are then reduced to the final median.

The population coefficient of variation is calculated across the three medians for each core metric:

```text
CV = population_standard_deviation(round_medians) / mean(round_medians)
```

If `CV ≤ 3%` is false for any of TTFT, Prefill, or Decode, the status is `INVALID_RUN`. Investigate noise, thermal slowdown, background workloads, or environmental changes before making any reproduction decision.

## ±5% Decision

After stability passes, calculate the following independently for all three metrics:

```text
ratio = measured_median / signed_reference
abs(ratio - 1) <= 0.05
```

All three metrics must satisfy `±5%` for `REPRODUCED`. If TTFT is no more than 105% of reference, Prefill and Decode are no less than 95% of reference, and at least one metric is better than reference by more than 5%, the status is `PERFORMANCE_PASS_BASELINE_DIVERGENCE`. Performance passed, but the baseline shifted significantly enough to require an audit of driver, power, timing, and build provenance.

Any other stable run is `NOT_REPRODUCED`. A host fingerprint that is not an exact match produces `COMPATIBILITY_RUN`; strong numbers cannot promote it to strict reproduction.

Reference values come only from the matching release's `release-lock.yaml`, never from a README, Issue, or hand-maintained table. If the local repository has no formal release directory, there is no certifiable reference value. The lock generation and verification logic is auditable in [materialize_release.py](../../tools/materialize_release.py).
