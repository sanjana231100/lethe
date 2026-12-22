# Offline eval summary

Numbers below come from the offline `MOCK=1` suite. Token counts are prompt estimates from the mock provider. Latency is wall-clock time on the machine that wrote this file.

Reproduce with: `MOCK=1 python evals/run_eval.py`

## Workload

- Lethe cycles: 4
- Naive steps: 24
- Units: 4
- TOKEN_BUDGET: 6000
- Mode: MOCK=1
- Cycles 2-4 mark units due so fixture price drops and sold listings are observed without waiting for the refresh interval.
- Clock and generated IDs are frozen so token counts repeat across runs.

## Lethe vs naive input tokens

| series | calls | first | final | p50 | p95 | max | calls <= budget | budget compliance |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Lethe | 57 | 883 | 3245 | 583 | 3224.2 | 3304 | 57 | yes |
| Naive | 24 | 532 | 10045 | 5287 | 9477.3 | 10045 | 13 | no |

## Lethe fact lifecycle

| created | promoted | superseded | contradicted | evicted | expired | active at end |
|---:|---:|---:|---:|---:|---:|---:|
| 36 | 30 | 4 | 8 | 0 | 0 | 30 |

## Memory, contradiction, and recovery checks

Pass rate: 6/6

| check | result | detail |
|---|---|---|
| price_supersede | pass | active asking_price=106995, superseded_events=1 |
| sold_listing_contradiction_cascade | pass | active_facts=0, contradicted_events=3 |
| canon_promotion | pass | promoted_events=3, generations=['canon', 'canon', 'canon'] |
| ttl_expiry | pass | expired=2, active=1, remaining=['specs'] |
| low_confidence_eviction | pass | evicted=1, remaining=['listing:strong'] |
| crash_resume_recovery | pass | resumed_events=1, cycles_after_resume=2, units_match=True |

## Memory lookup and context assembly latency

Iterations per fact count: 50

| stored facts | lookup p50 ms | lookup p95 ms | assemble p50 ms | assemble p95 ms | lookup+assemble p50 ms | lookup+assemble p95 ms |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 1.201 | 1.235 | 2.114 | 2.161 | 3.312 | 3.382 |
| 1000 | 12.173 | 13.068 | 13.093 | 13.253 | 25.292 | 26.301 |
| 5000 | 61.072 | 74.768 | 59.313 | 62.448 | 120.628 | 134.289 |
