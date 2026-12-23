# ADR-0265: Index STOP aliases for playback ambiguity checks

Date: 2026-11-08
Status: accepted for the opt-in STOP path only (ADR-0267)

## Decision

Make the shared STOP phrase set immutable and index its preserved Unicode
tokens by their first token at import. For each playback item, tokenize once
and compare the full alias only at matching positions. Retain the same
64-item and 8,192-character limits, contiguous matching within a single
item, and conservative result for invalid or failed input. The index holds
only the fixed grammar. Playback text remains scoped to its existing owners.

## Verification

The microbenchmark compared the exact `f2d3e52` predicate with the indexed
predicate over seven alternating trials on one CPU core. Both returned the
same decision for every fixture.

The focused gate passed 352 tests in 45.23 s. It covered the grammar,
speech analyzer, final verifier, raw capture, self-echo, STOP publication,
Runtime and paced-replay harness. Scoped Ruff and whitespace checks passed.

| Playback context | Old median CPU time | Indexed median CPU time |
| --- | ---: | ---: |
| Short negative | 80.546 µs | 20.043 µs |
| Short positive | 37.387 µs | 9.248 µs |
| Maximum-size negative | 323.30 ms | 141.59 ms |

These are matcher CPU times on synthetic text. Source closure, the two raw
model votes, speaker proof and Runtime cause claiming still follow ADR-0264.
The ignored packet `logs/runs/stop-cpu-20261029/verified-policy/alias-index-microbench-01`
retains the numeric timings, runnable benchmark and exact file bindings.
Receipt SHA-256 `23d1e0b45227f9478e5673335f6d7be89363d040e4d4b3fbdc35af5c2c4c4eca`.
