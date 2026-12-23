## Agent skills

### Issue tracker

Issues and specs for this repo are tracked using GitHub Issues. See `docs/agents/issue-tracker.md`.

### Triage labels

The default set of triage labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`) are used in this repo. See `docs/agents/triage-labels.md`.

### Domain docs

This is a single-context repository (`GLOSSARY.md` + `docs/adr/` at the repo root). See `docs/agents/domain.md`.

### Runtime layout & core freeze

- Public runtime API headers live under `include/harmony/` (`namespace harmony`) and implementation sources under `src/`, compiled into `lib/libharmony.a`, `bin/`, and `tests/bin/` via `./build.sh all`.
- Layer 2 evaluation and validation harnesses (`job_harmony_super.pbs`, `benchmarks/`, `colab/`) MUST NOT modify any files under `include/harmony/` or `src/` (frozen against baseline `3e3a77f5955015d32d7ac2c351902d9ae9b11be9`).

### Coding standards & review

Review standards and artifact conventions are documented in `CODING_STANDARDS.md`.

### Invariant checks

Run `bash tests/check_invariants.sh` to verify frozen runtime core invariants, C++ and Python unit tests, prebuilt benchmark harness guards, and glossary domain terminology before proposing or merging changes.

## Amendment (2026-12-20)

- Following authorized Issue #26 (#27–#32, #55) Layer 1 runtime updates (`include/harmony/`, `src/`), driver update (`benchmarks/benchmark_common.hpp`), and Colab Pre-Cluster Validation updates, the frozen runtime core baseline enforced by `tests/check_invariants.sh` is re-sealed at `858432d9d1736fa9ebb52c6caf43fdb09f695580` (superseding `4b53488899c8697c257f08fb3b22693da2b4c4ef`).

## Amendment (2026-12-21)

- Following PR #34 code-review Layer 1 fixes (`src/impl/balancing.cpp`, `src/impl/execution.cpp`) for directional cooldown preservation, EWMA intercept upward recovery, and early skew-watchdog no-op window backoff (plus regression tests in `tests/test_adaptive_balance.cpp` and `tests/test_migration_cost.cpp`), the frozen runtime core baseline enforced by `tests/check_invariants.sh` is re-sealed at `28046720a6f2e1608dd0777a39a34dfbd59b0b08` (superseding `858432d9d1736fa9ebb52c6caf43fdb09f695580`).

## Amendment (2026-12-21 / Issue #44 & #45)

- Following Issue #45 (granularity alignment, trailing-remainder handling, and sub-halo safety in the adaptive marginal elasticity guard, boundary cooldown, and last-partition halo pruning), the runtime core baseline enforced by `tests/check_invariants.sh` is re-sealed at `5136fa852dc3d71dac7b0367cb338e63d07eb174` (superseding `ed80f6475e9309216ce236fb4b7efead0fc1b7d8` and `28046720a6f2e1608dd0777a39a34dfbd59b0b08`).

## Amendment (2026-12-23)

- Following the squash merge of PR #52, the frozen runtime core baseline is re-sealed at reachable master commit `3e3a77f5955015d32d7ac2c351902d9ae9b11be9`. The frozen runtime core is unchanged from the prior baseline.
