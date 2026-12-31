## Agent skills

### Issue tracker

Issues and specs for this repo are tracked using GitHub Issues. See `docs/agents/issue-tracker.md`.

### Triage labels

The default set of triage labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`) are used in this repo. See `docs/agents/triage-labels.md`.

### Domain docs

This is a single-context repository (`GLOSSARY.md` + `docs/adr/` at the repo root). See `docs/agents/domain.md`.

### Runtime layout & core freeze

- Public runtime API headers live under `include/harmony/` (`namespace harmony`) and implementation sources under `src/`, compiled into `lib/libharmony.a`, `bin/`, and `tests/bin/` via `./build.sh all`.
- Layer 2 evaluation and validation harnesses (`scripts/pbs/`, `benchmarks/`, `colab/`) MUST NOT modify any files under `include/harmony/` or `src/`; `tests/check_invariants.sh` enforces their content against `tests/core_freeze_manifest.json`, independent of Git history.
- Unified PBS execution on single-node GPU hosts (including Google Colab) runs unmodified `scripts/pbs/*.pbs` jobs via the Local PBS Runner (`scripts/pbs/qsub_local.sh`, bootstrapped by `colab/bootstrap.sh` and `colab/harmony_colab.ipynb`); see `docs/adr/0004-unified-pbs-execution-via-local-runner.md`. `colab/runs_l4_s1/` preserves historical L4 Session 1 evidence.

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

- Following repeated squash-merge failures, the runtime freeze guard now compares source contents with `tests/core_freeze_manifest.json` instead of requiring a reachable baseline commit. Refresh the manifest only alongside an explicitly authorized Layer 1 runtime change, using `python3 tests/check_core_freeze.py --write-baseline`.

## Amendment (2026-12-27 / Issue #65)

- Following authorized Layer 1 implementation of [ADR-0005](docs/adr/0005-parameter-free-topology-aware-adaptive-balancing.md) (`#66`–`#70`) and subsequent Standards/Spec review fixes, `tests/core_freeze_manifest.json` is re-sealed on branch `feat/adaptive-parameter-free-spec`.
- Layer 2 evaluation harnesses (`benchmarks/`, `examples/`, `scripts/pbs/`, `colab/`) remain unmodified. Physical cluster GPU runs and OpenCL `window[1]` event accumulation remain unverified on CPU-only hosts.

## Amendment (2026-12-28 / Issue #65 Post-Colab T4 Calibration Fixes #72–#75)

- Following authorized post-Colab T4 calibration fixes on branch `feat/adaptive-parameter-free-spec`:
  - `#72` (`5897432`): tier-appropriate multi-rank `--profiling-file` priors and deadlock-free mixed `(PCIe + MPI)` EWMA calibration.
  - `#73` (`2dfdfd7`): capacity-weighted reference-stiffness **Marginal Elasticity** across active `j != i`, overshoot-only 1D **Secant Damping** (`ds * dsh < 0 && ds * proposed_move < 0`), and non-sticky sensitivity hold release after one verification window (pinned wavefronts excepted).
  - `#74` (`6c82a81`): **Device Pruning** evaluated against undamped equilibrium shares and net topological **Exposed Halo Overhead** delta (no crediting surviving `left <-> right` border halos on interior partition pruning).
  - `#75` (`cfc6088`): retired post-warmup `2 * W_0` delay in favor of unified payback scheduling, online parameter-free timing-jitter gate (`min_res` EWMA over active linear residuals), and noise-tolerant super-linear circuit-breaker rollback.
  - `#73` follow-up (`e9efaba`): clamped **Marginal Elasticity** reference stiffness `alpha >= 1.0` and released non-pinned sensitivity holds immediately on the next check (`hold_streak >= 1 && !pinned_wavefront`).
  - `#76`: attributed live `pack_counters()` `update_balance_window_events(true)` drains (`!timing_snapshot_`) to `Phase::device_wait` (pausing outer `Phase::statistics`), and aligned automatic execution-report sampling (`statistics_interval == 0`, `sample_iterations == 0`) in `BalanceMode::adaptive` to lockstep balancing decisions (plus the closing `"end"` interval).
  - PR #71 review fixes: inclusive `2 * W` rollback directional cooldown (`current_iteration > cooldown_until[b]`), capacity-weighted rollback `gamma` (`>= 1.0`), sibling **Secant Damping** preservation on non-pinned hold release, interior-partition own **Exposed Halo Overhead** credit under `HaloSync::overlap`, parameter-free `pinned_wavefront` zero-elasticity invariance, legacy `synchronize_hwtopolb_seed()` restoration (dedicated `adaptive_hwtopolb_seed()` for adaptive mode), steady-state allocation removal, `Runtime::Impl::AdaptiveState` consolidation, `per_iter_times` renaming, and helper deduplication.
- `tests/core_freeze_manifest.json` (26 files) is re-sealed for these authorized Layer 1 updates.
- Colab T4 v2 re-validation and physical multi-node cluster PBS **Unprofiled Repetition** runs remain pending until executed.

## Amendment (2026-12-31 / Issue #77 Post-n3 Cluster Calibration Fixes #78–#81)

- Following authorized Layer 1 fixes (`#78`, `#79`, `#80`, `#81`) anchored in `n3` cluster evidence on branch `feat/adaptive-parameter-free-spec`:
  - `#79`: active-device lower-median residual (`(count - 1) / 2`) for online timing-jitter estimation (`scratch.jitter_residuals`).
  - `#78`: symmetric per-device `cached_exposed_halo` for **Device Pruning** re-admission stability under `HaloSync::overlap`.
  - `#80`: online-jitter `pinned_wavefront` invariance (retiring `64 * eps`) and `scratch.prune_blocked` **Device Pruning** guard on released holds.
  - `#81`: reverted `!elasticity_froze` partial-elasticity hold retention and added payback-scaled hold-release verification (`clamp(ceil(cost / gain), kAdaptiveAutoWarmupSteps, warmup_steps)`) preserving `pre_verify_window` for rollback cooldown and AIMD backoff.
- `tests/core_freeze_manifest.json` (26 files) is re-sealed for these authorized Layer 1 updates.
- **Observed**: Post-`#81` physical `n3` double-precision **Unprofiled Repetitions** (`his`, `ocean`, `lu`, `map`, `cardiac`; `n = 10` per benchmark, 350 total runs across `results/cluster_paper` and `results/cluster_paper_fix81` at `cdc3063`) are documented in [`docs/n3-cluster-evaluation-report.md`](docs/n3-cluster-evaluation-report.md) and [`docs/load-balancing-analysis-and-spec.md`](docs/load-balancing-analysis-and-spec.md). Post-ADR-0005 `n1`, `n2`, `gpu1`, and single-precision (`float`) cluster runs remain unverified.
