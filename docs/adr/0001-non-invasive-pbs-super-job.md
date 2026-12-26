# Non-Invasive PBS Super Job Architecture for Variance Investigation

After earlier multi-job PBS dependency chains and invasive C++ diagnostic modifications triggered regressions that required reverts, we decided to implement the variance investigation plan strictly as a single-allocation PBS batch script ("Super Job") with external runner and post-processing tools, keeping the core HARMONY C++ runtime frozen and untouched. This guarantees that no cluster toolchain or MPI lifecycle bugs are re-introduced into the runtime, while leveraging runtime timing reports, external `nvidia-smi` telemetry, and prebuilt frontend binaries to isolate whether the seed-123 slowdown is an algorithmic or environmental artifact.

Minor non-invasive adjustments were made strictly to benchmark drivers (`benchmarks/kneighbor.cpp` and `benchmarks/leanmd.cpp`) to reject non-finite stencil outputs and isolate pure loop execution time (`loop_time_s`) from post-run validation, and to preflight testing (`tests/test_async_halo_opencl.cpp`) to enforce at least one verified OpenCL GPU per MPI rank.

## Status

accepted

## Considered Options

- **Invasive runtime-level instrumentation**: Modifying core runtime files (`src/runtime_impl.hpp`, `include/harmony/algorithms.hpp`) inside Layer 2 evaluation harnesses to emit custom trace CSVs or alter scheduling internals. Rejected because modifying frozen core C++ source code risks re-introducing cluster compilation bugs and MPI lifecycle defects.
- **Multi-job PBS dependency chain (`qsub -W depend=afterok`)**: Splitting execution across multiple small PBS jobs. Rejected because queue latency, job scheduling delays, and varying node allocations introduce uncontrolled hardware state divergence between runs.
- **Single-allocation non-invasive Super Job**: Retaining the frozen runtime core, executing an untimed warm-up, a rotated 5-repetition matrix, an A/B/A test for seed 123, and defensive Python stdlib post-processing inside a single PBS allocation. Accepted.

## Consequences

- The core runtime library (`include/harmony/` and `src/`) remains 100% frozen, untouched, and protected from Layer 2 regressions.
- Benchmark drivers `benchmarks/kneighbor.cpp` and `benchmarks/leanmd.cpp` isolate pure computation `loop_time_s` from verification inflation without altering runtime load-balancing behavior.
- Preflight validation `tests/test_async_halo_opencl.cpp` strictly verifies OpenCL GPUs per MPI rank before benchmark execution begins.
- Build procedures (`./build.sh all`) compile frontend binaries cleanly (`bin/` and `tests/bin/`) without recompilation on compute nodes.
- The entire evaluation completes deterministically on the exact same physical node and GPU state within a single 2-hour PBS reservation.

## Amendment (2026-10-21)

While the core runtime library remains 100% frozen and untouched, minimal modifications were authorized and applied strictly to benchmark drivers and preflight tests:
- `tests/test_async_halo_opencl.cpp`: Enforce a minimum of 1 verified OpenCL GPU per MPI rank in preflight validation.
- `benchmarks/kneighbor.cpp`: Add finite numerical checks (`!std::isfinite(val)`) to reject non-finite/NaN/Inf stencil outputs, and isolate pure loop execution time (`loop_time_s`) from verification inflation.
- `benchmarks/leanmd.cpp`: Add finite numerical checks to reject non-finite force outputs, and isolate pure loop execution time (`loop_time_s`) from verification inflation.

## Amendment (2026-11-18)

Upon migrating the fork's variance investigation and load-balancing capabilities (R1-R5, Super Job, and Pre-Cluster Validation) onto the refactored upstream `harmony` architecture (`namespace harmony`):
- The Layer 1 core freeze applies to `include/harmony/` and `src/` against baseline commit `5136fa852dc3d71dac7b0367cb338e63d07eb174` (updated by `## Amendment (2026-12-18)`, `## Amendment (2026-12-20)`, `## Amendment (2026-12-21)`, and `## Amendment (2026-12-21 / Issue #44 & #45)` below).
- Frontend compilation uses `./build.sh all` (producing `lib/libharmony.a`, `bin/topo_probe`, `bin/migration_profiler`, `bin/kneighbor`, `bin/leanmd`, and `tests/bin/test_*`).
- `job_harmony_super.pbs` integrates upstream `scripts/pbs/job_env.sh` and `scripts/pbs/rank_wrapper.sh` (per-rank GPU pinning and MIG rejection) while preserving the single-allocation 2-hour reservation, shared 60-second Preflight Verification budget, and prebuilt binary checks.
- `benchmarks/analyze_super_matrix.py` supports both upstream structured CSV timing reports (`#run`/`#timeline`/`#device`/`#process`/`#balance` via `--report-csv`) and Historical Evidence (`[DCL][balance-metrics]` logs), writing `super_matrix_summary.csv`, `super_matrix_paired.csv`, `hardware_telemetry.json`, and `SUPER_JOB_REPORT.md`.

No files under `include/harmony/` or `src/` were modified in Layer 2 (#42, #43).

## Amendment (2026-12-18)

After the upstream JSON stats squash merge (PR #11) landed on `master` as commit `4b53488899c8697c257f08fb3b22693da2b4c4ef`, the prior intermediate pull-request baseline commit became unreachable from `master` history:
- Synchronized the frozen runtime core baseline across `tests/check_invariants.sh`, `AGENTS.md`, `CODING_STANDARDS.md`, `README.md`, ADR-0001, and ADR-0002 to the reachable `master` commit `4b53488899c8697c257f08fb3b22693da2b4c4ef` (#22, #23, #24).
- The runtime core (`include/harmony/` and `src/`) itself remained untouched during the baseline update and stays 100% frozen across Super Job (`job_harmony_super.pbs`), Pre-Cluster Validation (`colab/`), and invariants checks (`tests/check_invariants.sh`).

## Amendment (2026-12-20)

Following completion of the authorized Layer 1 adaptive load-balancing runtime and driver work under Issue #26 (#27–#30, #55) and Pre-Cluster Validation harness updates (#31, #32):
- Authorized modifications landed under `include/harmony/` (`runtime.hpp`, `types.hpp`), `src/` (`detail/load_math.cpp`, `impl/balancing.cpp`, `impl/devices.cpp`, `impl/execution.cpp`, `impl/execution_report.cpp`, `impl/logging.cpp`, `impl/redistribution.cpp`, `runtime.cpp`, `runtime_impl.hpp`), and driver helper `benchmarks/benchmark_common.hpp` (plus example CLI wiring under `examples/`).
- Re-sealed the frozen runtime core baseline across `tests/check_invariants.sh`, `tests/test_check_invariants.py`, `tests/test_docs_consistency.py`, `AGENTS.md`, `CODING_STANDARDS.md`, `README.md`, ADR-0001, ADR-0002, and ADR-0003 to `858432d9d1736fa9ebb52c6caf43fdb09f695580` (superseding `4b53488899c8697c257f08fb3b22693da2b4c4ef`).
- All Layer 2 Super Job (`job_harmony_super.pbs`, `benchmarks/`) and Pre-Cluster Validation (`colab/`) harnesses remain prohibited from modifying `include/harmony/` or `src/` relative to `858432d9d1736fa9ebb52c6caf43fdb09f695580`. Multi-node PBS cluster performance remains **Unverified**.

## Amendment (2026-12-21)

Following PR #34 code-review Layer 1 fixes (`src/impl/balancing.cpp`, `src/impl/execution.cpp`) for directional cooldown preservation, EWMA intercept upward recovery, and early skew-watchdog no-op window backoff (plus regression tests in `tests/test_adaptive_balance.cpp` and `tests/test_migration_cost.cpp`):
- Re-sealed the frozen runtime core baseline across `tests/check_invariants.sh`, `tests/test_check_invariants.py`, `tests/test_docs_consistency.py`, `AGENTS.md`, `CODING_STANDARDS.md`, `README.md`, ADR-0001, ADR-0002, and ADR-0003 to `28046720a6f2e1608dd0777a39a34dfbd59b0b08` (superseding `858432d9d1736fa9ebb52c6caf43fdb09f695580`).
- All Layer 2 Super Job (`job_harmony_super.pbs`, `benchmarks/`) and Pre-Cluster Validation (`colab/`) harnesses remain prohibited from modifying `include/harmony/` or `src/` relative to `28046720a6f2e1608dd0777a39a34dfbd59b0b08`. Multi-node PBS cluster performance remains **Unverified**.

## Amendment (2026-12-21 / Issue #44 & #45)

Following Issue #45 (granularity alignment in adaptive marginal elasticity guard):
- Re-sealed the frozen runtime core baseline across `tests/check_invariants.sh`, `tests/test_check_invariants.py`, `tests/test_docs_consistency.py`, `AGENTS.md`, `CODING_STANDARDS.md`, `README.md`, ADR-0001, ADR-0002, and ADR-0003 to `5136fa852dc3d71dac7b0367cb338e63d07eb174` (superseding `ed80f6475e9309216ce236fb4b7efead0fc1b7d8` and `28046720a6f2e1608dd0777a39a34dfbd59b0b08`).
- All Layer 2 Super Job (`job_harmony_super.pbs`, `benchmarks/`) and Pre-Cluster Validation (`colab/`) harnesses remain prohibited from modifying `include/harmony/` or `src/` relative to `5136fa852dc3d71dac7b0367cb338e63d07eb174`. Multi-node PBS cluster performance remains **Unverified**.

## Amendment (2026-12-23)

Following repeated squash-merge failures, replaced the commit-ancestry-based runtime freeze baseline with per-file content hashes in `tests/core_freeze_manifest.json`. The guard now compares core file contents directly, so rewriting Git history does not require resealing the baseline. After an explicitly authorized Layer 1 runtime change, refresh the manifest with `python3 tests/check_core_freeze.py --write-baseline`.

## Amendment (2026-12-23 / Split PBS Benchmark Jobs)

Added two focused PBS batch entry points alongside `job_harmony_super.pbs`, sharing `scripts/pbs/run_benchmark_job.sh` and reusing `benchmarks/run_super_matrix.sh` and `benchmarks/analyze_super_matrix.py`:
- `job_harmony_erad_hwtopolb.pbs` compares `erad` vs. `hwtopolb` on `kneighbor` and `leanmd`.
- `job_harmony_balance_modes.pbs` compares `off`, `static_threshold`, `static_profiled`, `dynamic_threshold`, `dynamic_profiled`, and `adaptive` on `his`, `ocean`, `lu`, `map`, and `cardiac` (defaulting `BENCH_STATS_INTERVAL=1000` inside `run_benchmark_job.sh` without altering `run_super_matrix.sh`'s global default of `1`).
- Both jobs run on a 3-node `3+3+2` allocation (`compute-0-2`, `compute-3-6`, `compute-1-0`) across `-np 2, 4, 8` with `ONE_RANK_PER_NODE=0`, executing `medium` first (3 measured repetitions, `N=1000000`) and then `large` (2 measured repetitions, `N=2000000`), excluding the untimed warm-up, writing per-NP/per-scale outputs under `np-<NP>/<scale>/`. They check upfront workload binaries, verify GPU/MIG visibility on `-np 8`, probe OpenCL/MPI preflight across allocated node pairs (including `compute-1-0` when `-np 4` or `8` is requested), and fall back from `prun` to `mpiexec --hostfile` if `prun` ignores an overridden `PBS_NODEFILE`.
- `job_harmony_super.pbs` and its `--summarize-only` recovery workflow remain intact. The runtime core (`include/harmony/` and `src/`) remains frozen against `tests/core_freeze_manifest.json`. Multi-node execution on `compute-0-2`, `compute-3-6`, and `compute-1-0` remains **Unverified**.

## Amendment (2026-12-26 / Issue #62)

Relocated all three root-level PBS batch scripts into `scripts/pbs/` (`scripts/pbs/job_harmony_super.pbs`, `scripts/pbs/job_harmony_erad_hwtopolb.pbs`, and `scripts/pbs/job_harmony_balance_modes.pbs`) and adapted them together with `scripts/pbs/run_benchmark_job.sh` and `scripts/pbs/adaptive_n1.pbs`..`adaptive_n3.pbs` for the Local PBS Runner (`scripts/pbs/qsub_local.sh`):
- `scripts/pbs/job_harmony_super.pbs` and `scripts/pbs/run_benchmark_job.sh` use `${MODULES-...}` (omitting `:`) so an explicit empty `MODULES=""` skips module loading while unset preserves cluster defaults, and accept optional `OUT_DIR` overrides.
- `scripts/pbs/run_benchmark_job.sh` allows a uniform local 8-slot nodefile (`localhost`, `127.0.0.1`, or `$(hostname -s)`) while keeping strict `3+3+2` validation on non-local allocations, and rewrites `-np <N>` / `-n <N>` to the active subset count when running without `mpiexec --hostfile`.
- `scripts/pbs/adaptive_n1.pbs`, `adaptive_n2.pbs`, and `adaptive_n3.pbs` were initially adapted to source `scripts/pbs/job_env.sh` and subsequently retired once `scripts/pbs/paper_run.sh` absorbed `CONFIGS=adaptive`, `CHECK=1`, and migration profile reuse directly (see ADR-0004).
- The runtime core (`include/harmony/` and `src/`) remains frozen against `tests/core_freeze_manifest.json`. Multi-node cluster execution remains **Unverified**.
