# Adaptive Load-Balancing Control Constraints and Rejected Heuristics

To resolve severe dynamic load-balancing regressions on spatially localized workloads (`cardiac` 2-node dynamic slowdown from `192.81 s` to `331.45 s`), eliminate zero-cost intra-rank PCIe migration defects on single-node and hybrid-node runs, and remove brittle manual tuning parameters (`interval`, `threshold`, external `profiling_file`), future Layer 1 evolution of HARMONY's automatic balancer (`namespace harmony`) will follow a closed-loop **elasticity-guarded, coherence-bounded, AIMD-scheduled cost-benefit model** as specified in [`docs/load-balancing-analysis-and-spec.md`](../load-balancing-analysis-and-spec.md). Temporal capacity extrapolation, unsynchronized per-step host-timer triggers, and unbounded remaining-iteration gain amortization are explicitly rejected.

> **Relationship to ADR-0001**: Per [`docs/adr/0001-non-invasive-pbs-super-job.md`](./0001-non-invasive-pbs-super-job.md), following the authorized Layer 1 adaptive load-balancing implementation (#26: #27–#30, #55), PR #34 review fixes, and Issue #45 granularity alignment in the adaptive marginal elasticity guard, `include/harmony/` and `src/` are frozen for Layer 2 evaluation against the per-file content manifest at `tests/core_freeze_manifest.json`.

## Status

accepted

## Context

Empirical evaluation across five multi-device benchmarks (`his`, `ocean`, `lu`, `map`, `cardiac`) on `compute-0-2` (`RTX A2000` + `Opteron 6272`) and `compute-3-6` (`RTX 2000 Ada` + `Xeon E5620`) exposed structural contradictions in the open-loop piecewise-uniform throughput model ($C_i = N_i / T_i$):

1. **Spatial heterogeneity collapse (`cardiac`, 2 nodes)**: Conflating local domain work density $w(z, t)$ with hardware speed $S_i$ causes positive-feedback partition starvation of the device holding an active wavefront (`RTX A2000` shrunk `25% → 9% → 3% → 1%`), spilling stiff `double`-precision ODEs onto `Opteron 6272` (`1.56 s/it → 8.42–8.73 s/it`).
2. **Horizon and migration-cost defects (`profiled` policies)**: `maybe_rebalance_profiled()` multiplies per-step gain by all `remaining_iterations` (overestimating gain up to `9×–99×` when workload regimes shift rapidly) and ignores intra-rank PCIe device-to-device bytes when `src.owning_rank == dst.owning_rank` (producing `migration_cost = 0.0 s` and 8–9 spurious migrations on 1-node `ocean`, `lu`, and `map`).
3. **Fixed-interval (`10%`) and L2-threshold trade-offs**: Waiting `1,000` steps after a cold-start `warmup = 10` probe wastes `~15 s` in `his` and causes `SD = 18.07 s` threshold-cliff variance in `ocean`, while L2 load distance (`0.01`) misses gradual drift in `his` (`-38.9 s` vs. `dynamic_profiled`) yet fails to block destructive oscillations in `cardiac`.

## Considered Options

- **Temporal capacity extrapolation / polynomial forecasting ($\hat{C}_i(t + \Delta t) = C_i(t) + \frac{dC_i}{dt}\Delta t$)**: Rejected. In spatially localized wave problems (`cardiac`), apparent throughput $C_0 = N_0 / T_0$ drops when zero-work resting planes are stripped from `RTX A2000`; extrapolating that negative slope forward accelerates partition starvation and amplifies discrete differentiation noise (*derivative kick*) across partition boundary crossings.
- **Per-step host wall-clock bitwise trend triggers (`MPI_Wtime()` `dt > prev_dt` on every step)**: Rejected. Asynchronous OpenCL kernel launches return to the host in microseconds (`map`), so host step timers measure enqueue jitter unless `clFinish` is forced (destroying device overlap). Furthermore, evaluating unsynchronized local timing predicates triggers `MPI_Allreduce` rank divergence (deadlock) and misclassifies uniform global stiffening as load imbalance.
- **Unbounded remaining-iterations amortization with static L2 distance thresholds**: Rejected. Over-amortizes volatile regimes, breaks unknown-length convergence loops (`total_iterations <= 0`), and uses a dimensionless L2 cutoff disconnected from time-domain payoff.
- **Closed-loop elasticity-guarded, coherence-bounded, lockstep AIMD model**: Accepted for Layer 1 specification:
  1. **Marginal Elasticity Guard & Circuit-Breaker Rollback**: Damp or freeze partition shrinking when discrete elasticity $E_i = \frac{\Delta T_i / T_i}{\Delta N_i / N_i} < 0.2$, and revert to `prev_partitions_` if post-migration verification observes recipient step time exceeding pre-migration critical time by $> 15\%$.
  2. **Coherence-Bounded Horizon**: Amortize expected per-step savings over $H_{\text{eff}} = \min(R, H_{\text{coh}})$, growing $H_{\text{coh}}$ geometrically during stationary windows and contracting $H_{\text{coh}} \leftarrow W$ upon capacity volatility.
  3. **Full-Path PCIe+MPI Cost & Online Self-Calibration**: Price both intra-rank PCIe copies and inter-rank MPI bytes along the bottleneck rank and self-calibrate transfer slope/latency from live `(bytes_moved, migration_seconds)` measurements.
  4. **Lockstep AIMD Geometric Window + Constrained Non-Blocking Bitwise Skew Watchdog**: Follow early warm-up (`~10` steps) with an immediate polish check (`~25–30` steps), double $W$ deterministically on no-op decisions (zero extra MPI collectives), reset $W \leftarrow W_{\text{verify}}$ on migrations, and restrict optional bitwise `popcount` debouncing strictly to non-blocking `CL_COMPLETE` skew checks at deterministic power-of-two collective checkpoints.
  5. **Post-Warmup Under-Relaxation & Reversible Sub-2% Device Pruning**: Apply damping ($\beta \approx 0.65$) after warm-up to prevent L3 cache-cliff overshoot (`ocean`) and allow `allow_empty = true` with cached device capacity when communication overhead outweighs `< 2%` compute share.

## Consequences

- **Landed Layer 1 Implementation & Re-Sealed Core Freeze**: The closed-loop adaptive load-balancing design (#26: #27–#30, with code-review fixes in #55) is implemented across `include/harmony/` (`runtime.hpp`, `types.hpp`), `src/` (`detail/load_math.cpp`, `impl/balancing.cpp`, `impl/devices.cpp`, `impl/execution.cpp`, `impl/execution_report.cpp`, `impl/logging.cpp`, `impl/redistribution.cpp`, `runtime.cpp`, `runtime_impl.hpp`), and `benchmarks/benchmark_common.hpp`, paired with Colab Pre-Cluster Validation updates (#31, #32). Invariant guardrails (`tests/check_invariants.sh`) are re-sealed against commit `858432d9d1736fa9ebb52c6caf43fdb09f695580` (superseding `4b53488899c8697c257f08fb3b22693da2b4c4ef`).
- **Observed Offline Validation Outcomes**:
  - **C++ MPI & Unit Tests (`bash tests/run_tests.sh` via `tests/check_invariants.sh`)**: Passed on `-np 1` and `-np 2` after `./build.sh -q lib tools benchmarks tests` (including `test_migration_cost`, `test_adaptive_balance`, `test_benchmarks`, and `test_hierarchical`; `test_async_halo_opencl` skipped on CPU-only host when no physical GPU is present).
  - **Python Test Suite (`python3 -m unittest discover -s tests -p 'test_*.py'`)**: Passed at the time with the then-current commit-based runtime baseline; the content-manifest mechanism is documented in the 2026-12-23 amendment below.
  - **Comparative Colab Dry-Run (`colab/run_comparative_benchmarks.sh --dry-run`)**: Exited `0` planning `10` untimed warm-up(s) and `120` timed Unprofiled Repetition(s) across `his,ocean,lu,map,cardiac` (`dynamic_threshold,adaptive`, `--order aba`, `--repetitions 2`, `--scale small`, `--baseline-ref 4b53488899c8697c257f08fb3b22693da2b4c4ef`).
- **Unverified Empirical Performance Gate**: Multi-node PBS cluster performance benchmarks (`cardiac`, `his`, `ocean`, `lu`, `map` on `compute-0-2` and `compute-3-6` with 10 Unprofiled Repetitions) documented in [`docs/load-balancing-analysis-and-spec.md`](../load-balancing-analysis-and-spec.md) and real-GPU comparative Colab executions remain **Unverified**; no speedup or cluster regression-resolution claims are marked verified by this ADR.

## Amendment (2026-12-20)

Promoted from `proposed` to `accepted` after landing the authorized Issue #26 (#27–#32, #55) Layer 1 runtime and comparative Pre-Cluster Validation updates. Sealed the post-Layer-1 frozen runtime core baseline at `858432d9d1736fa9ebb52c6caf43fdb09f695580` (superseding `4b53488899c8697c257f08fb3b22693da2b4c4ef`). Offline C++ MPI (`-np 1`/`-np 2`), Python unit/CLI tests, and Colab comparative dry-run checks passed; multi-node PBS cluster performance remains **Unverified**.

## Amendment (2026-12-21)

Following PR #34 code-review Layer 1 fixes (`src/impl/balancing.cpp`, `src/impl/execution.cpp`) for directional cooldown preservation, EWMA intercept upward recovery, and early skew-watchdog no-op window backoff (plus regression tests in `tests/test_adaptive_balance.cpp` and `tests/test_migration_cost.cpp`), re-sealed the frozen runtime core baseline at `28046720a6f2e1608dd0777a39a34dfbd59b0b08` (superseding `858432d9d1736fa9ebb52c6caf43fdb09f695580`). Multi-node PBS cluster performance remains **Unverified**.

## Amendment (2026-12-21 / Issue #44 & #45)

Following Issue #45 (granularity alignment, trailing-remainder handling, and sub-halo safety in `src/impl/balancing.cpp`, plus last-partition remainder pruning fix in `src/impl/partitioning.cpp`), re-sealed the frozen runtime core baseline at `5136fa852dc3d71dac7b0367cb338e63d07eb174` (superseding `ed80f6475e9309216ce236fb4b7efead0fc1b7d8` and `28046720a6f2e1608dd0777a39a34dfbd59b0b08`).

- **Alignment rationale**: `apply_marginal_elasticity_guard` enforces configured `partition_->granularity` (domain-geometry contract such as 36-cell XY planes or 2D grid rows) rather than `kLaunchAlignment = 256` because upgrading small-granularity divisors (such as `gran=1` or `gran=64`) to `256` floors damped drops `< 256` elements to `0` (freezing valid damping in `test_adaptive_balance`), while OpenCL launches handle any non-256 remainder safely in `enqueue_range`.
- **Sub-halo & annotation safety**: Donor subtraction in `apply_marginal_elasticity_guard` protects re-admitted donors from dropping into `(0, max_halo_width)`, `all_frozen` checks `min_target < n_cur` after halo clamping, and `propose_adaptive_division` prunes sub-halo candidates unconditionally instead of relying on post-step emergency `rebalance_to()`.
- **Offline validation (Verified)**: Synthetic C++ MPI regression tests (`test_adaptive_balance` across `-np 1` and `-np 2`, including trailing-remainder damping and last-partition halo pruning) and Python unit/invariant tests.
- **Still Unverified**: Real-GPU execution of the updated elasticity guard on `cardiac` (and the full L4+CPU Pre-Cluster Validation matrix with retained per-step logs/telemetry) and multi-node PBS cluster performance remain **Unverified**.

## Amendment (2026-12-23)

Following repeated squash-merge failures, the commit-based freeze baseline was replaced by the content manifest in `tests/core_freeze_manifest.json`; no runtime files changed as part of this guardrail update.

## Amendment (2026-12-27)

Following multi-node cluster evaluation where `BalanceMode::adaptive` resolved the `cardiac` wavefront regression but degraded stationary and smooth-drift workloads (`his`) relative to `dynamic_profiled`, [ADR-0005](./0005-parameter-free-topology-aware-adaptive-balancing.md) partially supersedes this ADR in the authorized Layer 1 runtime revision (`#65`–`#76`, PR #71): retiring `S5` (`enable_skew_watchdog`), replacing fixed heuristic constants (`beta = 0.65`, `E_floor = 0.20`, `tol = 0.03`, `H_coh = 20`, `W_verify = 8`, `W_max = 1024`, `cooldown = 64`, `0.15` rollback margin, `0.02` pruning ceiling, `10` default warm-up) with share-space **Secant Damping** + normalized **Marginal Elasticity**, a harmonic **Coherence Horizon**, `window[1]` **Exposed Halo Overhead** pruning, native two-tier `(PCIe, MPI)` **Critical Migration Path** calibration, bitwise SplitMix32 seed determinism (adaptive mode only), and `8 -> 1` MPI collective consolidation. `tests/core_freeze_manifest.json` is re-sealed for these authorized Layer 1 updates; Layer 2 harnesses remain untouched.
