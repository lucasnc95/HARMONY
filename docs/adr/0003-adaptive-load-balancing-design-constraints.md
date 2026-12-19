# Adaptive Load-Balancing Control Constraints and Rejected Heuristics

To resolve severe dynamic load-balancing regressions on spatially localized workloads (`cardiac` 2-node dynamic slowdown from `192.81 s` to `331.45 s`), eliminate zero-cost intra-rank PCIe migration defects on single-node and hybrid-node runs, and remove brittle manual tuning parameters (`interval`, `threshold`, external `profiling_file`), future Layer 1 evolution of HARMONY's automatic balancer (`namespace harmony`) will follow a closed-loop **elasticity-guarded, coherence-bounded, AIMD-scheduled cost-benefit model** as specified in [`docs/load-balancing-analysis-and-spec.md`](../load-balancing-analysis-and-spec.md). Temporal capacity extrapolation, unsynchronized per-step host-timer triggers, and unbounded remaining-iteration gain amortization are explicitly rejected.

> **Relationship to ADR-0001**: Per [`docs/adr/0001-non-invasive-pbs-super-job.md`](./0001-non-invasive-pbs-super-job.md), `include/harmony/` and `src/` remain 100% frozen against baseline `623d220e538a9a027a2d0eb575e7cc079972a3c3` for all Layer 2 evaluation harnesses. This ADR records the architectural design constraints (`proposed` for Layer 1) prior to opening an authorized Layer 1 runtime implementation ticket.

## Status

proposed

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

- **Clear Layer 1 Implementation Blueprint**: Future runtime changes have bounded complexity (`~80–110` C++ lines across `src/impl/balancing.cpp`, `src/impl/execution.cpp`, and `src/impl/redistribution.cpp`) and explicit mathematical invariants preventing re-introduction of deadlock, queue-stall, or oscillation anti-patterns.
- **Core Freeze Preserved Until Layer 1 Ticket**: No files under `include/harmony/` or `src/` are modified by this specification; `tests/check_invariants.sh` continues to enforce baseline `623d220e538a9a027a2d0eb575e7cc079972a3c3`.
- **Empirical Verification Gate**: Any future Layer 1 implementation must pass all five multi-node PBS benchmark gates (`cardiac`, `his`, `ocean`, `lu`, `map` on `compute-0-2` and `compute-3-6` with 10 Unprofiled Repetitions) documented in [`docs/load-balancing-analysis-and-spec.md`](../load-balancing-analysis-and-spec.md) before performance claims are marked verified.
