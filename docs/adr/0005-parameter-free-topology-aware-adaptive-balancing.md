# Parameter-Free, Topology-Aware Closed-Loop Adaptive Load Balancing

Following multi-node cluster evaluation where the initial `BalanceMode::adaptive` design ([ADR-0003](./0003-adaptive-load-balancing-design-constraints.md)) resolved the severe `cardiac` wavefront regression but degraded stationary and smooth-drift workloads (such as `his`) relative to `dynamic_profiled`, we revise the `adaptive` model to eliminate all arbitrary heuristic constants, unify local non-linearity control in continuous share space, introduce native two-tier `(PCIe, MPI)` topology cost calibration and overlap-aware **Device Pruning**, enforce strict bitwise determinism, and collapse runtime synchronization and MPI collective overhead. This decision partially supersedes [ADR-0003](./0003-adaptive-load-balancing-design-constraints.md) while keeping `include/harmony/` and `src/` untouched against `tests/core_freeze_manifest.json` until an explicitly authorized Layer 1 implementation ticket executes and re-seals the manifest.

## Status

accepted and implemented on branch `feat/adaptive-parameter-free-spec` (`#66`–`#70` and review fixes; `tests/core_freeze_manifest.json` re-sealed for authorized Layer 1 edits; physical cluster GPU runs remain unverified)

## Context

Code and cluster review of the ADR-0003 implementation exposed six concrete structural flaws that caused `adaptive` to underperform on stationary and smooth-drift workloads (`his`, `lu`, `map`, `ocean`) despite fixing `cardiac`:

1. **Unnormalized elasticity under global stiffening (`his`)**: Computing discrete **Marginal Elasticity** from raw step times ($T_i$) instead of normalized step shares ($\tau_i = T_i / \sum_k T_k$) misclassifies uniform global stiffening (`244 -> 281 ms/it` in `his`) after any shrink ($\Delta N_i < 0$, $\Delta T_i > 0$) as $E_i < 0 < 0.20$, falsely freezing partitions. Moreover, the ~195-LOC post-discretization integer donor surgery in `apply_marginal_elasticity_guard` fails silently across remainder and sub-halo edge cases.
2. **Self-sabotaging control constants (`0.65`, `0.03`, `20`, `8`, `1024`, `64`, `0.15`, `10`)**: Starting **Coherence Horizon** at `20` steps (`500x` smaller than `R = 9,990`), collapsing it to `W` whenever post-warmup cache residency shifts shares by `>= 0.03`, braking every post-warmup move by `beta = 0.65`, and resetting `W = 8` after every migration starves gradual drift of horizon and triggers 7 consecutive GPU-draining `clWaitForEvents` checks per migration.
3. **Kernel-only timing and overlap-blind pruning (`window[0]` & `2%` cap)**: Measuring pure kernel time (`DeviceActivity::window[0]`) ignores halo copy activity (`window[1]`). Conversely, pricing boundary overhead via synchronous migration cost ignores `HaloSync::overlap` (falsely pruning slow CPUs in compute-bound `his` where halos are hidden under interior GPU kernels), while the hardcoded `2%` share ceiling prevents evaluating `4%–7%` CPUs (such as `Opteron 6272`) in genuinely halo-bound workloads (`ocean`).
4. **Single-tier migration slope conflating PCIe and MPI**: Lumping intra-rank PCIe bytes and inter-rank MPI network bytes `1:1` into one scalar `migration_slope_` misprices cross-node network transfers by an order of magnitude after local GPU-CPU moves (and vice versa), while external `TopoMetrics` is unpopulated unless explicitly injected by the caller.
5. **Dead/flawed skew watchdog and stochastic seed pollution**: `AutoBalancePolicy::enable_skew_watchdog` is disabled by default everywhere and compares raw local kernel times (firing false positives on heterogeneous GPU+CPU nodes). Meanwhile, `BalanceAlgorithm::hwtopolb` (`seed == 0`) uses non-deterministic `std::random_device` plus an extra `MPI_Bcast`, and random share perturbation degrades synchronous $\max_i T_i$ barriers while corrupting closed-loop derivatives.
6. **Runtime collective and queue-drain inflation**: `Runtime::execute()` runs `prune_micro_partitions_for_halos()` with two synchronous `MPI_Allreduce` barriers on *every iteration* (`20,000` barriers in a 10,000-step run) even when partitions are unchanged; each adaptive check executes up to 8 MPI collectives and drains OpenCL queues twice on no-op decisions.

## Considered Options

- **Global Total-Variation damping ($\beta = 1 - D$)**: Rejected. Synchronous parallel step time is governed by the bottleneck norm $L_\infty$ ($\max_i T_i$), whereas $D = \frac{1}{2}\sum_i |\Delta \hat{s}_i|$ is an $L_1$ global average. A `+100%` L3-cache bounce on a `4%`-share CPU (`Opteron 6272` jumping `4% -> 8%` in `ocean`) yields $D = 0.04 \implies \beta = 0.96$ (failing to damp cache spillover that stalls the entire cluster), while an exogenous `10%` GPU drift over 512 steps with $\Delta s_i = 0$ (`his`) is needlessly damped by `0.90`.
- **Two-phase hierarchical mode (`BalanceMode::hierarchical`) inside `adaptive`**: Rejected as overengineering (~385 LOC, 10+ MPI collectives, and a hardcoded `5%` inter-node hysteresis constant) when a native two-tier `(PCIe, MPI)` cost model achieves physical inter-node hysteresis in ~25 LOC with 1 MPI collective.
- **Non-blocking `CL_COMPLETE` partial-window pre-screening before AIMD checks**: Rejected as overengineering. Once `W = 8` post-migration cascades and the `W_max = 1024` ceiling are removed, stationary runs execute fewer than 10 checks over `10,000` steps; partial async event harvesting risks GPU-vs-CPU queue-depth bias without meaningful gain.
- **Parameter-free, topology-aware closed-loop adaptive model with consolidated runtime fast paths**: Accepted.

## Decision

The next authorized Layer 1 revision of `BalanceMode::adaptive` will follow seven strict rules (zero benchmark source changes):

1. **Unified Share-Space Local Sensitivity (**Secant Damping** + Normalized **Marginal Elasticity**, ~15 LOC)**:
   - Compute normalized step share $\tau_i = T_i / \sum_k T_k$ and normalized apparent capacity share $\hat{s}_i = C_i / \sum_k C_k$ before `partitions_from_loads()`, retiring the ~195-LOC post-cut integer surgery:
     - *No prior partition change ($\Delta s_i = 0$) or linear response ($\Delta \hat{s}_i = 0$)*: full step gain `1.0` (tracks `his` drift immediately).
     - *Opposing capacity bounce ($\Delta s_i \cdot \Delta \hat{s}_i < 0$, cache cliff)*: 1D fixed-point **Secant Damping** $\beta_i = \frac{|\Delta s_i|}{|\Delta s_i| + |\Delta \hat{s}_i|} \in (0, 1]$ (division-safe, `log`-free, damps `4%`-share CPU cache cliffs locally).
     - *Same-direction shrink collapse ($\Delta s_i < 0$ and $\hat{s}_i^{\text{now}} < s_i^{\text{cur}}$, localized wavefront)*: clamp proposed shrink in continuous `shares` by $\lambda_i = \operatorname{clamp}(\tilde{E}_i, 0, 1)$ where $\tilde{E}_i = \frac{\Delta \tau_i / \tau_i^{\text{prev}}}{\Delta s_i / s_i^{\text{prev}}}$.

2. **Zero-Parameter Harmonic **Coherence Horizon** & Ceiling-Free AIMD Schedule**:
   - Replace `tol = 0.03` and initial `H_coh = 20` with $H_{\text{eff}} = \left(\frac{1}{R} + \frac{D}{\Delta k}\right)^{-1}$, where $D = \frac{1}{2}\sum_i |\hat{s}_i^{(k)} - \hat{s}_i^{(k-1)}|$ over $\Delta k$ steps ($1/R = 0$ when `total_iterations <= 0`; $D/\Delta k = 0$ on initial exit from `1/P` equal division).
   - Honor explicit `policy.warmup > 0`; when `policy.warmup == 0`, discard cold-start iteration `1` and probe after one structural double-buffer cycle (`2` warmed steps, iteration `3`).
   - Remove `W_max = 1024` (`W <<= 1` unbounded up to `R`), guide post-migration next window by migration break-even steps $\operatorname{clamp}(\lceil T_{\text{mig}} / \max(\epsilon, \Delta T_{\text{gain}}) \rceil, W_0, W)$ (using immediate short verification only when elasticity/non-linearity risk is active), and set rollback boundary cooldown to `2 * W` (dropping the fixed `64` floor).

3. **Reference-Normalized Circuit-Breaker Rollback**:
   - Scale pre-migration bottleneck step time by non-recipient evolution $\gamma = \sum_{k \notin \text{rec}} T_k^{\text{now}} / \sum_{k \notin \text{rec}} T_k^{\text{before}}$ and roll back when $T_{\max}^{\text{now}} > \gamma T_{\max}^{\text{before}} + T_{\text{mig}} / W$, eliminating the hardcoded `0.15` margin and preventing false rollbacks under global stiffening.

4. **`window[1]` Timing & Overlap-Aware **Device Pruning** (No `2%` Cap)**:
   - Measure `DeviceActivity::window[1]` (`kernel + halo` union) in `adaptive` mode and evaluate pruning purely by cost-benefit without the `0.02` share ceiling, pricing boundary tax via **Exposed Halo Overhead** ($\max(0, \text{window}[1] - \text{window}[0]) / W_{\text{iters}}$ under `HaloSync::overlap`, falling back to transfer cost only when unoverlapped or unmeasured) and distinguishing intra-rank PCIe boundaries from inter-rank MPI boundaries.

5. **Native Two-Tier `(PCIe, MPI)` **Critical Migration Path** Cost**:
   - Split critical-path volume into $(V_{\text{intra}}, V_{\text{inter}})$ from native `owning_rank` topology and self-calibrate separate EWMA slopes `(slope_intra_, slope_inter_)` (seeded from `TopoMetrics` PCIe/MPI bandwidths when provided, while preserving `use_contention_adjustment`).

6. **Retirement of `S5` Skew Watchdog & Strict Bitwise Determinism**:
   - Remove `AutoBalancePolicy::enable_skew_watchdog` and internal skew-watchdog machinery.
   - Operate strictly deterministically (`BalanceAlgorithm::erad`) by default. When `BalanceAlgorithm::hwtopolb` (`perturbation_factor > 0`) is explicitly selected, derive per-attempt seeds deterministically on every rank via a bitwise SplitMix32 mixer over `(policy.seed, iteration_counter_)` (eliminating `std::random_device` and `MPI_Bcast(seed)`) and apply perturbation *after* Secant/Coherence state tracking.

7. **Runtime Fast Path, Bitwise Alignment & `8 -> 1` Collective Consolidation**:
   - Cache `verified_halo_width_` per partition generation in `Runtime::execute()` to eliminate `20,000` redundant per-iteration `MPI_Allreduce` calls in 10,000-step runs.
   - Replicate deterministic proposal math across all ranks from the single `MPI_Allreduce(MPI_SUM)` timing vector (collapsing up to 8 collectives per check down to 1), eliminate the duplicate `clWaitForEvents` drain on no-op checks, use bitwise masks `x & ~(unit - 1)` / `x & (unit - 1)` whenever `(unit & (unit - 1)) == 0`, store pruning/cooldown state in `uint64_t` bitmasks, and reuse preallocated scratch buffers.

## Consequences

- **Supersedes ADR-0003 Heuristics**: Retires `S5` (`enable_skew_watchdog`), post-cut integer elasticity surgery, single-slope migration pricing, `window[0]`-only adaptive timing, and all eleven hardcoded tuning constants in `BalanceMode::adaptive`.
- **Governance & Verification Gate**: No runtime source under `include/harmony/` or `src/` is modified by this ADR commit; `tests/core_freeze_manifest.json` remains intact until the dedicated Layer 1 implementation issue executes, updates unit tests, re-seals the manifest (`python3 tests/check_core_freeze.py --write-baseline`), and passes `bash tests/check_invariants.sh`. Multi-node cluster performance claims remain **Unverified** until paired **Unprofiled Repetition** runs complete on the target PBS allocation ([ADR-0001](./0001-non-invasive-pbs-super-job.md)).

## Amendment (2026-12-27 / Issue #65)

- Authorized Layer 1 implementation landed on branch `feat/adaptive-parameter-free-spec` across `#66`–`#70`, followed by Standards/Spec review fixes:
  - Complete `clear_runtime_state()` reset of adaptive flags/metrics (`adaptive_discard_cold_start_pending_`, `adaptive_first_probe_done_`, `adaptive_horizon_polish_skip_`, `adaptive_last_gain_per_iter_`, `adaptive_last_needs_fast_verify_`).
  - `apply_share_space_sensitivity()` checks **Secant Damping** (`delta_s * delta_s_hat < 0`) before normalized **Marginal Elasticity** (`delta_s < 0 && s_hat_now < s_cur`), and protects clamped shares during renormalization whenever non-clamped shares can absorb the residual.
  - `update_migration_cost_model()` updates `migration_slope_inter_` only from strictly positive residuals `inter_seconds = transfer_seconds - intra_share > 0` (preserving `migration_slope_inter_ >= migration_slope_intra_` on mixed calibrated transfers).
  - `collect_adaptive_times_and_validate()` deduplicates `(h0, h0^2, h1, h1^2)` packing/checking and uses uniform buffer sizing `(2 * n + 4)` across `use_sim` and `collect_times` flags so local rank divergence triggers a clean hash-mismatch error on the single `MPI_Allreduce`.
  - Under `HaloSync::overlap` with measured **Exposed Halo Overhead**, the boundary-tax floor uses `kAdaptiveHaloFreeLaunchOverheadSeconds` (`5 us`) instead of the unoverlapped `kAdaptiveKernelSplitOverheadSeconds` (`100 us`).
  - Circuit-breaker rollback retains the `gamma >= 1.0` floor (with finiteness guard) because removing it caused `harmonic_horizon_polish_exit` to falsely roll back a `0.008 -> 0.00524 s/it` overall speedup when a shrunk donor sped up per-element (`raw_gamma = 0.614`).
  - Preallocated scratch buffers in `Runtime::Impl` eliminate steady-state heap allocations in `apply_boundary_cooldown()`, `propose_adaptive_division()`'s pruning loop, `fill_partitions_from_loads()`, and `critical_migration_volume()`.
- `tests/core_freeze_manifest.json` is re-sealed with `python3 tests/check_core_freeze.py --write-baseline`.
- Retained by spec/compatibility: `set_simulated_halo_times()` remains `noexcept`; `HWTopoLB` attempt 0 keeps literal `policy_seed` (`tests/test_algorithms.cpp` asserts `report.balance[0].seed == seed`); rollback `gamma` retains `>= 1.0` floor (`harmonic_horizon_polish_exit` regression guard); `maybe_rebalance_profiled()` keeps `critical_migration_volume()`; `use_power_cap` `MPI_Bcast` remains untouched outside the default deterministic path.
- **Unverified**: physical cluster GPU runs and OpenCL `DeviceActivity::window[1]` event accumulation on real GPU hardware (CPU-only host validates simulated `k_t + h_t` seam only).

## Amendment (2026-12-28 / Issue #65 Post-Colab T4 Calibration Fixes #72–#75)

- Following authorized post-Colab T4 calibration fixes on branch `feat/adaptive-parameter-free-spec`:
  - `#72` (`5897432`): tier-appropriate multi-rank `--profiling-file` priors and deadlock-free mixed `(PCIe + MPI)` EWMA calibration.
  - `#73` (`2dfdfd7`): capacity-weighted reference-stiffness **Marginal Elasticity** across active `j != i`, overshoot-only 1D **Secant Damping** (`ds * dsh < 0 && ds * proposed_move < 0`), and non-sticky sensitivity hold release after one verification window (pinned wavefronts excepted).
  - `#74` (`6c82a81`): **Device Pruning** evaluated against undamped equilibrium shares and net topological **Exposed Halo Overhead** delta (no crediting surviving `left <-> right` border halos on interior partition pruning).
  - `#75` (`cfc6088`): retired post-warmup `2 * W_0` delay in favor of unified payback scheduling, online parameter-free timing-jitter gate (`min_res` EWMA over active linear residuals), and noise-tolerant super-linear circuit-breaker rollback.
  - `#73` follow-up (T4 v2 calibration): clamped **Marginal Elasticity** reference stiffness to `alpha = max(1.0, raw_alpha)` (mirroring rollback `gamma >= 1.0`, so peer GPU clock boost / speedup `< 1.0` never freezes a linearly scaling CPU) and released stale non-pinned sensitivity holds immediately on the next check (`hold_streak >= 1 && !pinned_wavefront`) so transient freezes never double-freeze against a stale baseline.
- `tests/core_freeze_manifest.json` (26 files) is re-sealed for these authorized Layer 1 updates.
- **Unverified**: Colab T4 v2 re-validation and physical multi-node cluster PBS **Unprofiled Repetition** runs remain pending until executed.
