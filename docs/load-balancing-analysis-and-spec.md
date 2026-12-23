# Load-Balancing Benchmark Analysis, Failure Hypotheses, and Adaptive Model Specification

**Keywords**: `heterogeneous-load-balancing`, `opencl-mpi`, `marginal-elasticity`, `coherence-horizon`, `aimd-scheduling`, `closed-loop-control`, `pcie-migration-cost`, `spmd-determinism`

This specification documents empirical findings from the five multi-device paper benchmarks (`his`, `ocean`, `lu`, `map`, `cardiac`), catalogs structural failure hypotheses in the current HARMONY load-balancing model, records accepted and rejected improvement strategies with their mathematical and computational foundations, and defines strict **DO** and **DO NOT** engineering rules for future Layer 1 runtime evolution.

> **Governance Boundary**: Per [`CODING_STANDARDS.md`](../CODING_STANDARDS.md) and [`docs/adr/0001-non-invasive-pbs-super-job.md`](./adr/0001-non-invasive-pbs-super-job.md), `include/harmony/` and `src/` remain 100% frozen against baseline `3e3a77f5955015d32d7ac2c351902d9ae9b11be9` during Layer 2 evaluation. Implementing any runtime change specified here requires an explicit Layer 1 issue and ADR amendment; see [`docs/adr/0003-adaptive-load-balancing-design-constraints.md`](./adr/0003-adaptive-load-balancing-design-constraints.md).

---

## 1. Empirical Benchmark Summary & Evidence Classification

Experimental configuration ([`scripts/pbs/paper_cases.sh`](../scripts/pbs/paper_cases.sh), [`scripts/pbs/paper_run.sh`](../scripts/pbs/paper_run.sh)): double precision, `10` Unprofiled Repetitions per configuration, `warmup = 10`, `interval = 10%` of total iterations, `threshold = 0.01`, evaluated across:
- **1 GPU**: `compute-0-2` (`RTX A2000 12 GB`)
- **1 Node (`n1`)**: `compute-0-2` (`RTX A2000` + `Opteron 6272`, 31 OpenCL CPU units)
- **2 Nodes (`n2`)**: `compute-0-2` (`RTX A2000` + `Opteron 6272`) + `compute-3-6` (`RTX 2000 Ada 16 GB` + `Xeon E5620`, 7 OpenCL CPU units)

### 1.1. Observed Benchmark Timings (Mean Wall Time ± 95% CI)

| Benchmark | Iterations (`interval`) | 1 GPU (s) | 2 Nodes `off` (s) | 2 Nodes `static_threshold` (s) | 2 Nodes `static_profiled` (s) | 2 Nodes `dynamic_threshold` (s) | 2 Nodes `dynamic_profiled` (s) | Key Regime Behavior |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **HIS** | `10,000` (`1,000`) | `3482.51 ± 0.04` | `2662.76 ± 4.85` | `1273.18 ± 3.25` | `1269.52 ± 4.19` | `1209.57 ± 2.05` | **`1170.72 ± 1.32`** (`2.97×`) | Smooth monotonic drift (`244 → 281 ms/it`); `dynamic_profiled` beats static by `98.8 s` and `dynamic_threshold` by `38.9 s`. |
| **Ocean** | `10,000` (`1,000`) | `139.23 ± 0.32` | `901.37 ± 2.33` | `77.82 ± 12.92` (`SD = 18.07 s`) | `70.24 ± 2.00` | **`69.21 ± 1.89`** (`2.01×`) | `69.83 ± 2.23` | Memory/halo-bound (`6 ms/it`); high variance in `static_threshold`; `Opteron 6272` sits `38%–51%` idle in `static_profiled`; `1 node` barely reaches `1.04×`. |
| **LU** | `1,000` (`100`) | `297.63 ± 0.87` | `326.32 ± 1.21` | `103.37 ± 0.73` | `102.90 ± 0.20` | `103.33 ± 0.49` | **`102.71 ± 0.20`** (`2.90×`) | Compute-heavy stationary 2D stencil; 1-node `dynamic_profiled` triggers `8/9` redundant rebalances. |
| **Map** | `1,000` (`100`) | `283.34 ± 0.01` | `191.99 ± 0.07` | `79.72 ± 1.20` | **`78.68 ± 0.35`** (`3.60×`) | `79.71 ± 1.03` | **`78.68 ± 0.06`** (`3.60×`) | Halo-free stationary 1D kernel; 1-node `dynamic_profiled` triggers `9/9` redundant rebalances. |
| **Cardiac** | `100` (`10`) | `318.09 ± 0.05` | `238.61 ± 1.35` | `193.24 ± 0.38` | **`192.81 ± 0.09`** (`1.65×`) | **`327.99 ± 3.90`** (`0.97×`) | **`331.45 ± 8.05`** (`0.96×`) | **Severe dynamic regression (+72% vs. static)**: traveling action-potential wave triggers partition starvation and CPU spillover (`8.42–8.73 s/it`). |

### 1.2. Evidence Classification Gate

- **Observed**: Wall-clock statistics, per-interval step durations (`1.45–2.49 s/it` baseline vs. `8.30–8.73 s/it` spikes in 2-node dynamic `cardiac`), partition cut trajectories (`RTX A2000` crushed `25% → 9% → 3% → 1%`; `Opteron 6272` oscillating `27% → 5% → 1% → 24%`), 1-node `dynamic_profiled` rebalance-at-every-interval histories, and exact runtime equations in [`src/impl/balancing.cpp`](../src/impl/balancing.cpp), [`src/detail/load_math.cpp`](../src/detail/load_math.cpp), [`src/impl/execution.cpp`](../src/impl/execution.cpp), [`src/impl/events.cpp`](../src/impl/events.cpp), and [`src/impl/redistribution.cpp`](../src/impl/redistribution.cpp).
- **Inferred**: Causal coupling between localized ToR-ORd adaptive ODE substepping (`1` resting substep vs. up to `1,000` depolarization substeps in [`examples/cardiac_tissue/torord_like.h`](../examples/cardiac_tissue/torord_like.h)), homogeneous average-throughput modeling ($C_i = N_i / T_i$), wavefront spillover onto `Opteron 6272`, and L3 cache working-set residency shifts in `ocean`.
- **Unverified**: Projected runtime reductions on physical cluster nodes (`compute-0-2`, `compute-3-6`). Speedup claims remain unverified until validated via paired Unprofiled Repetitions on the target PBS allocation.

---

## 2. Catalog of Model Failure Hypotheses

### H1 — Spatially Non-Uniform Work Blindness & Positive-Feedback Partition Starvation
- **Keywords**: `spatial-heterogeneity`, `average-vs-marginal-cost`, `partition-starvation`, `wavefront-spillover`
- **Mathematical Concept**: Failure of **piecewise-constant homogeneous work-density assumption** ($w(z, t) \equiv w_0$).
- **Code Location**: [`src/detail/load_math.cpp`](../src/detail/load_math.cpp) (`compute_partition_capacities`: `cap = partitions[i].element_count / times[i]`) and [`src/impl/balancing.cpp`](../src/impl/balancing.cpp) (`estimate_iteration_times`: `after = new_parts[i].element_count / capacity[i]`).
- **Mechanism**: True device execution time is an integral over local work density $w(z, t)$ divided by intrinsic hardware speed $S_i$:
  $$T_i = \frac{1}{S_i} \int_{a_i}^{b_i} w(z, t)\,dz$$
  HARMONY estimates apparent throughput $C_i = (b_i - a_i) / T_i = S_i / \bar{w}_i$. In `cardiac` (`5.0 ms` simulated, `384` z-planes), the depolarizing wavefront (`z = 0..25`, up to `1,000` ODE substeps/cell) stays inside `RTX A2000`, while `RTX 2000 Ada` processes resting cells (`1` substep/cell). Thus $\bar{w}_0 \gg \bar{w}_2$, making $C_0 \ll C_2$.
  1. At `it = 10`, HARMONY shrinks `RTX A2000` from `25%` (`z = 0..95`) to `9%` (`z = 0..34`). Because migrated border planes `z = 35..95` are resting cells ($w \approx 1$), $T_0$ **does not decrease**, so $C_0' = N_0' / T_0$ drops by another `2.8×`.
  2. Positive feedback crushes `RTX A2000` down to `~1%` (`z = 0..3`) by `it = 40`, forcing the stiff `double`-precision depolarization wavefront onto `Opteron 6272` (`41–50`: `8.42 s/it`) and triggering repeated cross-node thrashing (`81–90`: `8.73 s/it`).
  3. Notice also that because `warmup == interval == 10` in `cardiac`, [`src/impl/execution.cpp`](../src/impl/execution.cpp) (`scheduled = (it % interval == 0)`, `probe = !scheduled && it == warmup`) suppresses the separate warm-up probe, so `static` balances only **once** (`it = 10`, keeping the wave inside `RTX A2000`'s `9%` slice for `192.81 s`), whereas `dynamic` balances **9 times** and collapses (`331.45 s`).
- **Verdict**: **ACCEPTED** (primary cause of the 2-node `cardiac` regression).

### H2 — Unbounded Remaining-Iterations Amortization Overestimation
- **Keywords**: `amortization-horizon`, `non-stationary-gain`, `horizon-inflation`, `unknown-iteration-count`
- **Mathematical Concept**: **Stationary infinite-persistence assumption** in cost-benefit optimal stopping.
- **Code Location**: [`src/impl/balancing.cpp`](../src/impl/balancing.cpp) (`maybe_rebalance_profiled`: `estimated_gain = gain_per_iteration * remaining_iterations`).
- **Mechanism**: Multiplying instantaneous per-step gain $\Delta T$ by $R = N_{\text{total}} - k$ assumes $\Delta T$ persists unchanged until termination. When workload dynamics evolve over a coherence horizon $\tau_{\text{coh}} \ll R$, true recoverable gain is bounded by $\approx \Delta T \cdot \min(R, \tau_{\text{coh}})$. Using $R$ inflates early-run gain estimates by $R / \tau_{\text{coh}}$ (up to `9×` in `cardiac`, or `99×` in a 10,000-step dynamic run), approving heavy inter-node migrations that become obsolete within one interval. Additionally, requiring `total_iterations > 0` disables `profiled` policies in residual-convergence loops where total step count is unknown a priori.
- **Verdict**: **ACCEPTED**.

### H3 — Omitted Intra-Rank PCIe Migration Cost & Unused Live Migration Telemetry
- **Keywords**: `intra-rank-pcie`, `zero-cost-defect`, `critical-migration-path`, `online-calibration`
- **Computational Concept**: **Incomplete transfer-graph cost modeling** in heterogeneous memory hierarchies.
- **Code Location**: [`src/impl/balancing.cpp`](../src/impl/balancing.cpp) (`max_bytes_received_by_a_rank`: `if (start < end && src.owning_rank != dst.owning_rank)`) vs. [`src/impl/redistribution.cpp`](../src/impl/redistribution.cpp) (`redistribute_field_intersection`).
- **Mechanism**: Although [`tools/migration_profiler/migration_profiler.cpp`](../tools/migration_profiler/migration_profiler.cpp) measures intra-rank OpenCL device-to-device transfers, `max_bytes_received_by_a_rank()` ignores every byte moved between devices on the same MPI rank (`GPU 0 ↔ CPU 1` or `GPU 2 ↔ CPU 3`). On `1 node` (`size() == 1`), `max_bytes_received_by_a_rank()` returns `0`, yielding `migration_cost = 0.0 s` and causing `dynamic_profiled` to rebalance on sub-millisecond noise at almost every interval (`ocean`, `lu`, `map` 1-node histories). Furthermore, `apply_partitions()` already records exact live `record.bytes_moved` and `record.migration_seconds`, yet `maybe_rebalance_profiled()` never calibrates its cost model from live runtime transfers.
- **Verdict**: **ACCEPTED** (confirmed code defect).

### H4 — Undamped Deadbeat Control ($K = 1$) Under Cache/Working-Set Non-Linearity
- **Keywords**: `deadbeat-controller`, `cache-residency-cliff`, `proportional-overshoot`, `threshold-cliff-variance`
- **Mathematical / Computational Concept**: **Unit-gain deadbeat proportional control** applied to a **non-linear plant** ($C_i(N_i)$ depends on working-set size $N_i$ relative to L3 cache / NUMA local memory).
- **Code Location**: [`src/detail/load_math.cpp`](../src/detail/load_math.cpp) (`erad_loads_impl`: `shares[i] = capacity[i] / total_capacity`).
- **Mechanism**: In `ocean`, shrinking `Opteron 6272` from `25%–50%` (`670 MiB – 1.34 GiB`, DRAM/NUMA-bound) to `~4%–7%` (`55–95 MiB`, fitting largely inside `64 MB` aggregate L3 cache) sharply increases per-element CPU throughput. Unit-gain `ERAD` updates without damping overshoot the equilibrium, leaving `Opteron 6272` `38%–51%` idle in `static_profiled`, while `static_threshold` (`threshold = 0.01`) suffers a `SD = 18.07 s` cliff depending on whether noisy 10-step warm-up jitter places the `it = 1000` correction just above or below `0.01`.
- **Verdict**: **ACCEPTED**.

### H5 — Fixed-Interval (`10%`) Latency-Overhead Dilemma & L2-Threshold Dimensional Mismatch
- **Keywords**: `sampling-period`, `cold-start-persistence`, `queue-drain-stalls`, `dimensional-mismatch`
- **Computational Concept**: **Fixed-rate synchronous polling trade-off** and **dimensionless vs. time-domain decision gating**.
- **Code Location**: [`src/impl/execution.cpp`](../src/impl/execution.cpp) (`maybe_balance_after_step`: `it % interval == 0`) and [`src/impl/balancing.cpp`](../src/impl/balancing.cpp) (`l2_norm_diff(current_loads_, proposed) >= policy.threshold`).
- **Mechanism**:
  - Waiting `interval = 1000` after a noisy 10-step cold-start probe leaves `his` (`135 ms/it` vs. `119 ms/it`, ~`15 s` lost) and `ocean` (`8 ms/it` vs. `6 ms/it`) in unpolished partitions for `9.9%` of the entire execution.
  - Conversely, during stationary execution (`lu`, `map`), periodic `update_balance_window_events(true)` calls force `clWaitForEvents` queue drains and 5–7 MPI collectives every `100` steps.
  - Dimensionless L2 load distance (`0.01`) fails to capture gradual drift in long runs (`his` loses `38.9 s` vs. `dynamic_profiled`) while failing to block destructive large shifts in `cardiac` (L2 shift `> 0.20`).
- **Verdict**: **ACCEPTED**.

### H6 — Mandatory Non-Empty Partitions (`allow_empty = false`) & Kernel-Only Window Timing
- **Keywords**: `sub-threshold-device`, `halo-serialization`, `host-thread-contention`, `kernel-only-metric`
- **Computational Concept**: **Communication-to-computation surface-to-volume floor** and **Amdahl synchronization overhead**.
- **Code Location**: [`src/impl/balancing.cpp`](../src/impl/balancing.cpp) (`partitions_from_loads(proposed)` defaults to `allow_empty = false`) and [`src/impl/events.cpp`](../src/impl/events.cpp) (`elapsed[d] = activity_[d].window[0]`).
- **Mechanism**: Retaining a device with `< 2%` capacity share (e.g., `Xeon E5620` at `~1.2%` in 2-node `ocean`) saves `< 0.35 s` of GPU compute over `10,000` steps while imposing `20,000` host-staged halo transfers (`Route::host_copy`), splitting GPU launches into `interior + 2 borders`, and saturating CPU cores needed for MPI halo progress (`MPI: halo` exceeds `50%` of wall time in 2-node `ocean`).
- **Verdict**: **ACCEPTED**.

---

## 3. Strategy Evaluation Matrix (Accepted vs. Rejected)

Every candidate strategy — including initial exploratory proposals — is evaluated below against mathematical soundness, MPI/OpenCL runtime constraints, and code complexity.

| ID | Strategy | Verdict | Keywords | Mathematical / Computational Foundation |
| :---: | :--- | :---: | :--- | :--- |
| **S1** | Marginal Load Elasticity Guard & Post-Migration Circuit-Breaker Rollback | **ACCEPTED** | `marginal-elasticity`, `rollback`, `circuit-breaker` | Discrete logarithmic sensitivity ($E_i = \frac{\Delta T_i / T_i}{\Delta N_i / N_i}$) & supervisory feedback rollback |
| **S2** | Coherence-Bounded Amortization Horizon ($H_{\text{eff}} = \min(R, H_{\text{coh}})$) | **ACCEPTED** | `coherence-horizon`, `non-stationary-amortization` | Adaptive finite-horizon optimal stopping under regime volatility |
| **S3** | Full-Path PCIe+MPI Migration Cost & Online Self-Calibration | **ACCEPTED** | `pcie-cost`, `online-identification`, `live-telemetry` | Critical-path bottleneck volume ($\max_r V_r^{\text{PCIe+MPI}}$) & recursive affine cost estimation |
| **S4** | Lockstep AIMD Geometric Window Schedule + Two-Stage Warm-Up Polish | **ACCEPTED** | `aimd-backoff`, `two-stage-warmup`, `lockstep-fsm` | Additive-Increase / Multiplicative-Decrease scheduling via replicated deterministic FSM |
| **S5** | Bitwise Shift-Register Debouncer Over Non-Blocking OpenCL Skew at Coarse Checkpoints | **ACCEPTED WITH CONSTRAINTS** | `bitwise-debounce`, `popcount`, `non-blocking-events` | $K$-of-$M$ Hamming-weight digital majority filter over asynchronous `CL_COMPLETE` event skew |
| **S6** | Naive Per-Step Host-Timer Bitwise Trend Trigger (`MPI_Wtime` `dt > prev_dt` per step) | **REJECTED** | `enqueue-illusion`, `mpi-deadlock`, `false-positive` | Producer-consumer queue decoupling & SPMD collective ordering deadlock hazard |
| **S7** | Temporal Extrapolation / Interpolation of Apparent Capacities $\hat{C}_i(t + \Delta t)$ | **REJECTED** | `derivative-kick`, `starvation-acceleration`, `noise-gain` | High-frequency noise amplification of discrete differentiation over spatial discontinuities |
| **S8** | Standalone L2-Norm Partition Distance Gate (`l2_norm_diff >= threshold`) | **REJECTED (DEPRECATING)** | `dimensional-mismatch`, `drift-blindness` | Non-dimensional heuristic disconnected from time-domain payoff `[seconds]` |
| **S9** | Post-Warmup Under-Relaxation Damping ($\beta \in [0.5, 0.7]$) | **ACCEPTED** | `under-relaxation`, `cache-cliff-damping` | Damped fixed-point iteration ($s^{(k+1)} = (1-\beta)s^{(k)} + \beta s_{\text{ERAD}}$) |
| **S10** | Reversible Sub-Threshold Device Pruning (`allow_empty = true`) & Persistent Staging Buffer | **ACCEPTED** | `device-pruning`, `zero-alloc-staging`, `halo-cutoff` | Surface-to-volume communication cutoff & persistent buffer pooling |

---

### 3.1. Detailed Justifications for ACCEPTED Strategies

#### S1 — Marginal Load Elasticity Guard & Post-Migration Circuit-Breaker Rollback (`~35 LOC`)
- **Concept**: First-order discrete sensitivity (elasticity) analysis & closed-loop supervisory rollback.
- **Formulation**:
  For any partition $i$ whose element count changed by $|\Delta N_i| / N_i^{\text{prev}} \ge \epsilon_N$ (e.g., `0.05`) in the previous migration, compute observed time elasticity:
  $$E_i = \frac{(T_i - T_i^{\text{prev}}) / T_i^{\text{prev}}}{(N_i - N_i^{\text{prev}}) / N_i^{\text{prev}}}$$
  1. **Elasticity Clamp (Pre-Decision)**: Under uniform density, $E_i \approx 1$. If device $i$ was shrunk ($\Delta N_i < 0$) yet its step time failed to drop ($E_i < 0.2$, as on `RTX A2000` at `it = 10 → 20` in `cardiac`), the removed boundary region had near-zero marginal work density. Further reductions of $N_i$ are damped or frozen ($\lambda_i = \operatorname{clamp}(E_i, 0.0, 1.0)$).
  2. **Circuit-Breaker Rollback (Post-Verification)**: If after migrating elements into recipient device $j$, a short verification window ($W_{\text{verify}} = 4\text{–}8$ steps) observes $T_j^{\text{now}} > (1 + \alpha_{\text{deg}}) T_{\max}^{\text{before}}$ (e.g., $\alpha_{\text{deg}} = 0.15$; in `cardiac` `it = 41`, $T_1^{\text{now}} = 8.42\text{ s} \gg 1.56\text{ s}$), immediately revert to `prev_partitions_` and lock the offending cut for a cooldown horizon.
- **Justification for Acceptance**: Solves the `cardiac` 2-node collapse using only two stored scalars `(prev_elements, prev_iter_time)` per partition, with zero impact on uniform workloads (`his`, `ocean`, `lu`, `map`) where $E_i \approx 1$.

#### S2 — Coherence-Bounded Amortization Horizon (`~10 LOC`)
- **Concept**: Finite-horizon optimal stopping bounded by workload stationarity (regime coherence time).
- **Formulation**:
  $$\text{EstimatedGain} = \max(0,\, T_{\text{before}} - T_{\text{after}}) \times H_{\text{eff}}, \qquad H_{\text{eff}} = \min(R,\, H_{\text{coh}})$$
  where $R = N_{\text{total}} - k$ (or $+\infty$ when `total_iterations <= 0`). Initialize $H_{\text{coh}} = 2 W$. Whenever normalized device capacity shares change by $< \delta_{\text{coh}}$ (e.g., `0.03`) across consecutive windows, grow $H_{\text{coh}} \leftarrow \min(2 H_{\text{coh}}, R)$; when capacities jump by $\ge \delta_{\text{coh}}$, contract $H_{\text{coh}} \leftarrow W$.
- **Justification for Acceptance**: Unifies static and dynamic regimes. In stationary or slow-drifting runs (`lu`, `map`, `ocean`, `his`), $H_{\text{coh}} \to R$, preserving sensitivity to small persistent gains (`1.5 ms/it` over thousands of steps in `his`). In volatile runs (`cardiac`), $H_{\text{coh}}$ contracts to $W$, preventing over-amortized cross-node migrations and supporting open-ended convergence loops.

#### S3 — Full-Path PCIe+MPI Migration Cost & Online Self-Calibration (`~20 LOC`)
- **Concept**: Bottleneck transfer-path accounting and online affine system identification.
- **Formulation**:
  For each rank $r$, accumulate total migrated bytes touching rank $r$ across **both** inter-rank MPI transfers and intra-rank PCIe host-staged copies (`src.device_global_index != dst.device_global_index` with `src.owning_rank == r || dst.owning_rank == r`), plus per-field synchronization latency $N_{\text{fields}} \cdot b_{\text{sync}}$:
  $$V_{\text{crit}} = \max_{r} \left( V_r^{\text{MPI-tx/rx}} + V_r^{\text{PCIe-local}} \right)$$
  After every executed migration (starting at `warmup`), update effective slope $\hat{m} = \text{record.migration\_seconds} / \max(1, V_{\text{crit}})$ via EWMA, falling back to `profiling_file` or conservative defaults only prior to the first migration.
- **Justification for Acceptance**: Eliminates the `migration_cost == 0.0` defect on 1-node and intra-node GPU↔CPU transfers, removes all 8–9 spurious 1-node rebalances in `ocean`, `lu`, and `map`, and removes hard operational dependence on pre-generated `migration_profiler` files.

#### S4 — Lockstep AIMD Geometric Window Schedule + Two-Stage Warm-Up Polish (`~20 LOC`)
- **Concept**: Additive-Increase / Multiplicative-Decrease (AIMD) exponential backoff via replicated SPMD state machine.
- **Formulation**:
  - Probe 1 at $k_1 = W_{\text{warmup}}$ (e.g., `8` or `10`) with full gain $\beta = 1.0$ to escape equal division.
  - Polish check at $k_2 = k_1 + 2 W_{\text{warmup}}$ (e.g., `24` or `30`) to correct cold-start jitter and post-migration L3 cache residency shifts **without** waiting until `10%` of the run (`it = 1000`).
  - At each check:
    - If `applied == false`: $W \leftarrow \min(2 W,\, W_{\max})$ (bit shift `W <<= 1`).
    - If `applied == true`: $W \leftarrow W_{\text{verify}}$ (fast verification window, e.g., `8` steps).
- **Justification for Acceptance**: Because `applied` is already globally identical across all MPI ranks, `next_check_iteration` evolves deterministically in lockstep with **zero additional MPI collectives** and **zero per-step `clFinish` stalls**, eliminating both the `11–1000` unpolished penalty (~`15 s` in `his`, `±18 s` variance in `ocean`) and steady-state polling notches (`lu`, `map`).

#### S5 — Bitwise Shift-Register Debouncer Over Non-Blocking OpenCL Skew (`~25 LOC`, Constrained)
- **Concept**: $K$-of-$M$ Hamming-weight digital debounce filter over asynchronous hardware event telemetry.
- **Formulation & Mandatory Constraints**:
  1. **Non-blocking telemetry only**: Harvest exclusively already-completed OpenCL events (`update_balance_window_events(/*wait=*/false)` checking `CL_COMPLETE`), never blocking queues or trusting host `MPI_Wtime()` around asynchronous kernel enqueues.
  2. **Imbalance skew signal, not raw step duration**: Set bit `1` when normalized local inter-device skew $(T_{\max,\text{local}} - T_{\min,\text{local}}) / T_{\max,\text{local}} > \theta_{\text{skew}}$ or recipient device duration exceeds pre-migration critical time:
     ```cpp
     skew_bits = (skew_bits << 1) | static_cast<uint32_t>(local_skew > kHeuristicSkewTrigger);
     ```
  3. **Collective checkpoint determinism**: Only evaluate `__builtin_popcount(skew_bits & 0x7u) >= 3` at deterministic power-of-two sub-checkpoints `(steps_since_check & 15u) == 0` when $W \ge 64$, aggregating a single `uint8_t` via `MPI_Allreduce(..., MPI_BOR, comm_)` to trigger early wakeup safely across all ranks.
- **Justification for Conditional Acceptance**: Provides O(1) jitter-resistant early wakeup during long AIMD sleep windows while strictly preserving asynchronous GPU execution and MPI collective safety.

#### S9 & S10 — Post-Warmup Under-Relaxation Damping, Reversible Sub-Threshold Pruning, and Persistent Staging (`~25 LOC`)
- **Concepts**: Damped fixed-point iteration ($s_i^{\text{new}} = (1 - \beta)s_i^{\text{old}} + \beta s_i^{\text{raw}}$, $\beta = 1.0$ at initial warm-up, $\beta \approx 0.65$ thereafter), communication-overhead cutoff (`allow_empty = true` when proposed share $s_i < s_{\min} \approx 0.02$ and halo overhead exceeds offloaded compute, caching last measured $C_i$ so pruning remains reversible), and persistent `std::vector<unsigned char> migration_staging_buffer_` in `Runtime::Impl` (avoiding repeated `64 MiB` heap zero-initializations in [`src/impl/redistribution.cpp`](../src/impl/redistribution.cpp)).

---

### 3.2. Detailed Justifications for REJECTED Strategies

#### S6 (REJECTED) — Naive Per-Step Host-Timer Bitwise Trend Trigger (`MPI_Wtime` `dt > prev_dt` Every Iteration)
- **Why Rejected**:
  1. **Asynchronous Queueing Illusion**: In halo-free or overlapped steps (`map`), `Runtime::execute()` returns immediately after `clEnqueueNDRangeKernel`; host `MPI_Wtime()` measures ~`20 µs` driver enqueue jitter rather than `75 ms` GPU execution. Forcing `clFinish` per step to measure real `dt` destroys pipeline overlap.
  2. **Fatal MPI Collective Deadlock**: `maybe_balance_after_step()` executes `MPI_Allreduce` and `MPI_Bcast` on `comm_`. Any rank-local trigger firing at step $k$ on Rank 0 but step $k+1$ on Rank 1 deadlocks MPI immediately.
  3. **Symmetric Slowdown False Positives & Silent Idle False Negatives**: Uniform physical stiffening across all devices sets `dt > prev_dt` continuously despite perfect balance, whereas a non-critical device becoming `50%` idle (`ocean` `static_profiled`) leaves bottleneck `dt` constant (`trend_bits == 0`), missing genuine imbalance.

#### S7 (REJECTED) — Temporal Extrapolation / Polynomial Interpolation of Device Capacities $\hat{C}_i(t + \Delta t)$
- **Why Rejected**:
  1. **Accelerates Partition Starvation**: In `cardiac` (`it = 10 → 20`), apparent capacity $C_0$ of `RTX A2000` declines steeply as resting planes are stripped away. Extrapolating $C_0(t) + \frac{dC_0}{dt}\Delta t$ projects $\hat{C}_0 \to 0$, starving `RTX A2000` even faster and spilling the active wave onto `Opteron 6272` earlier.
  2. **Derivative-Kick Oscillation**: Discrete differentiation across piecewise-discontinuous spatial boundary crossings amplifies measurement noise and degrades feedback phase margin, worsening the `it = 70 → 80 → 90` overshoot cycle. Spatial/marginal elasticity (`S1`) and damped EWMA (`S9`) capture structural behavior stably without derivative blow-up.

#### S8 (REJECTED AS PRIMARY GATE) — Standalone L2-Norm Partition Distance Threshold (`threshold = 0.01`)
- **Why Rejected**:
  L2 load-vector distance is dimensionally incompatible with execution time: a `0.004` load shift rejected by `0.01` over `6,000` steps of `his` (`120 ms/it`) wastes `~39 s`, whereas a `0.25` load shift accepted by `0.01` over `10` steps of `cardiac` costs `+135 s`. Cost-benefit gating in units of **seconds** (`S2` + `S3`) supersedes arbitrary L2 cutoffs.

---

## 4. Engineering Specification: DO vs. DO NOT Rules

### 4.1. DO (Mandatory Design Practices)

- **DO decouple marginal boundary work from average partition throughput (`S1`)**: Track `(prev_elements, prev_iter_time)` per partition; freeze or damp further shrinking when observed elasticity $E_i < 0.2$, and roll back migrations when recipient device step time exceeds pre-migration critical-path step time by $> 15\%$ during post-migration verification.
- **DO bound amortization by regime coherence (`S2`)**: Compute expected gain over $H_{\text{eff}} = \min(R, H_{\text{coh}})$ so volatile workloads require rapid payback while stationary/slow-drift workloads accumulate over $R$.
- **DO price every byte on the critical migration path (`S3`)**: Include intra-rank PCIe host-staged copies (`src.owning_rank == dst.owning_rank`) alongside inter-rank MPI bytes, and self-calibrate transfer bandwidth/latency from live `(bytes_moved, migration_seconds)` records.
- **DO replace fixed `10%` intervals with lockstep AIMD geometric scheduling (`S4`)**: Follow an early warm-up probe (`~8–10` steps) with a quick post-warmup polish (`~24–30` steps), double $W$ on no-op checks, and reset $W \leftarrow W_{\text{verify}}$ after applied migrations.
- **DO apply post-warmup under-relaxation (`S9`) and reversible sub-2% device pruning (`S10`)**: Use full step $\beta = 1.0$ only on initial warm-up from equal split, damp subsequent updates ($\beta \approx 0.65$), allow `allow_empty = true` while retaining last measured $C_i$, and reuse a persistent host staging buffer during redistribution.
- **DO respect repository governance**: Keep `include/harmony/` and `src/` untouched in Layer 2 harnesses, open a dedicated Layer 1 issue + ADR amendment before modifying core runtime files, and run `bash tests/check_invariants.sh` before every merge.

### 4.2. DO NOT (Prohibited Anti-Patterns)

- **DO NOT trigger collective rebalancing from unsynchronized rank-local step timers (`S6`)**: Never enter `maybe_balance_after_step()` on a local condition that has not been deterministically agreed upon by all ranks in `comm_`.
- **DO NOT call `clFinish` or blocking `clWaitForEvents` every iteration to inspect step trends**: Per-step host synchronization stalls asynchronous GPU command queues and degrades fast stencils (`ocean` at `6 ms/it`, `map`). Only inspect `CL_COMPLETE` events non-blockingly (`wait = false`).
- **DO NOT extrapolate apparent capacities $C_i = N_i / T_i$ forward in time (`S7`)**: Linear or polynomial temporal extrapolation of $N_i / T_i$ destabilizes localized wave/front problems and magnifies cache-cliff overshoot.
- **DO NOT assume `src.owning_rank == dst.owning_rank` migrations are free (`H3`)**: Intra-node GPU↔CPU transfers traverse PCIe + host DRAM and stall device queues; never assign `0` cost to intra-rank redistribution.
- **DO NOT multiply per-step gain by unbounded `remaining_iterations` in volatile regimes (`H2`)**: Never assume a dynamic partition remains optimal for all remaining steps when capacity ratios fluctuate across consecutive windows.
- **DO NOT claim speedup or defect repair without multi-node hardware evidence**: Single-rank tests, CPU fallbacks, offline models, or Google Colab Pre-Cluster Validation runs ([`docs/adr/0002-colab-pre-cluster-validation.md`](./adr/0002-colab-pre-cluster-validation.md)) cannot verify multi-node performance claims.

---

## 5. Cluster Verification Protocol (Required Before Marking Any Runtime Change Verified)

When a Layer 1 runtime branch implements `S1`–`S5` and `S9`–`S10`, verification requires executing [`scripts/pbs/paper_run.sh`](../scripts/pbs/paper_run.sh) (`10` Unprofiled Repetitions, `double` precision, identical PBS node allocation `compute-0-2` + `compute-3-6`) and confirming all five acceptance gates:

1. **Cardiac (`n2`, 100 steps)**: Dynamic adaptive policy eliminates the `8.3–8.7 s/it` CPU spillover spikes, reducing mean wall time from `328–331 s` to parity with or better than `static_profiled` (`≤ 195 s`).
2. **HIS (`n2`, 10,000 steps)**: Adaptive policy preserves or improves upon `dynamic_profiled` (`≤ 1171 s`, `≥ 2.97×` over 1 GPU) by polishing `11–1000` early while tracking slow drift.
3. **Ocean (`n1` and `n2`, 10,000 steps)**: Eliminates 1-node `dynamic_profiled` migration spam (`≤ 2` migrations post-warmup vs. `9`), eliminates the `SD = 18.07 s` `static_threshold` variance cliff (`SD ≤ 3.5 s`), and reduces `Opteron 6272` idle imbalance.
4. **LU & Map (`n1` and `n2`, 1,000 steps)**: Zero spurious post-convergence migrations on 1 node and fewer synchronization stalls than fixed `interval = 100`, matching or improving `102.7 s` (`lu`) and `78.7 s` (`map`).
5. **Automated Guardrails**: `bash tests/check_invariants.sh` (updated with the new authorized Layer 1 baseline commit and ADR amendment), `python3 scripts/check_markdown_links.py`, and `python3 scripts/documentation_freshness.py --target` all exit `0`.

---

## Amendment (2026-12-21 / Issue #44 & #45)

- Following Issue #45 (granularity alignment, trailing-remainder handling, and sub-halo safety in the adaptive marginal elasticity guard, boundary cooldown, and last-partition halo pruning), the runtime core baseline is re-sealed at `5136fa852dc3d71dac7b0367cb338e63d07eb174` (superseding `ed80f6475e9309216ce236fb4b7efead0fc1b7d8` and `28046720a6f2e1608dd0777a39a34dfbd59b0b08`). Layer 2 harnesses (`job_harmony_super.pbs`, `benchmarks/`, `colab/`) MUST NOT modify `include/harmony/` or `src/` relative to this baseline.

## Amendment (2026-12-23)

- Following the squash merge of PR #52, the frozen runtime core baseline is re-sealed at reachable master commit `3e3a77f5955015d32d7ac2c351902d9ae9b11be9`. The frozen runtime core is unchanged from the prior baseline.
