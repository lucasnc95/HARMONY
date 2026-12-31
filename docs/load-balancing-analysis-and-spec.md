# Load-Balancing Benchmark Analysis, Failure Hypotheses, and Adaptive Model Specification

**Keywords**: `heterogeneous-load-balancing`, `opencl-mpi`, `marginal-elasticity`, `coherence-horizon`, `aimd-scheduling`, `closed-loop-control`, `pcie-migration-cost`, `spmd-determinism`

This specification documents empirical findings from the five multi-device paper benchmarks (`his`, `ocean`, `lu`, `map`, `cardiac`), catalogs structural failure hypotheses in the current HARMONY load-balancing model, records accepted and rejected improvement strategies with their mathematical and computational foundations, and defines strict **DO** and **DO NOT** engineering rules for future Layer 1 runtime evolution.

> **Governance Boundary**: Per [`CODING_STANDARDS.md`](../CODING_STANDARDS.md) and [`docs/adr/0001-non-invasive-pbs-super-job.md`](./adr/0001-non-invasive-pbs-super-job.md), `include/harmony/` and `src/` remain frozen against the per-file content manifest at `tests/core_freeze_manifest.json` during Layer 2 evaluation. Implementing any runtime change specified here requires an explicit Layer 1 issue and ADR amendment; see [`docs/adr/0003-adaptive-load-balancing-design-constraints.md`](./adr/0003-adaptive-load-balancing-design-constraints.md) and [`docs/adr/0005-parameter-free-topology-aware-adaptive-balancing.md`](./adr/0005-parameter-free-topology-aware-adaptive-balancing.md) (Section 6 below supersedes the fixed-constant heuristics of Sections 3–4 and landed under authorized Layer 1 Issues `#65`–`#76` / PR #71).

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
- **Unverified**: Historical 2-node (`n2`) and 1-node (`n1`) projected runtime reductions of ADR-0005 on `compute-0-2` and `compute-3-6`, as well as `gpu1` and single-precision (`float`) cluster runs. For observed 3-node (`n3`) double-precision physical cluster results (350 **Unprofiled Repetitions** across `cluster_paper` and post-`#81` `cluster_paper_fix81`), see Section 6.4 and [n3-cluster-evaluation-report.md](n3-cluster-evaluation-report.md).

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

## 6. Post-Cluster Review & ADR-0005 Parameter-Free, Topology-Aware Specification

Following initial Layer 1 delivery of `S1`–`S5` and `S9`–`S10` ([`docs/adr/0003-adaptive-load-balancing-design-constraints.md`](./adr/0003-adaptive-load-balancing-design-constraints.md)), multi-node cluster comparison against `dynamic_profiled` revealed an asymmetric outcome that motivates the simplified, parameter-free architecture formalized in [`docs/adr/0005-parameter-free-topology-aware-adaptive-balancing.md`](./adr/0005-parameter-free-topology-aware-adaptive-balancing.md).

### 6.1. Post-Cluster Evidence & Root-Cause Audit

- **Observed (Codebase & Qualitative Cluster Outcome)**:
  1. **Wavefront stabilization vs. stationary/smooth-drift degradation**: On the cluster, `BalanceMode::adaptive` resolved the severe `cardiac` dynamic regression (`H1`), but overall performance tied `dynamic_profiled` and degraded on workloads with stationary or smooth-drift balancing characteristics (notably `his`).
  2. **Shared `S3` baseline upgrade and harness asymmetry**: Intra-rank PCIe byte accounting (`max_bytes_received_by_a_rank`), online EWMA transfer calibration (`update_migration_cost_model`), and the persistent `64 MiB` host staging buffer (`migration_staging_buffer_`) were wired globally into `apply_partitions()` and `get_migration_overhead()`, upgrading `dynamic_profiled` alongside `adaptive`. Meanwhile, **Pre-Cluster Validation** ([`benchmarks/run_super_matrix.sh`](../benchmarks/run_super_matrix.sh)) omitted `--balance-warmup` (`warmup = 0`, where `adaptive` defaulted to `10` while `dynamic_profiled` waited until `interval`) over sub-`100 ms` runs, whereas cluster [`scripts/pbs/paper_run.sh`](../scripts/pbs/paper_run.sh) passes `WARMUP=10` to both policies over `70–1,170 s` runs.
  3. **Unnormalized elasticity freeze under global stiffening (`his`)**: `apply_marginal_elasticity_guard()` computes $E_i$ from raw partition step durations $T_i$ rather than normalized step shares $\tau_i = T_i / \sum_k T_k$. When `his` stiffens globally (`244 → 281 ms/it`), any previously shrunk partition ($\Delta N_i < 0$) that observes $\Delta T_i > 0$ yields $E_i < 0 < 0.20$, falsely freezing further drift tracking. In addition, its ~195-LOC post-discretization integer donor redistribution fails silently (`return false`) across remainder and sub-halo corner cases.
  4. **Control-loop self-sabotage (`0.65`, `0.03`, `20`, `8`, `1024`, `64`)**: Initializing **Coherence Horizon** to `H_coh = 20` (`500×` below `R = 9,990`), collapsing `H_coh <- W` whenever post-migration cache residency shifts shares by `>= 0.03`, braking every post-warmup move by `beta = 0.65`, and resetting `W = 8` after every applied migration suppresses early polish and forces 7 consecutive GPU-draining `clWaitForEvents` checks (`8 → 16 → 32 → 64 → 128 → 256 → 512 → 1024`) per migration.
  5. **Overlap-blind pruning and `window[0]` timing (`H6` / `S10`)**: `compute_balance_window_elapsed_local()` still reads `DeviceActivity::window[0]` (pure kernel time) instead of `window[1]` (`kernel + halo`). Conversely, `propose_adaptive_division()` prices boundary overhead via synchronous `get_migration_overhead(2 * halo_bytes)` even when `HaloSync::overlap` hides halo transfers beneath `~118 ms` interior GPU kernels in `his` (falsely pruning `Xeon E5620`), while `kAdaptivePruneShareFloor = 0.02` blocks testing `Opteron 6272` (`4%–7%` share) in halo-bound `ocean`.
  6. **Single-tier migration slope & dead `S5` watchdog**: `max_bytes_received_by_a_rank()` sums intra-node PCIe bytes and inter-node MPI bytes `1:1` into a single `migration_slope_` (conflating `~8 GB/s` PCIe with slower inter-node MPI links), while `Runtime::set_topo_metrics()` is never called by any benchmark or example. `AutoBalancePolicy::enable_skew_watchdog` is `false` everywhere and compares raw local kernel times.
  7. **Per-iteration MPI barrier defect in `Runtime::execute()`**: `prune_micro_partitions_for_halos()` executes two synchronous `MPI_Allreduce` calls on *every iteration* whenever `max_halo_width > 0` (`20,000` global MPI collectives in a 10,000-step `his` or `ocean` run), even when `partitions_` has not changed, and each adaptive balance check runs up to 8 MPI collectives plus two `clWaitForEvents` drains on no-ops.
- **Inferred**: Eliminating the arbitrary constants, normalizing elasticity against global stiffening, pricing **Exposed Halo Overhead** on `window[1]`, separating intra-rank PCIe from inter-rank MPI migration slopes, and removing per-step/per-check collective and queue-drain stalls directly removes the stationary/smooth-drift penalties while preserving `cardiac` wavefront protection.
- **Observed (Physical `n3` Cluster, Post-`#81`)**: Completed 350 double-precision **Unprofiled Repetitions** on `n3` (`compute-0-2`, `compute-0-7`, `compute-3-6`; 6 devices, `n = 10` per configuration; commit `cdc3063`); see Section 6.4 and [n3-cluster-evaluation-report.md](n3-cluster-evaluation-report.md).
- **Unverified**: Post-ADR-0005 physical cluster runs on `n1`, `n2`, `gpu1`, and single-precision (`float`) configurations remain unverified until executed on the target PBS allocation.

---

### 6.2. ADR-0005 Parameter-Free, Topology-Aware Control Laws (Superseding Fixed Heuristics in `S1`–`S5`, `S9`–`S10`)

All eleven hardcoded tuning constants (`beta = 0.65`, `E_floor = 0.20`, `min_dn = 0.05`, `tol = 0.03`, `H_coh_init = 20`, `W_verify = 8`, `W_max = 1024`, `cooldown = 64`, `rollback_deg = 0.15`, `prune_floor = 0.02`, `default_warmup = 10`) and `S5` (`enable_skew_watchdog`) are retired in favor of self-derived physical quantities:

1. **Unified Share-Space Local Sensitivity (**Secant Damping** + Normalized **Marginal Elasticity**, `~15 LOC`)**:
   Evaluate local sensitivity directly on continuous device shares *before* `partitions_from_loads()`, using normalized step cost $\tau_i = T_i / \sum_k T_k$ and apparent capacity share $\hat{s}_i = C_i / \sum_k C_k$, comparing prior applied share change $\Delta s_i = s_i^{\text{cur}} - s_i^{\text{prev}}$ with apparent capacity response $\Delta \hat{s}_i = \hat{s}_i^{\text{now}} - \hat{s}_i^{\text{prev}}$:
   - **Exogenous drift or stationary response ($\Delta s_i = 0$ or $\Delta \hat{s}_i = 0$)**: gain `1.0` (tracks `his` drift in one full step).
   - **Opposing capacity bounce ($\Delta s_i \cdot \Delta \hat{s}_i < 0$, cache/working-set cliff `ocean`)**: 1D fixed-point **Secant Damping**:
     $$\beta_i = \frac{|\Delta s_i|}{|\Delta s_i| + |\Delta \hat{s}_i|} \in (0, 1]$$
     Unlike global Total-Variation damping ($\beta = 1 - D$, an $L_1$ average that yields $\beta = 0.96$ when a `4%`-share CPU doubles to `8%` and stalls the $L_\infty$ cluster barrier $\max_i T_i$, while needlessly braking exogenous GPU drift when $\Delta s_i = 0$), per-device **Secant Damping** is `log`-free, `0/0`-safe for arbitrarily small $|\Delta s_i|$, and damps `4% ↔ 8%` cache ping-pong directly to `6%` ($\beta_1 = 0.50$).
   - **Same-direction shrink collapse ($\Delta s_i < 0$ and $\hat{s}_i^{\text{now}} < s_i^{\text{cur}}$, `cardiac` wavefront)**: clamp proposed shrink in continuous `shares` by $\lambda_i = \operatorname{clamp}(\tilde{E}_i, 0, 1)$ where $\tilde{E}_i = \frac{\Delta \tau_i / \tau_i^{\text{prev}}}{\Delta s_i / s_i^{\text{prev}}}$, delegating all granularity, conservation, and remainder rounding to `partitions_from_loads()`.

2. **Continuous Harmonic **Coherence Horizon** & Ceiling-Free AIMD Scheduling**:
   - **Harmonic Horizon**: Let $D = \frac{1}{2}\sum_i |\hat{s}_i^{(k)} - \hat{s}_i^{(k-1)}|$ over $\Delta k$ elapsed iterations ($D / \Delta k = 0$ on initial exit from artificial `1/P` equal split, and $1/R = 0$ when `total_iterations <= 0`):
     $$H_{\text{eff}} = \frac{1}{\frac{1}{R} + \frac{D}{\Delta k}}$$
     Yields $H_{\text{eff}} \approx R$ immediately on stationary and smooth-drift runs (`lu`, `map`, `ocean`, `his`) while contracting smoothly to $\sim \Delta k / D$ under high-velocity wave shifts (`cardiac`).
   - **Structural Auto-Warmup**: Honor explicit `policy.warmup > 0`; when `policy.warmup == 0`, discard cold-start iteration `1` and execute the initial probe after one complete double-buffer structural cycle (`2` warmed steps, iteration `3`).
   - **Ceiling-Free AIMD & Payback Window**: Remove `W_max = 1024` (`W <<= 1` up to `R`). Set post-migration next window from migration payback $W_{\text{payback}} = \lceil T_{\text{mig}} / \max(\epsilon, \Delta T_{\text{gain}}) \rceil$ clamped to $[W_0, W]$ (falling back to short verification only when non-linear/wavefront risk is detected), and set rollback directional cooldown to `2 * W` (removing the fixed `64` floor).

3. **Reference-Normalized Circuit-Breaker Rollback**:
   Scale pre-migration bottleneck duration by non-recipient evolution $\gamma = \sum_{k \notin \text{rec}} T_k^{\text{now}} / \sum_{k \notin \text{rec}} T_k^{\text{before}}$ and roll back whenever $T_{\max}^{\text{now}} > \gamma T_{\max}^{\text{before}} + T_{\text{mig}} / W$.

4. **`window[1]` Timing & Overlap-Aware **Device Pruning** (No `2%` Ceiling)**:
   Use `DeviceActivity::window[1]` (`kernel + halo` OpenCL union) as the **Balance Window** time metric in `adaptive` mode. Evaluate pruning purely by cost-benefit across any slow device share (including `4%–7%` CPUs), pricing boundary tax via **Exposed Halo Overhead** ($\max(0, \text{window}[1] - \text{window}[0]) / W_{\text{iters}}$ on neighbouring devices when `HaloSync::overlap` is active, using transfer cost only when unoverlapped or unmeasured) and distinguishing intra-rank PCIe boundaries from inter-rank MPI boundaries.

5. **Native Two-Tier `(PCIe, MPI)` **Critical Migration Path** Calibration**:
   Decompose critical-path volume into $(V_{\text{intra}}, V_{\text{inter}})$ using native `owning_rank` topology:
   $$T_{\text{mig}} = m_{\text{intra}} V_{\text{intra}} + m_{\text{inter}} V_{\text{inter}} + N_{\text{fields}} b_{\text{sync}}$$
   Self-calibrate `(m_intra, m_inter)` via EWMA from live intra-rank vs. inter-rank migrations (using `TopoMetrics` PCIe/MPI bandwidths as initial priors when `set_topo_metrics()` is supplied, while preserving `use_contention_adjustment`).

6. **Strict Bitwise Determinism & `HWTopoLB` Seed Mixing**:
   `BalanceMode::adaptive` is strictly deterministic by default (`BalanceAlgorithm::erad`). When `BalanceAlgorithm::hwtopolb` (`perturbation_factor > 0`) is explicitly requested for experimental comparison, per-attempt seeds are derived deterministically on all ranks via a bitwise SplitMix32 mixer over `(policy.seed, iteration_counter_)`—eliminating `std::random_device` non-determinism and `MPI_Bcast(hwtopolb seed)`—and applied *after* updating Secant and Coherence state.

---

### 6.3. Runtime-Only Low-Cost / Bitwise Fast Paths & Rejected Overengineering (`0` Benchmark Edits)

All execution optimizations remain 100% encapsulated inside Layer 1 (`include/harmony/`, `src/`), requiring zero modifications to `examples/`, `benchmarks/`, or `scripts/pbs/`:

- **Partition-Generation Halo Guard (`20,000 -> 2–4` `MPI_Allreduce`s)**: Cache `verified_halo_width_` per partition generation in `Runtime::Impl` (invalidated only in `set_partition()` and `apply_partitions()`) so `Runtime::execute()` skips `prune_micro_partitions_for_halos()` in `O(1)` with zero MPI collectives on unchanged layouts.
- **Collective & Queue-Drain Consolidation (`8 -> 1` MPI Collective, `2 -> 1` Drain)**: Compute the deterministic proposal identically on every rank from the reduced `times` vector (eliminating 3 `MPI_Bcast` and 2 decision `MPI_Allreduce` calls; fold any debug input/decision consistency check into a single bitwise mask reduction) and skip the redundant `clWaitForEvents` inside `reset_balance_window_events()` after a no-op check where queues were just drained.
- **Bitwise Power-of-Two Alignment, `uint64_t` State Bitmasks & Zero Heap Churn**: Use `x & ~(unit - 1)` and `x & (unit - 1)` whenever `(unit & (unit - 1)) == 0` (true for all five cluster benchmarks: `2^8`, `2^13`, `2^14`, with `/` and `%` fallback otherwise), encode pruned devices and directional boundary cooldowns in `uint64_t` bitmasks (`pruned_mask_`, `cooldown_pos_mask_`, `cooldown_neg_mask_`), and reuse preallocated scratch vectors in `Runtime::Impl`.
- **Explicitly Rejected Overengineering**:
  - *Non-blocking `CL_COMPLETE` partial-window pre-screening on AIMD checks*: Rejected; once `W = 8` cascades and `W_max = 1024` are removed, stationary runs execute `< 10` checks over `10,000` iterations, making partial async queue sampling unnecessary and prone to GPU-vs-CPU queue-depth skew.
  - *Two-phase `BalanceMode::hierarchical` embedding*: Rejected; two-tier `(V_intra, V_inter)` pricing provides physical inter-node hysteresis without 10+ hierarchical collectives or a hardcoded `5%` threshold.

### 6.4. Observed Physical `n3` Cluster Validation (Post-`#81`, 350 Runs)

A 350-run double-precision **Unprofiled Repetition** campaign (`n = 10` per configuration, `warmup = 10`, `interval = 10%`, `threshold = 0.01`, `HaloSync::overlap`) executed on `n3` (`compute-0-2`: `RTX A2000 12GB` + `Opteron 6272`; `compute-0-7`: `RTX A2000 12GB` + `Opteron 6272`; `compute-3-6`: `RTX 2000 Ada 16GB` + `Xeon E5620`; 6 OpenCL devices total), combining the 6-policy baseline suite (`results/cluster_paper`, 300 runs) and the post-`#81` `adaptive` suite at commit `cdc3063` (`results/cluster_paper_fix81`, 50 runs). Full methodology, per-policy distributions, phase breakdowns, and telemetry are documented in [n3-cluster-evaluation-report.md](n3-cluster-evaluation-report.md).

| Benchmark (`iterations`) | `off` (s) | Best non-adaptive (s) | Pre-fix `adaptive` (s) | Post-`#81` `adaptive` (s) | Speedup vs `off` | Δ vs Best non-adaptive (Welch `p`) | Key Observed Behavior |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **HIS** (`10,000`) | `1757.70 ± 3.42` | `817.65 ± 2.20` (`dynamic_profiled`) | `787.39 ± 1.16` | **`788.68 ± 1.42`** | `2.23×` | `-3.54%` (`p = 6.530e-14`) | 1st place; smooth drift tracked without pre-profiling. |
| **Ocean** (`10,000`) | `605.19 ± 2.64` | `49.89 ± 0.75` (`dynamic_profiled`) | `51.61 ± 1.20` | `50.20 ± 0.94` | `12.05×` | `+0.62%` (`p = 0.566`) | Statistical tie with `dynamic_profiled`; `-2.73%` vs pre-fix `adaptive` (`p = 0.051`). |
| **LU** (`1,000`) | `217.22 ± 0.96` | `66.68 ± 0.12` (`static_profiled`) | `66.96 ± 0.29` | `66.79 ± 0.22` | `3.25×` | `+0.16%` (`p = 0.344`) | Statistical tie with `static_profiled` and `dynamic_profiled` (`66.84 ± 0.22 s`, `p = 0.711`). |
| **Map** (`1,000`) | `128.22 ± 0.10` | `49.92 ± 0.36` (`static_threshold`) | `49.77 ± 0.24` | **`49.72 ± 0.19`** | `2.58×` | `-0.40%` (`p = 0.279`) | 1st place overall; `-1.03%` vs `dynamic_profiled` (`50.23 ± 0.27 s`, `p = 2.672e-03`). |
| **Cardiac** (`100`) | `195.55 ± 0.10` | `189.35 ± 0.06` (`static_threshold`) | `230.19 ± 1.42` | **`195.72 ± 0.47`** | `1.00×` | `+3.36%` (`p = 1.363e-10`) | `-14.98%` vs pre-fix `adaptive` (`p = 1.741e-14`), `-30.77%` vs `dynamic_profiled` (`282.73 ± 1.90 s`, `p = 1.685e-16`); `10/10` runs execute `it=10 (apply) → 20 (hold) → 40 (apply) → 42 (rollback) → 82 (cooldown block)`. |

- **Evidence status**: `n3` double-precision physical cluster results are **Observed**. Post-ADR-0005 physical cluster runs on `n1`, `n2`, `gpu1`, and single-precision (`float`) remain **Unverified**.

---

## Amendment (2026-12-21 / Issue #44 & #45)

- Following Issue #45 (granularity alignment, trailing-remainder handling, and sub-halo safety in the adaptive marginal elasticity guard, boundary cooldown, and last-partition halo pruning), the runtime core baseline is re-sealed at `5136fa852dc3d71dac7b0367cb338e63d07eb174` (superseding `ed80f6475e9309216ce236fb4b7efead0fc1b7d8` and `28046720a6f2e1608dd0777a39a34dfbd59b0b08`). Layer 2 harnesses (`job_harmony_super.pbs`, `benchmarks/`, `colab/`) MUST NOT modify `include/harmony/` or `src/` relative to this baseline.

## Amendment (2026-12-23)

- Following repeated squash-merge failures, the history-dependent commit baseline was replaced with `tests/core_freeze_manifest.json`, which pins frozen runtime file contents independently of Git ancestry.

## Amendment (2026-12-27 / ADR-0005 Specification)

- Added Section 6 recording post-cluster diagnosis and the parameter-free, topology-aware adaptive specification ([`docs/adr/0005-parameter-free-topology-aware-adaptive-balancing.md`](./adr/0005-parameter-free-topology-aware-adaptive-balancing.md)), alongside canonical adaptive balancing domain vocabulary in [`GLOSSARY.md`](../GLOSSARY.md). Per user direction, `include/harmony/` and `src/` remain untouched at the current `tests/core_freeze_manifest.json` baseline pending implementation of the dedicated Layer 1 specification issue.

## Amendment (2026-12-28 / Issue #65 Post-Colab T4 Calibration Fixes #72–#75)

- Following authorized post-Colab T4 calibration fixes on branch `feat/adaptive-parameter-free-spec`:
  - `#72` (`5897432`): tier-appropriate multi-rank `--profiling-file` priors and deadlock-free mixed `(PCIe + MPI)` EWMA calibration.
  - `#73` (`2dfdfd7`): capacity-weighted reference-stiffness **Marginal Elasticity** across active `j != i`, overshoot-only 1D **Secant Damping** (`ds * dsh < 0 && ds * proposed_move < 0`), and non-sticky sensitivity hold release after one verification window (pinned wavefronts excepted).
  - `#74` (`6c82a81`): **Device Pruning** evaluated against undamped equilibrium shares and net topological **Exposed Halo Overhead** delta (no crediting surviving `left <-> right` border halos on interior partition pruning).
  - `#75` (`cfc6088`): retired post-warmup `2 * W_0` delay in favor of unified payback scheduling, online parameter-free timing-jitter gate (`min_res` EWMA over active linear residuals), and noise-tolerant super-linear circuit-breaker rollback.
  - `#73` follow-up (T4 v2 calibration): clamped **Marginal Elasticity** reference stiffness to `alpha = max(1.0, raw_alpha)` (mirroring rollback `gamma >= 1.0`, so peer GPU clock boost / speedup `< 1.0` never freezes a linearly scaling CPU) and released stale non-pinned sensitivity holds immediately on the next check (`hold_streak >= 1 && !pinned_wavefront`) so transient freezes never double-freeze against a stale baseline.
  - `#76` (`c636f1b`): attributed live `pack_counters()` `update_balance_window_events(true)` drains (`!timing_snapshot_`) to `Phase::device_wait` (pausing outer `Phase::statistics` in `src/impl/timing.cpp`), and aligned automatic execution-report sampling (`statistics_interval == 0`, `sample_iterations == 0`) in `BalanceMode::adaptive` to lockstep balancing decisions plus the closing `"end"` interval (`src/impl/execution.cpp`, `include/harmony/runtime.hpp`, `README.md`).
- PR #71 review fixes (2026-12-28): enforced inclusive `2 * W` rollback directional cooldown (`current_iteration > cooldown_until[b]`), switched rollback `gamma` to `#73`-consistent capacity-weighted `sum(n_before/t_before)/sum(n_now/t_now)` (`>= 1.0`), preserved sibling **Secant Damping** on non-pinned elasticity hold release (`allow_elasticity_clamp=false` re-evaluation), credited an interior partition's own `exposed_halo_per_iter(idx)` under `HaloSync::overlap` (without crediting surviving `left <-> right` neighbor halos), replaced magic `0.5`/`0.9` `pinned_wavefront` thresholds with parameter-free zero-elasticity invariance (`lambda == 0.0 && t_tilde_now <= t_prev + 64 * eps * t_prev`), restored pre-PR #71 `synchronize_hwtopolb_seed()` for legacy modes (moving SplitMix32 to `adaptive_hwtopolb_seed()`), kept `critical_migration_volume()` in `maybe_rebalance_profiled()` per `#67`/`#72`, eliminated remaining steady-state vector copies, consolidated flat fields into `Runtime::Impl::AdaptiveState`, renamed `normalized_tau` / `adaptive_tau_` / `adaptive_prev_tau_shares_` to `per_iter_times` / `prev_per_iter_times`, and deduplicated shared helpers.
- `tests/core_freeze_manifest.json` (26 files) is re-sealed for these authorized Layer 1 updates.
- Historical note (2026-12-28): Colab T4 v2 re-validation was pending at the time; subsequent physical `n3` cluster double-precision **Unprofiled Repetitions** (post-`#81`, `cdc3063`) are now **Observed** (see Section 6.4 and [n3-cluster-evaluation-report.md](n3-cluster-evaluation-report.md)). Post-ADR-0005 `n1`, `n2`, `gpu1`, and single-precision (`float`) cluster runs remain **Unverified**.

## Amendment (2026-12-31 / Issue #77 Post-n3 Cluster Calibration Fixes #78–#81 & n3 Validation)

- Following authorized Layer 1 fixes (`#78`, `#79`, `#80`, `#81`) on branch `feat/adaptive-parameter-free-spec` (`cdc3063`), `tests/core_freeze_manifest.json` (26 files) is re-sealed.
- **Observed**: Post-`#81` physical `n3` double-precision **Unprofiled Repetitions** (`n = 10` per benchmark, 350 total runs across `results/cluster_paper` and `results/cluster_paper_fix81`) are documented in Section 6.4 and [n3-cluster-evaluation-report.md](n3-cluster-evaluation-report.md): `his` `788.68 ± 1.42 s` (`-3.54%` vs `dynamic_profiled`, `p = 6.530e-14`), `ocean` `50.20 ± 0.94 s` (`12.05×` vs `off`, tie with `dynamic_profiled`, `p = 0.566`), `lu` `66.79 ± 0.22 s` (tie with `static_profiled`, `p = 0.344`), `map` `49.72 ± 0.19 s` (1st place), and `cardiac` `195.72 ± 0.47 s` (`-14.98%` vs pre-fix `adaptive`, `-30.77%` vs `dynamic_profiled`, `10/10` runs executing `it=40 → it=42 → it=82`).
- **Unverified**: Post-ADR-0005 `n1`, `n2`, `gpu1`, and single-precision (`float`) cluster runs remain unverified.
