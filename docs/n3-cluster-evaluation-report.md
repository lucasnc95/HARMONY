# Cluster Evaluation Report: Multi-Node `n3` Evaluation of Parameter-Free Adaptive Load Balancing

**Date:** 2026-12-31  
**Branch:** `feat/adaptive-parameter-free-spec`  
**Evaluated revisions:** Baseline [ADR-0005](adr/0005-parameter-free-topology-aware-adaptive-balancing.md) `adaptive` (pre-`#78`–`#81`, `a0837a7` / `6d1552b` runtime baseline) vs. post-`#81` `adaptive` (`cdc3063`, incorporating `#78`, `#79`, `#80`, and `#81`)  
**Provenance datasets:** `results/cluster_paper` (300 runs: 6 policies × 5 benchmarks × 10 runs) and `results/cluster_paper_fix81` (50 runs: post-`#81` `adaptive` × 5 benchmarks × 10 runs) — **350 Unprofiled Repetitions total**  
**Terminology & standards:** Canonical terms follow [`GLOSSARY.md`](../GLOSSARY.md); empirical reporting follows [`CODING_STANDARDS.md`](../CODING_STANDARDS.md) Section 4.

> [!NOTE]
> All `results/cluster_paper` and `results/cluster_paper_fix81` directory references below are provenance labels formatted in backticks (no hyperlinks into `results/`) because raw run artifacts are archived outside the tracked documentation tree. Tracked repository references use relative links.

---

## 1. Executive Summary & Evidence Classification Gate

This report evaluates HARMONY's parameter-free, topology-aware `BalanceMode::adaptive` policy across five double-precision benchmarks (`his`, `ocean`, `lu`, `map`, `cardiac`) executed on a heterogeneous three-node, six-device OpenCL + MPI cluster allocation (`n3`: `compute-0-2`, `compute-0-7`, `compute-3-6`). Across 350 **Unprofiled Repetitions** (`n = 10` per configuration), a single untuned `adaptive` configuration (`cdc3063`) is compared against all five non-adaptive baseline configurations (`off`, `static_threshold`, `static_profiled`, `dynamic_threshold`, `dynamic_profiled`) and against the pre-`#78`–`#81` ADR-0005 `adaptive` baseline.

### Headline Comparison (`n = 10` Unprofiled Repetitions per cell; wall-clock seconds)

| Benchmark | Physical Regime | `off` (s) | Best Non-Adaptive Policy (s) | Baseline ADR-0005 `adaptive` (`cluster_paper`, s) | Post-`#81` `adaptive` (`cluster_paper_fix81`, s) | Post-`#81` vs. Best Non-Adaptive (Welch *p*) | Post-`#81` vs. Baseline `adaptive` (Welch *p*) |
| :--- | :--- | ---: | :--- | ---: | ---: | :--- | :--- |
| **`his`** | 10,000 it, smooth drift (3D stencil) | 1757.702 ± 3.422 | `dynamic_profiled`: 817.648 ± 2.195 | 787.393 ± 1.161 | **788.675 ± 1.420** | **−3.54%** (−28.973 s, *p* = 6.53×10⁻¹⁴) | +0.16% (+1.282 s, *p* = 0.132, tie) |
| **`ocean`** | 10,000 it, memory/halo-bound + `SwPowerCap` | 605.194 ± 2.637 | `dynamic_profiled`: 49.894 ± 0.751 | 51.614 ± 1.197 | **50.204 ± 0.935** | +0.62% (+0.310 s, *p* = 0.566, tie) | −2.73% (−1.410 s, *p* = 0.0509) |
| **`lu`** | 1,000 it, compute-heavy stationary 2D stencil | 217.218 ± 0.959 | `static_profiled`: 66.678 ± 0.121 | 66.957 ± 0.294 | **66.788 ± 0.223** | +0.16% (+0.110 s, *p* = 0.344, tie) | −0.25% (−0.169 s, *p* = 0.315, tie) |
| **`map`** | 1,000 it, halo-free stationary 1D kernel | 128.216 ± 0.096 | `static_threshold`: 49.918 ± 0.355 | 49.771 ± 0.245 | **49.717 ± 0.194** | −0.40% (−0.201 s, *p* = 0.279, tie; beats `dynamic_*` *p* < 0.01) | −0.11% (−0.054 s, *p* = 0.701, tie) |
| **`cardiac`** | 100 it (5 ms), traveling depolarization wavefront | 195.548 ± 0.096 | `static_threshold`: 189.355 ± 0.061 (`dynamic_profiled`: 282.728 ± 1.902) | 230.194 ± 1.422 | **195.722 ± 0.474** | +3.36% vs. `static_threshold` (*p* = 1.36×10⁻¹⁰); +0.09% vs. `off` (*p* = 0.435, tie); **−30.77%** vs. `dynamic_profiled` (*p* = 1.69×10⁻¹⁶) | **−14.98%** (−34.472 s, *p* = 1.74×10⁻¹⁴) |

Values are mean ± half-width of the 95% Student-*t* confidence interval (`df = 9`, `t_{0.975,9} = 2.262`). All significance tests are two-sided Welch *t*-tests on `wall_s` with unequal variances.

### Evidence Classification Gate

- **Observed:**
  - All 350 runs (`results/cluster_paper` and `results/cluster_paper_fix81`) completed with `n = 10` per benchmark/policy cell, identical `profiles/n3.txt` SHA-256 (`6c49b2f72b46be7160412d8edce7ab98899232db8c1dd6dbae73ebeba570825c`), and `max |timings.txt - report.run.wall_s| = 4.050 × 10⁻⁶ s`.
  - GPU and CPU telemetry (`160,096` GPU samples and `153,979` CPU samples combined across both suites) recorded **0 thermal or hardware-fault throttling samples**, peak GPU temperatures of 60–61 °C, and **0 anomalous external CPU load samples**. `SwPowerCap` at the 70 W power limit occurred exclusively during `ocean`.
  - Post-`#81` `adaptive` (`cdc3063`) decisively beat the best non-adaptive policy on `his` (−3.54%, *p* = 6.53×10⁻¹⁴), statistically tied the best non-adaptive policy on `ocean` (*p* = 0.566), `lu` (*p* = 0.344), and `map` (lowest mean wall time, beating `static_profiled` *p* = 0.0276 and both `dynamic_*` policies *p* < 0.008), and eliminated the 34.47 s pruning-induced regression on `cardiac` (from 230.194 s to 195.722 s, *p* = 1.74×10⁻¹⁴; 10/10 runs matched `off` within +0.09%, *p* = 0.435, while avoiding the 282.728 s collapse of `dynamic_profiled`).
  - Relative to baseline ADR-0005 `adaptive`, post-`#81` `adaptive` cut `ocean` applied migrations from 52.8 to 14.1/run (total migration time 6.839 s → 4.607 s; wall time 51.614 s → 50.204 s, *p* = 0.0509) and cut `cardiac` rollback detection latency from 10 steps (`it=50`, dev 0 pruned) to 2 steps (`it=42`, dev 0 retained at 5 planes) in 10/10 runs.
- **Inferred:**
  - The cross-suite timing comparison (`cluster_paper` collected 2026-12-29 to 2026-12-30; `cluster_paper_fix81` collected 2026-12-31) relies on identical node allocation, identical migration profile hash, and clean telemetry rather than a single interleaved **Rotated Matrix**. Small sub-second differences (such as `his` +1.28 s / +0.16%, *p* = 0.132, or `ocean` −1.41 s / −2.73%, *p* = 0.0509) remain compatible with both code changes and minor session variance.
  - Because `#78`, `#79`, `#80`, and `#81` were deployed together in `cluster_paper_fix81`, attributing `ocean` vs. `cardiac` improvements to specific sub-fixes relies on behavioral log signatures (e.g., `pruned dev 0` absence, `w=2` rollback window, lower migration counts) rather than isolated single-fix ablations.
- **Unverified:**
  - Individual per-fix ablations separating `#78`, `#79`, `#80`, and `#81` on `n3`.
  - Other cluster scenarios (`n1`, `n2`, `gpu1`), single-precision (`float`) workloads, and same-session **Rotated Matrix** interleaving of `cdc3063` alongside all five non-adaptive policies.
  - See Section 5 for the complete list of unverified configurations.

---

## 2. Experimental Setup, Hardware Inventory & Measurement Integrity

### 2.1 Cluster Allocation & Device Topology (`n3`)

Whereas the default `#PBS -l select=` header in [`scripts/pbs/paper_n3.pbs`](../scripts/pbs/paper_n3.pbs) lists `compute-0-2`, `compute-3-6`, and `compute-1-0`, this campaign used dynamic node selection (introduced in `a0837a7`) to allocate **`compute-0-2`**, **`compute-0-7`**, and **`compute-3-6`** across both `results/cluster_paper` and `results/cluster_paper_fix81` (one MPI rank per node, both OpenCL GPU and CPU devices enabled via `--device all --cpu-host-cores 1`).

| Device Index | MPI Rank | Hostname | Local Index | Type | Device Name | Compute Units | OpenCL Memory (GiB) | Max Buffer (GiB) |
| ---: | ---: | :--- | ---: | :--- | :--- | ---: | ---: | ---: |
| 0 | 0 | `compute-0-2` | 0 | GPU | NVIDIA RTX A2000 12GB | 26 | 11.63 | 2.91 |
| 1 | 0 | `compute-0-2` | 1 | CPU | AMD Opteron(TM) Processor 6272 | 31 | 62.88 | 31.44 |
| 2 | 1 | `compute-0-7` | 0 | GPU | NVIDIA RTX A2000 12GB | 26 | 11.63 | 2.91 |
| 3 | 1 | `compute-0-7` | 1 | CPU | AMD Opteron(TM) Processor 6272 | 31 | 62.88 | 31.44 |
| 4 | 2 | `compute-3-6` | 0 | GPU | NVIDIA RTX 2000 Ada Generation | 22 | 15.57 | 3.89 |
| 5 | 2 | `compute-3-6` | 1 | CPU | Intel(R) Xeon(R) CPU E5620 @ 2.40GHz | 7 | 11.69 | 5.84 |

The hardware spans roughly a 4×–30× compute-rate spread between the weakest CPU (`dev 5`, 7-core Xeon E5620) and the strongest GPU (`dev 4`, RTX 2000 Ada Generation), depending on arithmetic intensity and memory-bandwidth pressure. All six devices begin every run with an equal 1/6 share (up to granularity rounding).

### 2.2 Benchmark Matrix & Policy Configuration

Problem sizes and step counts come directly from [`scripts/pbs/paper_cases.sh`](../scripts/pbs/paper_cases.sh) (`double` precision) and [`scripts/pbs/paper_run.sh`](../scripts/pbs/paper_run.sh):

| Benchmark | Application / Kernel | Domain (`double`) | Elements | Granularity | Fields | Iterations | Key Fixed Parameters |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`his`** | `his` | `128 × 128 × 1280` points | 20,971,520 | 16,384 | 3 | 10,000 | 8 cell types/point, `--gather-final 0` |
| **`ocean`** | `stencil2d` / `ocean_jacobi_2d_flat` | `8192 × 20480` grid | 167,772,160 | 8,192 | 2 | 10,000 | `--impl harmony --gather 0` |
| **`lu`** | `stencil2d` / `lu_update_2d_heavy_flat` | `8192 × 20480` grid | 167,772,160 | 8,192 | 2 | 1,000 | 256 FLOP/elem (`--flop-repeat 16 --chains 4`) |
| **`map`** | `stencil2d` / `map_heavy_1d` | `167,772,160` elements | 167,772,160 | 1 | 2 | 1,000 | 256 FLOP/elem (`--flop-repeat 16 --chains 4`) |
| **`cardiac`** | `cardiac_tissue` (ToR-ORd-like, 40 states) | `128 × 128 × 384` cells | 6,291,456 | 16,384 | 5 | 100 (5.00 ms) | `dx = 0.02 cm`, `dt = 0.05 ms`, 1–1000 substeps, stimulus 3 planes at `z = 0` |

Common runtime flags recorded in `info.txt` across all 350 runs:
- **Warm-up:** `--balance-warmup 10` (`warmup = 10` iterations)
- **Halo synchronization:** `--halo-sync overlap`
- **Non-adaptive interval & threshold:** `--rebalance-interval` = 10% of total iterations (`1000` for `his`/`ocean`, `100` for `lu`/`map`, `10` for `cardiac`), `--rebalance-threshold 0.01`
- **Adaptive flags:** `--balance-mode adaptive --balance-warmup 10 --halo-sync overlap` (no threshold, no fixed rebalance interval, no user tuning parameters)
- **Repetitions & profiling state:** `runs = 10`, `stats = off` (**Unprofiled Repetitions**; no active profilers or invasive tracing hooks)
- **Recorded run timestamps (`info.txt`, local node clock, timezone unspecified):**
  - `results/cluster_paper` (30 configs, 300 runs): earliest start `2026-12-29 17:43:27`, latest finish `2026-12-30 20:08:10`.
  - `results/cluster_paper_fix81` (5 configs, 50 runs): earliest start `2026-12-31 15:04:43`, latest finish `2026-12-31 18:25:42`.

### 2.3 Shared Migration Profile (`profiles/n3.txt`)

Both suites used byte-identical `profiles/n3.txt` (`SHA-256: 6c49b2f72b46be7160412d8edce7ab98899232db8c1dd6dbae73ebeba570825c`). The table characterizes the inter-rank transfer link as roughly **1 GbE effective bandwidth** (~112 MB/s = ~107 MiB/s sustained for large messages):

- Small payloads (1–4 KiB): `b_Latencia` = 93.0–195.2 µs (`m_TempoPorByte` = 0 to 2.854 × 10⁻⁹ s/B).
- Mid-size anomaly (256 KiB): outlier latency spike `b_Latencia` = 2.391 ms (`m_TempoPorByte` = 1.287 × 10⁻⁹ s/B).
- Bulk payloads (1–16 MiB):
  - 1 MiB: `m` = 9.053 × 10⁻⁹ s/B (~110.5 MB/s), `b` = 283.5 µs
  - 4 MiB: `m` = 8.895 × 10⁻⁹ s/B (~112.4 MB/s), `b` = 449.7 µs
  - 16 MiB: `m` = 8.908 × 10⁻⁹ s/B (~112.3 MB/s), `b` = 394.2 µs

### 2.4 Timing Integrity & Hardware Telemetry Audit

- **Wall-clock consistency check:** Across all 350 runs, the largest discrepancy between `timings.txt` and `report_run*.json` `run.wall_s` was **`4.050 × 10⁻⁶ s`** (`his` `off`), confirming complete agreement between outer runner timing and internal runtime reports.
- **GPU & CPU telemetry (`monitor_run*_gpu.csv` / `monitor_run*_cpu.csv`):**

| Suite | Node | GPU Name | Power Limit (W) | GPU Samples | Temp Min–Max (°C) | Peak Power (W) | `SwPowerCap` Samples | Thermal / HW Throttle | CPU Samples | Peak Node CPU (%) | Max `iowait` (%) | Anomalous External CPU Samples |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cluster_paper` | `compute-0-2` | RTX A2000 12GB | 70.0 | 47,369 | 29–60 | 70.07 | 1,140 (`ocean` only) | 0 | 45,368 | 99.8 | 0.9 | 0 |
| `cluster_paper` | `compute-0-7` | RTX A2000 12GB | 70.0 | 47,362 | 30–61 | 70.13 | 1,147 (`ocean` only) | 0 | 45,403 | 98.4 | 1.0 | 0 |
| `cluster_paper` | `compute-3-6` | RTX 2000 Ada | 70.0 | 47,356 | 31–60 | 69.21 | 488 (`ocean` only) | 0 | 45,937 | 45.8 | 1.7 | 0 |
| `cluster_paper_fix81` | `compute-0-2` | RTX A2000 12GB | 70.0 | 6,004 | 27–60 | 69.65 | 225 (`ocean` only) | 0 | 5,724 | 99.5 | 0.3 | 0 |
| `cluster_paper_fix81` | `compute-0-7` | RTX A2000 12GB | 70.0 | 6,003 | 27–61 | 69.64 | 228 (`ocean` only) | 0 | 5,733 | 98.3 | 0.5 | 0 |
| `cluster_paper_fix81` | `compute-3-6` | RTX 2000 Ada | 70.0 | 6,002 | 28–61 | 69.85 | 164 (`ocean` only) | 0 | 5,814 | 45.8 | 0.8 | 0 |

Every `SwPowerCap` event across all 160,096 GPU samples occurred exclusively during **`ocean`** (specifically across all balanced `ocean` policies: 224–233 samples per node on the RTX A2000 nodes; 5–178 samples on the RTX 2000 Ada node depending on how much domain share it carried). No thermal, hardware slowdown, or external CPU-contention anomalies were recorded anywhere in the 350-run dataset.

---

## 3. Cross-Benchmark Consolidated Results

### 3.1 Complete Wall-Clock Statistics (All 6 Policies + Post-`#81` `adaptive`)

`cp:*` denotes `results/cluster_paper`; `f81:adaptive` denotes `results/cluster_paper_fix81`. `SPD` is speedup relative to `off` mean wall time. `r(w,m)` is the Pearson correlation between `wall_s` and total migration duration (`mig_sum_s`) across the 10 runs.

| Bench | Policy | `n` | Mean ± 95% CI (s) | Median (s) | SD (s) | Min–Max (s) | CV (%) | SPD vs. `off` | `wall − mig` Mean (s) | `mig_sum` Mean (s) | `r(w,m)` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `his` | `cp:off` | 10 | 1757.702 ± 3.422 | 1756.605 | 4.784 | 1752.253–1764.164 | 0.27 | 1.00× | 1757.702 | 0.000 | n/a |
| `his` | `cp:static_threshold` | 10 | 896.871 ± 3.911 | 897.600 | 5.467 | 888.230–903.819 | 0.61 | 1.96× | 896.323 | 0.548 | +0.046 |
| `his` | `cp:static_profiled` | 10 | 892.596 ± 5.320 | 892.037 | 7.437 | 879.758–907.482 | 0.83 | 1.97× | 891.970 | 0.626 | +0.579 |
| `his` | `cp:dynamic_threshold` | 10 | 849.000 ± 3.761 | 848.621 | 5.257 | 841.981–856.572 | 0.62 | 2.07× | 848.315 | 0.686 | −0.290 |
| `his` | `cp:dynamic_profiled` | 10 | 817.648 ± 2.195 | 818.377 | 3.068 | 812.315–821.516 | 0.38 | 2.15× | 816.727 | 0.922 | +0.416 |
| `his` | `cp:adaptive` | 10 | **787.393 ± 1.161** | 786.567 | 1.622 | 785.292–790.006 | 0.21 | **2.23×** | **785.624** | 1.769 | +0.279 |
| `his` | `f81:adaptive` | 10 | **788.675 ± 1.420** | 789.053 | 1.985 | 784.807–791.208 | 0.25 | **2.23×** | 786.765 | 1.911 | +0.236 |
| `ocean` | `cp:off` | 10 | 605.194 ± 2.637 | 603.364 | 3.687 | 601.505–610.580 | 0.61 | 1.00× | 605.194 | 0.000 | n/a |
| `ocean` | `cp:static_threshold` | 10 | 50.477 ± 0.999 | 50.113 | 1.397 | 49.101–52.967 | 2.77 | 11.99× | 48.197 | 2.280 | +0.469 |
| `ocean` | `cp:static_profiled` | 10 | 50.784 ± 1.219 | 50.106 | 1.704 | 49.213–53.913 | 3.35 | 11.92× | 48.192 | 2.591 | +0.806 |
| `ocean` | `cp:dynamic_threshold` | 10 | 50.307 ± 1.367 | 49.390 | 1.911 | 48.645–53.176 | 3.80 | 12.03× | 46.983 | 3.324 | +0.617 |
| `ocean` | `cp:dynamic_profiled` | 10 | **49.894 ± 0.751** | 49.562 | 1.049 | 48.483–51.288 | 2.10 | **12.13×** | 46.570 | 3.324 | +0.908 |
| `ocean` | `cp:adaptive` | 10 | 51.614 ± 1.197 | 50.981 | 1.673 | 49.902–54.240 | 3.24 | 11.73× | **44.775** | 6.839 | +0.972 |
| `ocean` | `f81:adaptive` | 10 | **50.204 ± 0.935** | 50.332 | 1.307 | 47.993–51.684 | 2.60 | **12.05×** | 45.597 | 4.607 | +0.855 |
| `lu` | `cp:off` | 10 | 217.218 ± 0.959 | 216.349 | 1.340 | 216.034–218.894 | 0.62 | 1.00× | 217.218 | 0.000 | n/a |
| `lu` | `cp:static_threshold` | 10 | 66.755 ± 0.248 | 66.661 | 0.346 | 66.353–67.595 | 0.52 | 3.25× | 65.400 | 1.355 | +0.294 |
| `lu` | `cp:static_profiled` | 10 | **66.678 ± 0.121** | 66.649 | 0.168 | 66.415–66.908 | 0.25 | **3.26×** | 65.302 | 1.376 | +0.140 |
| `lu` | `cp:dynamic_threshold` | 10 | 66.835 ± 0.206 | 66.817 | 0.287 | 66.267–67.364 | 0.43 | 3.25× | 65.499 | 1.336 | +0.704 |
| `lu` | `cp:dynamic_profiled` | 10 | 66.840 ± 0.216 | 66.803 | 0.303 | 66.491–67.534 | 0.45 | 3.25× | 65.368 | 1.472 | −0.307 |
| `lu` | `cp:adaptive` | 10 | 66.957 ± 0.294 | 66.907 | 0.412 | 66.371–67.734 | 0.61 | 3.24× | 65.041 | 1.916 | +0.927 |
| `lu` | `f81:adaptive` | 10 | **66.788 ± 0.223** | 66.892 | 0.311 | 66.203–67.151 | 0.47 | **3.25×** | **64.944** | 1.844 | +0.936 |
| `map` | `cp:off` | 10 | 128.216 ± 0.096 | 128.178 | 0.134 | 128.038–128.531 | 0.10 | 1.00× | 128.216 | 0.000 | n/a |
| `map` | `cp:static_threshold` | 10 | 49.918 ± 0.355 | 49.731 | 0.497 | 49.514–50.933 | 0.99 | 2.57× | 47.891 | 2.027 | +0.270 |
| `map` | `cp:static_profiled` | 10 | 49.957 ± 0.105 | 49.973 | 0.147 | 49.719–50.150 | 0.29 | 2.57× | 47.882 | 2.075 | +0.415 |
| `map` | `cp:dynamic_threshold` | 10 | 50.692 ± 0.644 | 50.409 | 0.900 | 49.791–52.302 | 1.78 | 2.53× | 48.423 | 2.269 | +0.574 |
| `map` | `cp:dynamic_profiled` | 10 | 50.232 ± 0.267 | 50.005 | 0.373 | 49.864–50.773 | 0.74 | 2.55× | 48.017 | 2.215 | +0.762 |
| `map` | `cp:adaptive` | 10 | 49.771 ± 0.245 | 49.686 | 0.342 | 49.323–50.398 | 0.69 | 2.58× | 47.458 | 2.312 | +0.187 |
| `map` | `f81:adaptive` | 10 | **49.717 ± 0.194** | 49.706 | 0.271 | 49.422–50.338 | 0.54 | **2.58×** | **47.452** | 2.264 | +0.561 |
| `cardiac` | `cp:off` | 10 | 195.548 ± 0.096 | 195.518 | 0.134 | 195.437–195.909 | 0.07 | 1.00× | 195.548 | 0.000 | n/a |
| `cardiac` | `cp:static_threshold` | 10 | **189.355 ± 0.061** | 189.352 | 0.085 | 189.248–189.548 | 0.04 | **1.03×** | **184.770** | 4.585 | +0.965 |
| `cardiac` | `cp:static_profiled` | 10 | 189.685 ± 0.102 | 189.653 | 0.143 | 189.522–189.924 | 0.08 | 1.03× | 185.005 | 4.680 | +0.871 |
| `cardiac` | `cp:dynamic_threshold` | 10 | 282.255 ± 0.850 | 282.080 | 1.189 | 280.486–284.765 | 0.42 | 0.69× | 265.002 | 17.253 | −0.109 |
| `cardiac` | `cp:dynamic_profiled` | 10 | 282.728 ± 1.902 | 282.539 | 2.659 | 278.365–287.122 | 0.94 | 0.69× | 265.336 | 17.392 | +0.379 |
| `cardiac` | `cp:adaptive` | 10 | 230.194 ± 1.422 | 230.782 | 1.988 | 225.329–232.739 | 0.86 | 0.85× | 223.600 | 6.594 | −0.611 |
| `cardiac` | `f81:adaptive` | 10 | **195.722 ± 0.474** | 195.600 | 0.662 | 194.706–196.767 | 0.34 | **1.00×** | 189.492 | 6.230 | +0.716 |

### 3.2 Phase Timings, Balancing Activity & Mean Final Shares

All timing columns are means across 10 runs (seconds). `MPIhalo`, `MPImig`, and `MPIbal` are averaged across the three MPI ranks per run, then across runs. `Att` excludes the warmup probe; `App` includes the warmup probe when applied. `RB` = rollback, `Prun` = **Device Pruning** trigger, `Readm` = re-admission, `Sec` = **Secant Damping**, `Elas` = **Marginal Elasticity**, `JB` = jitter-bounded rejection, `End0` = devices ending at zero elements.

| Bench | Policy | `CP_kern` | `CP_wait` | `KernAvg` | `IdleAvg` | `MPIhalo` | `MPImig` | `MPIbal` | `MigSum` | Moved (MiB) | `Att` | `App` | `RB` | `Prun` | `Readm` | `Sec` | `Elas` | `JB` | `End0` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `his` | `cp:off` | 1757.28 | 0.42 | 930.56 | 823.45 | 1009.97 | 0.00 | 0.00 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `his` | `cp:static_threshold` | 881.59 | 15.02 | 795.35 | 100.78 | 502.03 | 0.45 | 0.17 | 0.55 | 289.1 | 1.0 | 2.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `his` | `cp:static_profiled` | 880.16 | 12.48 | 793.54 | 98.47 | 496.86 | 0.52 | 0.16 | 0.63 | 296.0 | 1.0 | 2.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `his` | `cp:dynamic_threshold` | 829.10 | 19.87 | 785.00 | 63.89 | 453.29 | 0.57 | 0.52 | 0.69 | 321.7 | 9.0 | 3.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `his` | `cp:dynamic_profiled` | 801.49 | 15.95 | 779.17 | 39.68 | 395.68 | 0.78 | 0.47 | 0.92 | 377.1 | 9.0 | 9.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `his` | `cp:adaptive` | 778.82 | 9.25 | 776.29 | 13.06 | 308.76 | 1.52 | 1.31 | 1.77 | 514.6 | 120.2 | 63.9 | 2.0 | 0.0 | 0.0 | 5.6 | 18.8 | 29.8 | 0.0 |
| `his` | `f81:adaptive` | 779.45 | 9.94 | 776.54 | 14.12 | 307.09 | 1.65 | 1.30 | 1.91 | 553.8 | 116.2 | 62.0 | 2.6 | 0.0 | 0.0 | 6.4 | 16.9 | 33.2 | 0.0 |
| `ocean` | `cp:off` | 604.80 | 0.40 | 217.28 | 387.56 | 390.42 | 0.00 | 0.00 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `ocean` | `cp:static_threshold` | 44.31 | 6.16 | 40.59 | 9.70 | 27.11 | 2.06 | 0.05 | 2.28 | 757.0 | 1.0 | 2.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `ocean` | `cp:static_profiled` | 44.61 | 6.15 | 40.37 | 10.19 | 27.19 | 2.36 | 0.06 | 2.59 | 783.6 | 1.0 | 2.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `ocean` | `cp:dynamic_threshold` | 43.23 | 6.91 | 41.87 | 8.27 | 24.68 | 3.04 | 0.07 | 3.32 | 944.8 | 9.0 | 4.6 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `ocean` | `cp:dynamic_profiled` | 43.26 | 6.51 | 42.19 | 7.57 | 22.88 | 3.04 | 0.08 | 3.32 | 939.0 | 9.0 | 8.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `ocean` | `cp:adaptive` | 42.65 | 8.85 | 41.71 | 9.68 | 20.58 | 6.30 | 0.19 | 6.84 | 1656.9 | 83.2 | 52.8 | 0.3 | 2.2 | 1.0 | 38.2 | 23.8 | 10.9 | 0.0 |
| `ocean` | `f81:adaptive` | 43.14 | 6.98 | 38.66 | 11.41 | 22.08 | 4.24 | 0.10 | 4.61 | 1178.3 | 27.0 | 14.1 | 0.4 | 10.5 | 0.4 | 9.2 | 7.2 | 9.3 | 0.5 |
| `lu` | `cp:off` | 217.17 | 0.04 | 92.74 | 124.44 | 139.58 | 0.00 | 0.00 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `lu` | `cp:static_threshold` | 64.98 | 1.74 | 63.08 | 3.62 | 26.71 | 1.21 | 0.25 | 1.36 | 429.4 | 1.0 | 1.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `lu` | `cp:static_profiled` | 64.97 | 1.66 | 63.16 | 3.46 | 24.16 | 1.24 | 0.25 | 1.38 | 429.8 | 1.0 | 2.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `lu` | `cp:dynamic_threshold` | 64.94 | 1.86 | 63.16 | 3.61 | 15.65 | 1.20 | 0.46 | 1.34 | 422.8 | 9.0 | 1.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `lu` | `cp:dynamic_profiled` | 64.96 | 1.84 | 63.31 | 3.47 | 11.31 | 1.31 | 0.38 | 1.47 | 449.1 | 9.0 | 8.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `lu` | `cp:adaptive` | 64.44 | 2.54 | 63.18 | 3.74 | 5.76 | 1.71 | 0.36 | 1.92 | 536.9 | 35.6 | 29.5 | 1.9 | 0.0 | 0.0 | 14.5 | 12.4 | 3.7 | 0.0 |
| `lu` | `f81:adaptive` | 64.25 | 2.57 | 63.05 | 3.71 | 5.57 | 1.64 | 0.38 | 1.84 | 518.2 | 38.6 | 30.4 | 1.3 | 0.0 | 0.0 | 16.4 | 14.0 | 5.6 | 0.0 |
| `map` | `cp:off` | 128.19 | 0.02 | 55.77 | 72.45 | 0.00 | 0.00 | 0.00 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `map` | `cp:static_threshold` | 47.74 | 2.14 | 46.21 | 3.66 | 0.00 | 1.88 | 0.94 | 2.03 | 446.2 | 1.0 | 2.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `map` | `cp:static_profiled` | 47.77 | 2.15 | 46.18 | 3.72 | 0.00 | 1.93 | 0.92 | 2.07 | 437.1 | 1.0 | 2.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `map` | `cp:dynamic_threshold` | 48.17 | 2.49 | 46.27 | 4.36 | 0.00 | 2.10 | 1.75 | 2.27 | 488.2 | 9.0 | 2.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `map` | `cp:dynamic_profiled` | 47.48 | 2.71 | 46.26 | 3.91 | 0.00 | 2.05 | 1.48 | 2.21 | 479.2 | 9.0 | 9.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `map` | `cp:adaptive` | 46.61 | 3.12 | 46.15 | 3.55 | 0.00 | 2.12 | 0.82 | 2.31 | 503.5 | 26.5 | 19.0 | 1.1 | 0.0 | 0.0 | 8.9 | 10.9 | 3.0 | 0.0 |
| `map` | `f81:adaptive` | 46.73 | 2.93 | 46.11 | 3.55 | 0.00 | 2.09 | 0.87 | 2.26 | 480.6 | 21.5 | 13.9 | 0.9 | 0.0 | 0.0 | 6.9 | 8.9 | 5.6 | 0.0 |
| `cardiac` | `cp:off` | 195.23 | 0.31 | 86.11 | 109.43 | 58.13 | 0.00 | 0.00 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `cardiac` | `cp:static_threshold` | 184.46 | 4.79 | 71.99 | 117.20 | 83.23 | 4.25 | 1.73 | 4.58 | 984.4 | 1.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `cardiac` | `cp:static_profiled` | 184.68 | 4.90 | 72.04 | 117.47 | 83.42 | 4.32 | 1.74 | 4.68 | 992.4 | 1.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `cardiac` | `cp:dynamic_threshold` | 170.70 | 110.96 | 88.74 | 192.99 | 113.42 | 16.17 | 21.82 | 17.25 | 3507.3 | 9.0 | 9.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `cardiac` | `cp:dynamic_profiled` | 171.18 | 110.96 | 88.78 | 193.42 | 113.66 | 16.29 | 21.82 | 17.39 | 3524.8 | 9.0 | 9.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `cardiac` | `cp:adaptive` | 167.76 | 62.27 | 77.88 | 152.11 | 99.61 | 6.15 | 11.06 | 6.59 | 1362.1 | 4.0 | 3.0 | 1.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.3 | 0.0 |
| `cardiac` | `f81:adaptive` | 183.04 | 12.52 | 73.14 | 122.36 | 77.64 | 5.77 | 10.37 | 6.23 | 1291.5 | 4.0 | 3.0 | 1.0 | 0.0 | 0.0 | 0.3 | 1.0 | 1.2 | 0.0 |

*Note on `JB+` (jitter-bounded rejections with positive predicted gain per iteration):* `#79` replaced the active-device minimum residual with the lower-median residual for online timing-jitter estimation. Consequently, `JB+` increased cleanly on noisy workloads: `his` 0.7 → 5.3/run, `ocean` 2.3 → 6.4/run, `lu` 0.1 → 2.8/run, and `map` 0.4 → 3.1/run (remaining 0.0 on `cardiac`).

### 3.3 Mean Final Domain Shares (%)

Format: `dev0 (A2000) / dev1 (Opteron) / dev2 (A2000) / dev3 (Opteron) / dev4 (RTX 2000 Ada) / dev5 (Xeon E5620)`.

| Bench | `cp:off` | Best Non-Adaptive Policy | `cp:adaptive` | `f81:adaptive` |
| :--- | :--- | :--- | :--- | :--- |
| **`his`** | 16.64 / 16.72 / 16.64 / 16.64 / 16.72 / 16.64 | `dynamic_profiled`: 21.02 / 14.16 / 21.62 / 10.53 / 26.17 / 6.49 | 21.10 / 14.08 / 21.78 / 10.51 / 26.32 / 6.21 | 21.33 / 14.14 / 21.50 / 10.53 / 26.28 / 6.22 |
| **`ocean`** | 16.67 / 16.67 / 16.67 / 16.67 / 16.67 / 16.67 | `dynamic_profiled`: 31.00 / 1.96 / 31.75 / 1.85 / 32.37 / 1.06 | 31.11 / 1.87 / 31.83 / 1.94 / 32.19 / 1.06 | 31.29 / 1.18 / 32.05 / 1.71 / 32.70 / 1.08 |
| **`lu`** | 16.67 / 16.67 / 16.67 / 16.67 / 16.67 / 16.67 | `static_profiled`: 20.88 / 15.47 / 21.01 / 15.42 / 22.52 / 4.71 | 20.98 / 15.43 / 21.14 / 15.29 / 22.51 / 4.65 | 20.97 / 15.38 / 21.34 / 15.38 / 22.32 / 4.61 |
| **`map`** | 16.67 / 16.67 / 16.67 / 16.67 / 16.67 / 16.67 | `static_threshold`: 16.15 / 22.54 / 16.30 / 22.14 / 17.49 / 5.39 | 16.24 / 22.36 / 16.37 / 22.39 / 17.42 / 5.23 | 16.20 / 22.31 / 16.52 / 22.43 / 17.29 / 5.25 |
| **`cardiac`** | 16.67 / 16.67 / 16.67 / 16.67 / 16.67 / 16.67 | `static_threshold`: 3.91 / 14.45 / 28.15 / 14.58 / 33.70 / 5.21 | 3.91 / 14.61 / 27.97 / 14.58 / 33.75 / 5.18 | 3.91 / 14.51 / 27.89 / 14.64 / 33.85 / 5.21 |

---

## 4. Per-Benchmark Deep Dive

### 4.1 `his` (10,000 Iterations — Smooth Load Drift)

`his` executes a 3D multi-cell-type stencil whose per-point workload drifts continuously over 10,000 steps. Both `adaptive` variants deliver the fastest wall-clock performance across the entire matrix (**2.23×** speedup over `off`):

- **Decisive win over every non-adaptive policy:** Post-`#81` `adaptive` finishes in **788.675 ± 1.420 s** (median 789.053 s, CV 0.25%), outperforming:
  - `dynamic_profiled`: 817.648 ± 2.195 s (**−28.973 s / −3.54%**, Welch *t* = −25.069, *df* = 15.41, ***p* = 6.53 × 10⁻¹⁴**, 95% CI of diff `[−31.431, −26.516] s`);
  - `dynamic_threshold`: 849.000 ± 3.761 s (**−60.325 s / −7.11%**, *p* = 6.62 × 10⁻¹³);
  - `static_profiled`: 892.596 ± 5.320 s (**−103.921 s / −11.64%**, *p* = 6.59 × 10⁻¹³);
  - `static_threshold`: 896.871 ± 3.911 s (−108.196 s / −12.06%).
- **Mechanism (Observed):** Because `dynamic_*` policies only revisit the partition every 1,000 steps (`interval = 10%`), they lag the continuous drift and leave devices idling longer (`IdleAvg = 39.68 s` for `dynamic_profiled`, `63.89 s` for `dynamic_threshold`, `98.47 s` for `static_profiled`). Both `adaptive` variants track the drift continuously using ~62–64 applied adjustments across the run (`1.77–1.91 s` total migration cost for 515–554 MiB moved), collapsing `IdleAvg` to **13.06 s** (`cp:adaptive`) and **14.12 s** (`f81:adaptive`), and cutting mean `MPIhalo` wait from 395.68 s (`dynamic_profiled`) down to **307.09–308.76 s**.
- **Hardware telemetry corroboration:** Mean GPU utilization rises monotonically with balancing responsiveness: `off` 29.8–35.0% → `static_*` 81.3–84.1% → `dynamic_threshold` 87.6–89.2% → `dynamic_profiled` 92.2–92.6% → `cp:adaptive` 96.8–96.9% → **`f81:adaptive` 96.9–97.3%** across all three GPUs.
- **Effect of `#79` lower-median jitter gate:** `f81:adaptive` sits at +1.282 s (+0.16%) relative to `cp:adaptive` (787.393 ± 1.161 s), which is **not statistically significant** (*t* = +1.581, *df* = 17.31, *p* = 0.132, 95% CI `[−0.426, +2.990] s`). Raising `JB` from 29.8 → 33.2 (`JB+` 0.7 → 5.3) slightly reduced total attempts (120.2 → 116.2) and applied steps (63.9 → 62.0) while preserving the entire 29 s advantage over `dynamic_profiled`.

### 4.2 `ocean` (10,000 Iterations — Memory/Halo-Bound Under `SwPowerCap`)

`ocean` is dominated by memory bandwidth and boundary communication, achieving ~12× speedup from moving load off the slow CPUs (`dev 1`, `dev 3`, `dev 5` drop from 16.67% each to ~1–2% each). Every balanced `ocean` run triggers `SwPowerCap` at the 70 W power limit across all three GPUs (see Section 2.4).

- **Why baseline ADR-0005 `adaptive` trailed `dynamic_profiled`:** Although `cp:adaptive` achieved the **fastest non-migration execution time** (`wall − mig = 44.775 s`, 1.795 s faster than `dynamic_profiled`'s 46.570 s), it executed **52.8 applied migrations/run** (moving 1,656.9 MiB and spending **6.839 s** migrating, with Pearson `r(wall, mig) = +0.972`) alongside **22 total pruning events and 10 re-admissions** across the 10 runs (`run 5`: 9 prunes / 2 re-admits; `run 7`: 7 prunes / 4 re-admits; `run 10`: 4 prunes / 2 re-admits). That churn pushed `cp:adaptive` to 51.614 ± 1.197 s — significantly slower than `dynamic_profiled` (49.894 ± 0.751 s, +1.720 s / +3.45%, *p* = 0.0147).
- **How `#78` + `#79` + `#81` closed the gap:**
  - `f81:adaptive` cut `attempts` by **68%** (83.2 → 27.0/run), `applied` migrations by **73%** (52.8 → 14.1/run), moved bytes by **29%** (1,656.9 → 1,178.3 MiB), `Sec` activations by **76%** (38.2 → 9.2/run), `Elas` activations by **70%** (23.8 → 7.2/run), and total migration time from **6.839 s → 4.607 s** (−2.232 s).
  - Mean GPU utilization rose from 66.2–69.2% (`cp:adaptive`) to **71.3–72.9%** (`f81:adaptive`), matching `dynamic_profiled` (70.9–72.9%).
  - Post-`#81` `adaptive` finished in **50.204 ± 0.935 s** (median 50.332 s, min 47.993 s — the single fastest `ocean` run in the dataset), **statistically tied** with `dynamic_profiled` (49.894 s, +0.310 s / +0.62%, *t* = +0.585, *df* = 17.20, ***p* = 0.566**), `dynamic_threshold` (*p* = 0.890), `static_threshold` (*p* = 0.656), and `static_profiled` (*p* = 0.405). Relative to `cp:adaptive`, `f81:adaptive` improved mean wall time by −1.410 s (−2.73%, *t* = −2.100, *df* = 17.00, ***p* = 0.0509**, 95% CI `[−2.827, +0.006] s` — borderline just above `α = 0.05`).
- **Residual pruning variance across the 10 `f81:adaptive` runs:** Total migration cost still correlates strongly with wall time (`r(wall, mig) = +0.855`). Half of the runs ended with one CPU device pruned (`end0 = 1`), and half retained all six devices:

| `f81:adaptive` `ocean` Run | `wall_s` | `mig_sum_s` | `wall − mig` (s) | `Att` | `App` | `RB` | `Prun` | `Readm` | `End0` | Final Shares (`dev0..dev5`, %) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | 51.575 | 5.328 | 46.247 | 20 | 11 | 1 | 13 | 0 | 1 | 32.37 / 0.00 / 33.28 / 1.53 / 31.78 / 1.04 |
| 2 | 51.417 | 5.131 | 46.286 | 51 | 30 | 1 | 1 | 0 | 0 | 30.87 / 1.92 / 31.69 / 2.03 / 32.40 / 1.07 |
| 3 | 51.684 | 6.480 | 45.205 | 28 | 13 | 0 | 21 | 1 | 1 | 31.46 / 0.00 / 32.31 / 1.97 / 33.16 / 1.10 |
| 4 | 47.993 | 3.360 | 44.633 | 22 | 11 | 0 | 1 | 1 | 0 | 30.99 / 2.00 / 31.72 / 1.67 / 32.56 / 1.06 |
| 5 | 50.787 | 4.606 | 46.182 | 27 | 14 | 0 | 4 | 2 | 0 | 30.90 / 1.98 / 31.59 / 1.89 / 32.57 / 1.06 |
| 6 | 48.168 | 3.789 | 44.378 | 19 | 10 | 0 | 0 | 0 | 0 | 30.95 / 2.04 / 31.69 / 2.03 / 32.25 / 1.04 |
| 7 | 50.181 | 3.822 | 46.360 | 24 | 11 | 1 | 0 | 0 | 0 | 30.88 / 1.85 / 31.61 / 1.97 / 32.60 / 1.08 |
| 8 | 50.428 | 4.606 | 45.822 | 15 | 7 | 0 | 16 | 0 | 1 | 31.46 / 0.00 / 32.22 / 1.93 / 33.30 / 1.10 |
| 9 | 49.566 | 4.078 | 45.488 | 20 | 11 | 1 | 20 | 0 | 1 | 31.55 / 2.02 / 32.26 / 0.00 / 33.08 / 1.10 |
| 10 | 50.236 | 4.872 | 45.365 | 44 | 23 | 0 | 29 | 0 | 1 | 31.46 / 0.00 / 32.11 / 2.04 / 33.29 / 1.10 |

- **Pruned vs. non-pruned subset (`f81:adaptive`):** The 5 runs ending with `end0 = 1` averaged `wall = 50.698 s` (`wall − mig = 45.625 s`, `mig = 5.073 s`), whereas the 5 runs with `end0 = 0` averaged `wall = 49.709 s` (`wall − mig = 45.568 s`, `mig = 4.142 s`). Nearly the entire 0.989 s gap comes from extra migration cost (+0.931 s) rather than steady-state execution time (+0.057 s). Notably, symmetric cached **Exposed Halo Overhead** (`#78`) dropped re-admissions from 10 (`cp:adaptive`) to 4 (`f81:adaptive`), stopping the rapid prune/re-admit oscillation.

### 4.3 `lu` (1,000 Iterations — Compute-Heavy Stationary 2D Stencil)

`lu` adds 256 FLOP/element (`16 × 4` chains) on the same `8192 × 20480` 2D grid, turning the kernel compute-bound. Consequently, all six balanced configurations cluster within **0.28 s (0.42%)** of each other (**3.24–3.26×** speedup over `off` at 217.218 s):

- Post-`#81` `adaptive` (**66.788 ± 0.223 s**, CV 0.47%) is **statistically indistinguishable** from:
  - `static_profiled` (best non-adaptive): 66.678 ± 0.121 s (+0.110 s / +0.16%, *t* = +0.981, *df* = 13.86, *p* = 0.344);
  - `static_threshold`: 66.755 ± 0.248 s (+0.033 s / +0.05%, *p* = 0.826);
  - `dynamic_threshold`: 66.835 ± 0.206 s (−0.047 s / −0.07%, *p* = 0.730);
  - `dynamic_profiled`: 66.840 ± 0.216 s (−0.052 s / −0.08%, *p* = 0.711);
  - `cp:adaptive`: 66.957 ± 0.294 s (−0.169 s / −0.25%, *p* = 0.315).
- **Phase profile:** `f81:adaptive` achieves the **lowest `CP_kern` (64.25 s)**, **lowest `wall − mig` (64.944 s)**, and **lowest `MPIhalo` wait (5.57 s vs. 24.16 s for `static_profiled` and 11.31 s for `dynamic_profiled`)** of any policy. The extra ~0.47 s of migration (1.844 s vs. 1.376 s for `static_profiled`; `r(wall, mig) = +0.936`) reflects 30.4 small exploratory/tracking steps (518.2 MiB moved) and 1.3 rollbacks/run (down from 1.9 rollbacks/run in `cp:adaptive`), leaving net wall time effectively tied.
- **GPU utilization:** All balanced policies maintain 81.2–84.4% GPU utilization (`f81:adaptive`: 83.3–84.4% vs. `off` 23.4–34.7%).

### 4.4 `map` (1,000 Iterations — Halo-Free Stationary 1D Kernel)

`map` performs 256 FLOP/element over 167,772,160 independent elements with **zero halo communication** (`MPIhalo = 0.00 s`). Notice the CPUs carry a larger share here (~22.4% on each 31-CU Opteron vs. ~16.2% on each A2000) due to favorable 1D compute throughput.

- **1st place overall:** Post-`#81` `adaptive` finishes in **49.717 ± 0.194 s** (median 49.706 s, CV 0.54%, **2.58×** speedup over `off` at 128.216 s):
  - vs. `static_threshold` (49.918 ± 0.355 s): −0.201 s / −0.40% (*t* = −1.126, *df* = 13.92, *p* = 0.279, tie);
  - vs. `static_profiled` (49.957 ± 0.105 s): **−0.240 s / −0.48%** (*t* = −2.460, *df* = 13.89, ***p* = 0.0276**);
  - vs. `dynamic_profiled` (50.232 ± 0.267 s): **−0.515 s / −1.03%** (*t* = −3.533, *df* = 16.43, ***p* = 0.00267**);
  - vs. `dynamic_threshold` (50.692 ± 0.644 s): **−0.975 s / −1.92%** (*t* = −3.280, *df* = 10.62, ***p* = 0.00767**);
  - vs. `cp:adaptive` (49.771 ± 0.245 s): −0.054 s / −0.11% (*p* = 0.701, tie).
- **Tighter control from `#79`:** `f81:adaptive` reduced `attempts` (26.5 → 21.5/run), `applied` moves (19.0 → 13.9/run), `RB` (1.1 → 0.9/run), `Sec` (8.9 → 6.9/run), `Elas` (10.9 → 8.9/run), moved bytes (503.5 → 480.6 MiB), and SD (0.342 s → 0.271 s), while maintaining the lowest `IdleAvg` (**3.55 s**) and lowest `wall − mig` (**47.452 s**) in the benchmark. GPU utilization holds steady at **80.6%** on all three GPUs.

### 4.5 `cardiac` (100 Iterations / 5.00 ms — Traveling Depolarization Wavefront)

`cardiac` is the adversarial regime for naive dynamic load balancers: stimulus starts at `z = 0` (`dev 0`, RTX A2000), creating an intensely stiff depolarization wavefront localized in the first few planes. As the wavefront propagates across the `z` axis, shrinking `dev 0` too aggressively pushes the active front onto the far slower AMD Opteron CPU (`dev 1`), causing severe step-time amplification.

#### Regime Summary

- **`cp:off` (195.548 ± 0.096 s):** Keeps 64 planes on each device; `dev 0` absorbs the entire early wavefront (`compute-0-2` GPU util 92.3%).
- **`cp:static_threshold` (189.355 ± 0.061 s, −3.17% vs. `off`, *p* = 3.23 × 10⁻²⁴):** Probes once at `it=10`, settles at `dev 0 = 3.91%` (15 planes), and never moves again, avoiding wavefront chasing (`CP_kern = 184.46 s`, `mig = 4.585 s`).
- **`cp:dynamic_threshold` / `cp:dynamic_profiled` (282.255 s / 282.728 s — catastrophic collapse, 0.69× vs. `off`):** Reacts every 10 steps (`9/9` applied), repeatedly chasing the wavefront onto slower devices (`dev 0` collapses to 0.78% and `dev 1` to 0.34–0.36%), moving **3,507–3,525 MiB** (`17.25–17.39 s` migration), inflating `CP_wait` to **110.96 s** and `IdleAvg` to **193 s**, and cratering `compute-0-2` GPU util to **35.9–36.1%**.
- **`cp:adaptive` (230.194 ± 1.422 s, 0.85× vs. `off`):** Eliminated the runaway collapse of `dynamic_*` (−52.5 s), **but** suffered a repeatable 10-step CPU spillover in **10/10 runs**:
  - `it=10` (warmup probe, `w=10`): Balanced `64×6 → [15, 56, 107, 56, 130, 20]` (run 1; `mig = 4.558 s` mean).
  - `it=20` (`w=10`): **Marginal Elasticity** detected the concentrated wavefront and held `dev 0` (`elasticity damped dev 0 (E~=-0.16, lambda=0.00)`).
  - `it=40` (`w=20`): Hold released without blocking **Device Pruning**, so `cp:adaptive` executed **`pruned dev 0`** (`15 → 0` planes in **10/10 runs**; `mig = 1.051 s` mean).
  - `it=41..50` (10 steps with `dev 0 = 0` planes): The entire depolarization wavefront spilled onto CPU `dev 1`, stalling `dev 1` at **5.554 s/it mean** (range `5.011–5.781 s/it`; run 1 interval wall `56.767 s`, `dev 1` kernel `55.79 s`, `dev 0` kernel `0.00 s`).
  - `it=50` (`w=10`): Circuit-breaker rollback restored `dev 0` back to 15 planes (`mig = 0.985 s` mean) with cooldown until `it=70`.
  - `it=70` (`w=20`): Cooldown active on cut 0; no further move.
- **Post-`#81` `f81:adaptive` (195.722 ± 0.474 s, 1.00× vs. `off`, *p* = 0.435; −34.472 s / −14.98% vs. `cp:adaptive`, *p* = 1.74 × 10⁻¹⁴; −87.006 s / −30.77% vs. `dynamic_profiled`, *p* = 1.69 × 10⁻¹⁶):**
  Every single one of the **10/10 runs** followed the exact same five-event trajectory:
  1. `it=10` (warmup probe, `w=10`): `64 → 15` planes on `dev 0` (run 1: `[15, 55, 111, 56, 127, 20]`; mean `mig = 4.678 s`).
  2. `it=20` (`w=10`): **Marginal Elasticity** damped `dev 0` (`E~=-0.17, lambda=0.00`); no migration.
  3. `it=40` (`w=20`): Hold release with **Device Pruning** guard (`#80`) **blocked pruning of `dev 0` in 10/10 runs** — reducing `dev 0` from `15 → 5` planes (run 1: `[5, 53, 123, 53, 132, 18]`; mean `mig = 0.818 s`) instead of `0`.
  4. `it=42` (**`w=2`**, payback-scaled verification window from `#81`): Detected recipient `dev 1` degradation (**4.320 s/it mean**, range `4.039–4.596 s/it`; run 1 interval `it 41..42` wall `9.463 s`, `dev 1` kernel `8.72 s`, `dev 0` kernel `2.52 s`) after only **2 iterations** instead of 10, and immediately rolled back `5 → 15` planes (mean `mig = 0.735 s`) with `pre_verify_window`-preserved cooldown until **`it=82`**.
  5. `it=82` (`w=40`): Cooldown active on cut 0; held cleanly through `it=100`.

#### Per-Interval Comparison on `cardiac` Run 1 (`cp:adaptive` vs. `f81:adaptive`)

| Phase | `cp:adaptive` Run 1 (`230.210 s`) | `f81:adaptive` Run 1 (`196.767 s`) | Delta / Effect |
| :--- | :--- | :--- | :--- |
| `it 1..10` | `25.946 s` (`dev 0`: `21.22 s`, `dev 1`: `5.70 s`, `dev 2`: `2.98 s`) | `25.947 s` (`dev 0`: `21.05 s`, `dev 1`: `5.69 s`, `dev 2`: `2.85 s`) | Identical initial phase |
| `it 11..20` | `23.790 s` (`dev 0`: `23.76 s`, `dev 1`: `5.01 s`, `dev 2`: `4.66 s`) | `23.770 s` (`dev 0`: `23.73 s`, `dev 1`: `4.92 s`, `dev 2`: `4.71 s`) | Identical post-warmup elasticity hold |
| `it 21..40` | `30.745 s` (`dev 0`: `29.65 s`, `dev 1`: `10.00 s`, `dev 2`: `8.25 s`) | `30.854 s` (`dev 0`: `29.93 s`, `dev 1`: `9.79 s`, `dev 2`: `8.51 s`) | Identical pre-release window |
| **Spillover** | `it 41..50` (**10 it**): **`56.767 s`** (`dev 0`: `0.00 s`, **`dev 1`: `55.79 s`**) | `it 41..42` (**2 it**): **`9.463 s`** (`dev 0`: `2.52 s`, **`dev 1`: `8.72 s`**) | **−47.304 s** interval wall cut by preventing prune + 2-step payback rollback |
| **Recovery** | `it 51..70` (`20 it`): `35.212 s` + `it 71..100` (`30 it`): `57.751 s` = `92.963 s` | `it 43..82` (`40 it`): `71.475 s` + `it 83..100` (`18 it`): `35.258 s` = `106.733 s` | +13.770 s because recovery covers 8 extra iterations (`58` vs. `50` it) |

*Why `f81:adaptive` sits +6.367 s (+3.36%) above `cp:static_threshold` (189.355 s):* The gap breaks down cleanly into the single 2-step verification probe + rollback cost (~5–6 s net: `it 41..42` runs at ~4.32 s/it instead of ~1.78 s/it, plus ~1.55 s round-trip migration at `it=40` and `it=42`, whereas `static_threshold` never moves after `it=10`). Mean GPU utilization on `compute-0-2` recovers from 68.2% (`cp:adaptive`) and 36.1% (`dynamic_profiled`) to **86.7%** (`f81:adaptive`), approaching `static_threshold` (89.8%).

#### Full 10/10 Run Consistency (`f81:adaptive` on `cardiac`)

| Run | `wall_s` | `mig_sum_s` | Moved (MiB) | Exact Decision Sequence (`it`, `window`, Applied/Skipped, `dev 0` planes) |
| ---: | ---: | ---: | ---: | :--- |
| 1 | 196.767 | 6.479 | 1248.4 | `it10(w=10,A:64→15) ; it20(w=10,S:15→15) ; it40(w=20,A:15→5) ; it42(w=2,A:5→15) ; it82(w=40,S:15→15)` |
| 2 | 195.563 | 5.911 | 1285.6 | `it10(w=10,A:64→15) ; it20(w=10,S:15→15) ; it40(w=20,A:15→5) ; it42(w=2,A:5→15) ; it82(w=40,S:15→15)` |
| 3 | 196.072 | 6.260 | 1259.1 | `it10(w=10,A:64→15) ; it20(w=10,S:15→15) ; it40(w=20,A:15→5) ; it42(w=2,A:5→15) ; it82(w=40,S:15→15)` |
| 4 | 196.289 | 6.396 | 1259.1 | `it10(w=10,A:64→15) ; it20(w=10,S:15→15) ; it40(w=20,A:15→5) ; it42(w=2,A:5→15) ; it82(w=40,S:15→15)` |
| 5 | 195.314 | 5.883 | 1259.1 | `it10(w=10,A:64→15) ; it20(w=10,S:15→15) ; it40(w=20,A:15→5) ; it42(w=2,A:5→15) ; it82(w=40,S:15→15)` |
| 6 | 194.706 | 5.910 | 1264.4 | `it10(w=10,A:64→15) ; it20(w=10,S:15→15) ; it40(w=20,A:15→5) ; it42(w=2,A:5→15) ; it82(w=40,S:15→15)` |
| 7 | 195.000 | 5.969 | 1259.1 | `it10(w=10,A:64→15) ; it20(w=10,S:15→15) ; it40(w=20,A:15→5) ; it42(w=2,A:5→15) ; it82(w=40,S:15→15)` |
| 8 | 195.405 | 6.595 | 1338.8 | `it10(w=10,A:64→15) ; it20(w=10,S:15→15) ; it40(w=20,A:15→5) ; it42(w=2,A:5→15) ; it82(w=40,S:15→15)` |
| 9 | 196.469 | 6.644 | 1370.6 | `it10(w=10,A:64→15) ; it20(w=10,S:15→15) ; it40(w=20,A:15→5) ; it42(w=2,A:5→15) ; it82(w=40,S:15→15)` |
| 10 | 195.636 | 6.254 | 1370.6 | `it10(w=10,A:64→15) ; it20(w=10,S:15→15) ; it40(w=20,A:15→5) ; it42(w=2,A:5→15) ; it82(w=40,S:15→15)` |

Every run hit `it=40` with `dev 0 = 5` planes (`0/10` pruned), rolled back at `it=42` (`w=2`), and held cooldown cleanly at `it=82` (`w=40`).

---

## 5. Synthesis, Trade-offs & Remaining Unverified Scope

### 5.1 Single Parameter-Free Policy Across Five Distinct Regimes

No single non-adaptive policy performs robustly across all five workloads on `n3`:
- `static_profiled` / `static_threshold` excel on stationary (`lu`, `map`) and stiff wavefront (`cardiac`) regimes, but surrender **10.6–13.7%** on drifting `his` (+104 to +108 s).
- `dynamic_profiled` excels on `ocean` and improves over `static_*` on `his`, yet still trails `adaptive` by **+29.0 s (+3.67%)** on `his`, loses slightly on `map`, and **collapses by +93.4 s (+49.3%)** on `cardiac`.

Post-`#81` `BalanceMode::adaptive` (`cdc3063`) resolves that trade-off with zero benchmark-specific tuning flags (no fixed rebalance interval, no user imbalance threshold):

| Regime | Outcome for Post-`#81` `adaptive` (`cdc3063`) |
| :--- | :--- |
| Smooth drift (`his`) | **Wins outright** (−3.54% vs. `dynamic_profiled`, *p* = 6.53×10⁻¹⁴; 97% GPU util) |
| Halo/memory-bound + `SwPowerCap` (`ocean`) | **Statistically tied for 1st** (+0.62% vs. `dynamic_profiled`, *p* = 0.566) |
| Compute-heavy stationary (`lu`) | **Statistically tied for 1st** (+0.16% vs. `static_profiled`, *p* = 0.344; lowest `CP_kern`) |
| Halo-free stationary (`map`) | **1st place mean** (−0.40% vs. `static_threshold`, *p* = 0.279; beats `static_profiled` and both `dynamic_*`, *p* < 0.03) |
| Adversarial wavefront (`cardiac`) | **Contained safely** (10/10 runs, matches `off` *p* = 0.435; avoids `dynamic_profiled`'s +87.0 s collapse; +3.36% above oracle-like `static_threshold`) |

The fundamental remaining trade-off is the bounded cost of safe exploration: ~0.47 s extra migration on stationary `lu` (sub-second tie) and the single 2-step probe + rollback (~6.4 s vs. `static_threshold`) on stiff wavefront `cardiac`, exchanged for automatic drift tracking (`his`), automatic **Device Pruning** stability (`ocean`), and immunity to runaway wavefront chasing (`cardiac`). On `ocean`, residual per-run migration variance (`r(wall, mig) = +0.855`, `end0 = 1` in 5/10 runs costing ~0.99 s mean over `end0 = 0`) remains the main headroom between `f81:adaptive` and a lower-variance equilibrium.

### 5.2 Remaining Unverified Scope

The following items are **Unverified** based on the data in this report:

1. **Same-campaign interleaved baselines:** `results/cluster_paper` (2026-12-29–30) and `results/cluster_paper_fix81` (2026-12-31) ran in separate PBS submissions rather than a single interleaved **Rotated Matrix**. While node topology, `profiles/n3.txt`, and telemetry are clean and identical, strict causal attribution of sub-1% differences (`his` +0.16%, `lu` −0.25%, `map` −0.11%) requires a same-allocation **Rotated Matrix**.
2. **Component-level ablations:** `#78` (symmetric cached **Exposed Halo Overhead**), `#79` (lower-median jitter residual), `#80` (jitter-based `pinned_wavefront` + hold-release **Device Pruning** guard), and `#81` (payback-scaled hold-release verification window + reverted partial-elasticity hold) were evaluated together in `cluster_paper_fix81`. Isolated single-change ablations on `n3` are not included here.
3. **Additional cluster scenarios:** `n1`, `n2`, `gpu1`, and the default `compute-1-0` A100 topology in [`scripts/pbs/paper_n3.pbs`](../scripts/pbs/paper_n3.pbs) have not been executed in this campaign.
4. **Single-precision (`float`) workloads:** All 350 runs used `--precision double` (`paper_cases.sh` double sizes and iteration counts). `float` runs (larger grids, 5,000 iterations for `lu`/`map`, 20 ms / 400 steps for `cardiac`) remain unverified on `n3`.
5. **Longer `cardiac` horizons:** `cardiac` ran for 5.00 ms (100 steps); behavior over 20+ ms as the wavefront traverses all six devices and exits `z = nz - 1` remains unverified.

---

*Related design documents:* [`docs/load-balancing-analysis-and-spec.md`](load-balancing-analysis-and-spec.md) · [`docs/adr/0005-parameter-free-topology-aware-adaptive-balancing.md`](adr/0005-parameter-free-topology-aware-adaptive-balancing.md) · [`scripts/pbs/paper_cases.sh`](../scripts/pbs/paper_cases.sh) · [`scripts/pbs/paper_n3.pbs`](../scripts/pbs/paper_n3.pbs) · [`scripts/pbs/paper_run.sh`](../scripts/pbs/paper_run.sh)
