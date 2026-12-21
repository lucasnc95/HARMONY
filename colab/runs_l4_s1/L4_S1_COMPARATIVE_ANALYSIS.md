# Pre-Cluster Validation: L4+CPU Session 1 (`adaptive` vs. `dynamic_threshold` / `dynamic_profiled`)

> **ADR-0002 Operational Boundary**: Single-node Colab virtualized GPU+CPU (`NVIDIA L4` + `pocl-opencl-icd`, `ranks=2`, `12` vCPUs). Validates functional correctness, stability, and relative policy behavior only; does not substitute multi-node PBS cluster evaluations or support cluster scalability/speedup claims.

## 1. Environment & P0 Session Gate (**Observed**)

- **Hardware / Stack**: `NVIDIA L4` (`23,034 MiB`, driver `580.82.07`, CUDA `13.0`, OpenCL `3.0`) + `Portable Computing Language` (`Intel Xeon @ 2.20 GHz`, `12` vCPUs), commit `a5db4e2`.
- **P0 Gate (`session_audit.py` + `opencl_microbench.c`)**: `raw=GO`, `effective=GO` (`HEURISTIC_MAX_CV=0.055`, `HEURISTIC_DRIFT_RATIO_MAX=1.031`).
- **Verification**: `75/75` (`medium`, `order=rotated`, `n=5`) and `72/72` (`large`, `order=aba`, `n=6` / `3` seeds, excluding `cardiac`) completed with `exit_code=0` and `verification_status=PASS`.

## 2. Measured Summary (**Observed**)

### `medium` (`his,ocean,lu,map,cardiac`, `n=5` Unprofiled Repetitions per policy)

| Workload | `dynamic_threshold` med (CV / migs) | `dynamic_profiled` med (CV / migs) | `adaptive` med (CV / migs) | Paired `adaptive / dyn_thresh` (wins) | Paired `adaptive / dyn_prof` (wins) |
|---|---:|---:|---:|---:|---:|
| `cardiac` | `16.4067s` (0.069 / 87) | `12.4564s` (0.152 / 7) | **`4.6733s`** (0.119 / 29) | `0.2973` (`5/5`) | `0.4106` (`5/5`) |
| `his` | `0.0807s` (0.120 / 4) | `0.0803s` (0.054 / 1) | **`0.0514s`** (0.130 / 1) | `0.6849` (`5/5`) | `0.6222` (`5/5`) |
| `lu` | `0.0634s` (0.450 / 4) | `0.0576s` (0.434 / 3) | **`0.0412s`** (0.051 / 1) | `0.6451` (`5/5`) | `0.7142` (`5/5`) |
| `map` | `0.0197s` (0.073 / 4) | `0.0192s` (0.025 / 2) | **`0.0154s`** (0.022 / 1) | `0.7646` (`5/5`) | `0.8002` (`5/5`) |
| `ocean` | `0.0578s` (0.130 / 4) | `0.0461s` (0.121 / 2) | **`0.0329s`** (0.027 / 1) | `0.5981` (`5/5`) | `0.6994` (`5/5`) |

### `large` (`his,ocean,lu,map`, A/B/A Test, `n=6` / `3` seeds per policy)

| Workload | `dynamic_threshold` med (CV / migs) | `dynamic_profiled` med (CV / migs) | `adaptive` med (CV / migs) | Paired `adaptive / dyn_thresh` (wins) | Paired `adaptive / dyn_prof` (wins) |
|---|---:|---:|---:|---:|---:|
| `his` | `0.1650s` (0.045 / 6) | `0.1713s` (0.165 / 1) | **`0.0925s`** (0.019 / 1) | `0.5563` (`3/3`) | `0.5080` (`3/3`) |
| `lu` | `0.0903s` (0.297 / 4) | `0.0940s` (0.044 / 2) | **`0.0701s`** (0.027 / 1) | `0.7478` (`3/3`) | `0.7474` (`3/3`) |
| `map` | `0.0334s` (0.059 / 4) | `0.0312s` (0.065 / 2) | **`0.0271s`** (0.027 / 1) | `0.8127` (`3/3`) | `0.8430` (`3/3`) |
| `ocean` | `0.0939s` (0.049 / 5) | `0.0917s` (0.077 / 2) | **`0.0649s`** (0.015 / 1) | `0.6824` (`3/3`) | `0.6909` (`3/3`) |

A/B/A `A1` vs `A2` medians in `large` remained aligned (`his` `0.160s` vs `0.166s`, `lu` `0.091s` vs `0.090s`, `map` `0.033s` vs `0.034s`, `ocean` `0.092s` vs `0.096s` on `dynamic_threshold`), indicating low intra-session drift.

## 3. Code-Grounded Interpretation (**Inferred**)

- **No observed regressions**: `adaptive` outperformed both baselines in `25/25` paired `medium` comparisons and `12/12` paired `large` seed comparisons, with lower `CV` (`<= 0.051` on `lu/map/ocean/his` `large` and `lu/map/ocean` `medium`).
- **Stationary workloads (`his`, `ocean`, `lu`, `map`)**: `adaptive` converged to `1` migration (median) vs `4–6` (`dynamic_threshold`) and `1–3` (`dynamic_profiled`), cutting `bytes_moved` and `migration_time_s` by `2–4x` via geometric AIMD window doubling (`src/impl/execution.cpp`), coherence-bounded horizon + PCIe/MPI migration cost (`src/impl/balancing.cpp`), and post-warmup damping (`beta = 0.65`).
- **Moving wavefront (`cardiac`, `medium`)**: `dynamic_threshold` thrashed (`87` migrations, `4.36 MB`, `16.41s`), while `dynamic_profiled` under-migrated (`7` migrations, `0.71 MB`, `12.46s`). `adaptive` sustained `29` migrations (`2.18 MB`, `4.67s`, lowest `peak_step_time_s=0.0576s`), tracking the wavefront without GPU starvation via elasticity guarding, circuit-breaker rollback, and `H_coh` bounding.

## 4. Unverified Scope

- Raw per-step stdout logs (`samples_logs.tar.gz`) and `hardware_telemetry.log` were not downloaded from `s1` before VM termination, so exact per-mechanism trigger counts (`elasticity`, `rollback`, `pruning`) and GPU throttle bitmasks remain unverified for `s1`.
- Single session (`s1`) only; `cardiac` at `scale=large` and multi-node PBS cluster runs remain unverified.
