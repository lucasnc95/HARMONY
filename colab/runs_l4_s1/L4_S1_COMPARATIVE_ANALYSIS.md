# Pre-Cluster Validation: L4+CPU Session (PR #52 Post-Fix Run: `adaptive` vs. `dynamic_threshold` / `dynamic_profiled`)

> **ADR-0002 Operational Boundary**: Single-node Colab virtualized GPU+CPU (`NVIDIA L4` + `pocl-opencl-icd`, `ranks=2`, `12` vCPUs). Validates functional correctness, stability, and relative policy behavior only; does not substitute multi-node PBS cluster evaluations or support cluster scalability/speedup claims.

## 1. Environment & P0 Session Gate (**Observed**)

- **Hardware / Stack**: `NVIDIA L4` (`23,034 MiB`, driver `580.82.07`, CUDA `13.0`, OpenCL `3.0`) + `Portable Computing Language` (`cpu-skylake-avx512-Intel(R) Xeon(R) CPU @ 2.20GHz`, `12` vCPUs), PR #52 (`af36e93`).
- **P0 Gate (`session_audit.py` + `opencl_microbench.c`)**: `raw=WARN`, `effective=WARN` (recorded in `comparative_manifest.json` with `allow_warn=true`), strict RFC 8259 JSON, dual GPU+CPU probe enabled:
  - GPU `d2h_common_bytes_per_s` `cv=0.109` (max CV `0.109`, max drift ratio `1.095`).
  - PoCL CPU `h2d_common_bytes_per_s` `cv=0.159`, `d2h_common_bytes_per_s` `cv=0.160`, `kernel_sync_us` `cv=0.180` (CPU max CV `0.180`, CPU max drift ratio `1.161`).
- **Verification**:
  - `medium` (`order=rotated`, `n=5`, `75` samples): `60/60` `PASS` (`cardiac`, `lu`, `map`, `ocean` with explicit `Verification=passed`) and `15/15` `UNVERIFIED` (`his` checksum-only with `exit_code=0`); `0` `FAIL`.
  - `large` (`order=aba`, `n=6` / `3` seeds, excluding `cardiac`, `72` unique `sample_id`s, `0` collisions): `54/54` `PASS` (`lu`, `map`, `ocean`) and `18/18` `UNVERIFIED` (`his` checksum-only with `exit_code=0`); `0` `FAIL`.
  - `measured_groups`: `75` (`medium`) and `60` (`large`).
- **Alignment & Halo Invariants (Raw `samples/` Audit)**:
  - Across `1,920` balancing decisions (`1,614` `medium` + `306` `large`): `0` granularity/conservation violations, `0` sub-halo violations, `0` emergency manual `rebalance_to()` prunes.
  - All `5/5` `cardiac` `adaptive` runs preserved exact `6,192`-byte XY-plane alignment (`bytes_moved % 6192 == 0`).

## 2. Measured Summary (**Observed**)

### `medium` (`his,ocean,lu,map,cardiac`, `n=5` Unprofiled Repetitions per policy)

| Workload | `dynamic_threshold` med (CV / migs) | `dynamic_profiled` med (CV / migs) | `adaptive` med (CV / migs) | Paired `adaptive / dyn_thresh` (`<1.0`) | Paired `adaptive / dyn_prof` (`<1.0`) |
|---|---:|---:|---:|---:|---:|
| `cardiac` | `15.1992s` (0.061 / 88) | `13.2865s` (0.152 / 7) | **`4.7483s`** (0.128 / 36) | `0.3248` (`5/5`) | `0.4079` (`5/5`) |
| `his` | `0.0805s` (0.058 / 4) | `0.0738s` (0.126 / 1) | **`0.0508s`** (0.028 / 1) | `0.6048` (`5/5`) | `0.6521` (`5/5`) |
| `lu` | `0.0539s` (0.469 / 4) | `0.0616s` (0.463 / 3) | **`0.0417s`** (0.161 / 1) | `0.7492` (`4/5`) | `0.6172` (`5/5`) |
| `map` | `0.0216s` (0.067 / 4) | `0.0168s` (0.142 / 2) | **`0.0150s`** (0.028 / 1) | `0.6946` (`5/5`) | `0.8883` (`5/5`) |
| `ocean` | `0.0560s` (0.109 / 4) | `0.0464s` (0.145 / 3) | **`0.0332s`** (0.086 / 1) | `0.5744` (`5/5`) | `0.7210` (`5/5`) |

### `large` (`his,ocean,lu,map`, A/B/A Test, `n=6` distinct samples / `3` seeds per policy)

| Workload | `dynamic_threshold` med (CV / migs) | `dynamic_profiled` med (CV / migs) | `adaptive` med (CV / migs) | Paired `adaptive / dyn_thresh` (`<1.0`) | Paired `adaptive / dyn_prof` (`<1.0`) |
|---|---:|---:|---:|---:|---:|
| `his` | `0.1632s` (0.066 / 6) | `0.1530s` (0.042 / 1) | **`0.0950s`** (0.043 / 1.5) | `0.5728` (`3/3`) | `0.6363` (`3/3`) |
| `lu` | `0.0886s` (0.036 / 4) | `0.0900s` (0.054 / 2) | **`0.0699s`** (0.032 / 1) | `0.7934` (`3/3`) | `0.7850` (`3/3`) |
| `map` | `0.0322s` (0.044 / 4) | `0.0309s` (0.060 / 3) | **`0.0267s`** (0.040 / 1) | `0.8669` (`3/3`) | `0.8656` (`3/3`) |
| `ocean` | `0.0884s` (0.056 / 5) | `0.0891s` (0.073 / 2.5) | **`0.0665s`** (0.029 / 1) | `0.7590` (`3/3`) | `0.7461` (`3/3`) |

A/B/A `A1` vs `A2` medians in `large` remained aligned (`his` `0.167s` vs `0.159s`, `lu` `0.089s` vs `0.088s`, `map` `0.031s` vs `0.033s`, `ocean` `0.089s` vs `0.088s` on `dynamic_threshold`), indicating low intra-session drift.

## 3. Artifacts Retained

- `medium/` and `large/` retain `comparative_manifest.json`, `comparative_samples.csv`, `comparative_summary.csv`, `comparative_summary.json`, `metrics_manifest.json`, `network_projections.csv`, `session_profile.json`, and `hardware_telemetry.log` (`3,232` samples in `medium`, `102` in `large`; max L4 temperature `66.0 °C`, max power `37.08 W`).
- Raw per-sample directories (`samples/`, ~133 MB uncompressed) are excluded from git history to avoid repository bloat.

## 4. Unverified Scope

- `his` outputs only an order-dependent checksum without a numerical reference comparison (`UNVERIFIED`).
- Single `WARN` session only (`cardiac` at `scale=large` and multi-node PBS cluster runs remain unverified).
