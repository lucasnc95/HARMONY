# HARMONY Colab Pre-Cluster Validation (virtual-cluster lab)

This directory contains the Colab "virtual cluster" laboratory for HARMONY
Pre-Cluster Validation: a single-node virtualized GPU (shared L4) environment
that runs real multi-rank MPI+OpenCL HARMONY workloads, captures robust measured
metrics, and then applies a deterministic post-measurement network-cost model to
produce *modeled* sensitivity projections. Measured and modeled data are kept
strictly separated, and no automatic better/worse verdict is ever issued.

All implementation in this directory is confined to `colab/`; the frozen runtime
core (`include/harmony/`, `src/`) and `benchmarks/` are never modified.

## Operational boundary (read first)

Pre-Cluster Validation runs on a **single-node virtualized Colab GPU** with a
**shared L4** (no MIG isolation) and **oversubscribed MPI ranks**. Results
validate functional correctness, stability, and relative behavior only. They:

- cannot substitute multi-node PBS/HPC cluster evaluation;
- do not support absolute cluster prediction, scalability, or speedup claims;
- are functional/relative only;
- make no unmeasured causal attribution.

Mode A modeled projections are conditional sensitivity ("given observed
decisions"), not counterfactual balancer behavior.

## Contents

| File | Purpose |
|------|---------|
| `bootstrap.sh` | Colab environment bootstrap (Open MPI, OpenCL headers/ICD, dev tools). |
| `build.sh` | Colab build entry (delegates to `./build.sh`). |
| `run_validation.sh` | Pre-Cluster Validation runner (Phases 1-4 + telemetry). |
| `run_comparative_benchmarks.sh` | Comparative baseline-vs-adaptive runner (Issue #40): smoke/full modes, filters, A/B worktrees, resume, telemetry, manifest. |
| `comparative_summary.py` | Schedule builder, summary aggregator, and `summary` mode (Issue #38). |
| `visualize_validation.py` | Parsing/summary helpers for validation and comparative artifacts. |
| `network_model.py` | Deterministic Hockney network projection model (Issue #39). |
| `metrics_extract.py` | Discover-first metrics extractor / normalizer (Issue #37). |
| `session_audit.py` / `session_audit.sh` | Session audit gate (Issue #36): inventory + microbenchmarks + GO/WARN/NO-GO. |
| `cluster_profiles.json` | Network profile presets (loopback_reference, lan_10g, lan_25g, ib_hdr, eth_congested + pessimistic variants). |
| `harmony_colab.ipynb` | Interactive Colab notebook walkthrough. |

## Usage

All commands run from the repository root. The runner plans and executes in a
`runs/colab_compare_<timestamp>/` directory (overridable with `--runs-dir`).

### Smoke mode (fast, minutes)

```bash
bash colab/run_comparative_benchmarks.sh --mode smoke --no-telemetry
```

Runs a tiny representative subset (`kneighbor` + `ocean`, ranks 1/2, policies
`off`/`dynamic_threshold`/`adaptive` on the candidate, `dynamic_threshold` on
the current ref), 2 repetitions. Because `n < 5`, statistics are reported with
`stats_limited=true` (median/min/max only; IQR/p95 omitted).

### Full mode

```bash
bash colab/run_comparative_benchmarks.sh --mode full \
    --workloads his,ocean,lu,map,cardiac,kneighbor,leanmd \
    --policies off,static_threshold,static_profiled,dynamic_threshold,dynamic_profiled,adaptive \
    --ranks 1,2,4 --repetitions 5 --scale small
```

Full matrix; default repetitions = 5. Filters `--workloads`, `--ranks`,
`--policies` control cost and avoid Colab timeouts.

### Cluster PBS parity mode (`--scale paper`)

```bash
bash colab/run_comparative_benchmarks.sh --mode full \
    --scale paper --workloads his,ocean,lu,map,cardiac \
    --policies off,static_threshold,static_profiled,dynamic_threshold,dynamic_profiled,adaptive \
    --ranks 1 --order aba --repetitions 3
```

`--scale paper` mirrors the double-precision domain sizes, iteration counts,
warm-up (`10`), rebalance interval (10% of iterations), threshold (`0.01`),
`--cpu-host-cores 1`, `--halo-sync overlap`, `--gather-final 0` / `--gather 0`,
`--impl harmony`, and `--stats-interval 0` used by `scripts/pbs/paper_cases.sh`,
`scripts/pbs/paper_run.sh`, and `scripts/pbs/adaptive_n*.pbs`. In live runs
without an explicit `--profiling-file`, the runner measures the migration
profile with `bin/migration_profiler` once and passes `--profiling-file` to both
`*_profiled` and `adaptive` policies. Individual overrides (`--precision`,
`--cpu-host-cores`, `--halo-sync`, `--gather-final`) are also available for all
scales.

### Resume (cross-session)

```bash
bash colab/run_comparative_benchmarks.sh --mode full --resume \
    --session-profile session_profile.json \
    --session-verdict GO --session-compatible true
```

`--resume` skips completed `(ref, workload, rank)` units. On resume, P0 is
revalidated and compared against the prior run's `session_profile.json`; if
`compatible_for_relative_compare=false`, resume is **blocked** unless
`--allow-cross-session` is explicitly passed (recorded in the manifest).

### Gate overrides

- `--allow-warn`: promote a WARN session verdict to GO (recorded in manifest).
  `NO-GO` (hard failures: no GPU, OpenCL/MPI unavailable, build failure) cannot
  be overridden.
- `--allow-cross-session`: allow resume across an incompatible session
  (recorded in manifest).

### A/B worktree reproduction (baseline ref)

```bash
bash colab/run_comparative_benchmarks.sh --mode full \
    --baseline-ref 4b53488899c8697c257f08fb3b22693da2b4c4ef \
    --current-ref master
```

The candidate (`HEAD`) runs the full policy matrix; the baseline ref (built in an
isolated temporary git worktree) runs `dynamic_threshold` only (official
baseline) plus optional `off`. Use `--full-matrix-both-refs` to run the full
matrix on both refs (opt-in). The manifest records ref, commit SHA, worktree
path, and binary hash per side for traceability.

### Dry run (plan only, no MPI)

```bash
bash colab/run_comparative_benchmarks.sh --dry-run --mode smoke
```

Writes `comparative_manifest.json` and prints the planned sample schedule without
invoking MPI or creating any worktree.

### Visible slots (rank detection)

Ranks are detected dynamically from visible vCPUs/slots (default: `os.cpu_count`,
overridable with `--visible-slots N`). Default set: `1` (policy-overhead check,
non-balancing), `2` (small/degenerate), and `4` when it fits without
oversubscription. `oversubscribed` is recorded per execution.

## Artifact layout

A run directory (`runs/colab_compare_<ts>/`) contains:

| Artifact | Meaning |
|----------|---------|
| `comparative_manifest.json` | Run manifest: run_id, refs (commit SHA/worktree/binary hash per side), matrix, node model, session verdict/gate flags, telemetry metadata, network-profiles ref, feedback-bias + boundary notes, missing_metrics. |
| `comparative_samples.csv` | **Measured** (`measured_real`): one row per real timed execution (`sample_id` unique) with identity + measured fields only. Never duplicated per network profile. |
| `network_projections.csv` | **Modeled** (`modeled`): one row per `(sample_id, profile_name)` with modeled fields only (`t_hockney_s`, `t_projected_s`, `t_delta_raw_s`, `clamped_to_zero`, ...). Never mutates measured samples. |
| `comparative_summary.json/.csv` | Aggregated stats by `(ref_side, workload, policy, ranks, device)` and by `(..., profile_name)` for projections: median/MAD/IQR/p95/min/max/n, `stats_limited` when `n < 5`, numeric deltas/ratios vs `dynamic_threshold` and vs current ref. **No winner/better/worse field.** |
| `hardware_telemetry.log` | Continuous GPU telemetry time series (single collector, no per-sample spawning). |
| `session_profile.json` | P0 session audit: inventory + microbenchmark samples + HEURISTIC_* + verdict. |
| `metrics_manifest.json` | Metrics normalization manifest with `missing_metrics` (no invented/ghost columns). |

### Measured vs. modeled separation

- `comparative_samples.csv` holds only **measured_real** values (real execution).
- `network_projections.csv` holds only **modeled** values (post-measurement Hockney
  projections), joined to samples via `sample_id`.
- `wall_real_s` is preserved intact in projections; it is never mutated.
- Projections are labeled `value_domain=modeled`; samples are `value_domain=measured_real`.
- No measured value is ever duplicated across network profiles.

## Mode A feedback-bias limitation

In Mode A, `adaptive` and `dynamic_threshold` make migration decisions reacting to
**real loopback/L4 contention**, not to the simulated network profile. Therefore:

- Network projections evaluate sensitivity **of observed runs**, not re-decided runs.
- Projections are **conditional sensitivity** ("given observed decisions"), not counterfactual balancer decisions.
- When exposed, algorithmic halo/exchange traffic (`B_halo_fixed`/`M_halo_fixed`) is separated from rebalancing traffic (`B_rebalance` = `bytes_moved_total`) in sensitivity outputs.

This limitation is disclosed in the manifest, the summary, and the notebook.

## B / M semantics and `asymmetry_ratio`

- **Hockney formula** (deterministic, no jitter multiplier): `t = latency_s * M + B / bandwidth_Bps`, with `latency_s = latency_us * 1e-6` and `bandwidth_Bps = bandwidth_GBps * 1e9`.
- **`B` / `M` semantics**: per-rank critical path by default. When only global totals exist, they are converted with a documented `P_comm` (`B = B_global / P_comm`, `M = M_global / P_comm`) and marked `comm_scope=global_estimated`; if unknown, `bytes_unknown`/`messages_unknown=true` and parametric sensitivity is emitted (`modeled_parametric`).
- **Traffic separation** (when exposed): `B_halo_fixed`/`M_halo_fixed` (algorithmic) vs `B_rebalance`/`M_rebalance` (bytes_moved_total).
- **`asymmetry_ratio`**: **informational-only in v1**. It is recorded per profile but does **NOT** multiply `t_hockney` (`ASYMMETRY_RATIO_MULTIPLIES_HOCKNEY = false`). It is not a formula input until implemented and documented consistently.

## Network profile presets and parameterization

Profiles live in `colab/cluster_profiles.json` and are editable/explicit:

- `loopback_reference` (default reference; assumed loopback fabric, increment 0 unless filled by a same-session MPI ping-pong measurement, in which case it is named `loopback_measured`);
- `lan_10g`, `lan_25g`, `ib_hdr` (nominal);
- `eth_congested` (cluster-degradation plausible);
- pessimistic variants: `lan_10g_pessimistic`, `lan_25g_pessimistic`, `ib_hdr_pessimistic`, `eth_congested_pessimistic`.

Each profile records `name, latency_us, bandwidth_GBps, asymmetry_ratio, variant, notes`. Variation is represented only as declared nominal/pessimistic variants — never as a `jitter_pct * k` multiplier. Reference profile is selected with `--network-profiles` / `--reference-profile`.

## Summary semantics

`comparative_summary.json/.csv` aggregates per `(ref_side, workload, policy, ranks, device)` and per `(..., profile_name)` for projections, reporting median/MAD/IQR/p95/min/max/n:

- `stats_limited=true` when `n < 5` (median/min/max only; IQR/p95 omitted).
- Numeric deltas/ratios vs `dynamic_threshold` (official baseline) and vs the current ref.
- Projections include `t_delta_raw_s` (signed) and `clamped_to_zero` awareness (`clamped_to_zero_count`, `clamped_to_zero_any`, `t_delta_raw_s_median`).
- **No `winner`/`better`/`worse` field anywhere** — all comparisons are numeric, for the researcher's own analysis.

## Pre-Cluster Validation boundary note

Single-node virtualized Colab GPU with a shared L4 and oversubscribed MPI ranks:
functional/relative only; no absolute cluster prediction; no substitution for
multi-node PBS/HPC evaluation; no scalability/speedup claims; no unmeasured
causal attribution. Mode A projections are conditional sensitivity, not absolute
cluster prediction.
