# Comparative Sample Metrics Schema

`comparative_samples.csv` is the normalized measured-data artifact for comparative
Pre-Cluster Validation. Its schema was frozen after the discovery pass inspected
the real artifact fields emitted by `his`, `ocean`, `lu`, `map`, `cardiac`,
`kneighbor`, and `leanmd`. One row is one real, timed execution; untimed warm-up
is excluded. Every `sample_id` is unique.

The schema contains identity fields and measured or directly derived fields only.
It does not contain network-cost projection fields; those belong in a separate
artifact. Missing measured values are written as `NA`. They are also listed in
`metrics_manifest.json` under `missing_metrics.by_sample` and
`missing_metrics.by_workload`. No value is invented to fill a gap.

`metrics_extract.py discover --inputs-root DIR --output metrics_discovery.json`
classifies each metric per workload as `available` (reported directly),
`derivable` (computed only from emitted real fields), or `unavailable` (no real
source observed). `metrics_extract.py normalize --inputs-root DIR --manifest
comparative_manifest.json --csv comparative_samples.csv --manifest-out
metrics_manifest.json` emits the CSV and manifest.

## Frozen columns

| Column | Meaning |
|---|---|
| `sample_id` | Unique identifier from the comparative manifest. |
| `workload` | Frozen workload name from the comparative manifest. |
| `phase` | Manifest phase; only `timed` executions are emitted. |
| `timed` | `true` for a measured execution; warm-up rows are omitted. |
| `variant` | Compared build side from the comparative manifest. |
| `git_ref` | Ref label associated with the compared build side. |
| `policy` | Balancing policy requested for the execution. |
| `algo` | Balance algorithm; scientific examples use `default`. |
| `ranks` | MPI rank count from the comparative manifest. |
| `device` | OpenCL device selector from the comparative manifest. |
| `order_mode` | Repetition order from the comparative manifest. |
| `repetition` | Repetition index from the comparative manifest. |
| `aba_slot` | A/B/A Test slot when that order is used; empty otherwise. |
| `seed` | Deterministic seed from the comparative manifest. |
| `run_index` | Execution index from the comparative manifest. |
| `wall_time_s` | Workload timing-window duration in seconds: `execution_report.run.wall_s`, `report.csv` `#run.wall_s`, or benchmark log `total_time_s`. |
| `loop_time_s` | Benchmark log loop duration in seconds; `NA` for workloads that do not emit it. |
| `peak_step_time_s` | Largest observed per-step or sampled per-iteration time in seconds: raw step times when emitted, otherwise real interval or balancing iteration times. It is a sampled maximum, not a full trace when raw steps are absent. |
| `migration_count` | Applied balancing operations from `balancing_applied`, applied report rows, or benchmark `num_rebalances`. |
| `bytes_moved` | Migration bytes reported by `bytes_migrated` or `bytes_moved`; `NA` when no real source is present. |
| `migration_time_s` | Migration time in seconds from the execution report or applied balancing rows. |
| `verification_status` | `PASS`, `FAIL`, or `UNVERIFIED` from the observed exit code, application result, and log markers. |
| `verification_detail` | Measured verification result text and exit-code context; `NA` when none was emitted. |
| `exit_code` | Process exit code observed by the runner metadata. |
