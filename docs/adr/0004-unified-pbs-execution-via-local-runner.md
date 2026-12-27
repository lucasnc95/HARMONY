# Unified PBS Execution via Local PBS Runner

To eliminate duplicated build, benchmark, and reporting logic between Google Colab and the HPC cluster, we unify Pre-Cluster Validation and cluster execution around the repository's unmodified `scripts/pbs/*.pbs` batch jobs via a lightweight **Local PBS Runner** (`scripts/pbs/qsub_local.sh`). This decision supersedes [ADR-0002](0002-colab-pre-cluster-validation.md) while keeping the C++ runtime core (`include/harmony/` and `src/`) frozen against `tests/core_freeze_manifest.json`.

## Status

accepted

## Context

Under ADR-0002, Google Colab Pre-Cluster Validation maintained a parallel stack of Colab-specific build scripts, runners, telemetry collectors, and summary tools under `colab/`. Over time, that parallel stack diverged from the cluster scripts in `scripts/pbs/`:

- Changes to build targets, workload parameters, or report formats had to be mirrored across two separate harnesses.
- Sixteen retired `colab/` scripts, notebooks, and tools (and ten associated test suites) duplicated functionality already provided by `./build.sh all`, `scripts/pbs/*.pbs`, `scripts/pbs/paper_stats.sh`, and `tools/harmony_plot.py`.
- Three cluster PBS scripts (`job_harmony_super.pbs`, `job_harmony_balance_modes.pbs`, `job_harmony_erad_hwtopolb.pbs`) lived at the repository root rather than alongside the rest of the PBS suite in `scripts/pbs/`.

Developers need a single, faithful execution path where the exact `.pbs` scripts submitted on the HPC cluster run unchanged on a single-node GPU host (such as Google Colab L4 or a local Linux workstation) prior to queue submission.

## Decision

We unify Pre-Cluster Validation and cluster execution under `scripts/pbs/` and reduce `colab/` to a thin bootstrap and notebook layer:

1. **Content-Based Core Runtime Freeze**:
   - The runtime core in `include/harmony/` and `src/` remains frozen against per-file SHA-256 hashes in `tests/core_freeze_manifest.json`, verified by `python3 tests/check_core_freeze.py` inside `tests/check_invariants.sh` independent of Git commit ancestry.

2. **Consolidated PBS Scripts under `scripts/pbs/`**:
   - All three root PBS scripts (`job_harmony_super.pbs`, `job_harmony_balance_modes.pbs`, `job_harmony_erad_hwtopolb.pbs`) are relocated into `scripts/pbs/` alongside `paper_*.pbs` and `stats_*.pbs`.
   - The `adaptive` balancing mode, optional pre-execution check (`CHECK=1`), and migration profile reuse are unified directly into `scripts/pbs/paper_run.sh` (and sorted in `scripts/pbs/paper_stats.sh`), retiring the duplicate standalone `adaptive_n{1,2,3}.pbs` scripts so all balance modes dispatch identically via `paper_n{1,2,3}.pbs` (`-v CONFIGS=adaptive`).
   - No `.pbs` batch scripts remain at the repository root.

3. **Local PBS Runner (`scripts/pbs/qsub_local.sh`)**:
   - Interprets standard `#PBS` directives and CLI options (`-v`, `-N`, `-o`, `-j`, `-l` for `select=` and `walltime=`, `--enforce-walltime`, `--`, `-h`/`--help`).
   - Creates a temporary single-host `PBS_NODEFILE` populated with `localhost` slots matching the requested process count and cleans it up on exit.
   - Defaults `ONE_RANK_PER_NODE=0` and `MODULES=""` (unless explicitly provided via `-v` or the caller environment) so `scripts/pbs/job_env.sh` skips cluster Lmod calls.
   - Constructs `LAUNCHER="mpirun --oversubscribe -np <N>"`, adding `--allow-run-as-root` conditionally when executing as root (e.g., inside Colab containers).
   - Ignores `walltime` by default and supports opt-in enforcement via `--enforce-walltime` using `timeout`.
   - Streams combined stdout/stderr synchronously through `tee` to the resolved log file.

4. **PBS Script Adaptations for `job_env.sh` and Local Execution**:
   - `scripts/pbs/paper_run.sh` supports `CONFIGS=adaptive`, optional `CHECK=1` (`CHECK_ITERATIONS=20`) pre-execution verification, and reuse of existing `results/paper/profiles/<scenario>.txt` profiles before running `migration_profiler`.
   - `scripts/pbs/run_benchmark_job.sh` adapts `make_nodefile` to support uniform local 8-slot hostfiles and `launcher_for_subset` to rewrite `-np` for `-np 2`, `4`, and `8` subsets when using the Local PBS Runner.
   - `scripts/pbs/rank_wrapper.sh` restricts `--monitor` telemetry capture (GPU CSV, CPU CSV, and busiest-process snapshots) to local rank 0 per host (`OMPI_COMM_WORLD_LOCAL_RANK`, `PMIX_LOCAL_RANK`, `PMI_LOCAL_RANK`, `MPI_LOCALRANKID`, `MV2_COMM_WORLD_LOCAL_RANK`).

5. **Minimal `colab/` Surface and Preserved Historical Data**:
   - `colab/bootstrap.sh` installs Open MPI, OpenCL headers, ICD loader, and `clinfo`, enables OpenCL CPU (`pocl-opencl-icd`) alongside the physical NVIDIA OpenCL GPU by default (opt-out via `--no-cpu-opencl`, `--gpu-only`, or `COLAB_ENABLE_CPU_OPENCL=0`), and installs a `qsub` shim on `PATH` (default `/usr/local/bin`, configurable via `QSUB_SHIM_DIR`) delegating to `scripts/pbs/qsub_local.sh`.
   - `colab/harmony_colab.ipynb` is rewritten as a minimal, linear 7-section notebook: operational boundary, repository clone/pull, `colab/bootstrap.sh`, `./build.sh all`, Google Drive persistence via a `results` symlink, parameterized `qsub scripts/pbs/<job>.pbs` submission, and result inspection with `scripts/pbs/paper_stats.sh` and `tools/harmony_plot.py`.
   - `colab/runs_l4_s1/` is preserved intact as recorded historical evidence from L4 Session 1.
   - The sixteen retired `colab/` scripts, notebooks, and tools (`HARMONY_benchmarks.ipynb`, `METRICS_SCHEMA.md`, `README.md`, `build.sh`, `cluster_profiles.json`, `comparative_summary.py`, `metrics_extract.py`, `network_model.py`, `opencl_microbench.c`, `run_comparative_benchmarks.sh`, `run_validation.sh`, `session_audit.py`, `session_audit.sh`, `session_audit_colab.ipynb`, `telemetry_collector.py`, `visualize_validation.py`) and ten obsolete test suites are removed.

## Consequences

- **Single Execution Path**: Local workstations, Google Colab, and the HPC cluster share the same `./build.sh all` build, the same `scripts/pbs/*.pbs` jobs, and the same post-processing tools (`scripts/pbs/paper_stats.sh`, `tools/harmony_plot.py`, `benchmarks/analyze_super_matrix.py`).
- **Explicit Operational Boundary**: Pre-Cluster Validation on Google Colab L4 executes on a single-node virtualized GPU with MPI ranks oversubscribed on one host. It validates compilation, driver discovery, functional behavior, and operational parity, but **cannot substitute multi-node HPC cluster speedup measurements, interconnect latency evaluations, or scaling claims**. Authoritative performance and scaling evidence remains governed by physical multi-node PBS cluster executions ([ADR-0001](0001-non-invasive-pbs-super-job.md)).
- **Smaller Maintenance Surface**: Retiring duplicate scripts and obsolete tests keeps Layer 2 tooling concise and aligned with the frozen core runtime (`include/harmony/` and `src/`).
- **Offline Test Coverage**: The unified path is verified offline by `tests/test_qsub_local.py`, `tests/test_pbs_jobs_local.py`, `tests/test_rank_wrapper.py`, `tests/test_colab_bootstrap.py`, `tests/test_colab_notebook.py`, and `tests/test_docs_consistency.py`.
