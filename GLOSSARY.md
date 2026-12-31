# HARMONY Heterogeneous Balancing and Cluster Evaluation

Domain model and ubiquitous language for HARMONY's dynamic load balancing, OpenCL GPU execution, and HPC PBS cluster evaluation.

## Cluster Evaluation and Validation

**Super Job**:
A single-allocation PBS batch script that executes the complete variance evaluation matrix, hardware telemetry, and post-processing without modifying core C++ source files.
_Avoid_: Orchestrator, multi-stage pipeline, mega job, bot

**Unprofiled Repetition**:
A benchmark run executed without active profilers or invasive tracing hooks, used exclusively for representative wall-clock timing samples.
_Avoid_: Profiled run, traced sample, benchmark pass

**Rotated Matrix**:
An experimental schedule that systematically alternates algorithm execution order and permutes seed sequences across repetitions to decouple seed bias from thermal or run-order effects.
_Avoid_: Random matrix, shuffle run

**A/B/A Test**:
A sequential execution of `ERAD -> HWTOPOLB -> ERAD` under identical seed and warmed hardware conditions to isolate algorithmic perturbation from state drift.
_Avoid_: Sandwich test, back-to-back run, repeat probe

**Preflight Verification**:
A fast check of OpenCL GPU discovery and MPI halo communication executed immediately at job start to fail fast before launching benchmark workloads.
_Avoid_: Smoke test suite, sanity check

**Historical Evidence**:
The immutable raw CSVs, logs, and metadata recorded from the initial cluster run on compute nodes 1-0 and 1-1.
_Avoid_: Legacy logs, old runs

**Pre-Cluster Validation**:
An optional verification run in a single-node GPU environment (such as Google Colab or a local Linux workstation) that executes the repository's PBS batch jobs via the Local PBS Runner prior to HPC cluster submission.
_Avoid_: Cloud cluster, Colab benchmark, production run

**Local PBS Runner**:
A lightweight local execution layer that interprets PBS directives and sets up a synthetic single-host PBS environment so cluster `.pbs` jobs run unmodified without a PBS batch scheduler daemon.
_Avoid_: Colab runner, fake PBS, cluster emulator

## Adaptive Load Balancing

**Balance Window**:
A contiguous span of simulation steps over which per-device execution and halo activity are accumulated to inform a repartitioning decision.
_Avoid_: Polling slice, measurement epoch

**Coherence Horizon**:
The expected future span of steps over which the currently observed workload regime persists, bounding how far per-step balancing savings can be amortized.
_Avoid_: Payback horizon, infinite horizon

**Marginal Elasticity**:
The local sensitivity of a partition's normalized step cost to a change in its assigned domain slice, separating concentrated boundary work from average partition throughput.
_Avoid_: Boundary stiffness, local throughput slope

**Device Pruning**:
The reversible assignment of zero domain elements to a device whose boundary communication and synchronization tax exceeds its offloaded compute contribution.
_Avoid_: Device eviction, permanent drop

**Critical Migration Path**:
The bottleneck data-transfer volume across a domain repartition, accounting for both inter-rank network traffic and intra-node device-to-device copies on the most heavily loaded rank.
_Avoid_: Bottleneck byte sum, network-only cost

**Secant Damping**:
A parameter-free fixed-point relaxation rule that scales a device's partition adjustment inversely to an opposing jump in apparent device capacity caused by cache or memory-hierarchy cliffs.
_Avoid_: Fixed beta factor, arbitrary under-relaxation

**Exposed Halo Overhead**:
The portion of boundary halo transfer and synchronization time that is not hidden behind overlapped interior partition computation and directly extends step duration.
_Avoid_: Raw halo volume, unmasked halo latency
