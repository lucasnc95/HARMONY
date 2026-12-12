# HARMONY

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lispz1610/HARMONY/blob/feature/migrate-to-upstream-harmony/colab/harmony_colab.ipynb)

An abstraction layer over **OpenCL + MPI** that runs OpenCL kernels on a
heterogeneous cluster (CPUs, GPUs and accelerators on several nodes) with
**automatic load balancing**.

You write ordinary OpenCL kernels and describe the data and what each kernel
reads and writes; the runtime (namespace `harmony`):

- discovers the OpenCL devices of every MPI rank;
- partitions a 1D domain among all devices;
- runs several kernels per step, concurrently when they do not depend on each other;
- exchanges halos between neighbouring partitions only when needed, with every
  message in flight at once and overlapped with the computation of the interior;
- measures the time of each device and redistributes the data when it pays off;
- gathers the result on rank 0;
- measures the time of every phase and writes a standard log and report for
  every application.

## Repository layout

```
build.sh               builds the library and the tools
bsbash/                build functions (incremental compilation, MPI/OpenCL detection)
include/harmony/       public API
  types.hpp              types: FieldSpec, KernelBinding, HaloSpec, ExecutionStep, AutoBalancePolicy, ...
  runtime.hpp            harmony::Runtime and the builders (bind / step)
src/                   library (libharmony.a)
  build.sh               list of library sources
  runtime.cpp            public API facade
  runtime_impl.hpp       declaration of Runtime::Impl (private)
  impl/                  implementation, one file per responsibility
    devices.cpp            MPI, device discovery, OpenCL queues
    resources.cpp          fields (buffers) and kernels
    partitioning.cpp       domain decomposition, loads <-> partitions
    execution.cpp          execute(): invocations, queues, full/interior/border phases
    events.cpp             dependencies between commands, kernel statistics, synchronization
    communication.cpp      chunked MPI transfers and gather()
    halo.cpp               halo exchange between neighbouring partitions
    redistribution.cpp     data migration after a repartition, rebalance_to()
    balancing.cpp          balancing policies (threshold and profiled)
    timing.cpp             per-phase timers and the timing report (data)
    logging.cpp            run header, balancing log, summary and CSV report
  detail/                internal helpers (errors, load math, tables)
tools/migration_profiler/  measures the migration cost (profiled policies)
tools/topo_probe/          measures PCIe and MPI latency/bandwidth (JSON output)
benchmarks/                kNeighbor, LeanMD, Super Job matrix runner, telemetry probe, and analyzer
colab/                     optional Google Colab Pre-Cluster Validation scripts and notebook
examples/                  standalone applications, each with its own build.sh
  quickstart_stencil1d/  minimal example, checked against the CPU
  multi_kernel/          three kernels per step, checked against the CPU
  cardiac_tissue/        cardiac tissue with a ToR-ORd-like cell model, 2 kernels per step + VTK snapshots
  his/                   Human Immune System simulation (3D mesh) + VTK snapshots
  stencil2d/             2D stencils and a map kernel (ocean, lu, map): HARMONY vs. hand-written MPI+OpenCL
  run_checks.sh          builds and checks every example
tests/                     C++ unit/preflight tests (tests/bin/test_*), Python harnesses, and check_invariants.sh
docs/adr/                  Architectural Decision Records (Super Job & Pre-Cluster Validation)
job_harmony_super.pbs      single-allocation PBS Super Job batch script
GLOSSARY.md                domain ubiquitous language and prohibited synonyms
CODING_STANDARDS.md        frozen core invariants, artifact names, and review standards
```

## Requirements

- C++17 compiler with an MPI wrapper (`mpicxx`, `mpic++`; MPICH or Open MPI)
- OpenCL 1.2+ (headers and ICD loader) and at least one driver/device
- bash

## Building

```bash
./build.sh
```

Produces `lib/libharmony.a`, `bin/migration_profiler`, and `bin/topo_probe`. The build is
incremental: only what changed (sources, included headers or flags) is
recompiled.

```
Usage: ./build.sh [options] [targets]

Targets (default: lib tools):
  lib        static library lib/libharmony.a
  tools      bin/migration_profiler and bin/topo_probe
  benchmarks bin/kneighbor and bin/leanmd (needs lib)
  examples   builds every example with its own build.sh (needs lib)
  tests      builds C++ tests into tests/bin/ with tests/build.sh (needs lib)
  all        builds lib, tools, benchmarks, examples and tests
  install    copies include/ and lib/ to the prefix given with -p
  clean      removes build/, lib/, bin/, examples/*/bin/ and tests/ build output

Options:
  -r         release build (default): -O3
  -d         debug build: -O0 -g
  -j N       parallel compilations (default: number of cores)
  -p DIR     installation prefix for "install"
  -q         quiet: only errors
  -v         verbose: print every command
  -h         this help
```

Environment variables: `MPICXX` (MPI wrapper), `OPENCL_INCLUDE_DIR` (directory
with `CL/cl.h`), `OPENCL_LIBRARY_DIR` (directory with `libOpenCL.so`),
`CL_TARGET_OPENCL_VERSION` (default 300) and `EXTRA_CXXFLAGS`.

OpenCL is searched in the default paths and in common locations
(`/usr/local/cuda`, `/opt/rocm`, ...). The flags found are written to
`lib/harmony_config.sh`, which the `build.sh` of every example (or of your own
application) reads to use the same compiler and OpenCL. When the OpenCL
library is outside the default paths, its directory is stored in the
executable (rpath), so `LD_LIBRARY_PATH` is not needed.

For example, with a specific MPI wrapper and OpenCL installation:

```bash
MPICXX=/path/to/mpi/bin/mpic++ \
OPENCL_INCLUDE_DIR=/path/to/opencl/include \
OPENCL_LIBRARY_DIR=/path/to/opencl/lib \
./build.sh
```

To install elsewhere (headers + library):

```bash
./build.sh -p $HOME/opt/harmony install
```

## Using the API

`bind(...).arg(...)` binds the arguments of a kernel, and
`step(...).invoke(...).with_halo_exchange(...).with_balance(...)` builds one
iteration.

```cpp
#include <harmony/runtime.hpp>

int main(int argc, char** argv) {
    auto runtime = harmony::Runtime::create(argc, argv);       // initializes MPI
    runtime.discover_devices({harmony::DeviceKind::all, 0});   // every device of every rank
    runtime.set_partition({n, 1, sizeof(float), 1});           // n elements of one float

    auto u = runtime.create_field({"u", n, 1, sizeof(float), harmony::BufferUsage::read_write, host_u.data(),
                                   harmony::RedistributionDependency::proportional});
    // ... v, g, e in the same way
    auto gradient = runtime.create_kernel({"kernels.cl", "gradient", ""});
    auto update   = runtime.create_kernel({"kernels.cl", "update", ""});
    auto energy   = runtime.create_kernel({"kernels.cl", "energy", ""});

    auto bind_gradient = runtime.bind(gradient)
        .arg(0, u, harmony::Access::read)
        .arg(1, g, harmony::Access::write)
        .arg(2, n)
        .build();
    auto bind_update = runtime.bind(update)
        .arg(0, u, harmony::Access::read)
        .arg(1, g, harmony::Access::read)
        .arg(2, v, harmony::Access::write)
        .arg(3, c)
        .arg(4, n)
        .build();
    auto bind_energy = runtime.bind(energy)
        .arg(0, u, harmony::Access::read)
        .arg(1, e, harmony::Access::write)
        .arg(2, n)
        .build();

    harmony::ExecutionStep step = runtime.step("advance")
        .invoke(bind_gradient)
        .invoke(bind_update)
        .invoke(bind_energy)
        .with_halo_exchange(harmony::HaloSpec{1, {u, g}})      // width 1, fields u and g
        .with_halo_sync(harmony::HaloSync::overlap)
        .with_balance(harmony::AutoBalancePolicy{
            harmony::BalanceMode::dynamic_profiled,
            100,                     // interval
            0.0f,                    // threshold (threshold modes)
            iterations,              // total_iterations (profiled modes)
            "profiling_results.txt", // profiling_file (profiled modes)
            10                       // warmup: probe at iteration 10; attempts at 100, 200, ...
        })
        .tag_field(v, harmony::StepFieldRole::rebalance_source)  // optional
        .synchronize_at_end(false)
        .build();

    runtime.set_run_info({"my_app", {{"Elements", std::to_string(n)}}});  // run header

    runtime.start_timing();
    for (int it = 0; it < iterations; ++it) runtime.execute(step);   // usually alternates u <-> v
    runtime.stop_timing();

    runtime.gather(v, result.data(), n * sizeof(float));              // whole field on rank 0
    runtime.add_result("Max value", "...");                           // shown in the summary
    runtime.print_timing_report();                                    // summary on rank 0
}
```

Concepts:

- **Field**: a distributed buffer of `global_elements` elements. Every device
  keeps a full-size replica but only updates its own partition (+ halos).
  `RedistributionDependency::proportional` means the field follows the
  partition; `none` means replicated data (e.g. parameters), which can only be
  read.
- **Partition**: boundaries are always multiples of `granularity` (e.g. one XY
  plane of a 3D mesh).
- **KernelBinding** (`runtime.bind(kernel)`): a kernel and its arguments.
  - `arg(i, field, access)`: a field and how the kernel uses it:
    `Access::read`, `Access::write` (overwrites the whole partition) or
    `Access::read_write`;
  - `arg(i, field)`: without an explicit access the runtime uses `read` for
    replicated fields and for fields with a halo exchange in the step, and
    `read_write` (the most conservative) otherwise;
  - `arg(i, value)`: a scalar (int, float, trivially copyable struct, ...).
- **ExecutionStep** (`runtime.step(name)`): one iteration.
  - `invoke(binding, geometry)`: one kernel; several `invoke` calls = several
    kernels, in program order. `LaunchGeometry{global_offset, global_size,
    local_size}` is optional; `global_size` must be 0 or the number of
    elements of the partition (each device runs only its own part);
  - `with_halo_exchange(HaloSpec{width, {fields}})`: fields whose borders the
    kernels read. May be called several times for different widths;
  - `with_halo_sync(HaloSync)`: what happens right before the halo exchange;
  - `with_balance(AutoBalancePolicy{...})`: balancing policy;
  - `tag_field(field, StepFieldRole::rebalance_source)`: fields moved when the
    division changes. Without any `tag_field`, every proportional field of the
    step is moved;
  - `synchronize_at_end(bool)`: wait for the devices at the end of the step
    (default `false`, which keeps computation and communication overlapped).
- **DeviceSelection** (`discover_devices({kind, max_devices_per_rank,
  kernel_queues, cpu_host_cores})`): which devices are used,
  how many independent kernel queues each one gets (default 4) and how many
  cores of each CPU device are left free for the MPI process (default 0; the
  CPU device then becomes an OpenCL sub-device with the remaining cores).

### Several kernels per step

A step is an **ordered list of `invoke`s**, and every field argument declares
its access. The result is always the same as running the kernels one after
another, in the written order; concurrency is an optimization of the runtime.
From the accesses and the `HaloSpec`s the runtime derives:

| What | How |
|---|---|
| **Dependencies** | read-after-write, write-after-read and write-after-write, per field and per device, enforced with OpenCL events |
| **Concurrency** | each device has several kernel queues (`DeviceSelection::kernel_queues`, default 4). A kernel that depends on an earlier kernel of the step goes to that kernel's queue; an independent one goes to the next queue and runs at the same time. In the example above, `update` waits for `gradient` (it reads `g`), and `energy` runs concurrently with both |
| **When to exchange halos** | a field's halo becomes stale when the field is written and is exchanged only when a later kernel reads it (field listed in a `HaloSpec`), once. In the example, `u` is exchanged before `gradient` and `g` before `update`, with no explicit call |
| **What to migrate** | the fields tagged with `tag_field(..., rebalance_source)`; without tags, every proportional field used by the step |

Rules checked by `execute()` (error with a clear message):

- replicated fields (`none`) cannot be written;
- a field with a halo exchange cannot be `read_write` in the same kernel, nor
  read with a halo by a kernel that also writes it (the neighbours would read
  values already changed); use two buffers;
- `LaunchGeometry::global_size` must be 0 or the number of elements.

Limitations: all kernels of a step traverse the same partitioned domain (one
work-item per element), and a `write` must write every element of the
partition. Every device keeps the whole domain of each field in one OpenCL
buffer, so each field must fit in the largest buffer of the smallest device
(`CL_DEVICE_MAX_MEM_ALLOC_SIZE`; on NVIDIA usually 1/4 of the memory). The
device table of the run header shows it ("Max buffer"), and HARMONY warns
when a field does not fit.

Partition boundaries are multiples of `PartitionSpec::granularity`. When the
granularity divides 256, they are also multiples of 256, so every partition
except the last is a whole number of work-groups. Kernels without
`LaunchGeometry::local_size` run in work-groups chosen once per kernel and
device (the largest multiple of the preferred work-group size multiple up to
256 and to the kernel's limit); the elements that do not fill a whole group
run as one smaller work-group. Performance therefore does not depend on the
partition sizes produced by load balancing.

## Halo exchange

A kernel that needs an out-of-date halo runs in three phases per partition
(`run_interior_phase`, `exchange_halo_set`, `run_border_phase`): **interior**
(no neighbour data), **halo exchange** and **borders**. Without a pending
halo it runs at once. The exchange processes every message of every field and
every pair of neighbours together:

1. every `MPI_Irecv` is posted first;
2. every device read is enqueued at once; between devices of the same rank
   and the same OpenCL context the copy happens on the device
   (`clEnqueueCopyBuffer`, without the host);
3. each `MPI_Isend` starts as soon as its read finishes;
4. each received halo is written to its device as soon as it arrives
   (`MPI_Waitany`);
5. finally, the sends and the writes are waited for.

The interior never waits for the exchange (it does not read the ghost
region); the borders depend on the halo writes through OpenCL events. Halo
messages use their own MPI communicator.

The synchronization before the exchange is chosen per step (`with_halo_sync(...)`):

| `HaloSync` | Behaviour |
|---|---|
| `overlap` (default) | the exchange happens while the interior is computed |
| `local` | waits for the devices of the rank to finish the interior first |
| `global` | `local` + `MPI_Barrier`: every rank starts the exchange together |

In the examples: `--halo-sync overlap|local|global`.

## Timing

Measuring adds no synchronization: CPU times are read with `MPI_Wtime` and
device times come from OpenCL profiling events, so the overlap between
computation and halo exchange is unchanged.

- `start_timing()` and `stop_timing()` are collective and delimit the measured
  interval. `stop_timing()` returns the wall time of the slowest process and
  freezes the counters: whatever comes later, such as `gather()`, is not in the
  report.
- `timing_report()` (collective) returns the measurements (`TimingReport`).
- `print_timing_report()` (collective) prints the summary on rank 0.
- `write_timing_report(path)` (collective) writes the same data as CSV.

CPU times of each MPI process are **exclusive**: when a phase starts inside
another one, the outer phase is paused, so the phases of a process add up to
the wall time. For each device, compute + transfers + idle also add up to the
wall time; concurrent kernels are counted once.

## Log reference

HARMONY produces the whole log of a run; applications describe themselves
with `set_run_info()` and report their results with `add_result()`. Rank 0
writes to standard output:

1. the **run header**, before the first `execute()`;
2. one **balancing entry** per load-balancing decision (`set_verbose(false)`
   omits them);
3. the **statistics** of the last interval, when `set_statistics_interval(n)`
   is set: every `n` iterations and after every balancing decision (warm-up
   probe included), whatever the balancing policy;
4. the **summary**, printed by `print_timing_report()`.

Warnings go to standard error with the prefix `[HARMONY] warning:`.

### Run header

| Section | Content |
|---|---|
| Application | the parameters given with `set_run_info()`, in order |
| Execution | MPI processes, devices, domain size and granularity, data held by each device, first step (name and kernels), halo exchanges (width and fields), halo synchronization, load-balancing policy, warm-up probe, balancing schedule, threshold or migration profile |
| Devices | per device: global index, MPI rank, host, type, compute units, global memory, largest buffer (`CL_DEVICE_MAX_MEM_ALLOC_SIZE`), initial partition (elements and share) and name |

### Balancing entry

```
[HARMONY] Iteration <i> | <Warm-up probe | Balancing <n>> (<policy>) | <applied | kept> | <reason>
          Time per iteration: <t> measured over <w> iterations, <t'> <predicted | with the proposed division>
          <device table>                                              (if applied)
          Migration: <bytes> in <time> | Decision: <time>          (if applied)
```

- **Time per iteration**: kernel time per iteration of the slowest device in
  the measured window (the iterations since the previous decision), and the
  same quantity predicted for the proposed division, assuming each device
  keeps its measured throughput.
- **Reason**: threshold policies, `change <d> >= threshold <t>` (L2 distance
  between the current and the proposed cumulative loads); profiled policies,
  `gain <g> > cost <c> (<n> iterations left)` (time saved until the end of the
  run against the predicted migration cost).
- **Device table**: kernel time per iteration in the window, elements and
  share before and after; `slowest` marks the device that sets the time of
  the step.
- **Decision**: CPU time spent computing the decision; waits for queued
  kernels and for other processes are reported in their own phases.

### Statistics

```
[HARMONY] Statistics | iterations <a> to <b> of <n> | <interval | balancing | warm-up probe> | <t> (<t/i> per iteration) | elapsed <e>
          <tables>
```

`Runtime::set_statistics_interval(n)` (`--stats-interval n` in the examples)
prints the statistics every `n` iterations and after every balancing
decision, with or without load balancing. Every block covers only the
iterations since the previous one, so consecutive blocks show how the run
changes: a balancing decision closes an interval, and the next block shows
the run with the new division. Percentages are of the duration of the
interval. Printing is collective: it waits for the queued commands of every
device, and its cost appears as `Statistics` in the process table. The
summary shows the same tables for the whole run.

| Table | One row per | Content |
|---|---|---|
| Processes | MPI process | exclusive phases of its CPU: launching kernels, waiting for devices, preparing halos, MPI waits (halo, migration, balancing, barriers), migration, balancing decisions, gather, statistics and time outside HARMONY (they add up to the elapsed time), and peak resident memory |
| Devices | device | elements and share of the domain; exclusive activities of the device: kernels, halo copies, migration copies, gather copies, other copies and idle time (they add up to the elapsed time); kernel time per iteration |
| Kernels | kernel and device | launches, total and mean duration, share of the elapsed time |
| Copies | kind of copy and device | count, volume, total and mean duration, bandwidth; kinds: halo read, halo write, halo device-to-device copy, migration read and write, gather read |
| Command queues | device | commands completed and their time in the queue (enqueue to start, including the wait for the commands they depend on): mean, maximum and total |
| MPI traffic | MPI process | halo messages and bytes sent and received, migration and gather bytes |

Device times come from OpenCL profiling events. Commands that overlap are
counted once in the exclusive activities, with priority to kernels, then
halo, migration, gather and other copies. A device with a large idle time
waits for the slowest device, for MPI or for its host process.

### Summary

| Section | Content |
|---|---|
| Run | wall time, iterations, load-balancing totals |
| Critical path | the MPI process that drives the device with the most kernel time, with its wall time split into exclusive parts: `Kernels` (kernel time of that device), `OpenCL other` (rest of the time blocked in OpenCL: launches, copies, driver latency), `Halo` (preparing halo copies), MPI waits (`MPI halo`, `MPI migration`, `MPI balancing`, `MPI barriers`), `Migration`, `Balancing`, `Gather` and `Outside` (time outside HARMONY calls) |
| Statistics | the tables of the statistics for the whole run (processes, devices, kernels, copies, command queues, MPI traffic) |
| Load balancing | every decision (time per iteration measured and predicted, data moved, migration and decision time, reason) and the share of each device after every applied change |
| Results | the values given with `add_result()` |

MPI time is time spent waiting for messages and collectives. A process that
reaches a halo exchange or a balancing collective before its neighbours waits
there, so MPI time on a fast process usually measures the time it waits for
the slowest one.

### CSV report

`write_timing_report(path)` writes one row type per line, each preceded by a
header line starting with `#`: `run`, `timeline` (critical path), `device`
(exclusive activities and command queues), `kernel`, `copy`, `process`
(phases and MPI traffic), `balance`, `progress_device`, `progress_process`,
`progress_kernel` and `progress_copy` (the statistics of every interval
printed during the run: first and last iteration, trigger, start and
duration) and `result`.

### Example

HIS, 8 × 8 × 40 points, 2 MPI processes, warm-up probe at iteration 10,
dynamic threshold balancing every 50 iterations, statistics every 50
iterations:

```
====================================================================================================
HARMONY  his
====================================================================================================
Application
  Mesh                    8 x 8 x 40 points
  Cell types              8 per point
  Precision               float
  Iterations              100
Execution
  MPI processes           2
  Devices                 2
  Domain                  2,560 elements, granularity 64
  Data per device         160.0 KiB (3 fields)
  Step                    his-step-a-from-b: ProcessarPontos
  Halo exchange           64 elements: malha_b
  Halo synchronization    overlap
  Load balancing          dynamic threshold
  Warm-up probe           iteration 10
  Balancing schedule      every 50 iterations
  Threshold               0.05
Devices
  Dev  Rank  Host  Type  Compute units   Memory  Max buffer  Elements   Share  Name
  ---  ----  ----  ----  -------------  -------  ----------  --------  ------  ------------------------------------
  0    0     vm    CPU               4  3.1 GiB     1.0 GiB     1,280  50.0 %  cpu-skylake-avx512-Intel(R) Xeon(...
  1    1     vm    CPU               4  3.1 GiB     1.0 GiB     1,280  50.0 %  cpu-skylake-avx512-Intel(R) Xeon(...
====================================================================================================
[HARMONY] Iteration 10 | Warm-up probe (dynamic threshold) | applied | change 0.1 >= threshold 0.05
          Time per iteration: 194.8 us measured over 10 iterations, 179.9 us predicted
          Dev  Type  Name                                  Kernel time/iteration  Elements before  Elements after  Share before  Share after
          ---  ----  ------------------------------------  ---------------------  ---------------  --------------  ------------  -----------  -------
          0    CPU   cpu-skylake-avx512-Intel(R) Xeon(...               194.8 us            1,280           1,024        50.0 %       40.0 %  slowest
          1    CPU   cpu-skylake-avx512-Intel(R) Xeon(...               149.9 us            1,280           1,536        50.0 %       60.0 %
          Migration: 8.0 KiB in 163.3 us | Decision: 18.0 us
[HARMONY] Statistics | iterations 1 to 10 of 100 | warm-up probe | 5.47 ms (547.0 us per iteration) | elapsed 5.47 ms
          Processes (exclusive phases of the CPU of each MPI process)
            Rank  Host             Launch       Device wait         Halo prep           MPI halo    MPI migration     MPI balancing    MPI barriers         Migration        Balancing           Outside  Peak RAM
            ----  ----  -----------------  ----------------  ----------------  -----------------  ---------------  ----------------  --------------  ----------------  ---------------  ----------------  --------
            0     vm     328.8 us (6.0 %)  4.45 ms (81.4 %)  116.8 us (2.1 %)   152.6 us (2.8 %)  27.1 us (0.5 %)   49.2 us (0.9 %)  7.6 us (0.1 %)  124.9 us (2.3 %)  88.9 us (1.6 %)  119.7 us (2.2 %)  86.4 MiB
            1     vm    877.1 us (16.0 %)  3.09 ms (56.6 %)  171.5 us (3.1 %)  961.8 us (17.6 %)  58.9 us (1.1 %)  112.5 us (2.1 %)  6.0 us (0.1 %)   95.1 us (1.7 %)  19.9 us (0.4 %)   72.2 us (1.3 %)  86.2 MiB
          Devices (exclusive activities of each device)
            Dev  Rank  Type  Name                                  Elements   Share           Kernels     Halo copies  Migration copies              Idle  Kernel time/iteration
            ---  ----  ----  ------------------------------------  --------  ------  ----------------  --------------  ----------------  ----------------  ---------------------
            0    0     CPU   cpu-skylake-avx512-Intel(R) Xeon(...     1,024  40.0 %  1.95 ms (35.6 %)  5.9 us (0.1 %)    0.4 us (0.0 %)  3.52 ms (64.3 %)               194.8 us
            1    1     CPU   cpu-skylake-avx512-Intel(R) Xeon(...     1,536  60.0 %  1.50 ms (27.4 %)  5.1 us (0.1 %)    1.1 us (0.0 %)  3.96 ms (72.5 %)               149.9 us
          Kernels
            Dev  Kernel           Launches    Total     Mean  Share of elapsed
            ---  ---------------  --------  -------  -------  ----------------
            0    ProcessarPontos        37  1.95 ms  52.6 us            35.6 %
            1    ProcessarPontos        37  1.50 ms  40.5 us            27.4 %
          Copies
            Dev  Kind                              Count    Volume   Total    Mean   Bandwidth
            ---  --------------------------------  -----  --------  ------  ------  ----------
            0    halo read (device to host)            9  18.0 KiB  3.1 us  0.3 us   5.95 GB/s
            0    halo write (host to device)           9  18.0 KiB  2.8 us  0.3 us   6.61 GB/s
            0    migration read (device to host)       1   8.0 KiB  0.4 us  0.4 us  19.32 GB/s
            1    halo read (device to host)            9  18.0 KiB  2.7 us  0.3 us   6.91 GB/s
            1    halo write (host to device)           9  18.0 KiB  2.5 us  0.3 us   7.43 GB/s
            1    migration write (host to device)      1   8.0 KiB  1.1 us  1.1 us   7.63 GB/s
          Command queues (time from enqueue to start, including the wait for dependencies)
            Dev  Commands      Mean      Max     Total
            ---  --------  --------  -------  --------
            0          56  248.0 us  2.37 ms  13.89 ms
            1          56  197.3 us  2.41 ms  11.05 ms
          MPI traffic
            Rank  Halo messages sent  Halo sent  Halo received  Migration sent  Migration received  Gather sent  Gather received
            ----  ------------------  ---------  -------------  --------------  ------------------  -----------  ---------------
            0                      9   18.0 KiB       18.0 KiB         8.0 KiB                 0 B          0 B              0 B
            1                      9   18.0 KiB       18.0 KiB             0 B             8.0 KiB          0 B              0 B
[HARMONY] Iteration 50 | Balancing 1 (dynamic threshold) | applied | change 0.2 >= threshold 0.05
          Time per iteration: 540.5 us measured over 40 iterations, 360.4 us predicted
          Dev  Type  Name                                  Kernel time/iteration  Elements before  Elements after  Share before  Share after
          ---  ----  ------------------------------------  ---------------------  ---------------  --------------  ------------  -----------  -------
          0    CPU   cpu-skylake-avx512-Intel(R) Xeon(...               231.5 us            1,024           1,536        40.0 %       60.0 %
          1    CPU   cpu-skylake-avx512-Intel(R) Xeon(...               540.5 us            1,536           1,024        60.0 %       40.0 %  slowest
          Migration: 16.0 KiB in 183.2 us | Decision: 17.7 us
[HARMONY] Statistics | iterations 11 to 50 of 100 | balancing | 24.10 ms (602.4 us per iteration) | elapsed 29.57 ms
          Processes (exclusive phases of the CPU of each MPI process)
            Rank  Host             Launch        Device wait         Halo prep          MPI halo    MPI migration    MPI balancing     MPI barriers        Migration        Balancing        Statistics          Outside  Peak RAM
            ----  ----  -----------------  -----------------  ----------------  ----------------  ---------------  ---------------  ---------------  ---------------  ---------------  ----------------  ---------------  --------
            0     vm    10.78 ms (44.8 %)   798.9 us (3.3 %)  3.08 ms (12.8 %)  8.99 ms (37.3 %)  44.1 us (0.2 %)   8.7 us (0.0 %)  37.4 us (0.2 %)  97.6 us (0.4 %)  83.7 us (0.3 %)  155.0 us (0.6 %)  15.1 us (0.1 %)  86.4 MiB
            1     vm     988.2 us (4.1 %)  22.22 ms (92.2 %)  366.2 us (1.5 %)  192.6 us (0.8 %)  62.5 us (0.3 %)  62.6 us (0.3 %)   3.1 us (0.0 %)  79.6 us (0.3 %)  19.1 us (0.1 %)  101.7 us (0.4 %)   2.3 us (0.0 %)  86.2 MiB
          Devices (exclusive activities of each device)
            Dev  Rank  Type  Name                                  Elements   Share            Kernels      Halo copies  Migration copies               Idle  Kernel time/iteration
            ---  ----  ----  ------------------------------------  --------  ------  -----------------  ---------------  ----------------  -----------------  ---------------------
            0    0     CPU   cpu-skylake-avx512-Intel(R) Xeon(...     1,536  60.0 %   9.26 ms (38.4 %)  41.9 us (0.2 %)    2.2 us (0.0 %)  14.79 ms (61.4 %)               231.5 us
            1    1     CPU   cpu-skylake-avx512-Intel(R) Xeon(...     1,024  40.0 %  21.62 ms (89.7 %)  19.8 us (0.1 %)    0.5 us (0.0 %)   2.45 ms (10.2 %)               540.5 us
          Kernels
            Dev  Kernel           Launches     Total      Mean  Share of elapsed
            ---  ---------------  --------  --------  --------  ----------------
            0    ProcessarPontos       160   9.26 ms   57.9 us            38.4 %
            1    ProcessarPontos       160  21.62 ms  135.1 us            89.7 %
          Copies
            Dev  Kind                              Count    Volume    Total    Mean   Bandwidth
            ---  --------------------------------  -----  --------  -------  ------  ----------
            0    halo read (device to host)           40  80.0 KiB  18.0 us  0.4 us   4.55 GB/s
            0    halo write (host to device)          40  80.0 KiB  23.9 us  0.6 us   3.43 GB/s
            0    migration write (host to device)      1  16.0 KiB   2.2 us  2.2 us   7.55 GB/s
            1    halo read (device to host)           40  80.0 KiB   8.2 us  0.2 us  10.05 GB/s
            1    halo write (host to device)          40  80.0 KiB  11.7 us  0.3 us   7.03 GB/s
            1    migration read (device to host)       1  16.0 KiB   0.5 us  0.5 us  30.62 GB/s
          Command queues (time from enqueue to start, including the wait for dependencies)
            Dev  Commands      Mean       Max     Total
            ---  --------  --------  --------  --------
            0         241   31.1 us  518.5 us   7.49 ms
            1         241  145.6 us  880.6 us  35.09 ms
          MPI traffic
            Rank  Halo messages sent  Halo sent  Halo received  Migration sent  Migration received  Gather sent  Gather received
            ----  ------------------  ---------  -------------  --------------  ------------------  -----------  ---------------
            0                     40   80.0 KiB       80.0 KiB             0 B            16.0 KiB          0 B              0 B
            1                     40   80.0 KiB       80.0 KiB        16.0 KiB                 0 B          0 B              0 B
[HARMONY] Statistics | iterations 51 to 100 of 100 | interval | 38.39 ms (767.8 us per iteration) | elapsed 67.96 ms
          Processes (exclusive phases of the CPU of each MPI process)
            Rank  Host             Launch        Device wait        Halo prep           MPI halo  MPI migration  MPI balancing  MPI barriers    Migration    Balancing        Statistics           Outside  Peak RAM
            ----  ----  -----------------  -----------------  ---------------  -----------------  -------------  -------------  ------------  -----------  -----------  ----------------  ----------------  --------
            0     vm     738.9 us (1.9 %)  34.76 ms (90.5 %)  1.23 ms (3.2 %)    1.31 ms (3.4 %)    0 s (0.0 %)    0 s (0.0 %)   0 s (0.0 %)  0 s (0.0 %)  0 s (0.0 %)  163.4 us (0.4 %)  187.5 us (0.5 %)  86.4 MiB
            1     vm    13.16 ms (34.3 %)   205.3 us (0.5 %)  3.17 ms (8.2 %)  21.71 ms (56.5 %)    0 s (0.0 %)    0 s (0.0 %)   0 s (0.0 %)  0 s (0.0 %)  0 s (0.0 %)  110.4 us (0.3 %)   40.5 us (0.1 %)  86.2 MiB
          Devices (exclusive activities of each device)
            Dev  Rank  Type  Name                                  Elements   Share            Kernels      Halo copies  Migration copies               Idle  Kernel time/iteration
            ---  ----  ----  ------------------------------------  --------  ------  -----------------  ---------------  ----------------  -----------------  ---------------------
            0    0     CPU   cpu-skylake-avx512-Intel(R) Xeon(...     1,536  60.0 %  34.44 ms (89.7 %)  23.8 us (0.1 %)       0 s (0.0 %)   3.92 ms (10.2 %)               688.8 us
            1    1     CPU   cpu-skylake-avx512-Intel(R) Xeon(...     1,024  40.0 %   8.15 ms (21.2 %)  57.0 us (0.1 %)       0 s (0.0 %)  30.18 ms (78.6 %)               163.1 us
          Kernels
            Dev  Kernel           Launches     Total      Mean  Share of elapsed
            ---  ---------------  --------  --------  --------  ----------------
            0    ProcessarPontos       200  34.44 ms  172.2 us            89.7 %
            1    ProcessarPontos       200   8.15 ms   40.8 us            21.2 %
          Copies
            Dev  Kind                         Count     Volume    Total    Mean   Bandwidth
            ---  ---------------------------  -----  ---------  -------  ------  ----------
            0    halo read (device to host)      50  100.0 KiB   8.2 us  0.2 us  12.42 GB/s
            0    halo write (host to device)     50  100.0 KiB  15.5 us  0.3 us   6.59 GB/s
            1    halo read (device to host)      50  100.0 KiB  28.3 us  0.6 us   3.62 GB/s
            1    halo write (host to device)     50  100.0 KiB  28.7 us  0.6 us   3.57 GB/s
          Command queues (time from enqueue to start, including the wait for dependencies)
            Dev  Commands      Mean       Max     Total
            ---  --------  --------  --------  --------
            0         300  149.2 us   1.05 ms  44.76 ms
            1         300   22.3 us  146.1 us   6.70 ms
          MPI traffic
            Rank  Halo messages sent  Halo sent  Halo received  Migration sent  Migration received  Gather sent  Gather received
            ----  ------------------  ---------  -------------  --------------  ------------------  -----------  ---------------
            0                     50  100.0 KiB      100.0 KiB             0 B                 0 B          0 B              0 B
            1                     50  100.0 KiB      100.0 KiB             0 B                 0 B          0 B              0 B
====================================================================================================
HARMONY  summary  his
====================================================================================================
Run
  Wall time               68.15 ms
  Iterations              100 (681.5 us per iteration)
  Load balancing          dynamic threshold: 2 decisions (warm-up probe + 1 attempt), 2 applied, 24.0 KiB moved in 346.5 us
Critical path: rank 0, device 0 (CPU, cpu-skylake-avx512-Intel(R) Xeon(...)
      Wall            Kernels     OpenCL other        Halo prep           MPI halo    MPI migration    MPI balancing     MPI barriers         Migration         Balancing        Statistics           Outside
  --------  -----------------  ---------------  ---------------  -----------------  ---------------  ---------------  ---------------  ----------------  ----------------  ----------------  ----------------
  68.15 ms  45.65 ms (67.0 %)  6.22 ms (9.1 %)  4.43 ms (6.5 %)  10.45 ms (15.3 %)  71.1 us (0.1 %)  57.9 us (0.1 %)  47.7 us (0.1 %)  222.5 us (0.3 %)  172.5 us (0.3 %)  688.2 us (1.0 %)  144.4 us (0.2 %)
Processes (exclusive phases of the CPU of each MPI process)
  Rank  Host             Launch        Device wait        Halo prep           MPI halo     MPI migration     MPI balancing      MPI barriers         Migration         Balancing        Statistics           Outside   Peak RAM
  ----  ----  -----------------  -----------------  ---------------  -----------------  ----------------  ----------------  ----------------  ----------------  ----------------  ----------------  ----------------  ---------
  0     vm    11.85 ms (17.4 %)  40.02 ms (58.7 %)  4.43 ms (6.5 %)  10.45 ms (15.3 %)   71.1 us (0.1 %)   57.9 us (0.1 %)   47.7 us (0.1 %)  222.5 us (0.3 %)  172.5 us (0.3 %)  688.2 us (1.0 %)  144.4 us (0.2 %)   86.4 MiB
  1     vm    15.02 ms (22.0 %)  25.52 ms (37.4 %)  3.70 ms (5.4 %)  22.86 ms (33.5 %)  121.4 us (0.2 %)  175.1 us (0.3 %)  137.3 us (0.2 %)  174.7 us (0.3 %)   39.0 us (0.1 %)  361.1 us (0.5 %)   31.8 us (0.0 %)  149.1 MiB
Devices (exclusive activities of each device)
  Dev  Rank  Type  Name                                  Elements   Share            Kernels      Halo copies  Migration copies               Idle  Kernel time/iteration
  ---  ----  ----  ------------------------------------  --------  ------  -----------------  ---------------  ----------------  -----------------  ---------------------
  0    0     CPU   cpu-skylake-avx512-Intel(R) Xeon(...     1,536  60.0 %  45.65 ms (67.0 %)  71.5 us (0.1 %)    2.6 us (0.0 %)  22.43 ms (32.9 %)               456.5 us
  1    1     CPU   cpu-skylake-avx512-Intel(R) Xeon(...     1,024  40.0 %  31.27 ms (45.9 %)  81.9 us (0.1 %)    1.6 us (0.0 %)  36.80 ms (54.0 %)               312.7 us
Kernels
  Dev  Kernel           Launches     Total      Mean  Share of elapsed
  ---  ---------------  --------  --------  --------  ----------------
  0    ProcessarPontos       397  45.65 ms  115.0 us            67.0 %
  1    ProcessarPontos       397  31.27 ms   78.8 us            45.9 %
Copies
  Dev  Kind                              Count     Volume    Total    Mean   Bandwidth
  ---  --------------------------------  -----  ---------  -------  ------  ----------
  0    halo read (device to host)           99  198.0 KiB  29.3 us  0.3 us   6.91 GB/s
  0    halo write (host to device)          99  198.0 KiB  42.2 us  0.4 us   4.80 GB/s
  0    migration read (device to host)       1    8.0 KiB   0.4 us  0.4 us  19.32 GB/s
  0    migration write (host to device)      1   16.0 KiB   2.2 us  2.2 us   7.55 GB/s
  1    halo read (device to host)           99  198.0 KiB  39.1 us  0.4 us   5.19 GB/s
  1    halo write (host to device)          99  198.0 KiB  42.9 us  0.4 us   4.73 GB/s
  1    migration read (device to host)       1   16.0 KiB   0.5 us  0.5 us  30.62 GB/s
  1    migration write (host to device)      1    8.0 KiB   1.1 us  1.1 us   7.63 GB/s
Command queues (time from enqueue to start, including the wait for dependencies)
  Dev  Commands      Mean      Max     Total
  ---  --------  --------  -------  --------
  0         597  110.8 us  2.37 ms  66.14 ms
  1         597   88.5 us  2.41 ms  52.83 ms
MPI traffic
  Rank  Halo messages sent  Halo sent  Halo received  Migration sent  Migration received  Gather sent  Gather received
  ----  ------------------  ---------  -------------  --------------  ------------------  -----------  ---------------
  0                     99  198.0 KiB      198.0 KiB         8.0 KiB            16.0 KiB          0 B              0 B
  1                     99  198.0 KiB      198.0 KiB        16.0 KiB             8.0 KiB          0 B              0 B
Load balancing
  Decision  Iteration  Result         Time/iteration  Migration  Migration time  Decision time  Reason
  --------  ---------  -------  --------------------  ---------  --------------  -------------  ----------------------------
  warm-up          10  applied  194.8 us -> 179.9 us    8.0 KiB        163.3 us        18.0 us  change 0.1 >= threshold 0.05
  1                50  applied  540.5 us -> 360.4 us   16.0 KiB        183.2 us        17.7 us  change 0.2 >= threshold 0.05
Division (share of the domain per device)
  Dev  Type   Start  warm-up @10  #1 @50
  ---  ----  ------  -----------  ------
  0    CPU   50.0 %       40.0 %  60.0 %
  1    CPU   50.0 %       60.0 %  40.0 %
Results
  Checksum                5d5fdb58d0684263
====================================================================================================
```

## Balancing policies

`AutoBalancePolicy{mode, interval, threshold, total_iterations, profiling_file, warmup}`

| Mode | When it tries | How it decides |
|---|---|---|
| `off` | never | — |
| `static_threshold` | once, at iteration `interval` | L2 distance between the current and the proposed cumulative loads ≥ `threshold` |
| `dynamic_threshold` | at iterations `interval`, `2·interval`, `3·interval`, ... | same |
| `static_profiled` | once, at iteration `interval` | estimated time saved until the end of the run > estimated migration cost |
| `dynamic_profiled` | at iterations `interval`, `2·interval`, `3·interval`, ... | same |

**Warm-up probe** (`warmup`, `0` = none). At iteration `warmup` the runtime
measures the devices and adjusts the division with the same rule as the
policy, so the run does not stay long with the initial (equal) division. The
probe is **not** a balancing attempt: the attempts keep their schedule (the
multiples of `interval`), and a static policy still makes its single attempt
at iteration `interval`. With `warmup = 10` and `interval = 1000`: probe at
iteration 10, attempts at 1000, 2000, 3000, ... (static: only at 1000). Each
probe or attempt measures the iterations since the previous one; there is no
attempt at the last iteration, and when the warm-up iteration is also a balancing
iteration, only the attempt runs. The log shows the probe as `Warm-up probe`
and the attempts as `Balancing N`. In the examples: `--balance-warmup N` (his,
cardiac, stencil2d) or `--warmup N` (quickstart and multi_kernel), and
`--rebalance-interval N` / `--interval N`.

The proposed loads are proportional to the measured throughput of each device
(elements per second of kernel time in the window). The profiled modes use
the file written by `migration_profiler`, with linear segments
`cost = m * bytes + b`; without the file a conservative model is used. The
gain per iteration uses the actual number of iterations of the window.

A manual repartition is also possible with `Runtime::rebalance_to(cumulative_loads)`.

## Examples

The examples are **not part of the library**: each directory is a standalone
application with its own `main`, argument parser, kernels and `build.sh`. They
use only the public API (`include/harmony`) and `lib/libharmony.a`, and can be
copied out of the repository.

```bash
./build.sh                         # library
./examples/his/build.sh            # one example -> examples/his/bin/his
./build.sh examples                # or all of them
```

The `build.sh` of each example uses `HARMONY_ROOT` (default: the repository
root; the prefix of `./build.sh -p DIR install` also works) and reads
`lib/harmony_config.sh` to use the same compiler and OpenCL as the library;
`MPICXX`, `OPENCL_INCLUDE_DIR` and `OPENCL_LIBRARY_DIR` take precedence. Every
example accepts `--kernel-file` to point to another `.cl` file.

### quickstart_stencil1d

```bash
mpirun -np 2 examples/quickstart_stencil1d/bin/quickstart_stencil1d --n 100000 --iterations 200 --interval 50
```

One kernel per step. Prints `max |device - cpu|` and returns a non-zero code if
it differs from the sequential version.

### multi_kernel

```bash
mpirun -np 2 examples/multi_kernel/bin/multi_kernel --n 200000 --iterations 100
```

Three kernels per step (`gradient` → `update`, and `energy` concurrently), with
the halo of the intermediate field `g` exchanged automatically. Checked
against the CPU.

### cardiac_tissue — cardiac tissue (ToR-ORd-like model)

```bash
mpirun -np 2 examples/cardiac_tissue/bin/cardiac_tissue --nx 24 --ny 24 --nz 384 --time 100
```

Monodomain with operator splitting, **two kernels per step** (`tor_ord.cl`):

| Kernel | Accesses | What it does |
|---|---|---|
| `diffusion` | `vm`: read (halo of 1 plane), `vm_tmp`: write | 7-point Laplacian, no-flux boundaries |
| `reaction` | `vm_tmp`: read, `state`: read_write, `vm`: write | integrates the cell model over `dt` |

`reaction` waits for `diffusion` (it reads `vm_tmp`), and the halo of `vm` is
exchanged automatically before every `diffusion`, because `vm` was written by
the `reaction` of the previous step. The 3D tissue (`nx × ny × nz`) is
linearized in 1D with `z` as the slowest axis, so HARMONY cuts the tissue in
`z` planes and the halo is one plane (`nx·ny` elements).

**Cell model** (`torord_like.h`, the same file compiled in the kernel and in
the CPU check): O'Hara-Rudy family (ORd 2011, the basis of ToR-ORd), with 40
state variables + V, ~15 currents, three cell types (endo/mid/epi along `x`,
as in MonoAlg3D's `ToRORd_fkatp_mixed_endo_mid_epi`) and two ToR-ORd-style
extensions: ICaL split between subspace (80%) and cytosol (20%), and chloride
currents (ICaCl, IClb). **It is not the published ToR-ORd calibration**: it is
a benchmark model with the same structure and cost. For scientific use,
replace `torord_like.h` with the official equations. Single cell at 1 Hz:
rest −87.5 mV, peak ~39 mV, max dV/dt ~250 V/s, APD90 of 248 ms (endo),
229 ms (epi) and 341 ms (mid). In tissue the conduction velocity is ~0.5 m/s.

**Why it is a good balancing test:** every cell splits `dt` into substeps
according to the stiffness of the phase of the action potential (limits on
the change of V, `--dv-max`, and of cytosolic Ca²⁺, `--ca-tol`). With the
default values the cost per cell is ~120 substeps in the upstroke, 10–13
during Ca²⁺ release and early plateau, ~2.5 in the plateau, ~1.5 in
repolarization and 1 at rest. The wave starts at `z = 0` and travels along `z`,
the partitioned axis, so the expensive region moves from one device to the
next; then the whole tissue goes through plateau, repolarization and rest,
and the total cost changes again. Because the cost per element moves with the
wave front, dynamic balancing based on the previous window can oscillate, and
a static decision taken during the stimulus can become wrong later. To make
the kernel heavier: lower `--dv-max`/`--ca-tol`, raise `--min-substeps` or use
`--precision double`.

Results reported in the summary: fraction of activated cells and conduction
velocity along `z`. `--check 1` compares with a sequential CPU run (small
tissues only) and reports the verification.

| Option | Default | Description |
|---|---|---|
| `--nx --ny --nz` | `24 24 384` | tissue size in cells; the wave travels along `z` |
| `--dx` / `--dt` | `0.01` cm / `0.01` ms | discretization (stability: D·dt/dx² ≤ 1/6) |
| `--time` | `100` | simulated ms |
| `--diffusivity` | `0.0012` | cm²/ms |
| `--bcl` / `--stim-planes` | `500` / `3` | time between stimuli and stimulated planes |
| `--dv-max` / `--ca-tol` | `0.005` / `2e-5` | substep tolerances (smaller = heavier) |
| `--min-substeps` / `--max-substeps` | `1` / `1000` | substep limits |
| `--precision` | `float` | `float` or `double` |
| `--balance-mode` / `--balance-strategy` | `dynamic` / `threshold` | as in HIS |
| `--rebalance-interval` / `--rebalance-threshold` | `200` steps / `0.01` | |
| `--balance-warmup` | `0` (none) | step of the warm-up probe |
| `--device` | `all` | `all`, `gpu` or `cpu`: OpenCL devices used |
| `--cpu-host-cores` | `0` | cores of each CPU device left to the MPI process |
| `--report-csv` | — | timing report as CSV |
| `--stats-interval` | `0` | steps between statistics (also after every balancing decision); `0` = only the summary |
| `--halo-sync`, `--verbose`, `--timing-file`, `--check` | | as in the other examples |

### his — Human Immune System

```bash
mpirun -np 2 examples/his/bin/his --x 50 --y 50 --z 3200 --iterations 10000 \
  --balance-mode dynamic --balance-strategy threshold \
  --rebalance-interval 1000 --rebalance-threshold 0.0003125
```

| Option | Default | Description |
|---|---|---|
| `--x --y --z` | `50 50 3200` | mesh dimensions |
| `--iterations` | `10000` | time steps |
| `--precision` | `float` | `float` or `double` |
| `--balance-mode` | `dynamic` | `off`, `static` or `dynamic` |
| `--balance-strategy` | `threshold` | `threshold` or `profiled` |
| `--rebalance-interval` | `1000` | iterations between attempts |
| `--balance-warmup` | `0` (none) | iteration of the warm-up probe |
| `--rebalance-threshold` | `0.0003125` | threshold of the threshold strategy |
| `--profiling-file` | `profiling_results.txt` | profile of the profiled strategy |
| `--timing-file` | — | appends the wall time (one line per run) |
| `--gather-final` | `1` | gathers the final mesh on rank 0 and reports its checksum |
| `--halo-sync` | `overlap` | `overlap`, `local` or `global` |
| `--verbose` | `1` | `0` omits the balancing entries of the log |
| `--device` | `all` | `all`, `gpu` or `cpu` |
| `--cpu-host-cores` | `0` | cores of each CPU device left to the MPI process |
| `--report-csv` | — | timing report as CSV |
| `--stats-interval` | `0` | iterations between statistics (also after every balancing decision); `0` = only the summary |

Note on the model: in the equation of the anti-inflammatory cytokine (CA),
the diffusion term uses `Laplaciano(CELULAS_A_OFFSET, ...)`, i.e. the
diffusion of the **antigen** and not of CA itself, so CA exceeds its ceiling
`caInf = 3.6` near the antigen front. Fixing it changes the reference results
(checksum).

### stencil2d — ocean, lu and map: HARMONY vs. MPI+OpenCL

One program with three kernels (`stencil2d.cl`), selected with `--kernel`:

| Kernel | What it does |
|---|---|
| `ocean` | 5-point Jacobi average on an `nx × ny` grid (memory bound), halo of one row |
| `lu` | 9-point weighted average + a loop of floating-point operations, halo of one row |
| `map` | element-wise map with the same floating-point loop, no halo |

```bash
mpirun -np 2 examples/stencil2d/bin/stencil2d --impl both --kernel lu --nx 1024 --ny 1024 --iters 100
```

With `--impl both` the hand-written MPI+OpenCL version runs first, then the
HARMONY version; the summary reports the MPI+OpenCL wall time and the
comparison of the results (they must be bit-identical).

| Option | Default | Description |
|---|---|---|
| `--impl` | `harmony` | `harmony`, `mpiocl` or `both` |
| `--kernel` | `ocean` | `ocean`, `lu` or `map` |
| `--nx --ny` / `--n` | `1024 1024` / `16777216` | grid size (ocean, lu) / number of elements (map) |
| `--iters` | `100` | iterations |
| `--precision` | `float` | `float` or `double` (both versions) |
| `--flop-repeat` / `--chains` | `64` / `1` | the floating-point loop of `lu`/`map` does 4 × `flop-repeat` × `chains` operations per element. With 1 chain each work-item only has dependent operations, which favours GPUs; with 4 chains a CPU can fill its vector units |
| `--device` | `all` | `all`, `gpu` or `cpu` |
| `--balance-mode` / `--balance-strategy` | `off` / `profiled` | balancing (HARMONY only) |
| `--rebalance-interval` / `--balance-warmup` / `--rebalance-threshold` / `--profiling-file` | | as in the other examples |
| `--halo-sync` | `overlap` | `overlap`, `local` or `global` (HARMONY only) |
| `--timing-file` | — | appends the wall time (with `--impl both`: HARMONY and MPI+OpenCL) |
| `--report-csv` | — | timing report as CSV |
| `--verbose` | `1` | `0` omits the balancing entries of the log |
| `--stats-interval` | `0` | iterations between statistics (also after every balancing decision); `0` = only the summary |
| `--gather` | `1` | collects the result on rank 0 (`0` for benchmarks; required by `--impl both`) |
| `--cpu-host-cores` | `0` | cores of each CPU device left to the MPI process |

## Figures: VTK snapshots

HIS and the cardiac tissue have a second program, `his_snapshots` and
`cardiac_snapshots` (built by the `build.sh` of each example), which runs the
**same simulation** (same kernels and HARMONY steps, with balancing) and writes
the mesh as legacy VTK files (`STRUCTURED_POINTS`, binary) at a given
interval, **without timing**. Run it once, with a small mesh, to make figures
of the phases of the computation in ParaView (the series `name_0000.vtk`,
`name_0001.vtk`, ... opens as an animation).

```bash
mpirun -np 2 examples/cardiac_tissue/bin/cardiac_snapshots --nx 24 --ny 24 --nz 256 --time 300 --every 2 --output vtk/cardiac
mpirun -np 2 examples/his/bin/his_snapshots --x 32 --y 32 --z 256 --iterations 20000 --every 1000 --output vtk/his
```

| Program | Fields (one value per point) |
|---|---|
| `cardiac_snapshots` | `Vm` (mV), `Cai` (mM), `activation_time` (ms; −1 = not activated yet), `substeps_per_step` (cell-model substeps per time step since the previous snapshot: the **cost** of each phase), `celltype` (0 endo, 1 epi, 2 mid), `device`, `rank` |
| `his_snapshots` | the 8 populations (`A_antigen`, `MR_resting_macrophage`, `MA_activated_macrophage`, `N_neutrophil`, `CH_proinflammatory_cytokine`, `ND_apoptotic_neutrophil`, `G_protein_granules`, `CA_antiinflammatory_cytokine`), `device`, `rank` |

`device` is the device that owns each point at that moment: coloring by it
shows the division of the domain following the wave (cardiac) when balancing
is on. Options: size, `--time`/`--iterations`, `--every`, `--output`,
`--precision`, `--device` and the balancing options (`--help` lists them all).
The spacing in the files is in mm (cardiac: `dx`; HIS: 0.1, the `deltaX` of the
kernel).

## Migration profile

```bash
mpirun -np 2 bin/migration_profiler profiling_results.txt
```

Measures the time to migrate growing volumes between neighbouring devices
(OpenCL + MPI) and writes the linear segments used by the profiled policies.
It should be measured with the same nodes as the runs.

## Running with MPI

Start one MPI process per node; each process drives every OpenCL device of its
node (`discover_devices`). Many MPI launchers bind each process to a single
core by default, and an OpenCL CPU device then exposes a single compute unit.
Disable the binding when CPU devices are used, for example with Open MPI:

```bash
mpirun --bind-to none -np 2 ./my_app
```

`DeviceSelection::cpu_host_cores` (`--cpu-host-cores` in the examples) leaves
cores of the CPU device free for the MPI process, which drives the other
devices and the communication.

## Tests

```bash
./examples/run_checks.sh
```

Builds the examples and runs the checks: quickstart, multi_kernel and
cardiac_tissue against the CPU, small HIS runs with balancing (float and
double), stencil2d against the MPI+OpenCL version (float and double) and the
two VTK snapshot programs. `RANKS=4` changes the number of ranks and
`MPIRUN="mpirun --oversubscribe"` the launcher. At least one OpenCL device is
needed; without a GPU, [POCL](https://portablecl.org) provides a CPU device.

Note: POCL 5.0 has an internal bug (`pocl_release_dlhandle_cache: Assertion
'found->ref_count > 0'`) when it exposes more than one device
(`POCL_DEVICES="cpu cpu"`). To emulate several devices per rank, also set
`POCL_KERNEL_CACHE=0`.

Run the C++ and Python unit/integration test suites and repository invariant gate:

```bash
./build.sh all
bash tests/run_tests.sh
bash tests/check_invariants.sh
```

## Pre-Cluster Validation and PBS Super Job Evaluation

### Pre-Cluster Validation on Google Colab (Optional)

For developers without local access to a physical OpenCL-compatible GPU, HARMONY provides an optional **Pre-Cluster Validation** testbed on Google Colab. This workflow validates C++17 compilation via `./build.sh`, OpenCL GPU device discovery, multi-rank MPI asynchronous halo exchange, and finite numerical outputs (`std::isfinite` checks) before submitting jobs to the HPC cluster PBS queue.

> **Operational Boundary**: Google Colab runs on a single-node virtualized GPU with MPI ranks oversubscribed on one GPU. It validates functional correctness and fail-fast toolchain readiness, and **cannot substitute multi-node cluster benchmark measurements, interconnect latency evaluations, or speedup claims** (see [ADR-0001](docs/adr/0001-non-invasive-pbs-super-job.md) and [ADR-0002](docs/adr/0002-colab-pre-cluster-validation.md)).

Run Pre-Cluster Validation in two ways:

1. **Interactive Notebook (1-click)**:
   Open [`colab/harmony_colab.ipynb`](colab/harmony_colab.ipynb) via the Colab badge at the top of this README, select a GPU runtime (`Runtime -> Change runtime type -> T4 GPU`), and run the cells sequentially.
2. **Modular CLI Scripts**:
   - `bash colab/bootstrap.sh`: Provisions Open MPI, OpenCL headers, ICD loader, and `clinfo`, and verifies an OpenCL GPU via `nvidia-smi` and `clinfo` (rejecting CPU-only fallback).
   - `bash colab/build.sh`: Compiles `lib/libharmony.a`, `bin/topo_probe`, `bin/kneighbor`, `bin/leanmd`, and `tests/bin/test_*` via `./build.sh lib tools benchmarks tests`.
   - `bash colab/run_validation.sh`: Executes the 3-phase validation suite (Phase 1 R1-R5 unit tests, Phase 2 1- and 2-rank `tests/bin/test_async_halo_opencl`, Phase 3 short `bin/kneighbor` and `bin/leanmd` runs under `erad` and `hwtopolb`), writing logs and `colab_status.json`.

### Super Job Variance Investigation Workflow

To evaluate multi-GPU load-balancing variance (`erad` vs. `hwtopolb`) on the HPC cluster while keeping the core runtime (`include/harmony/` and `src/`) 100% frozen against baseline `a861c8609436fd6bfc022bfffdb4d613e5518a02`, HARMONY provides a single-allocation PBS Super Job (`job_harmony_super.pbs`). It runs Preflight Verification, an untimed warm-up, a 5-repetition Rotated Matrix, an isolated A/B/A Test for seed 123, and multi-node GPU telemetry.

1. **Pre-build on frontend** (compute-node compilation is strictly forbidden):
   ```bash
   ./build.sh all
   ```
2. **Submit Super Job**:
   ```bash
   qsub job_harmony_super.pbs
   ```
3. **Monitor job**:
   ```bash
   qstat -u $USER
   ```
4. **Artifacts generated in `results/variance_run_<JOBID>/`**:
   - `SUPER_JOB_REPORT.md`: Markdown report with paired speedup ratios, dispersion analysis, and telemetry diagnostics.
   - `super_matrix_summary.csv`: Aggregated per-sample wall times, loop durations, balance metrics, and boundary shifts.
   - `super_matrix_paired.csv`: Paired comparison speedups (`erad` vs. `hwtopolb`) and repetition classification per seed.
   - `hardware_telemetry.log`: Raw multi-node `nvidia-smi` telemetry snapshots.
   - `hardware_telemetry.json`: Structured per-node and per-rank telemetry aggregated by `benchmarks/analyze_super_matrix.py`.
   - `run_manifest.json`: Machine-readable manifest tracking every sample execution, seed schedule, and exit status.
5. **Offline recovery command**:
   Regenerate reports idempotently from raw CSVs and logs without re-running cluster workloads:
   ```bash
   python3 benchmarks/analyze_super_matrix.py --output-dir results/variance_run_<JOBID> --summarize-only
   ```
