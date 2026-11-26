# HARMONY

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
examples/              standalone applications, each with its own build.sh
  quickstart_stencil1d/  minimal example, checked against the CPU
  multi_kernel/          three kernels per step, checked against the CPU
  cardiac_tissue/        cardiac tissue with a ToR-ORd-like cell model, 2 kernels per step + VTK snapshots
  his/                   Human Immune System simulation (3D mesh) + VTK snapshots
  stencil2d/             2D stencils and a map kernel (ocean, lu, map): HARMONY vs. hand-written MPI+OpenCL
  run_checks.sh          builds and checks every example
```

## Requirements

- C++17 compiler with an MPI wrapper (`mpicxx`, `mpic++`; MPICH or Open MPI)
- OpenCL 1.2+ (headers and ICD loader) and at least one driver/device
- bash

## Building

```bash
./build.sh
```

Produces `lib/libharmony.a` and `bin/migration_profiler`. The build is
incremental: only what changed (sources, included headers or flags) is
recompiled.

```
Usage: ./build.sh [options] [targets]

Targets (default: lib tools):
  lib        static library lib/libharmony.a
  tools      bin/migration_profiler
  examples   builds every example with its own build.sh (needs lib)
  install    copies include/ and lib/ to the prefix given with -p
  clean      removes build/, lib/, bin/ and the examples' build output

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
3. the **statistics**, when `set_statistics_interval(n)` is set: every `n`
   iterations and after every balancing decision (warm-up probe included);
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
[HARMONY] Statistics | iteration <i> of <n> (<p> %) | <interval | balancing | warm-up probe> | elapsed <t> (<t/i> per iteration)
          <tables>
```

`Runtime::set_statistics_interval(n)` (`--stats-interval n` in the examples)
prints the statistics every `n` iterations and after every balancing
decision. Every value is cumulative since `start_timing()`; percentages are
of the elapsed time. Printing is collective: it waits for the queued
commands of every device, and its cost appears as `Statistics` in the
process table. The same tables close the summary.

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
(phases and MPI traffic), `balance`, `progress_device` and `progress_process`
(the statistics printed during the run, with their iteration and elapsed
time) and `result`.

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
  0    0     vm    CPU               4  3.2 GiB     1.0 GiB     1,280  50.0 %  cpu-skylake-avx512-Intel(R) Xeon(...
  1    1     vm    CPU               4  3.2 GiB     1.0 GiB     1,280  50.0 %  cpu-skylake-avx512-Intel(R) Xeon(...
====================================================================================================
[HARMONY] Iteration 10 | Warm-up probe (dynamic threshold) | applied | change 0.1 >= threshold 0.05
          Time per iteration: 219.0 us measured over 10 iterations, 175.2 us predicted
          Dev  Type  Name                                  Kernel time/iteration  Elements before  Elements after  Share before  Share after
          ---  ----  ------------------------------------  ---------------------  ---------------  --------------  ------------  -----------  -------
          0    CPU   cpu-skylake-avx512-Intel(R) Xeon(...               219.0 us            1,280           1,024        50.0 %       40.0 %  slowest
          1    CPU   cpu-skylake-avx512-Intel(R) Xeon(...               143.2 us            1,280           1,536        50.0 %       60.0 %
          Migration: 8.0 KiB in 142.9 us | Decision: 12.9 us
[HARMONY] Statistics | iteration 10 of 100 (10.0 %) | warm-up probe | elapsed 4.26 ms (425.8 us per iteration)
          Processes (exclusive phases of the CPU of each MPI process)
            Rank  Host            Launch       Device wait         Halo prep          MPI halo    MPI migration    MPI balancing    MPI barriers         Migration        Balancing          Outside  Peak RAM
            ----  ----  ----------------  ----------------  ----------------  ----------------  ---------------  ---------------  --------------  ----------------  ---------------  ---------------  --------
            0     vm    3.45 ms (81.1 %)   24.4 us (0.6 %)  419.6 us (9.9 %)   28.9 us (0.7 %)  20.8 us (0.5 %)  30.9 us (0.7 %)  5.2 us (0.1 %)  114.1 us (2.7 %)  70.3 us (1.7 %)  92.3 us (2.2 %)  88.1 MiB
            1     vm    1.94 ms (45.6 %)  348.8 us (8.2 %)  255.4 us (6.0 %)  1.43 ms (33.5 %)  53.6 us (1.3 %)  78.3 us (1.8 %)  4.6 us (0.1 %)   80.8 us (1.9 %)  12.2 us (0.3 %)  59.4 us (1.4 %)  88.0 MiB
          Devices (exclusive activities of each device)
            Dev  Rank  Type  Name                                  Elements   Share           Kernels     Halo copies  Migration copies              Idle  Kernel time/iteration
            ---  ----  ----  ------------------------------------  --------  ------  ----------------  --------------  ----------------  ----------------  ---------------------
            0    0     CPU   cpu-skylake-avx512-Intel(R) Xeon(...     1,024  40.0 %  2.19 ms (51.4 %)  6.1 us (0.1 %)    0.4 us (0.0 %)  2.06 ms (48.4 %)               219.0 us
            1    1     CPU   cpu-skylake-avx512-Intel(R) Xeon(...     1,536  60.0 %  1.43 ms (33.6 %)  6.5 us (0.2 %)    1.1 us (0.0 %)  2.82 ms (66.2 %)               143.2 us
          Kernels
            Dev  Kernel           Launches    Total     Mean  Share of elapsed
            ---  ---------------  --------  -------  -------  ----------------
            0    ProcessarPontos        37  2.19 ms  59.2 us            51.4 %
            1    ProcessarPontos        37  1.43 ms  38.7 us            33.6 %
          Copies
            Dev  Kind                              Count    Volume   Total    Mean   Bandwidth
            ---  --------------------------------  -----  --------  ------  ------  ----------
            0    halo read (device to host)            9  18.0 KiB  3.0 us  0.3 us   6.13 GB/s
            0    halo write (host to device)           9  18.0 KiB  3.1 us  0.3 us   5.89 GB/s
            0    migration read (device to host)       1   8.0 KiB  0.4 us  0.4 us  21.79 GB/s
            1    halo read (device to host)            9  18.0 KiB  3.4 us  0.4 us   5.43 GB/s
            1    halo write (host to device)           9  18.0 KiB  3.1 us  0.3 us   5.98 GB/s
            1    migration write (host to device)      1   8.0 KiB  1.1 us  1.1 us   7.13 GB/s
          Command queues (time from enqueue to start, including the wait for dependencies)
            Dev  Commands     Mean       Max    Total
            ---  --------  -------  --------  -------
            0          56  23.5 us  126.2 us  1.31 ms
            1          56  25.5 us  276.2 us  1.43 ms
          MPI traffic
            Rank  Halo messages sent  Halo sent  Halo received  Migration sent  Migration received  Gather sent  Gather received
            ----  ------------------  ---------  -------------  --------------  ------------------  -----------  ---------------
            0                      9   18.0 KiB       18.0 KiB         8.0 KiB                 0 B          0 B              0 B
            1                      9   18.0 KiB       18.0 KiB             0 B             8.0 KiB          0 B              0 B
[HARMONY] Iteration 50 | Balancing 1 (dynamic threshold) | applied | change 0.2 >= threshold 0.05
          Time per iteration: 472.8 us measured over 40 iterations, 315.2 us predicted
          Dev  Type  Name                                  Kernel time/iteration  Elements before  Elements after  Share before  Share after
          ---  ----  ------------------------------------  ---------------------  ---------------  --------------  ------------  -----------  -------
          0    CPU   cpu-skylake-avx512-Intel(R) Xeon(...               184.2 us            1,024           1,536        40.0 %       60.0 %
          1    CPU   cpu-skylake-avx512-Intel(R) Xeon(...               472.8 us            1,536           1,024        60.0 %       40.0 %  slowest
          Migration: 16.0 KiB in 161.1 us | Decision: 14.0 us
[HARMONY] Statistics | iteration 50 of 100 (50.0 %) | balancing | elapsed 24.88 ms (497.6 us per iteration)
          Processes (exclusive phases of the CPU of each MPI process)
            Rank  Host             Launch        Device wait         Halo prep          MPI halo     MPI migration     MPI balancing     MPI barriers         Migration         Balancing        Statistics          Outside  Peak RAM
            ----  ----  -----------------  -----------------  ----------------  ----------------  ----------------  ----------------  ---------------  ----------------  ----------------  ----------------  ---------------  --------
            0     vm    12.30 ms (49.4 %)   993.8 us (4.0 %)   2.32 ms (9.3 %)  8.53 ms (34.3 %)   49.0 us (0.2 %)   36.3 us (0.1 %)   7.4 us (0.0 %)  240.2 us (1.0 %)  140.0 us (0.6 %)  176.0 us (0.7 %)  95.4 us (0.4 %)  88.1 MiB
            1     vm     2.64 ms (10.6 %)  19.48 ms (78.3 %)  442.5 us (1.8 %)   1.74 ms (7.0 %)  184.3 us (0.7 %)  103.8 us (0.4 %)  11.7 us (0.0 %)  103.9 us (0.4 %)   25.5 us (0.1 %)   81.0 us (0.3 %)  60.5 us (0.2 %)  88.0 MiB
          Devices (exclusive activities of each device)
            Dev  Rank  Type  Name                                  Elements   Share            Kernels      Halo copies  Migration copies               Idle  Kernel time/iteration
            ---  ----  ----  ------------------------------------  --------  ------  -----------------  ---------------  ----------------  -----------------  ---------------------
            0    0     CPU   cpu-skylake-avx512-Intel(R) Xeon(...     1,536  60.0 %   9.56 ms (38.4 %)  26.7 us (0.1 %)    2.2 us (0.0 %)  15.29 ms (61.5 %)               191.1 us
            1    1     CPU   cpu-skylake-avx512-Intel(R) Xeon(...     1,024  40.0 %  20.34 ms (81.8 %)  17.4 us (0.1 %)    1.6 us (0.0 %)   4.52 ms (18.2 %)               406.9 us
          Kernels
            Dev  Kernel           Launches     Total      Mean  Share of elapsed
            ---  ---------------  --------  --------  --------  ----------------
            0    ProcessarPontos       197   9.56 ms   48.5 us            38.4 %
            1    ProcessarPontos       197  20.34 ms  103.3 us            81.8 %
          Copies
            Dev  Kind                              Count    Volume    Total    Mean   Bandwidth
            ---  --------------------------------  -----  --------  -------  ------  ----------
            0    halo read (device to host)           49  98.0 KiB  12.9 us  0.3 us   7.78 GB/s
            0    halo write (host to device)          49  98.0 KiB  13.8 us  0.3 us   7.26 GB/s
            0    migration read (device to host)       1   8.0 KiB   0.4 us  0.4 us  21.79 GB/s
            0    migration write (host to device)      1  16.0 KiB   1.8 us  1.8 us   9.18 GB/s
            1    halo read (device to host)           49  98.0 KiB   8.1 us  0.2 us  12.34 GB/s
            1    halo write (host to device)          49  98.0 KiB   9.2 us  0.2 us  10.88 GB/s
            1    migration read (device to host)       1  16.0 KiB   0.4 us  0.4 us  38.01 GB/s
            1    migration write (host to device)      1   8.0 KiB   1.1 us  1.1 us   7.13 GB/s
          Command queues (time from enqueue to start, including the wait for dependencies)
            Dev  Commands      Mean       Max     Total
            ---  --------  --------  --------  --------
            0         297   22.7 us  239.0 us   6.74 ms
            1         297  106.4 us  728.7 us  31.60 ms
          MPI traffic
            Rank  Halo messages sent  Halo sent  Halo received  Migration sent  Migration received  Gather sent  Gather received
            ----  ------------------  ---------  -------------  --------------  ------------------  -----------  ---------------
            0                     49   98.0 KiB       98.0 KiB         8.0 KiB            16.0 KiB          0 B              0 B
            1                     49   98.0 KiB       98.0 KiB        16.0 KiB             8.0 KiB          0 B              0 B
====================================================================================================
HARMONY  summary  his
====================================================================================================
Run
  Wall time               66.68 ms
  Iterations              100 (666.8 us per iteration)
  Load balancing          dynamic threshold: 2 decisions (warm-up probe + 1 attempt), 2 applied, 24.0 KiB moved in 304.0 us
Critical path: rank 0, device 0 (CPU, cpu-skylake-avx512-Intel(R) Xeon(...)
      Wall            Kernels     OpenCL other        Halo prep          MPI halo    MPI migration    MPI balancing     MPI barriers         Migration         Balancing        Statistics           Outside
  --------  -----------------  ---------------  ---------------  ----------------  ---------------  ---------------  ---------------  ----------------  ----------------  ----------------  ----------------
  66.68 ms  47.96 ms (71.9 %)  5.26 ms (7.9 %)  2.73 ms (4.1 %)  9.79 ms (14.7 %)  49.0 us (0.1 %)  36.3 us (0.1 %)  41.6 us (0.1 %)  240.2 us (0.4 %)  140.0 us (0.2 %)  323.1 us (0.5 %)  104.4 us (0.2 %)
Processes (exclusive phases of the CPU of each MPI process)
  Rank  Host             Launch        Device wait        Halo prep           MPI halo     MPI migration     MPI balancing     MPI barriers         Migration         Balancing        Statistics           Outside   Peak RAM
  ----  ----  -----------------  -----------------  ---------------  -----------------  ----------------  ----------------  ---------------  ----------------  ----------------  ----------------  ----------------  ---------
  0     vm    13.70 ms (20.5 %)  39.52 ms (59.3 %)  2.73 ms (4.1 %)   9.79 ms (14.7 %)   49.0 us (0.1 %)   36.3 us (0.1 %)  41.6 us (0.1 %)  240.2 us (0.4 %)  140.0 us (0.2 %)  323.1 us (0.5 %)  104.4 us (0.2 %)   88.1 MiB
  1     vm    11.43 ms (17.1 %)  19.66 ms (29.5 %)  2.18 ms (3.3 %)  32.79 ms (49.2 %)  184.3 us (0.3 %)  103.8 us (0.2 %)  15.7 us (0.0 %)  103.9 us (0.2 %)   25.5 us (0.0 %)  163.1 us (0.2 %)   13.4 us (0.0 %)  150.9 MiB
Devices (exclusive activities of each device)
  Dev  Rank  Type  Name                                  Elements   Share            Kernels      Halo copies  Migration copies               Idle  Kernel time/iteration
  ---  ----  ----  ------------------------------------  --------  ------  -----------------  ---------------  ----------------  -----------------  ---------------------
  0    0     CPU   cpu-skylake-avx512-Intel(R) Xeon(...     1,536  60.0 %  47.96 ms (71.9 %)  46.3 us (0.1 %)    2.2 us (0.0 %)  18.67 ms (28.0 %)               479.6 us
  1    1     CPU   cpu-skylake-avx512-Intel(R) Xeon(...     1,024  40.0 %  25.43 ms (38.1 %)  42.9 us (0.1 %)    1.6 us (0.0 %)  41.20 ms (61.8 %)               254.3 us
Kernels
  Dev  Kernel           Launches     Total      Mean  Share of elapsed
  ---  ---------------  --------  --------  --------  ----------------
  0    ProcessarPontos       397  47.96 ms  120.8 us            71.9 %
  1    ProcessarPontos       397  25.43 ms   64.1 us            38.1 %
Copies
  Dev  Kind                              Count     Volume    Total    Mean   Bandwidth
  ---  --------------------------------  -----  ---------  -------  ------  ----------
  0    halo read (device to host)           99  198.0 KiB  20.0 us  0.2 us  10.12 GB/s
  0    halo write (host to device)          99  198.0 KiB  26.3 us  0.3 us   7.72 GB/s
  0    migration read (device to host)       1    8.0 KiB   0.4 us  0.4 us  21.79 GB/s
  0    migration write (host to device)      1   16.0 KiB   1.8 us  1.8 us   9.18 GB/s
  1    halo read (device to host)           99  198.0 KiB  20.2 us  0.2 us  10.05 GB/s
  1    halo write (host to device)          99  198.0 KiB  22.8 us  0.2 us   8.91 GB/s
  1    migration read (device to host)       1   16.0 KiB   0.4 us  0.4 us  38.01 GB/s
  1    migration write (host to device)      1    8.0 KiB   1.1 us  1.1 us   7.13 GB/s
Command queues (time from enqueue to start, including the wait for dependencies)
  Dev  Commands     Mean       Max     Total
  ---  --------  -------  --------  --------
  0         597  92.1 us   1.00 ms  55.01 ms
  1         597  60.1 us  728.7 us  35.85 ms
MPI traffic
  Rank  Halo messages sent  Halo sent  Halo received  Migration sent  Migration received  Gather sent  Gather received
  ----  ------------------  ---------  -------------  --------------  ------------------  -----------  ---------------
  0                     99  198.0 KiB      198.0 KiB         8.0 KiB            16.0 KiB          0 B              0 B
  1                     99  198.0 KiB      198.0 KiB        16.0 KiB             8.0 KiB          0 B              0 B
Load balancing
  Decision  Iteration  Result         Time/iteration  Migration  Migration time  Decision time  Reason
  --------  ---------  -------  --------------------  ---------  --------------  -------------  ----------------------------
  warm-up          10  applied  219.0 us -> 175.2 us    8.0 KiB        142.9 us        12.9 us  change 0.1 >= threshold 0.05
  1                50  applied  472.8 us -> 315.2 us   16.0 KiB        161.1 us        14.0 us  change 0.2 >= threshold 0.05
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
