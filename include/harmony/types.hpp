// Public data types of the HARMONY runtime.
//
// Everything a user needs to describe devices, fields (distributed buffers),
// kernels, launch geometry, halo exchange and load-balancing policies.

#ifndef HARMONY_TYPES_HPP
#define HARMONY_TYPES_HPP

#include <mpi.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace harmony {

// Every error raised by the runtime (OpenCL, MPI or misuse of the API).
class Error : public std::runtime_error {
public:
    explicit Error(const std::string& msg) : std::runtime_error(msg) {}
};

// ---------------------------------------------------------------------------
// Enumerations
// ---------------------------------------------------------------------------

enum class DeviceKind {
    all,
    cpu,
    gpu,
    accelerator
};

enum class BufferUsage {
    read_only,
    write_only,
    read_write
};

// How a field must be moved when the domain is repartitioned.
enum class RedistributionDependency {
    none,          // replicated / read-only data (e.g. parameters): never moved
    proportional,  // element i belongs to the device that owns element i
    total          // reserved: every device needs the whole field
};

enum class BalanceMode {
    off,
    static_threshold,   // a single rebalance attempt (after the warm-up)
    dynamic_threshold,  // a rebalance attempt every `interval` iterations
    static_profiled,    // like static_threshold, decided by the cost model
    dynamic_profiled,   // like dynamic_threshold, decided by the cost model
    hierarchical,       // two-phase intra-node + hysteresis-gated inter-node
    adaptive            // coherence-bounded cost-benefit with lockstep AIMD scheduling
};

// Load-calculation algorithm used by automatic balancing (R4).
enum class BalanceAlgorithm {
    erad,     // deterministic throughput-proportional shares
    hwtopolb  // bounded stochastic perturbation around throughput shares
};

// How a kernel uses a field argument. The runtime derives from it the
// dependencies between kernels, which halos to exchange and when.
enum class Access {
    read,
    write,       // the kernel overwrites every element of its partition
    read_write
};

// What happens right before the halos are exchanged.
enum class HaloSync {
    overlap,  // no wait: the exchange runs while the interior is computed
    local,    // wait until this rank's devices finish the interior
    global    // local + MPI barrier (every rank starts the exchange together)
};

// ---------------------------------------------------------------------------
// Handles and kernel arguments
// ---------------------------------------------------------------------------

struct FieldHandle {
    int value{-1};
};

struct KernelHandle {
    int value{-1};
};

// Raw bytes of a scalar kernel argument (int, float, struct, ...).
struct ScalarArg {
    std::vector<unsigned char> bytes;

    ScalarArg() = default;

    template <typename T, typename = std::enable_if_t<std::is_trivially_copyable_v<T>>>
    ScalarArg(const T& value) : bytes(sizeof(T)) {
        std::memcpy(bytes.data(), &value, sizeof(T));
    }
};

// A field passed to a kernel and how the kernel uses it. When the access is
// not given (KernelBindingBuilder::arg(index, field)) the runtime uses:
//   replicated fields (RedistributionDependency::none)  -> read
//   fields in one of the step's halo exchanges          -> read
//   any other field                                     -> read_write
struct FieldArg {
    FieldHandle field;
    std::optional<Access> access{};
};

using KernelArg = std::variant<FieldArg, ScalarArg>;

// ---------------------------------------------------------------------------
// Devices and partitions
// ---------------------------------------------------------------------------

struct DeviceSelection {
    DeviceKind kind{DeviceKind::all};
    int max_devices_per_rank{0};  // 0 = no limit
    int kernel_queues{4};         // independent kernels that may run at once on a device

    // Compute units of every CPU device left free for the MPI process (which
    // drives the other devices and MPI). The CPU device is then created as an
    // OpenCL sub-device with the remaining units. 0 = use the whole CPU.
    int cpu_host_cores{0};
};

struct DeviceInfo {
    int rank{0};
    std::string host;                // host name of the owning MPI process
    int local_index{-1};
    int global_index{-1};
    std::string name;
    DeviceKind kind{DeviceKind::all};
    unsigned int compute_units{0};
    std::uint64_t global_memory{0};  // bytes (CL_DEVICE_GLOBAL_MEM_SIZE)
    std::uint64_t max_buffer{0};     // largest buffer (CL_DEVICE_MAX_MEM_ALLOC_SIZE); each field is one buffer
};

// Contiguous slice [global_offset, global_offset + element_count) of the
// domain assigned to one device. local_index is -1 on non-owning ranks.
struct DevicePartition {
    int device_global_index{-1};
    int owning_rank{-1};
    int local_index{-1};
    std::size_t global_offset{0};
    std::size_t element_count{0};
};

struct DeviceTiming {
    double kernel_seconds_last{0.0};
    double kernel_seconds_avg{0.0};
    std::uint64_t samples{0};
};

// ---------------------------------------------------------------------------
// Hardware topology metrics
// ---------------------------------------------------------------------------

struct TopoMetrics {
    // Per-device PCIe round-trip latency in nanoseconds (ns).
    std::vector<double> pcie_latency_ns;
    // Per-device PCIe peak bandwidth in gigabytes per second (GB/s).
    std::vector<double> pcie_bandwidth_gbps;
    // Rank-to-rank MPI latency in nanoseconds, indexed by [src_rank * rank_count + dst_rank].
    std::vector<double> mpi_latency_ns;
    // Rank-to-rank MPI bandwidth in gigabytes per second with the same indexing.
    std::vector<double> mpi_bandwidth_gbps;
    bool synthetic{false};

    // Flat N x N matrix of NUMA distances (where N is the number of NUMA nodes).
    std::vector<int> numa_distance;
    // Mapping from global device index to NUMA node index.
    std::vector<int> device_numa_node;

    // Per-device memory contention factor in [1.0, inf), where 1.0 = no contention.
    std::vector<double> memory_contention_factor;
    // Per-device Thermal Design Power in watts (W).
    std::vector<double> thermal_tdp_watts;
    // Per-device current measured power draw in watts (W).
    std::vector<double> current_power_watts;
};

// ---------------------------------------------------------------------------
// Specifications
// ---------------------------------------------------------------------------

// A distributed buffer. Its size is
// global_elements * units_per_element * bytes_per_unit bytes.
struct FieldSpec {
    std::string name;
    std::size_t global_elements = 0;
    std::size_t units_per_element = 0;
    std::size_t bytes_per_unit = 0;
    BufferUsage usage = BufferUsage::read_write;
    const void* host_ptr = nullptr;  // optional initial data
    RedistributionDependency redistribution = RedistributionDependency::proportional;
};

// Description of the application, shown in the run header.
struct RunInfo {
    std::string application;                                      // e.g. "cardiac_tissue"
    std::vector<std::pair<std::string, std::string>> parameters;  // name, value (in order)
};

struct KernelSpec {
    std::string source_file;
    std::string entry_point;
    std::string build_options;
};

// Domain decomposition. Partition boundaries are always multiples of
// `granularity` elements (e.g. one XY plane of a 3D mesh).
struct PartitionSpec {
    std::size_t global_elements{0};
    std::size_t units_per_element{0};
    std::size_t bytes_per_unit{0};
    std::size_t granularity{1};
};

// ---------------------------------------------------------------------------
// Execution steps
// ---------------------------------------------------------------------------

// Where a kernel runs. The domain is split among the devices, so each device
// launches the kernel over its own partition only.
struct LaunchGeometry {
    std::size_t global_offset{0};             // added to every work-item id
    std::size_t global_size{0};               // 0 or PartitionSpec::global_elements
    std::optional<std::size_t> local_size{};  // work-group size (default: driver)
};

// A kernel with its arguments (built with Runtime::bind()).
struct KernelBinding {
    KernelHandle kernel;
    std::vector<std::pair<unsigned, KernelArg>> args;
};

// One kernel launch inside a step.
struct KernelInvocation {
    KernelBinding binding;
    LaunchGeometry geometry;
};

// Fields whose borders (`width_elements` elements on each side of every
// partition) are copied between neighbouring devices before a kernel reads
// them. The exchange only happens when the field changed since the last one.
struct HaloSpec {
    std::size_t width_elements{0};
    std::vector<FieldHandle> fields;
};

struct AutoBalancePolicy {
    BalanceMode mode{BalanceMode::off};

    // Balancing attempts happen at multiples of `interval`:
    //   dynamic modes: iterations interval, 2*interval, 3*interval, ...
    //   static modes:  only iteration `interval`.
    int interval{0};

    // Threshold modes: minimum L2 distance between the current and the
    // proposed cumulative loads to accept a rebalance (e.g. 0.05).
    float threshold{0.0f};

    // Total number of iterations of the run (used by the profiled modes).
    int total_iterations{0};

    // Linear segments of the migration-cost profile
    // (output of tools/migration_profiler).
    std::string profiling_file;

    // Warm-up probe (0 = none): at iteration `warmup` the runtime measures
    // the devices and adjusts the division with the same rule, so the run
    // does not stay long with the initial (equal) division. The probe is NOT
    // a balancing attempt: the attempts keep their schedule (multiples of
    // `interval`) and a static policy still makes its single attempt.
    int warmup{0};

    // Load-calculation algorithm (R4).
    BalanceAlgorithm algorithm{BalanceAlgorithm::erad};
    float perturbation_factor{0.0f};
    unsigned int seed{0};  // 0 = auto-generate on rank 0 and broadcast via MPI_Bcast

    // Contention and power-capping controls (R5).
    bool use_contention_adjustment{false};
    bool use_power_cap{false};
    double power_budget_watts{0.0};

    // NUMA migration cost-to-gain ratio threshold (R2, default 0.50).
    // If < 0.0, falls back to Runtime::numa_cost_gain_ratio_threshold().
    double numa_cost_gain_ratio_threshold{0.50};

    // Adaptive mode only: optional non-blocking OpenCL event skew watchdog
    // evaluated at deterministic power-of-two stride checkpoints (every 16 steps) when W >= 64.
    bool enable_skew_watchdog{false};
};

// Extra meaning of a field in a step (Runtime::step().tag_field()).
enum class StepFieldRole {
    // Moved to its new owner when a rebalance is applied. Without any tag,
    // every proportional field used by the step is moved; tagging only the
    // fields that hold state (e.g. the buffer just written in a ping-pong
    // scheme) avoids moving data that will be overwritten anyway.
    rebalance_source
};

struct StepFieldTag {
    FieldHandle field;
    StepFieldRole role{StepFieldRole::rebalance_source};
};

// One iteration of the application: kernels with sequential semantics.
// The result is always the same as running them one after another; the
// runtime overlaps the ones that do not depend on each other.
struct ExecutionStep {
    std::string name;
    std::vector<KernelInvocation> invocations;
    std::vector<HaloSpec> halos;  // one per with_halo_exchange()
    HaloSync halo_sync{HaloSync::overlap};
    AutoBalancePolicy balance{};
    bool synchronize_at_end{false};
    std::vector<StepFieldTag> field_tags;
};

// ---------------------------------------------------------------------------
// Timing report (Runtime::timing_report / print_timing_report)
//
// Every time covers the interval between start_timing() and stop_timing().
// ---------------------------------------------------------------------------

// Exclusive activity of one device over an interval, from OpenCL profiling
// events: kernel + halo + migration + gather + other + idle = the interval.
// Commands that overlap are counted once, with priority to kernels, then
// halo, migration, gather and other copies.
struct DeviceActivityTimes {
    double kernel_seconds{0.0};     // OpenCL kernels running
    double halo_seconds{0.0};       // halo copies (reads, writes and device-to-device copies)
    double migration_seconds{0.0};  // data migration after a rebalance
    double gather_seconds{0.0};     // reads of Runtime::gather()
    double other_seconds{0.0};      // other copies
    double wait_seconds{0.0};       // idle: no command running (waiting for other devices, MPI or the host)

    double transfer_seconds() const { return halo_seconds + migration_seconds + gather_seconds + other_seconds; }
};

// Kind of a copy between host and device memory (or between devices).
enum class CopyKind : int {
    halo_read,        // device -> host, halo for another process or context
    halo_write,       // host -> device, halo from another process or context
    halo_copy,        // device -> device, same OpenCL context
    migration_read,   // device -> host, data migration
    migration_write,  // host -> device, data migration
    gather_read,      // device -> host, Runtime::gather()
    other,
    count
};

// One kernel on one device.
struct KernelStats {
    std::string name;
    std::size_t launches{0};  // NDRange launches (a step may launch a kernel more than once per device)
    double seconds{0.0};      // sum of the launch durations
};

// One kind of copy on one device.
struct CopyStats {
    CopyKind kind{CopyKind::other};
    std::size_t count{0};
    std::size_t bytes{0};
    double seconds{0.0};  // sum of the copy durations
};

// What one device did between start_timing() and stop_timing() (or until now).
// Idle time of a device (DeviceActivityTimes::wait_seconds) split by what its
// MPI process was doing meanwhile. Device intervals are placed on the host
// clock with the offset measured from completed commands; the parts are
// scaled to add up to wait_seconds.
struct DeviceIdleTimes {
    double launch_seconds{0.0};         // enqueuing kernels and copies
    double device_wait_seconds{0.0};    // waiting for another device of the process
    double halo_seconds{0.0};           // preparing halo copies
    double mpi_halo_seconds{0.0};       // MPI: waiting for halos of another process
    double mpi_migration_seconds{0.0};  // MPI: migrated data
    double mpi_balance_seconds{0.0};    // MPI: balancing measurements
    double mpi_sync_seconds{0.0};       // MPI: synchronization (barriers, collectives of statistics)
    double migration_seconds{0.0};      // data migration (local part)
    double balance_seconds{0.0};        // balancing decision
    double gather_seconds{0.0};         // Runtime::gather()
    double statistics_seconds{0.0};     // periodic statistics
    double unmeasured_seconds{0.0};     // outside the runtime (application code)
};

struct DeviceReport {
    int global_index{-1};
    int rank{-1};
    std::string name;
    DeviceKind kind{DeviceKind::all};
    std::size_t elements{0};       // size of its partition at the end
    DeviceActivityTimes activity;  // adds up to the wall time
    DeviceIdleTimes idle;          // activity.wait_seconds split by what the process was doing
    std::vector<KernelStats> kernels;  // every kernel launched on the device
    std::vector<CopyStats> copies;     // every kind of copy made on the device
    std::size_t commands{0};           // kernels and copies completed
    double queue_seconds{0.0};         // sum over commands of (start - enqueue): time in the queue,
                                       // including the wait for the commands it depends on
    double queue_max_seconds{0.0};     // longest time in the queue of one command
    // Same values grouped as before (kept for compatibility):
    double compute_seconds{0.0};   // = activity.kernel_seconds
    double transfer_seconds{0.0};  // = activity.transfer_seconds()
    double idle_seconds{0.0};      // = activity.wait_seconds
};

// Time of one device in six exclusive parts that add up to the wall time:
// what the device did (OpenCL kernels and copies) and, while it was idle,
// what held it: its MPI process enqueuing commands or waiting for another
// device (OpenCL), waiting for MPI, or running host code.
struct DeviceTimeBreakdown {
    double kernel_seconds{0.0};          // OpenCL kernels running
    double copy_seconds{0.0};            // OpenCL copies: halo, data migration, gather, other
    double wait_opencl_seconds{0.0};     // idle while the process enqueued commands or waited for another device
    double wait_mpi_halo_seconds{0.0};   // idle while the process waited for the MPI halo exchange
    double wait_mpi_other_seconds{0.0};  // idle during other MPI: load balancing (measurements, migrated data), synchronization
    double wait_host_seconds{0.0};       // idle while the process ran host code: HARMONY (balancing
                                         // decision, statistics) or the application
};

// Breakdown of a device of a TimingReport (or of an interval of one).
inline DeviceTimeBreakdown time_breakdown(const DeviceReport& d) {
    const DeviceActivityTimes& a = d.activity;
    const DeviceIdleTimes& i = d.idle;
    DeviceTimeBreakdown b;
    b.kernel_seconds = a.kernel_seconds;
    b.copy_seconds = a.transfer_seconds();
    b.wait_opencl_seconds =
        i.launch_seconds + i.device_wait_seconds + i.halo_seconds + i.migration_seconds + i.gather_seconds;
    b.wait_mpi_halo_seconds = i.mpi_halo_seconds;
    b.wait_mpi_other_seconds = i.mpi_migration_seconds + i.mpi_balance_seconds + i.mpi_sync_seconds;
    b.wait_host_seconds = i.balance_seconds + i.statistics_seconds + i.unmeasured_seconds;
    return b;
}

// MPI traffic of one process.
struct MpiTraffic {
    std::size_t halo_messages_sent{0};
    std::size_t halo_bytes_sent{0};
    std::size_t halo_bytes_received{0};
    std::size_t migration_bytes_sent{0};
    std::size_t migration_bytes_received{0};
    std::size_t gather_bytes_sent{0};
    std::size_t gather_bytes_received{0};
};

// How the CPU of one MPI process spent the wall time. Every field is
// exclusive (no time is counted twice), so they add up to the wall time.
struct RankReport {
    int rank{-1};
    std::string host;
    double launch_seconds{0.0};         // execute(): preparing and enqueueing kernels
    double device_wait_seconds{0.0};    // waiting for kernels/transfers to finish
    double halo_seconds{0.0};           // halo exchange (without its waits)
    double mpi_halo_seconds{0.0};       // MPI waits: halo exchange
    double mpi_migration_seconds{0.0};  // MPI waits: data migration
    double mpi_balance_seconds{0.0};    // MPI waits: balancing decisions
    double mpi_sync_seconds{0.0};       // MPI waits: synchronization (barriers, collectives of statistics)
    double migration_seconds{0.0};      // moving data after a rebalance (without MPI)
    double balance_seconds{0.0};        // measuring and deciding (without MPI)
    double gather_seconds{0.0};         // Runtime::gather()
    double statistics_seconds{0.0};     // collecting and printing periodic statistics
    double unmeasured_seconds{0.0};     // outside the runtime (application code, ...)
    std::size_t peak_memory_bytes{0};   // peak resident host memory (RAM) of the process
    double cpu_seconds{0.0};            // CPU time of the process (user + system, all threads)
    int cpu_cores{0};                   // CPUs the process may run on (its affinity mask)
    MpiTraffic traffic;

    double mpi_seconds() const {
        return mpi_halo_seconds + mpi_migration_seconds + mpi_balance_seconds + mpi_sync_seconds;
    }
};

// One load-balancing attempt (automatic or rebalance_to()). The vectors have
// one entry per device (global index order).
struct BalanceRecord {
    int number{0};                       // 1, 2, 3, ... (0 = warm-up probe)
    bool warmup_probe{false};            // the warm-up probe, not a balancing attempt
    std::size_t iteration{0};
    std::string policy;                  // "static threshold", "dynamic profiled", ..., "manual"
    bool applied{false};
    std::string reason;
    std::size_t window_iterations{0};    // iterations measured for the decision
    std::vector<double> window_seconds;  // kernel time of each device in those iterations
    double iteration_seconds_before{0.0};  // slowest device, per iteration (measured)
    double iteration_seconds_after{0.0};   // slowest device, per iteration (expected)
    std::vector<std::size_t> elements_before;
    std::vector<std::size_t> elements_after;
    std::size_t bytes_moved{0};
    double decision_seconds{0.0};
    double migration_seconds{0.0};
    std::string algorithm{"erad"};        // "erad", "hwtopolb", or "manual"
    float perturbation_factor{0.0f};
    unsigned int seed{0};
    bool contention_adjusted{false};
    bool power_capped{false};
    double power_budget_watts{0.0};
    double throttle_factor{1.0};
};

// The critical path: the time of the slowest device (the one with most
// kernel time), split as in DeviceTimeBreakdown. It adds up to the wall time.
struct TimelineReport {
    int rank{-1};    // process of the slowest device
    int device{-1};  // slowest device (global index)
    DeviceTimeBreakdown time;
};

// A named value reported by the application (Runtime::add_result()).
struct ApplicationResult {
    std::string name;
    std::string value;
};

// Statistics of one interval of the run (Runtime::set_statistics_interval):
// iterations (first_iteration, last_iteration], counted from start_timing().
// Every time covers only that interval; it adds up to wall_seconds.
struct ProgressRecord {
    std::size_t first_iteration{0};  // last iteration of the previous interval (0 at the start)
    std::size_t last_iteration{0};
    double start_seconds{0.0};       // start of the interval, since start_timing()
    double wall_seconds{0.0};        // duration of the interval
    std::string trigger;             // "interval", "balancing" or "warm-up probe"
    std::vector<DeviceReport> devices;
    std::vector<RankReport> ranks;
};

struct TimingReport {
    double wall_seconds{0.0};   // between start_timing() and stop_timing()
    std::size_t iterations{0};  // execute() calls in the same interval
    std::vector<DeviceReport> devices;
    std::vector<RankReport> ranks;
    std::vector<BalanceRecord> balance;
    TimelineReport timeline;
    std::vector<ApplicationResult> results;
    std::vector<ProgressRecord> progress;  // statistics of every interval printed during the run
};

} // namespace harmony

#endif // HARMONY_TYPES_HPP
