// Private implementation of harmony::Runtime.
//
// The class is declared here and implemented across src/impl/*.cpp, one file
// per responsibility:
//
//   devices.cpp         MPI start-up/shutdown, OpenCL discovery, teardown
//   resources.cpp       fields (buffers) and kernels
//   partitioning.cpp    domain decomposition and load <-> partition mapping
//   execution.cpp       execute(): kernel calls, queues, halo needs, balancing trigger
//   events.cpp          dependency tracking, kernel statistics, synchronization
//   communication.cpp   chunked MPI transfers and gather()
//   halo.cpp            halo exchange between neighbouring partitions
//   redistribution.cpp  data migration after a repartition, rebalance_to()
//   balancing.cpp       automatic load-balancing policies
//   timing.cpp          phase timers and the timing report (data)
//   logging.cpp         everything printed: run header, balancing log, summary, CSV

#ifndef HARMONY_RUNTIME_IMPL_HPP
#define HARMONY_RUNTIME_IMPL_HPP

#include "harmony/runtime.hpp"
#include "detail/checks.hpp"
#include "detail/format.hpp"
#include "detail/opencl_resources.hpp"

#include <CL/cl.h>
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace harmony {

namespace detail {
// Statistics of the interval between two cumulative reports (prev may be
// null: the interval starts at start_timing()). Defined in impl/logging.cpp.
TimingReport interval_statistics(const TimingReport& now, const TimingReport* prev);
} // namespace detail


// What the CPU of this process is doing. Times are exclusive: a phase that
// starts inside another pauses it (see PhaseTimer), so the phases add up to
// the time spent inside the runtime; the rest is "unmeasured".
enum class Phase : int {
    launch,         // execute(): preparing and enqueueing kernels
    device_wait,    // waiting for kernels/transfers to finish
    halo,           // halo exchange (planning, enqueueing copies)
    mpi_halo,       // MPI waits of the halo exchange
    mpi_migration,  // MPI transfers of a data migration
    mpi_balance,    // MPI collectives of a balancing decision
    mpi_sync,       // MPI synchronization: barriers and the collectives of statistics
    migration,      // moving data after a rebalance
    balance,        // measuring and deciding a rebalance
    gather,         // Runtime::gather()
    statistics,     // collecting and printing periodic statistics
    count
};

namespace detail {

// A command whose profiling information is collected once it completes.
struct PendingCommand {
    cl_event event{nullptr};
    double enqueued{0.0};                 // host time (MPI_Wtime) after the command was enqueued
    int kernel{-1};                       // kernel id, or -1 for a copy
    CopyKind copy{CopyKind::other};       // kind of copy (copies only)
    std::size_t bytes{0};                 // bytes copied (copies only)
};

// Activity of one device from OpenCL profiling events.
//
// Busy time is kept as nested unions of command intervals:
//   [0] kernels  [1] + halo  [2] + migration  [3] + gather  [4] + other copies (all commands)
// The exclusive time of each activity is the difference of two consecutive
// unions, so overlapping commands are counted once, with priority to kernels.
struct DeviceActivity {
    static constexpr int kUnions = 5;
    // Idle time by what the process was doing: one slot per Phase, and the
    // last one for "outside the runtime".
    static constexpr int kIdleSlots = static_cast<int>(Phase::count) + 1;
    static constexpr int kCopyKinds = static_cast<int>(CopyKind::count);

    std::array<double, kUnions> total{};   // since start_timing()
    std::array<double, kUnions> window{};  // since the last balancing decision
    std::array<double, kUnions> until{};   // end of the last counted interval of each union

    std::vector<std::size_t> kernel_launches;  // by kernel id
    std::vector<double> kernel_seconds;        // by kernel id (sum of durations)
    std::array<std::size_t, kCopyKinds> copy_count{};
    std::array<std::size_t, kCopyKinds> copy_bytes{};
    std::array<double, kCopyKinds> copy_seconds{};
    std::size_t commands{0};
    double queue_seconds{0.0};
    double queue_max_seconds{0.0};
    double queue_max_interval_seconds{0.0};  // since the last periodic statistics

    // Idle time split by host phase, since start_timing() (not scaled; see
    // Runtime::Impl::attribute_idle).
    std::array<double, kIdleSlots> idle{};
    double attributed_until{0.0};                     // host time up to which idle time is split
    std::vector<std::pair<double, double>> busy_host;  // busy intervals not yet split, host clock
    double clock_offset{0.0};                         // device clock - host clock (seconds)
    bool has_clock_offset{false};

    void clear_totals() {
        total.fill(0.0);
        idle.fill(0.0);
        std::fill(kernel_launches.begin(), kernel_launches.end(), 0);
        std::fill(kernel_seconds.begin(), kernel_seconds.end(), 0.0);
        copy_count.fill(0);
        copy_bytes.fill(0);
        copy_seconds.fill(0.0);
        commands = 0;
        queue_seconds = 0.0;
        queue_max_seconds = 0.0;
        queue_max_interval_seconds = 0.0;
    }
};

// Scales the parts of `idle` so that they add up to `wait` (all to
// unmeasured_seconds when nothing was split).
inline void scale_idle(DeviceIdleTimes& idle, double wait) {
    double* v[] = {&idle.launch_seconds, &idle.device_wait_seconds, &idle.halo_seconds, &idle.mpi_halo_seconds,
                   &idle.mpi_migration_seconds, &idle.mpi_balance_seconds, &idle.mpi_sync_seconds,
                   &idle.migration_seconds, &idle.balance_seconds, &idle.gather_seconds,
                   &idle.statistics_seconds, &idle.unmeasured_seconds};
    double sum = 0.0;
    for (double* x : v) sum += std::max(0.0, *x);
    if (sum <= 0.0) {
        for (double* x : v) *x = 0.0;
        idle.unmeasured_seconds = std::max(0.0, wait);
        return;
    }
    for (double* x : v) *x = std::max(0.0, *x) * wait / sum;
}

// Union that a copy belongs to first (see DeviceActivity).
inline int copy_category(CopyKind kind) {
    switch (kind) {
        case CopyKind::halo_read:
        case CopyKind::halo_write:
        case CopyKind::halo_copy: return 1;
        case CopyKind::migration_read:
        case CopyKind::migration_write: return 2;
        case CopyKind::gather_read: return 3;
        default: return 4;
    }
}

// A field argument with its access and halo resolved for one step.
struct ResolvedFieldArg {
    FieldHandle field;
    Access access{Access::read};
    std::size_t halo{0};  // only for reads of fields in a halo exchange
};

} // namespace detail

// Exclusive activity times from the nested unions of detail::DeviceActivity
// (kUnions values) over an interval of `wall` seconds (timing.cpp).
DeviceActivityTimes activity_times(const double* unions, double wall);

class Runtime::Impl {
public:
    Impl(int& argc, char**& argv);
    ~Impl();

    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;

    // --- devices.cpp --------------------------------------------------------
    void initialize_mpi_from_runtime();
    void discover_devices(const DeviceSelection& selection);
    void set_simulated_devices_count(int count) noexcept;
    void set_simulated_ranks_for_testing(int ranks) noexcept;
    void set_simulated_times(const std::vector<double>& times) noexcept;
    void clear_simulated_times() noexcept;
    void set_simulated_halo_times(const std::vector<double>& times) noexcept;
    void clear_simulated_halo_times() noexcept;
    void set_simulated_migration_seconds(double seconds) noexcept;
    void clear_simulated_migration_seconds() noexcept;
    void set_topo_metrics(const TopoMetrics& metrics);
    const std::optional<TopoMetrics>& topo_metrics() const noexcept { return topo_metrics_; }
    void set_numa_cost_gain_ratio_threshold(double threshold) noexcept {
        numa_cost_gain_ratio_threshold_ = threshold;
    }
    double numa_cost_gain_ratio_threshold() const noexcept {
        return numa_cost_gain_ratio_threshold_;
    }
    void print_devices(std::ostream& os) const;

    const std::vector<DeviceInfo>& devices() const noexcept { return devices_; }
    const std::vector<DeviceInfo>& global_devices() const noexcept { return global_devices_; }
    const std::vector<DevicePartition>& partitions() const noexcept { return partitions_; }
    const std::vector<DeviceTiming>& device_timings() const noexcept { return device_timings_; }
    int rank() const noexcept { return rank_; }
    int size() const noexcept { return simulated_ranks_ > 0 ? simulated_ranks_ : mpi_size_; }
    MPI_Comm communicator() const noexcept { return comm_; }

    // --- resources.cpp ------------------------------------------------------
    FieldHandle create_field(const FieldSpec& spec);
    KernelHandle create_kernel(const KernelSpec& spec);

    // --- partitioning.cpp ---------------------------------------------------
    void set_partition(const PartitionSpec& spec);
    void print_partitions(const std::string& title, std::ostream& os) const;

    // --- execution.cpp ------------------------------------------------------
    void execute(const ExecutionStep& step);

    // --- redistribution.cpp -------------------------------------------------
    void rebalance_to(const std::vector<float>& loads);

    // --- communication.cpp --------------------------------------------------
    void gather(FieldHandle field, void* host_dst, std::size_t bytes);

    // --- events.cpp ---------------------------------------------------------
    void synchronize(bool force_finish);

    // --- timing.cpp ---------------------------------------------------------
    void start_timing();
    double stop_timing();
    TimingReport timing_report();
    // With interval_queue_max, DeviceReport::queue_max_seconds is the maximum
    // since the last periodic statistics (and that maximum is reset).
    TimingReport collect_report(bool interval_queue_max);  // collective
    // Counters of this process (no MPI) and the report built from the
    // counters of every process.
    std::vector<double> pack_counters(bool interval_queue_max, int kernel_count);
    TimingReport build_report(const std::vector<const double*>& rank_data, int kernel_count, std::size_t iterations,
                              std::optional<double> measured_wall) const;
    void gather_host_names();  // collective, once
    // Samples of the execution report without statistics: kept by each
    // process (no MPI) and exchanged by flush_samples() (collective).
    void record_sample(const char* trigger);
    void flush_samples();
    void print_timing_report(std::ostream& os);
    void write_timing_report(const std::string& path);
    void set_verbose(bool verbose) { verbose_ = verbose; }

    // --- logging.cpp --------------------------------------------------------
    void set_run_info(const RunInfo& info) { run_info_ = info; }
    void add_result(const std::string& name, const std::string& value) { results_.push_back({name, value}); }
    void set_statistics_interval(int iterations) { statistics_interval_ = iterations > 0 ? iterations : 0; }
    void set_execution_report(const std::string& path, int sample_iterations) {
        execution_report_path_ = path;
        execution_report_interval_ = sample_iterations > 0 ? sample_iterations : 0;
    }
    void write_execution_report(const std::string& path);
    int sample_interval(const ExecutionStep& step) const;

private:
    // While alive, the CPU time is charged to `phase` (the enclosing phase is
    // paused and resumed at destruction).
    class PhaseTimer {
    public:
        PhaseTimer(Impl& impl, Phase phase);
        ~PhaseTimer();
        PhaseTimer(const PhaseTimer&) = delete;
        PhaseTimer& operator=(const PhaseTimer&) = delete;

    private:
        Impl& impl_;
    };
    void enter_phase(Phase phase);
    void leave_phase();
    // Seconds charged to `phase` so far, including the running part when it
    // is the current phase.
    double phase_seconds_now(Phase phase) const;
    // Seconds spent computing a balancing decision (without the waits for
    // queued kernels and for the other ranks, which have their own phases).
    double decision_seconds_now() const { return phase_seconds_now(Phase::balance); }

    // --- devices.cpp --------------------------------------------------------
    void release_opencl_objects();
    void clear_runtime_state();
    void gather_global_device_info();

    // --- resources.cpp ------------------------------------------------------
    void write_initial_field_data(FieldHandle h, const void* host_ptr);
    detail::RegisteredField& field_or_throw(FieldHandle h, const char* context);

    // --- partitioning.cpp ---------------------------------------------------
    int owner_rank_of_global_device(int g) const;
    int local_index_of_global_device(int g) const;
    void rebuild_partitions_equal_like_wrapper();
    std::size_t cut_unit(std::size_t parts) const;
    void fill_partitions_from_loads(const std::vector<float>& loads,
                                    std::vector<DevicePartition>& out,
                                    bool allow_empty = false) const;
    std::vector<DevicePartition> partitions_from_loads(const std::vector<float>& loads,
                                                       bool allow_empty = false) const;
    void fill_loads_from_partitions(const std::vector<DevicePartition>& parts,
                                    std::vector<float>& out) const;
    std::vector<float> loads_from_partitions(const std::vector<DevicePartition>& parts) const;

    // --- execution.cpp ------------------------------------------------------
    // Which part of each partition a launch covers.
    enum class LaunchPart { full, interior, border };

    using ResolvedFieldArg = detail::ResolvedFieldArg;

    std::vector<ResolvedFieldArg> resolve_field_args(const KernelInvocation& ki, const ExecutionStep& step) const;
    void validate_invocation(const KernelInvocation& ki, const std::vector<ResolvedFieldArg>& fields) const;
    void prune_micro_partitions_for_halos(std::size_t max_halo_width);
    void bump_partition_generation() noexcept {
        ++partition_generation_;
        verified_safe_halo_width_ = 0;
    }
    std::vector<std::size_t> assign_queues(const std::vector<std::vector<ResolvedFieldArg>>& fields) const;
    void run_invocation(const KernelInvocation& ki, const std::vector<ResolvedFieldArg>& fields,
                        std::size_t queue_slot, HaloSync sync);
    void run_full_phase(detail::RegisteredKernel& rk, const KernelInvocation& ki,
                        const std::vector<ResolvedFieldArg>& fields, std::size_t queue_slot);
    void run_interior_phase(detail::RegisteredKernel& rk, const KernelInvocation& ki,
                            const std::vector<ResolvedFieldArg>& fields, std::size_t queue_slot, std::size_t halo);
    void run_border_phase(detail::RegisteredKernel& rk, const KernelInvocation& ki,
                          const std::vector<ResolvedFieldArg>& fields, std::size_t queue_slot, std::size_t halo);
    void enqueue_range(std::size_t local_device, cl_kernel kernel, const KernelInvocation& ki,
                       const std::vector<ResolvedFieldArg>& fields, std::size_t queue_slot, LaunchPart part,
                       std::size_t offset, std::size_t count);
    std::vector<cl_event> field_dependencies_for_binding(const std::vector<ResolvedFieldArg>& fields,
                                                         std::size_t local_device, LaunchPart part) const;
    void record_field_events(const std::vector<ResolvedFieldArg>& fields, std::size_t local_device,
                             LaunchPart part, cl_event ev);
    void bind_kernel_args(std::size_t local_device, cl_kernel kernel, const KernelBinding& binding);
    std::size_t default_group_size(const KernelInvocation& ki, std::size_t local_device, cl_kernel kernel);
    void wait_before_halo_exchange(HaloSync sync);
    std::vector<FieldHandle> fields_with_role(const ExecutionStep& step, StepFieldRole role) const;
    std::vector<FieldHandle> fields_used_by(const ExecutionStep& step) const;
    void maybe_balance_after_step(const ExecutionStep& step);
    std::vector<FieldHandle> unique_existing_proportional_fields(const std::vector<FieldHandle>& input) const;

    // --- events.cpp ---------------------------------------------------------
    void set_field_read_event(detail::AccessTracker& tracker, cl_event ev);
    void set_field_write_event(detail::AccessTracker& tracker, cl_event ev);
    void release_tracked_field_events();

    // Kernel statistics: durations (sum) and busy time (union of the kernel
    // intervals of a device) go to the totals and to the balance window.
    void append_balance_window_kernel_events(std::size_t local_device, cl_event ev, int kernel);
    void track_transfer_event(std::size_t local_device, cl_event ev, CopyKind kind, std::size_t bytes);
    void update_balance_window_events(bool wait);
    void reset_balance_window_events(bool wait_for_events = true);
    void fill_balance_window_elapsed_local(std::vector<double>& elapsed,
                                           std::vector<double>* elapsed_with_halo = nullptr);
    std::vector<double> compute_balance_window_elapsed_local();
    void update_device_timings(const std::vector<double>& elapsed_local);

    void synchronize_all_local_devices(bool force_finish);
    void synchronize_untimed(bool force_finish);  // local devices + MPI barrier

    // --- communication.cpp --------------------------------------------------
    int mpi_tag_upper_bound() const;
    void check_mpi_tag_base(int tag_base, std::size_t total_bytes, const char* context) const;
    void mpi_transfer_bytes_chunked(const unsigned char* sendbuf, unsigned char* recvbuf,
                                    std::size_t total_bytes, int peer_rank, int tag_base,
                                    bool do_send, bool do_recv);

    // --- halo.cpp -----------------------------------------------------------
    // Exchanges the halo of every (field, width) pair in a single batch.
    void exchange_halo_set(const std::vector<std::pair<FieldHandle, std::size_t>>& fields);

    // --- redistribution.cpp -------------------------------------------------
    void redistribute_field_intersection(FieldHandle fh,
                            const std::vector<DevicePartition>& old_parts,
                            const std::vector<DevicePartition>& new_parts);
    void redistribute_selected_registered_fields(const std::vector<FieldHandle>& fields,
                             const std::vector<DevicePartition>& old_parts,
                             const std::vector<DevicePartition>& new_parts,
                             bool synchronize_ranks = true);
    void apply_partitions(const std::vector<FieldHandle>& fields,
                          const std::vector<DevicePartition>& old_parts,
                          const std::vector<DevicePartition>& new_parts,
                          BalanceRecord& record,
                          bool synchronize_ranks = true);
    std::size_t bytes_moved(const std::vector<FieldHandle>& fields,
                            const std::vector<DevicePartition>& old_parts,
                            const std::vector<DevicePartition>& new_parts) const;
    std::vector<FieldHandle> all_field_handles() const;

    // --- balancing.cpp ------------------------------------------------------
    void validate_collective_balance_inputs(const std::vector<FieldHandle>& fields, const char* context);
    double estimate_total_migration_cost_seconds(const std::vector<FieldHandle>& fields,
                                                 const std::vector<DevicePartition>& old_parts,
                                                 const std::vector<DevicePartition>& new_parts) const;
    bool passes_numa_cost_gate(const std::vector<FieldHandle>& fields,
                               const std::vector<DevicePartition>& old_parts,
                               const std::vector<DevicePartition>& new_parts,
                               const AutoBalancePolicy& policy,
                               BalanceRecord& record);
    bool maybe_rebalance_from_timings(const std::vector<FieldHandle>& requested_fields,
                                      const AutoBalancePolicy& policy, BalanceRecord& record);
    bool maybe_rebalance_profiled(const std::vector<FieldHandle>& requested_fields,
                                  const AutoBalancePolicy& policy, BalanceRecord& record);
    bool maybe_rebalance_adaptive(const std::vector<FieldHandle>& requested_fields,
                                  const AutoBalancePolicy& policy, BalanceRecord& record,
                                  std::size_t current_window,
                                  const std::vector<HaloSpec>& halos = {},
                                  HaloSync halo_sync = HaloSync::overlap);
    bool propose_adaptive_division(std::vector<DevicePartition>& new_parts,
                                   const AutoBalancePolicy& policy, BalanceRecord& record,
                                   const std::vector<double>& times,
                                   const std::vector<HaloSpec>& halos,
                                   HaloSync halo_sync,
                                   double current_jitter,
                                   std::vector<double>& effective_capacities,
                                   std::vector<double>& unperturbed_s_hat,
                                   std::vector<double>& per_iter_times,
                                   bool& hold_sensitivity_history,
                                   std::string& proposal_note);
    bool evaluate_adaptive_pruning(std::size_t n,
                                   const std::vector<double>& times,
                                   std::size_t window_iterations,
                                   const std::vector<double>& effective_capacities,
                                   const std::vector<double>& unperturbed_s_hat,
                                   const std::vector<HaloSpec>& halos,
                                   HaloSync halo_sync,
                                   std::size_t halo_bytes_per_boundary,
                                   std::size_t halo_field_count,
                                   std::vector<float>& proposed);
    bool evaluate_adaptive_rollback(const std::vector<FieldHandle>& fields,
                                    const std::vector<double>& times,
                                    std::size_t window_iterations,
                                    std::size_t current_window,
                                    double current_jitter,
                                    std::size_t remaining_iterations,
                                    bool unbounded_total,
                                    BalanceRecord& record);
    std::size_t update_adaptive_coherence_horizon(const std::vector<double>& unperturbed_s_hat,
                                                  std::size_t current_window,
                                                  std::size_t remaining_iterations,
                                                  bool unbounded_total);
    bool maybe_rebalance_hierarchical(const std::vector<FieldHandle>& requested_fields,
                                      const AutoBalancePolicy& policy, BalanceRecord& record);
    std::vector<double> collect_global_balance_times_from_window(const char* context);
    void collect_adaptive_times_and_validate(const std::vector<FieldHandle>& fields,
                                             const char* context,
                                             bool& window_drained,
                                             bool collect_times = true);
    unsigned int synchronize_hwtopolb_seed(unsigned int policy_seed);
    unsigned int adaptive_hwtopolb_seed(unsigned int policy_seed) const;
    void apply_collective_power_cap(std::vector<float>& proposed, const AutoBalancePolicy& policy,
                                    BalanceRecord& record);
    bool propose_division(std::vector<DevicePartition>& new_parts, const AutoBalancePolicy& policy,
                          BalanceRecord& record, const char* context,
                          const std::vector<double>* precollected_times = nullptr);
    struct MigrationVolume {
        std::size_t intra_bytes{0};
        std::size_t inter_bytes{0};
        bool empty() const noexcept { return intra_bytes == 0 && inter_bytes == 0; }
    };
    MigrationVolume critical_migration_volume(const std::vector<FieldHandle>& fields,
                                                const std::vector<DevicePartition>& old_parts,
                                                const std::vector<DevicePartition>& new_parts) const;
    void load_profiling_data(const std::string& profiling_file);
    void seed_migration_priors_from_topo(const TopoMetrics& metrics);
    const detail::ProfileSegment* lookup_profile_segment(std::size_t total_bytes) const;
    double profile_segment_slope(std::size_t total_bytes) const;
    double effective_intra_slope(std::size_t total_bytes) const;
    double effective_inter_slope(std::size_t total_bytes) const;
    void update_migration_cost_model(const MigrationVolume& volume,
                                     std::size_t field_count,
                                     double migration_seconds);
    double get_migration_overhead(const MigrationVolume& volume, std::size_t field_count = 1) const;
    double get_migration_overhead(std::size_t volume, std::size_t field_count = 1) const;

    // --- logging.cpp --------------------------------------------------------
    void print_run_header(const ExecutionStep& step);
    void print_balance_interval_metrics(BalanceRecord record);
    // Collective: prints the cumulative statistics on rank 0 (and keeps them
    // for the CSV report).
    void print_statistics(const char* trigger);
    TimingReport record_interval(const char* trigger);  // collective
    TimingReport append_interval(TimingReport now, const char* trigger);
    void print_statistics_tables(std::ostream& out, const TimingReport& r, const std::string& indent) const;
    detail::Table device_table(bool with_partition) const;

    // --- state --------------------------------------------------------------
    bool mpi_initialized_by_runtime_{false};
    int& argc_;
    char**& argv_;
    int rank_{0};
    int mpi_size_{1};
    int simulated_ranks_{0};
    MPI_Comm comm_{MPI_COMM_WORLD};
    MPI_Comm halo_comm_{MPI_COMM_NULL};  // private communicator for halo messages

    std::vector<detail::PlatformContext> platforms_;
    std::vector<detail::LocalDevice> local_devices_;
    std::vector<DeviceInfo> devices_;
    std::vector<DeviceInfo> global_devices_;
    std::vector<int> all_device_counts_;  // devices per rank
    std::vector<DevicePartition> partitions_;
    std::optional<PartitionSpec> partition_;
    std::uint64_t partition_generation_{0};
    std::uint64_t verified_halo_generation_{0};
    std::size_t verified_safe_halo_width_{0};

    std::unordered_map<int, detail::RegisteredField> fields_;
    std::unordered_map<int, detail::RegisteredKernel> kernels_;
    int next_field_id_{0};
    int next_kernel_id_{0};

    std::size_t iteration_counter_{0};

    // Host staging buffers reused by every halo exchange.
    std::vector<std::vector<unsigned char>> halo_buffers_;
    // Host staging buffer reused across redistribution field-partition intersections.
    std::vector<unsigned char> migration_staging_buffer_;

    // Device statistics, per local device. "Busy" times are unions of the
    // profiled intervals (overlapping commands count once).
    std::vector<std::deque<detail::PendingCommand>> pending_kernel_events_;
    std::vector<std::deque<detail::PendingCommand>> pending_transfer_events_;
    std::vector<detail::DeviceActivity> activity_;

    // Load balancing.
    std::vector<float> current_loads_;  // cumulative
    std::vector<DeviceTiming> device_timings_;
    bool static_balance_attempted_{false};  // static modes: one attempt per run
    std::optional<AutoBalancePolicy> balance_policy_;  // last policy seen (for the report)
    std::size_t balance_window_start_iteration_{0};    // iteration the balance window started
    double balance_window_start_time_{0.0};            // MPI_Wtime() when the balance window started
    std::vector<detail::ProfileSegment> profiling_data_;
    bool profiling_loaded_{false};
    bool profiling_data_has_file_{false};
    std::string profiling_file_loaded_;
    bool migration_cost_calibrated_{false};
    bool migration_intra_calibrated_{false};
    bool migration_inter_calibrated_{false};
    double migration_slope_intra_{0.0};
    double migration_slope_inter_{0.0};
    double migration_topo_intra_prior_{0.0};
    double migration_topo_inter_prior_{0.0};
    double migration_sync_latency_{0.0};
    std::size_t migration_calibration_samples_{0};
    std::size_t migration_intra_samples_{0};
    std::size_t migration_inter_samples_{0};

    // Consolidated adaptive load-balancing state (replicated deterministically across ranks).
    struct AdaptiveCooldownState {
        std::uint64_t neg_mask{0};
        std::uint64_t pos_mask{0};
        std::vector<std::int8_t> dir_fallback;
        std::vector<std::size_t> until;

        void reset() {
            neg_mask = 0;
            pos_mask = 0;
            dir_fallback.clear();
            until.clear();
        }
    };

    struct AdaptiveSensitivityHistory {
        std::vector<double> prev_applied_shares;
        std::vector<double> prev_capacity_shares;
        std::vector<double> prev_per_iter_times;
        std::size_t hold_streak{0};

        void reset() {
            prev_applied_shares.clear();
            prev_capacity_shares.clear();
            prev_per_iter_times.clear();
            hold_streak = 0;
        }
    };

    struct AdaptiveScratchBuffers {
        std::vector<double> local_elapsed;
        std::vector<double> local_elapsed_with_halo;
        std::vector<double> allreduce_send;
        std::vector<double> allreduce_recv;
        std::vector<double> global_times;
        std::vector<double> global_kernel_times;
        std::vector<double> global_exposed_halo;
        std::vector<double> measured_cap;
        std::vector<double> eff_cap;
        std::vector<double> s_cur;
        std::vector<double> s_hat;
        std::vector<double> per_iter_times;
        std::vector<double> adj_shares;
        std::vector<double> work_shares;
        std::vector<double> pruned_shares;
        std::vector<double> eq_shares;
        std::vector<double> eq_pruned_shares;
        std::vector<double> jitter_residuals;
        std::vector<double> proposed_pruned_halo;
        std::vector<float> proposed_loads;
        std::vector<float> kept_loads;
        std::vector<float> pruned_loads;
        std::vector<float> ind_loads;
        std::vector<std::uint8_t> sens_clamped;
        std::vector<std::uint8_t> prune_blocked;
        std::vector<std::size_t> prune_candidates;
        std::vector<std::size_t> old_cuts;
        std::vector<std::size_t> cuts;
        std::vector<DevicePartition> old_parts;
        std::vector<DevicePartition> new_parts;
        std::vector<DevicePartition> kept_parts;
        std::vector<DevicePartition> pruned_parts;
        mutable std::vector<float> cum_loads;
        mutable std::vector<std::size_t> part_cuts;
        mutable std::vector<std::size_t> rank_intra_bytes;
        mutable std::vector<std::size_t> rank_inter_bytes;
    };

    struct AdaptiveState {
        // Schedule and Coherence Horizon tracking.
        bool schedule_initialized{false};
        bool discard_cold_start_pending{false};
        bool first_probe_done{false};
        std::size_t warmup_steps{0};
        std::size_t window{0};
        std::size_t last_check_iteration{0};
        std::size_t next_check_iteration{0};
        std::size_t coherence_horizon{0};
        bool horizon_polish_skip{false};
        std::vector<double> prev_shares;

        // Share-space sensitivity and reference-normalized circuit-breaker rollback.
        bool verify_pending{false};
        bool last_was_rollback{false};
        std::vector<DevicePartition> prev_partitions;
        AdaptiveSensitivityHistory sensitivity;
        std::vector<double> prev_iter_times;
        double t_max_before{0.0};
        double last_migration_cost{0.0};
        double last_gain_per_iter{0.0};
        bool last_needs_fast_verify{false};
        bool last_was_hold_release{false};
        std::size_t pre_verify_window{0};

        // Online per-iteration timing jitter (sigma_T) and prior checked baseline.
        double step_jitter{0.0};
        std::vector<double> prev_checked_iter_times;
        std::vector<std::size_t> prev_checked_elements;

        // Compact directional cooldown and reversible pruning state.
        AdaptiveCooldownState cooldown;
        std::uint64_t pruned_mask{0};
        std::vector<std::uint8_t> pruned_fallback;
        std::vector<double> cached_capacities;
        std::vector<double> cached_exposed_halo;
        bool has_halo_telemetry{false};

        // Preallocated scratch buffers to avoid steady-state heap churn in adaptive checks.
        AdaptiveScratchBuffers scratch;

        void reset() {
            schedule_initialized = false;
            discard_cold_start_pending = false;
            first_probe_done = false;
            warmup_steps = 0;
            window = 0;
            last_check_iteration = 0;
            next_check_iteration = 0;
            coherence_horizon = 0;
            horizon_polish_skip = false;
            prev_shares.clear();
            verify_pending = false;
            last_was_rollback = false;
            prev_partitions.clear();
            sensitivity.reset();
            prev_iter_times.clear();
            t_max_before = 0.0;
            last_migration_cost = 0.0;
            last_gain_per_iter = 0.0;
            last_needs_fast_verify = false;
            last_was_hold_release = false;
            pre_verify_window = 0;
            step_jitter = 0.0;
            prev_checked_iter_times.clear();
            prev_checked_elements.clear();
            cooldown.reset();
            pruned_mask = 0;
            pruned_fallback.clear();
            cached_capacities.clear();
            cached_exposed_halo.clear();
            scratch.jitter_residuals.clear();
            scratch.proposed_pruned_halo.clear();
            scratch.prune_blocked.clear();
            scratch.local_elapsed_with_halo.clear();
            scratch.global_kernel_times.clear();
            scratch.global_exposed_halo.clear();
            has_halo_telemetry = false;
        }
    };

    AdaptiveState adaptive_;

    // Timing.
    std::array<double, static_cast<int>(Phase::count)> phase_seconds_{};
    std::vector<Phase> phase_stack_;
    double phase_mark_{0.0};
    // Host phases since start_timing(), to split the idle time of every
    // device (see attribute_idle). Closed segments only; the open one starts
    // at phase_mark_.
    struct PhaseSegment {
        double start;
        double end;
        int slot;  // Phase, or Phase::count for "outside the runtime"
    };
    std::deque<PhaseSegment> phase_log_;
    bool phase_log_active_{false};
    int current_phase_slot() const {
        return phase_stack_.empty() ? static_cast<int>(Phase::count) : static_cast<int>(phase_stack_.back());
    }
    void log_phase_segment(double now);
    void attribute_idle(std::size_t d, double horizon);
    double timing_start_{0.0};
    std::optional<double> timing_wall_;  // set by stop_timing()

    // Counters frozen by stop_timing(), so later calls (e.g. gather) do not
    // leak into the report.
    struct TimingSnapshot {
        std::array<double, static_cast<int>(Phase::count)> phase_seconds{};
        std::vector<detail::DeviceActivity> activity;
        MpiTraffic traffic;
        std::size_t iterations{0};
        std::size_t balance_records{0};
        double cpu_seconds{0.0};
    };
    std::optional<TimingSnapshot> timing_snapshot_;
    std::size_t timing_start_iteration_{0};
    std::vector<BalanceRecord> balance_log_;
    bool verbose_{true};
    bool run_header_printed_{false};
    int statistics_interval_{0};                 // iterations between statistics (0 = off)
    std::string execution_report_path_;          // set_execution_report() (empty = off)
    int execution_report_interval_{0};           // iterations between report samples (0 = automatic)
    double cpu_time_start_{0.0};                 // process CPU time at start_timing()
    std::vector<DevicePartition> initial_partitions_;  // partitions at start_timing()
    std::optional<ExecutionStep> report_step_;   // first step executed (for the report)
    std::size_t last_statistics_iteration_{static_cast<std::size_t>(-1)};
    std::vector<ProgressRecord> progress_;       // statistics of every interval printed so far
    std::optional<TimingReport> last_statistics_report_;  // cumulative counters at the last print
    struct LocalSample {
        std::string trigger;
        std::size_t iterations{0};
        int kernel_count{0};
        std::vector<double> counters;  // pack_counters()
    };
    std::vector<LocalSample> pending_samples_;  // samples not exchanged yet
    std::vector<std::string> host_names_;       // of every rank
    MpiTraffic mpi_traffic_;                     // this rank, since start_timing()
    RunInfo run_info_;
    std::vector<ApplicationResult> results_;
    int balance_attempts_{0};
    bool devices_discovered_{false};
    bool simulated_devices_{false};
    std::vector<double> simulated_times_;
    std::vector<double> simulated_halo_times_;
    std::optional<double> simulated_migration_seconds_;
    std::optional<TopoMetrics> topo_metrics_{};
    double numa_cost_gain_ratio_threshold_{0.50};
};

} // namespace harmony

#endif // HARMONY_RUNTIME_IMPL_HPP
