// Time measurement and the timing report (the data; logging.cpp prints it).
//
// CPU time of each process is split into exclusive phases (PhaseTimer): when
// a phase starts inside another one, the outer phase is paused. The phases
// therefore add up to the time spent inside the runtime, and whatever is
// left of the wall time is "not measured" (application code, ...).
//
// Device times come from OpenCL profiling events: compute is the union of
// the kernel intervals, transfers the extra time with host <-> device copies,
// and idle the rest.

#include "runtime_impl.hpp"
#include "detail/format.hpp"

#include <algorithm>
#include <sys/resource.h>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace harmony {

namespace {

int index_of(Phase p) { return static_cast<int>(p); }

} // namespace

// Exclusive activity times from the nested busy unions of a device over an
// interval of `wall` seconds (see detail::DeviceActivity).
DeviceActivityTimes activity_times(const double* unions, double wall) {
    DeviceActivityTimes t;
    t.kernel_seconds = std::max(0.0, unions[0]);
    t.halo_seconds = std::max(0.0, unions[1] - unions[0]);
    t.migration_seconds = std::max(0.0, unions[2] - unions[1]);
    t.gather_seconds = std::max(0.0, unions[3] - unions[2]);
    t.other_seconds = std::max(0.0, unions[4] - unions[3]);
    t.wait_seconds = std::max(0.0, wall - unions[4]);
    return t;
}

namespace {

} // namespace

// ---------------------------------------------------------------------------
// Exclusive phase timers
// ---------------------------------------------------------------------------

Runtime::Impl::PhaseTimer::PhaseTimer(Impl& impl, Phase phase) : impl_(impl) { impl_.enter_phase(phase); }

Runtime::Impl::PhaseTimer::~PhaseTimer() { impl_.leave_phase(); }

void Runtime::Impl::enter_phase(Phase phase) {
    const double now = MPI_Wtime();
    if (!phase_stack_.empty()) phase_seconds_[index_of(phase_stack_.back())] += now - phase_mark_;
    phase_stack_.push_back(phase);
    phase_mark_ = now;
}

double Runtime::Impl::phase_seconds_now(Phase phase) const {
    double s = phase_seconds_[index_of(phase)];
    if (!phase_stack_.empty() && phase_stack_.back() == phase) s += MPI_Wtime() - phase_mark_;
    return s;
}

void Runtime::Impl::leave_phase() {
    const double now = MPI_Wtime();
    if (!phase_stack_.empty()) {
        phase_seconds_[index_of(phase_stack_.back())] += now - phase_mark_;
        phase_stack_.pop_back();
    }
    phase_mark_ = now;
}

// ---------------------------------------------------------------------------
// Measured interval
// ---------------------------------------------------------------------------

void Runtime::Impl::start_timing() {
    synchronize_untimed(true);
    update_balance_window_events(true);

    phase_seconds_.fill(0.0);
    for (detail::DeviceActivity& act : activity_) act.clear_totals();
    mpi_traffic_ = MpiTraffic{};
    progress_.clear();
    last_statistics_report_.reset();
    for (detail::DeviceActivity& act : activity_) act.queue_max_interval_seconds = 0.0;
    last_statistics_iteration_ = static_cast<std::size_t>(-1);
    // A balance window without iterations yet starts with the measurement, so
    // set-up work (field creation, kernel builds) is not counted as waiting.
    if (iteration_counter_ == balance_window_start_iteration_) {
        for (detail::DeviceActivity& act : activity_) act.window.fill(0.0);
        balance_window_start_time_ = MPI_Wtime();
    }
    balance_log_.clear();
    balance_attempts_ = 0;
    timing_wall_.reset();
    timing_snapshot_.reset();
    timing_start_iteration_ = iteration_counter_;
    timing_start_ = MPI_Wtime();
    phase_mark_ = timing_start_;
}

double Runtime::Impl::stop_timing() {
    synchronize_untimed(true);  // waiting for the last kernels is part of the run
    update_balance_window_events(true);

    const double local = MPI_Wtime() - timing_start_;
    double wall = local;
    detail::check_mpi(MPI_Allreduce(&local, &wall, 1, MPI_DOUBLE, MPI_MAX, comm_), "MPI_Allreduce(wall time)");
    timing_wall_ = wall;

    TimingSnapshot snap;
    snap.phase_seconds = phase_seconds_;
    snap.activity = activity_;
    snap.traffic = mpi_traffic_;
    snap.iterations = iteration_counter_ - timing_start_iteration_;
    snap.balance_records = balance_log_.size();
    timing_snapshot_ = std::move(snap);
    return wall;
}

// ---------------------------------------------------------------------------
// Report
// ---------------------------------------------------------------------------

TimingReport Runtime::Impl::timing_report() { return collect_report(false); }

TimingReport Runtime::Impl::collect_report(bool interval_queue_max) {
    update_balance_window_events(true);

    // After stop_timing() the frozen counters are reported.
    const auto& seconds = timing_snapshot_ ? timing_snapshot_->phase_seconds : phase_seconds_;
    const auto& activity = timing_snapshot_ ? timing_snapshot_->activity : activity_;
    const MpiTraffic& traffic = timing_snapshot_ ? timing_snapshot_->traffic : mpi_traffic_;

    TimingReport report;
    report.iterations = timing_snapshot_ ? timing_snapshot_->iterations : iteration_counter_ - timing_start_iteration_;
    if (timing_wall_.has_value()) {
        report.wall_seconds = *timing_wall_;
    } else {
        const double local = MPI_Wtime() - timing_start_;
        detail::check_mpi(MPI_Allreduce(&local, &report.wall_seconds, 1, MPI_DOUBLE, MPI_MAX, comm_),
                          "MPI_Allreduce(wall time)");
    }
    const double wall = report.wall_seconds;

    // ---- Processes: phase times and host name of every rank -----------------
    constexpr int kPhases = static_cast<int>(Phase::count);
    std::vector<double> all_phases(static_cast<std::size_t>(kPhases) * mpi_size_);
    detail::check_mpi(MPI_Allgather(seconds.data(), kPhases, MPI_DOUBLE, all_phases.data(), kPhases, MPI_DOUBLE,
                                    comm_),
                      "MPI_Allgather(phase times)");

    char host[MPI_MAX_PROCESSOR_NAME] = {};
    int host_len = 0;
    MPI_Get_processor_name(host, &host_len);
    std::vector<char> hosts(static_cast<std::size_t>(MPI_MAX_PROCESSOR_NAME) * mpi_size_);
    detail::check_mpi(MPI_Allgather(host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, hosts.data(), MPI_MAX_PROCESSOR_NAME,
                                    MPI_CHAR, comm_),
                      "MPI_Allgather(host names)");

    // Peak resident memory of each process (ru_maxrss is in KiB on Linux).
    struct rusage usage {};
    getrusage(RUSAGE_SELF, &usage);
    const double local_peak = static_cast<double>(usage.ru_maxrss) * 1024.0;
    std::vector<double> all_peaks(static_cast<std::size_t>(mpi_size_));
    detail::check_mpi(MPI_Allgather(&local_peak, 1, MPI_DOUBLE, all_peaks.data(), 1, MPI_DOUBLE, comm_),
                      "MPI_Allgather(peak memory)");

    // MPI traffic of each process.
    constexpr int kTraffic = 7;
    const double local_traffic[kTraffic] = {
        static_cast<double>(traffic.halo_messages_sent), static_cast<double>(traffic.halo_bytes_sent),
        static_cast<double>(traffic.halo_bytes_received), static_cast<double>(traffic.migration_bytes_sent),
        static_cast<double>(traffic.migration_bytes_received), static_cast<double>(traffic.gather_bytes_sent),
        static_cast<double>(traffic.gather_bytes_received)};
    std::vector<double> all_traffic(static_cast<std::size_t>(kTraffic) * mpi_size_);
    detail::check_mpi(MPI_Allgather(local_traffic, kTraffic, MPI_DOUBLE, all_traffic.data(), kTraffic, MPI_DOUBLE,
                                    comm_),
                      "MPI_Allgather(MPI traffic)");

    for (int r = 0; r < mpi_size_; ++r) {
        const double* p = &all_phases[static_cast<std::size_t>(r) * kPhases];
        RankReport rr;
        rr.rank = r;
        rr.host = std::string(&hosts[static_cast<std::size_t>(r) * MPI_MAX_PROCESSOR_NAME]);
        rr.launch_seconds = p[index_of(Phase::launch)];
        rr.device_wait_seconds = p[index_of(Phase::device_wait)];
        rr.halo_seconds = p[index_of(Phase::halo)];
        rr.mpi_halo_seconds = p[index_of(Phase::mpi_halo)];
        rr.mpi_migration_seconds = p[index_of(Phase::mpi_migration)];
        rr.mpi_balance_seconds = p[index_of(Phase::mpi_balance)];
        rr.mpi_sync_seconds = p[index_of(Phase::mpi_sync)];
        rr.migration_seconds = p[index_of(Phase::migration)];
        rr.balance_seconds = p[index_of(Phase::balance)];
        rr.gather_seconds = p[index_of(Phase::gather)];
        rr.statistics_seconds = p[index_of(Phase::statistics)];
        const double* t = &all_traffic[static_cast<std::size_t>(r) * kTraffic];
        rr.traffic.halo_messages_sent = static_cast<std::size_t>(t[0]);
        rr.traffic.halo_bytes_sent = static_cast<std::size_t>(t[1]);
        rr.traffic.halo_bytes_received = static_cast<std::size_t>(t[2]);
        rr.traffic.migration_bytes_sent = static_cast<std::size_t>(t[3]);
        rr.traffic.migration_bytes_received = static_cast<std::size_t>(t[4]);
        rr.traffic.gather_bytes_sent = static_cast<std::size_t>(t[5]);
        rr.traffic.gather_bytes_received = static_cast<std::size_t>(t[6]);
        double measured = 0.0;
        for (int k = 0; k < kPhases; ++k) measured += p[k];
        rr.unmeasured_seconds = std::max(0.0, wall - measured);
        rr.peak_memory_bytes = static_cast<std::size_t>(all_peaks[static_cast<std::size_t>(r)]);
        report.ranks.push_back(rr);
    }

    // ---- Devices: every counter of every device of every rank ---------------
    // Layout per device: global index, kUnions unions, commands, queue sum,
    // queue max, (count, bytes, seconds) per kind of copy, (launches,
    // seconds) per kernel id. Every rank creates the same kernels.
    if (local_devices_.empty() && simulated_ranks_ > 0 && simulated_ranks_ != mpi_size_) {
        for (const DeviceInfo& info : global_devices_) {
            DeviceReport dr;
            dr.global_index = info.global_index;
            dr.rank = info.rank;
            dr.name = info.name;
            dr.kind = info.kind;
            if (info.rank == rank_ && info.local_index >= 0 &&
                static_cast<std::size_t>(info.local_index) < activity.size()) {
                const detail::DeviceActivity& act = activity[static_cast<std::size_t>(info.local_index)];
                dr.activity = activity_times(act.total.data(), wall);
                dr.compute_seconds = dr.activity.kernel_seconds;
                dr.transfer_seconds = dr.activity.transfer_seconds();
                dr.idle_seconds = dr.activity.wait_seconds;
                dr.commands = act.commands;
                dr.queue_seconds = act.queue_seconds;
                dr.queue_max_seconds = interval_queue_max ? act.queue_max_interval_seconds : act.queue_max_seconds;
            } else {
                dr.activity.wait_seconds = wall;
                dr.idle_seconds = wall;
            }
            for (const DevicePartition& p : partitions_) {
                if (p.device_global_index == dr.global_index) dr.elements = p.element_count;
            }
            report.devices.push_back(dr);
        }
    } else {
        constexpr int kUnions = detail::DeviceActivity::kUnions;
        constexpr int kCopies = detail::DeviceActivity::kCopyKinds;
        const int kernel_count = next_kernel_id_;
        const int per_device = 1 + kUnions + 3 + 3 * kCopies + 2 * kernel_count;
        std::vector<double> local_dev;
        const std::size_t dev_count = !local_devices_.empty() ? local_devices_.size() : devices_.size();
        for (std::size_t d = 0; d < dev_count; ++d) {
            const int g_idx = !local_devices_.empty() ? local_devices_[d].global_index : devices_[d].global_index;
            const detail::DeviceActivity empty_act{};
            const detail::DeviceActivity& act = d < activity.size() ? activity[d] : empty_act;
            local_dev.push_back(static_cast<double>(g_idx));
            for (double u : act.total) local_dev.push_back(u);
            local_dev.push_back(static_cast<double>(act.commands));
            local_dev.push_back(act.queue_seconds);
            local_dev.push_back(interval_queue_max ? act.queue_max_interval_seconds : act.queue_max_seconds);
            for (int c = 0; c < kCopies; ++c) {
                local_dev.push_back(static_cast<double>(act.copy_count[c]));
                local_dev.push_back(static_cast<double>(act.copy_bytes[c]));
                local_dev.push_back(act.copy_seconds[c]);
            }
            for (int k = 0; k < kernel_count; ++k) {
                const std::size_t kk = static_cast<std::size_t>(k);
                local_dev.push_back(kk < act.kernel_launches.size() ? static_cast<double>(act.kernel_launches[kk]) : 0.0);
                local_dev.push_back(kk < act.kernel_seconds.size() ? act.kernel_seconds[kk] : 0.0);
            }
        }
        std::vector<int> counts(mpi_size_), displs(mpi_size_);
        int total = 0;
        for (int r = 0; r < mpi_size_; ++r) {
            counts[r] = (all_device_counts_.size() == static_cast<std::size_t>(mpi_size_))
                            ? all_device_counts_[static_cast<std::size_t>(r)] * per_device
                            : 0;
            displs[r] = total;
            total += counts[r];
        }
        std::vector<double> all_dev(static_cast<std::size_t>(total));
        detail::check_mpi(MPI_Allgatherv(local_dev.data(), static_cast<int>(local_dev.size()), MPI_DOUBLE,
                                         all_dev.data(), counts.data(), displs.data(), MPI_DOUBLE, comm_),
                          "MPI_Allgatherv(device statistics)");

        for (std::size_t i = 0; i + static_cast<std::size_t>(per_device) <= all_dev.size(); i += per_device) {
            const double* v = &all_dev[i];
            DeviceReport dr;
            dr.global_index = static_cast<int>(v[0]);
            dr.activity = activity_times(v + 1, wall);
            dr.compute_seconds = dr.activity.kernel_seconds;
            dr.transfer_seconds = dr.activity.transfer_seconds();
            dr.idle_seconds = dr.activity.wait_seconds;
            const double* q = v + 1 + kUnions;
            dr.commands = static_cast<std::size_t>(q[0]);
            dr.queue_seconds = q[1];
            dr.queue_max_seconds = q[2];
            const double* c = q + 3;
            for (int k = 0; k < kCopies; ++k, c += 3) {
                if (c[0] <= 0.0) continue;
                dr.copies.push_back({static_cast<CopyKind>(k), static_cast<std::size_t>(c[0]),
                                     static_cast<std::size_t>(c[1]), c[2]});
            }
            for (int k = 0; k < kernel_count; ++k, c += 2) {
                if (c[0] <= 0.0) continue;
                auto it = kernels_.find(k);
                dr.kernels.push_back({it != kernels_.end() ? it->second.spec.entry_point : "kernel " + std::to_string(k),
                                      static_cast<std::size_t>(c[0]), c[1]});
            }
            for (const DeviceInfo& info : global_devices_) {
                if (info.global_index != dr.global_index) continue;
                dr.rank = info.rank;
                dr.name = info.name;
                dr.kind = info.kind;
            }
            for (const DevicePartition& p : partitions_) {
                if (p.device_global_index == dr.global_index) dr.elements = p.element_count;
            }
            report.devices.push_back(dr);
        }
    }

    // ---- Critical path: the process of the slowest device ---------------------
    TimelineReport& tl = report.timeline;
    double slowest = -1.0;
    for (const DeviceReport& d : report.devices) {
        if (d.compute_seconds > slowest) {
            slowest = d.compute_seconds;
            tl.device = d.global_index;
            tl.rank = d.rank;
        }
    }
    if (tl.rank < 0 && !report.ranks.empty()) tl.rank = 0;
    for (const RankReport& p : report.ranks) {
        if (p.rank != tl.rank) continue;
        const double opencl = p.launch_seconds + p.device_wait_seconds;
        tl.opencl_compute_seconds = std::min(opencl, std::max(0.0, slowest));
        tl.opencl_other_seconds = opencl - tl.opencl_compute_seconds;
        tl.halo_seconds = p.halo_seconds;
        tl.mpi_halo_seconds = p.mpi_halo_seconds;
        tl.mpi_migration_seconds = p.mpi_migration_seconds;
        tl.mpi_balance_seconds = p.mpi_balance_seconds;
        tl.mpi_sync_seconds = p.mpi_sync_seconds;
        tl.migration_seconds = p.migration_seconds;
        tl.balance_seconds = p.balance_seconds;
        tl.gather_seconds = p.gather_seconds;
        tl.statistics_seconds = p.statistics_seconds;
        tl.unmeasured_seconds = p.unmeasured_seconds;
    }

    const std::size_t records = timing_snapshot_ ? timing_snapshot_->balance_records : balance_log_.size();
    report.balance.assign(balance_log_.begin(), balance_log_.begin() + static_cast<std::ptrdiff_t>(records));
    report.results = results_;
    report.progress = progress_;
    if (interval_queue_max && !timing_snapshot_) {
        for (detail::DeviceActivity& act : activity_) act.queue_max_interval_seconds = 0.0;
    }
    return report;
}

} // namespace harmony
