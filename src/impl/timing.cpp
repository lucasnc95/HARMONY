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
#include <optional>
#include <sys/resource.h>
#include <sched.h>
#include <unistd.h>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace harmony {

namespace {

int index_of(Phase p) { return static_cast<int>(p); }

// CPU time of the process: user + system, every thread.
double process_cpu_seconds() {
    struct rusage usage {};
    getrusage(RUSAGE_SELF, &usage);
    return static_cast<double>(usage.ru_utime.tv_sec + usage.ru_stime.tv_sec) +
           1e-6 * static_cast<double>(usage.ru_utime.tv_usec + usage.ru_stime.tv_usec);
}

// CPUs the process may run on (its affinity mask, as set by the batch system).
int available_cpus() {
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) return CPU_COUNT(&set);
#endif
    const long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? static_cast<int>(n) : 1;
}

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
    log_phase_segment(now);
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
    log_phase_segment(now);
    if (!phase_stack_.empty()) {
        phase_seconds_[index_of(phase_stack_.back())] += now - phase_mark_;
        phase_stack_.pop_back();
    }
    phase_mark_ = now;
}

// Closes the segment of the current phase (or of the time outside the
// runtime) at `now`.
void Runtime::Impl::log_phase_segment(double now) {
    if (!phase_log_active_ || now <= phase_mark_) return;
    const int slot = current_phase_slot();
    if (!phase_log_.empty() && phase_log_.back().slot == slot && phase_log_.back().end == phase_mark_) {
        phase_log_.back().end = now;
    } else {
        phase_log_.push_back({phase_mark_, now, slot});
    }
}

// Splits the idle time of local device d between attributed_until and
// `horizon` (host clock) by the host phase running at the same time, and
// drops the phase segments that no device needs any more. Busy intervals
// that reach past the horizon are kept for the next call.
void Runtime::Impl::attribute_idle(std::size_t d, double horizon) {
    if (d >= activity_.size()) return;
    detail::DeviceActivity& act = activity_[d];
    const double from = act.attributed_until;
    if (horizon > from) {
        auto& busy = act.busy_host;
        std::sort(busy.begin(), busy.end());
        const double now = MPI_Wtime();
        auto add_idle = [&](double a, double b) {
            if (b <= a) return;
            // Closed segments, then the open one (phase_mark_ .. now).
            auto it = std::lower_bound(phase_log_.begin(), phase_log_.end(), a,
                                       [](const PhaseSegment& s, double t) { return s.end <= t; });
            for (; it != phase_log_.end() && it->start < b; ++it) {
                const double lo = std::max(a, it->start), hi = std::min(b, it->end);
                if (hi > lo) act.idle[static_cast<std::size_t>(it->slot)] += hi - lo;
            }
            const double lo = std::max(a, phase_mark_), hi = std::min(b, now);
            if (hi > lo) act.idle[static_cast<std::size_t>(current_phase_slot())] += hi - lo;
        };
        double cursor = from;
        for (const auto& [s, e] : busy) {
            if (s >= horizon) break;
            if (s > cursor) add_idle(cursor, s);
            cursor = std::max(cursor, e);
            if (cursor >= horizon) break;
        }
        if (cursor < horizon) add_idle(cursor, horizon);
        act.attributed_until = horizon;
        busy.erase(std::remove_if(busy.begin(), busy.end(), [&](const auto& iv) { return iv.second <= horizon; }),
                   busy.end());
    }

    double oldest = act.attributed_until;
    for (const detail::DeviceActivity& a : activity_) oldest = std::min(oldest, a.attributed_until);
    while (!phase_log_.empty() && phase_log_.front().end <= oldest) phase_log_.pop_front();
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
    pending_samples_.clear();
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
    phase_log_.clear();
    phase_log_active_ = true;
    for (detail::DeviceActivity& act : activity_) {
        act.attributed_until = timing_start_;
        act.busy_host.clear();
    }
    cpu_time_start_ = process_cpu_seconds();
    initial_partitions_ = partitions_;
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
    snap.cpu_seconds = process_cpu_seconds() - cpu_time_start_;
    timing_snapshot_ = std::move(snap);
    phase_log_active_ = false;
    phase_log_.clear();
    return wall;
}

// ---------------------------------------------------------------------------
// Report
// ---------------------------------------------------------------------------

// collect_report() keeps the idle split of every device unscaled, so that
// intervals can be subtracted; the public report scales it.
TimingReport Runtime::Impl::timing_report() {
    TimingReport r = collect_report(false);
    for (DeviceReport& d : r.devices) detail::scale_idle(d.idle, d.activity.wait_seconds);
    return r;
}

// ---- Counters of this process ----------------------------------------------
// Layout: wall since start_timing(), phase seconds, peak RAM, CPU time, CPUs,
// MPI traffic (kTraffic), then per local device: global index, kUnions
// unions, commands, queue sum, queue max, (count, bytes, seconds) per kind of
// copy, idle seconds per slot, (launches, seconds) per kernel id, elements.
namespace {
constexpr int kPhases = static_cast<int>(Phase::count);
constexpr int kTraffic = 7;
constexpr int kHeader = 1 + kPhases + 3 + kTraffic;
constexpr int kUnions = detail::DeviceActivity::kUnions;
constexpr int kCopies = detail::DeviceActivity::kCopyKinds;
constexpr int kIdle = detail::DeviceActivity::kIdleSlots;

int values_per_device(int kernel_count) { return 1 + kUnions + 3 + 3 * kCopies + kIdle + 2 * kernel_count + 1; }
} // namespace

std::vector<double> Runtime::Impl::pack_counters(bool interval_queue_max, int kernel_count) {
    if (!timing_snapshot_) {
        PhaseTimer wait_timer(*this, Phase::device_wait);
        update_balance_window_events(true);
    } else {
        update_balance_window_events(true);
    }

    // After stop_timing() the frozen counters are reported.
    const auto& seconds = timing_snapshot_ ? timing_snapshot_->phase_seconds : phase_seconds_;
    const auto& activity = timing_snapshot_ ? timing_snapshot_->activity : activity_;
    const MpiTraffic& traffic = timing_snapshot_ ? timing_snapshot_->traffic : mpi_traffic_;

    const std::size_t dev_count = !local_devices_.empty() ? local_devices_.size() : devices_.size();
    std::vector<double> v;
    v.reserve(kHeader + dev_count * static_cast<std::size_t>(values_per_device(kernel_count)));
    v.push_back(timing_wall_ ? *timing_wall_ : MPI_Wtime() - timing_start_);
    for (double x : seconds) v.push_back(x);
    // Peak resident memory (ru_maxrss is in KiB on Linux), CPU time and CPUs of the process.
    struct rusage usage {};
    getrusage(RUSAGE_SELF, &usage);
    v.push_back(static_cast<double>(usage.ru_maxrss) * 1024.0);
    v.push_back(timing_snapshot_ ? timing_snapshot_->cpu_seconds : process_cpu_seconds() - cpu_time_start_);
    v.push_back(static_cast<double>(available_cpus()));
    for (std::size_t x : {traffic.halo_messages_sent, traffic.halo_bytes_sent, traffic.halo_bytes_received,
                          traffic.migration_bytes_sent, traffic.migration_bytes_received, traffic.gather_bytes_sent,
                          traffic.gather_bytes_received}) {
        v.push_back(static_cast<double>(x));
    }

    const detail::DeviceActivity empty_act{};
    for (std::size_t d = 0; d < dev_count; ++d) {
        const detail::DeviceActivity& act = d < activity.size() ? activity[d] : empty_act;
        const int global = !local_devices_.empty() ? local_devices_[d].global_index : devices_[d].global_index;
        v.push_back(static_cast<double>(global));
        for (double u : act.total) v.push_back(u);
        v.push_back(static_cast<double>(act.commands));
        v.push_back(act.queue_seconds);
        v.push_back(interval_queue_max ? act.queue_max_interval_seconds : act.queue_max_seconds);
        for (int c = 0; c < kCopies; ++c) {
            v.push_back(static_cast<double>(act.copy_count[c]));
            v.push_back(static_cast<double>(act.copy_bytes[c]));
            v.push_back(act.copy_seconds[c]);
        }
        for (double x : act.idle) v.push_back(x);
        for (int k = 0; k < kernel_count; ++k) {
            const std::size_t kk = static_cast<std::size_t>(k);
            v.push_back(kk < act.kernel_launches.size() ? static_cast<double>(act.kernel_launches[kk]) : 0.0);
            v.push_back(kk < act.kernel_seconds.size() ? act.kernel_seconds[kk] : 0.0);
        }
        std::size_t elements = 0;
        for (const DevicePartition& p : partitions_) {
            if (p.device_global_index == global) elements = p.element_count;
        }
        v.push_back(static_cast<double>(elements));
    }
    if (interval_queue_max && !timing_snapshot_) {
        for (detail::DeviceActivity& act : activity_) act.queue_max_interval_seconds = 0.0;
    }
    return v;
}

// Host names of every process (they do not change): gathered once.
void Runtime::Impl::gather_host_names() {
    if (!host_names_.empty()) return;
    char host[MPI_MAX_PROCESSOR_NAME] = {};
    int host_len = 0;
    MPI_Get_processor_name(host, &host_len);
    std::vector<char> hosts(static_cast<std::size_t>(MPI_MAX_PROCESSOR_NAME) * mpi_size_);
    detail::check_mpi(MPI_Allgather(host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, hosts.data(), MPI_MAX_PROCESSOR_NAME,
                                    MPI_CHAR, comm_),
                      "MPI_Allgather(host names)");
    for (int r = 0; r < mpi_size_; ++r) host_names_.emplace_back(&hosts[static_cast<std::size_t>(r) * MPI_MAX_PROCESSOR_NAME]);
}

// The cumulative report from the counters of every process (rank_data[r]
// points to the counters of rank r). The wall time is `measured_wall` when
// given (after stop_timing()), otherwise the longest of the processes.
TimingReport Runtime::Impl::build_report(const std::vector<const double*>& rank_data, int kernel_count,
                                         std::size_t iterations, std::optional<double> measured_wall) const {
    TimingReport report;
    report.iterations = iterations;
    double wall = 0.0;
    for (const double* h : rank_data) wall = std::max(wall, h[0]);
    if (measured_wall) wall = *measured_wall;
    report.wall_seconds = wall;

    // ---- Processes ------------------------------------------------------------
    for (int r = 0; r < mpi_size_; ++r) {
        const double* p = rank_data[static_cast<std::size_t>(r)] + 1;
        RankReport rr;
        rr.rank = r;
        rr.host = static_cast<std::size_t>(r) < host_names_.size() ? host_names_[static_cast<std::size_t>(r)] : "";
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
        double measured = 0.0;
        for (int k = 0; k < kPhases; ++k) measured += p[k];
        rr.unmeasured_seconds = std::max(0.0, wall - measured);
        const double* h = p + kPhases;
        rr.peak_memory_bytes = static_cast<std::size_t>(h[0]);
        rr.cpu_seconds = h[1];
        rr.cpu_cores = static_cast<int>(h[2]);
        const double* t = h + 3;
        rr.traffic.halo_messages_sent = static_cast<std::size_t>(t[0]);
        rr.traffic.halo_bytes_sent = static_cast<std::size_t>(t[1]);
        rr.traffic.halo_bytes_received = static_cast<std::size_t>(t[2]);
        rr.traffic.migration_bytes_sent = static_cast<std::size_t>(t[3]);
        rr.traffic.migration_bytes_received = static_cast<std::size_t>(t[4]);
        rr.traffic.gather_bytes_sent = static_cast<std::size_t>(t[5]);
        rr.traffic.gather_bytes_received = static_cast<std::size_t>(t[6]);
        report.ranks.push_back(rr);
    }

    // ---- Devices ----------------------------------------------------------------
    const int per_device = values_per_device(kernel_count);
    for (int r = 0; r < mpi_size_; ++r) {
        const int devices = (r < static_cast<int>(all_device_counts_.size()))
                                ? all_device_counts_[static_cast<std::size_t>(r)]
                                : 0;
        for (int i = 0; i < devices; ++i) {
            const double* v = rank_data[static_cast<std::size_t>(r)] + kHeader + i * per_device;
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
            {
                const double* s = c;  // idle time by host phase (Phase order, then outside)
                DeviceIdleTimes& it = dr.idle;
                it.launch_seconds = s[index_of(Phase::launch)];
                it.device_wait_seconds = s[index_of(Phase::device_wait)];
                it.halo_seconds = s[index_of(Phase::halo)];
                it.mpi_halo_seconds = s[index_of(Phase::mpi_halo)];
                it.mpi_migration_seconds = s[index_of(Phase::mpi_migration)];
                it.mpi_balance_seconds = s[index_of(Phase::mpi_balance)];
                it.mpi_sync_seconds = s[index_of(Phase::mpi_sync)];
                it.migration_seconds = s[index_of(Phase::migration)];
                it.balance_seconds = s[index_of(Phase::balance)];
                it.gather_seconds = s[index_of(Phase::gather)];
                it.statistics_seconds = s[index_of(Phase::statistics)];
                it.unmeasured_seconds = s[kIdle - 1];
                c += kIdle;
            }
            for (int k = 0; k < kernel_count; ++k, c += 2) {
                if (c[0] <= 0.0) continue;
                auto it = kernels_.find(k);
                dr.kernels.push_back({it != kernels_.end() ? it->second.spec.entry_point : "kernel " + std::to_string(k),
                                      static_cast<std::size_t>(c[0]), c[1]});
            }
            dr.elements = static_cast<std::size_t>(c[0]);
            for (const DeviceInfo& info : global_devices_) {
                if (info.global_index != dr.global_index) continue;
                dr.rank = info.rank;
                dr.name = info.name;
                dr.kind = info.kind;
            }
            report.devices.push_back(dr);
        }
    }
    if (local_devices_.empty() && simulated_ranks_ > mpi_size_) {
        for (const DeviceInfo& info : global_devices_) {
            if (info.rank < mpi_size_) continue;
            DeviceReport dr;
            dr.global_index = info.global_index;
            dr.rank = info.rank;
            dr.name = info.name;
            dr.kind = info.kind;
            dr.activity.wait_seconds = wall;
            dr.idle_seconds = wall;
            dr.idle.unmeasured_seconds = wall;
            for (const DevicePartition& p : partitions_) {
                if (p.device_global_index == dr.global_index) dr.elements = p.element_count;
            }
            report.devices.push_back(dr);
        }
    }

    // ---- Critical path: the slowest device -------------------------------------
    TimelineReport& tl = report.timeline;
    const DeviceReport* slowest = nullptr;
    for (const DeviceReport& d : report.devices) {
        if (slowest == nullptr || d.activity.kernel_seconds > slowest->activity.kernel_seconds) slowest = &d;
    }
    if (slowest != nullptr) {
        tl.rank = slowest->rank;
        tl.device = slowest->global_index;
        DeviceReport scaled = *slowest;  // the idle parts are raw here
        detail::scale_idle(scaled.idle, scaled.activity.wait_seconds);
        tl.time = time_breakdown(scaled);
    } else if (!report.ranks.empty()) {
        tl.rank = 0;
    }
    return report;
}

TimingReport Runtime::Impl::collect_report(bool interval_queue_max) {
    flush_samples();
    const int kernel_count = next_kernel_id_;
    const std::vector<double> local = pack_counters(interval_queue_max, kernel_count);

    // The collectives wait for the other processes: MPI synchronization.
    std::vector<double> all;
    std::vector<int> displs(static_cast<std::size_t>(mpi_size_));
    {
        PhaseTimer sync(*this, Phase::mpi_sync);
        gather_host_names();
        std::vector<int> counts(static_cast<std::size_t>(mpi_size_));
        int total = 0;
        for (int r = 0; r < mpi_size_; ++r) {
            const int devices = (r < static_cast<int>(all_device_counts_.size()))
                                    ? all_device_counts_[static_cast<std::size_t>(r)]
                                    : 0;
            counts[static_cast<std::size_t>(r)] = kHeader + devices * values_per_device(kernel_count);
            displs[static_cast<std::size_t>(r)] = total;
            total += counts[static_cast<std::size_t>(r)];
        }
        all.resize(static_cast<std::size_t>(total));
        detail::check_mpi(MPI_Allgatherv(local.data(), static_cast<int>(local.size()), MPI_DOUBLE, all.data(),
                                         counts.data(), displs.data(), MPI_DOUBLE, comm_),
                          "MPI_Allgatherv(statistics)");
    }
    std::vector<const double*> rank_data;
    for (int r = 0; r < mpi_size_; ++r) rank_data.push_back(all.data() + displs[static_cast<std::size_t>(r)]);
    TimingReport report = build_report(
        rank_data, kernel_count,
        timing_snapshot_ ? timing_snapshot_->iterations : iteration_counter_ - timing_start_iteration_, timing_wall_);

    const std::size_t records = timing_snapshot_ ? timing_snapshot_->balance_records : balance_log_.size();
    report.balance.assign(balance_log_.begin(), balance_log_.begin() + static_cast<std::ptrdiff_t>(records));
    report.results = results_;
    report.progress = progress_;
    return report;
}

// ---- Samples of the execution report ------------------------------------------
// Without periodic statistics, every process keeps its counters at each
// sample and the processes exchange them only when the report is needed:
// sampling adds no synchronization between the processes.
void Runtime::Impl::record_sample(const char* trigger) {
    PhaseTimer timer(*this, Phase::statistics);
    LocalSample sample;
    sample.trigger = trigger;
    sample.iterations = iteration_counter_ - timing_start_iteration_;
    sample.kernel_count = next_kernel_id_;
    sample.counters = pack_counters(true, sample.kernel_count);
    pending_samples_.push_back(std::move(sample));
    last_statistics_iteration_ = pending_samples_.back().iterations;
}

void Runtime::Impl::flush_samples() {
    if (pending_samples_.empty()) return;  // the same samples on every process
    std::vector<double> local;
    for (const LocalSample& s : pending_samples_) local.insert(local.end(), s.counters.begin(), s.counters.end());

    std::vector<double> all;
    std::vector<int> displs(static_cast<std::size_t>(mpi_size_));
    {
        PhaseTimer sync(*this, Phase::mpi_sync);
        gather_host_names();
        std::vector<int> counts(static_cast<std::size_t>(mpi_size_));
        int total = 0;
        for (int r = 0; r < mpi_size_; ++r) {
            const int devices = (r < static_cast<int>(all_device_counts_.size()))
                                    ? all_device_counts_[static_cast<std::size_t>(r)]
                                    : 0;
            int count = 0;
            for (const LocalSample& s : pending_samples_) count += kHeader + devices * values_per_device(s.kernel_count);
            counts[static_cast<std::size_t>(r)] = count;
            displs[static_cast<std::size_t>(r)] = total;
            total += count;
        }
        all.resize(static_cast<std::size_t>(total));
        detail::check_mpi(MPI_Allgatherv(local.data(), static_cast<int>(local.size()), MPI_DOUBLE, all.data(),
                                         counts.data(), displs.data(), MPI_DOUBLE, comm_),
                          "MPI_Allgatherv(samples)");
    }

    std::vector<std::size_t> cursor(displs.begin(), displs.end());
    for (const LocalSample& s : pending_samples_) {
        std::vector<const double*> rank_data;
        for (int r = 0; r < mpi_size_; ++r) {
            const std::size_t rr = static_cast<std::size_t>(r);
            rank_data.push_back(all.data() + cursor[rr]);
            const int devices = (r < static_cast<int>(all_device_counts_.size())) ? all_device_counts_[rr] : 0;
            cursor[rr] += static_cast<std::size_t>(kHeader + devices * values_per_device(s.kernel_count));
        }
        append_interval(build_report(rank_data, s.kernel_count, s.iterations, std::nullopt), s.trigger.c_str());
    }
    pending_samples_.clear();
}

} // namespace harmony
