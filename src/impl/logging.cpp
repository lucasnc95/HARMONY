// Everything HARMONY prints. Rank 0 writes to standard output:
//
//   run header    before the first step: application, execution settings, devices
//   balancing     one entry per load-balancing decision (Runtime::set_verbose)
//   statistics    statistics of every process and device over the last
//                 interval, every Runtime::set_statistics_interval()
//                 iterations and after every balancing decision
//   summary       Runtime::print_timing_report()
//
// and Runtime::write_timing_report() writes the same data as CSV. Warnings
// go to standard error with the prefix "[HARMONY] warning:". The format is
// described in README.md ("Log reference").

#include "runtime_impl.hpp"
#include "detail/format.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace harmony {

namespace {

constexpr std::size_t kRuleWidth = 100;
constexpr std::size_t kKeyWidth = 24;
constexpr std::size_t kNameWidth = 36;
// Balancing table of the summary: beyond this many decisions only the
// applied ones are listed.
constexpr std::size_t kMaxSummaryRows = 30;
// Columns of the table of shares over time.
constexpr std::size_t kMaxDivisionColumns = 12;
const char* const kEventIndent = "          ";

std::string rule() { return std::string(kRuleWidth, '='); }

void title(std::ostream& out, const std::string& text) {
    out << rule() << "\n" << text << "\n" << rule() << "\n";
}

// "  Key                     value"
void key_value(std::ostream& out, const std::string& key, const std::string& value) {
    out << "  " << std::left << std::setw(static_cast<int>(kKeyWidth)) << key << std::right << value << "\n";
}

// "1.234 s (12.3 %)"
std::string seconds_and_share(double seconds, double wall) {
    std::string out = detail::format_seconds(seconds);
    if (wall > 0.0) out += " (" + detail::format_percent(seconds / wall) + ")";
    return out;
}

const DeviceInfo* find_device(const std::vector<DeviceInfo>& devices, std::size_t index) {
    for (const DeviceInfo& d : devices) {
        if (d.global_index == static_cast<int>(index)) return &d;
    }
    return nullptr;
}

std::string device_name(const std::vector<DeviceInfo>& devices, std::size_t index) {
    const DeviceInfo* d = find_device(devices, index);
    return d ? detail::truncate(d->name, kNameWidth) : "?";
}

std::string device_type(const std::vector<DeviceInfo>& devices, std::size_t index) {
    const DeviceInfo* d = find_device(devices, index);
    return d ? detail::device_kind_name(d->kind) : "?";
}

std::size_t slowest_device(const std::vector<double>& seconds) {
    std::size_t slowest = 0;
    for (std::size_t i = 1; i < seconds.size(); ++i) {
        if (seconds[i] > seconds[slowest]) slowest = i;
    }
    return slowest;
}

std::string copy_kind_name(CopyKind k) {
    switch (k) {
        case CopyKind::halo_read: return "halo read (device to host)";
        case CopyKind::halo_write: return "halo write (host to device)";
        case CopyKind::halo_copy: return "halo copy (device to device)";
        case CopyKind::migration_read: return "migration read (device to host)";
        case CopyKind::migration_write: return "migration write (host to device)";
        case CopyKind::gather_read: return "gather read (device to host)";
        default: return "other";
    }
}

// "12.3 GB/s"
std::string bandwidth(std::size_t bytes, double seconds) {
    if (seconds <= 0.0) return "-";
    const double v = static_cast<double>(bytes) / seconds;
    char buf[32];
    if (v >= 1.0e9) std::snprintf(buf, sizeof(buf), "%.2f GB/s", v / 1.0e9);
    else if (v >= 1.0e6) std::snprintf(buf, sizeof(buf), "%.1f MB/s", v / 1.0e6);
    else std::snprintf(buf, sizeof(buf), "%.1f kB/s", v / 1.0e3);
    return buf;
}

bool is_dynamic(BalanceMode m) {
    return m == BalanceMode::adaptive || m == BalanceMode::hierarchical ||
           m == BalanceMode::dynamic_threshold || m == BalanceMode::dynamic_profiled;
}
bool is_threshold(BalanceMode m) {
    return m == BalanceMode::dynamic_threshold || m == BalanceMode::static_threshold;
}

std::string policy_name(BalanceMode m) {
    if (m == BalanceMode::off) return "off";
    if (m == BalanceMode::adaptive) return "adaptive";
    if (m == BalanceMode::hierarchical) return "hierarchical";
    return std::string(is_dynamic(m) ? "dynamic" : "static") + " " + (is_threshold(m) ? "threshold" : "profiled");
}

std::string halo_sync_name(HaloSync s) {
    switch (s) {
        case HaloSync::overlap: return "overlap";
        case HaloSync::local: return "local";
        case HaloSync::global: return "global";
    }
    return "?";
}

std::string share(const std::vector<std::size_t>& elements, std::size_t i) {
    double total = 0.0;
    for (std::size_t e : elements) total += static_cast<double>(e);
    return detail::format_percent(total > 0.0 && i < elements.size() ? elements[i] / total : 0.0);
}

// ---- Interval statistics: difference of two cumulative reports ------------

std::size_t minus(std::size_t a, std::size_t b) { return a > b ? a - b : 0; }
double minus(double a, double b) { return std::max(0.0, a - b); }

DeviceReport device_interval(const DeviceReport& now, const DeviceReport* prev) {
    DeviceReport d = now;
    if (prev == nullptr) {
        detail::scale_idle(d.idle, d.activity.wait_seconds);
        return d;
    }
    {
        DeviceIdleTimes& i = d.idle;
        const DeviceIdleTimes& j = prev->idle;
        i.launch_seconds = minus(i.launch_seconds, j.launch_seconds);
        i.device_wait_seconds = minus(i.device_wait_seconds, j.device_wait_seconds);
        i.halo_seconds = minus(i.halo_seconds, j.halo_seconds);
        i.mpi_halo_seconds = minus(i.mpi_halo_seconds, j.mpi_halo_seconds);
        i.mpi_migration_seconds = minus(i.mpi_migration_seconds, j.mpi_migration_seconds);
        i.mpi_balance_seconds = minus(i.mpi_balance_seconds, j.mpi_balance_seconds);
        i.mpi_sync_seconds = minus(i.mpi_sync_seconds, j.mpi_sync_seconds);
        i.migration_seconds = minus(i.migration_seconds, j.migration_seconds);
        i.balance_seconds = minus(i.balance_seconds, j.balance_seconds);
        i.gather_seconds = minus(i.gather_seconds, j.gather_seconds);
        i.statistics_seconds = minus(i.statistics_seconds, j.statistics_seconds);
        i.unmeasured_seconds = minus(i.unmeasured_seconds, j.unmeasured_seconds);
    }
    DeviceActivityTimes& a = d.activity;
    const DeviceActivityTimes& b = prev->activity;
    a.kernel_seconds = minus(a.kernel_seconds, b.kernel_seconds);
    a.halo_seconds = minus(a.halo_seconds, b.halo_seconds);
    a.migration_seconds = minus(a.migration_seconds, b.migration_seconds);
    a.gather_seconds = minus(a.gather_seconds, b.gather_seconds);
    a.other_seconds = minus(a.other_seconds, b.other_seconds);
    a.wait_seconds = minus(a.wait_seconds, b.wait_seconds);
    d.compute_seconds = a.kernel_seconds;
    d.transfer_seconds = a.transfer_seconds();
    d.idle_seconds = a.wait_seconds;
    d.commands = minus(now.commands, prev->commands);
    d.queue_seconds = minus(now.queue_seconds, prev->queue_seconds);
    d.kernels.clear();
    for (const KernelStats& k : now.kernels) {
        KernelStats i = k;
        for (const KernelStats& p : prev->kernels) {
            if (p.name != k.name) continue;
            i.launches = minus(k.launches, p.launches);
            i.seconds = minus(k.seconds, p.seconds);
        }
        if (i.launches > 0) d.kernels.push_back(i);
    }
    d.copies.clear();
    for (const CopyStats& c : now.copies) {
        CopyStats i = c;
        for (const CopyStats& p : prev->copies) {
            if (p.kind != c.kind) continue;
            i.count = minus(c.count, p.count);
            i.bytes = minus(c.bytes, p.bytes);
            i.seconds = minus(c.seconds, p.seconds);
        }
        if (i.count > 0) d.copies.push_back(i);
    }
    detail::scale_idle(d.idle, d.activity.wait_seconds);
    return d;
}

RankReport rank_interval(const RankReport& now, const RankReport* prev) {
    if (prev == nullptr) return now;
    RankReport r = now;
    r.launch_seconds = minus(now.launch_seconds, prev->launch_seconds);
    r.device_wait_seconds = minus(now.device_wait_seconds, prev->device_wait_seconds);
    r.halo_seconds = minus(now.halo_seconds, prev->halo_seconds);
    r.mpi_halo_seconds = minus(now.mpi_halo_seconds, prev->mpi_halo_seconds);
    r.mpi_migration_seconds = minus(now.mpi_migration_seconds, prev->mpi_migration_seconds);
    r.mpi_balance_seconds = minus(now.mpi_balance_seconds, prev->mpi_balance_seconds);
    r.mpi_sync_seconds = minus(now.mpi_sync_seconds, prev->mpi_sync_seconds);
    r.migration_seconds = minus(now.migration_seconds, prev->migration_seconds);
    r.balance_seconds = minus(now.balance_seconds, prev->balance_seconds);
    r.gather_seconds = minus(now.gather_seconds, prev->gather_seconds);
    r.statistics_seconds = minus(now.statistics_seconds, prev->statistics_seconds);
    r.unmeasured_seconds = minus(now.unmeasured_seconds, prev->unmeasured_seconds);
    r.cpu_seconds = minus(now.cpu_seconds, prev->cpu_seconds);
    MpiTraffic& t = r.traffic;
    const MpiTraffic& p = prev->traffic;
    t.halo_messages_sent = minus(t.halo_messages_sent, p.halo_messages_sent);
    t.halo_bytes_sent = minus(t.halo_bytes_sent, p.halo_bytes_sent);
    t.halo_bytes_received = minus(t.halo_bytes_received, p.halo_bytes_received);
    t.migration_bytes_sent = minus(t.migration_bytes_sent, p.migration_bytes_sent);
    t.migration_bytes_received = minus(t.migration_bytes_received, p.migration_bytes_received);
    t.gather_bytes_sent = minus(t.gather_bytes_sent, p.gather_bytes_sent);
    t.gather_bytes_received = minus(t.gather_bytes_received, p.gather_bytes_received);
    return r;
}

// Statistics of the interval between two cumulative reports (prev may be
// null: the interval starts at start_timing()).
TimingReport interval_report(const TimingReport& now, const TimingReport* prev) {
    TimingReport r;
    r.wall_seconds = prev ? minus(now.wall_seconds, prev->wall_seconds) : now.wall_seconds;
    r.iterations = prev ? minus(now.iterations, prev->iterations) : now.iterations;
    for (const DeviceReport& d : now.devices) {
        const DeviceReport* p = nullptr;
        if (prev) {
            for (const DeviceReport& q : prev->devices) {
                if (q.global_index == d.global_index) p = &q;
            }
        }
        r.devices.push_back(device_interval(d, p));
    }
    for (const RankReport& k : now.ranks) {
        const RankReport* p = nullptr;
        if (prev) {
            for (const RankReport& q : prev->ranks) {
                if (q.rank == k.rank) p = &q;
            }
        }
        r.ranks.push_back(rank_interval(k, p));
    }
    return r;
}

} // namespace

TimingReport detail::interval_statistics(const TimingReport& now, const TimingReport* prev) {
    return interval_report(now, prev);
}

// ---------------------------------------------------------------------------
// Devices
// ---------------------------------------------------------------------------

detail::Table Runtime::Impl::device_table(bool with_partition) const {
    std::vector<detail::Table::Column> cols = {{"Dev", false},   {"Rank", false},          {"Host", false},
                                               {"Type", false},  {"Compute units", true}, {"Memory", true},
                                               {"Max buffer", true}};
    if (with_partition) cols.insert(cols.end(), {{"Elements", true}, {"Share", true}});
    cols.push_back({"Name", false});
    detail::Table table(cols);

    const double total = partition_.has_value() ? static_cast<double>(partition_->global_elements) : 0.0;
    for (const DeviceInfo& d : global_devices_) {
        std::vector<std::string> row = {std::to_string(d.global_index), std::to_string(d.rank), d.host,
                                        detail::device_kind_name(d.kind), std::to_string(d.compute_units),
                                        detail::format_bytes(d.global_memory), detail::format_bytes(d.max_buffer)};
        if (with_partition) {
            std::size_t elements = 0;
            for (const DevicePartition& p : partitions_) {
                if (p.device_global_index == d.global_index) elements = p.element_count;
            }
            row.push_back(detail::format_count(elements));
            row.push_back(detail::format_percent(total > 0.0 ? elements / total : 0.0));
        }
        row.push_back(detail::truncate(d.name, kNameWidth));
        table.add_row(row);
    }
    return table;
}

// ---------------------------------------------------------------------------
// Run header
// ---------------------------------------------------------------------------

void Runtime::Impl::print_run_header(const ExecutionStep& step) {
    run_header_printed_ = true;
    if (rank_ != 0) return;

    std::ostringstream out;
    title(out, "HARMONY" + (run_info_.application.empty() ? std::string() : "  " + run_info_.application));

    if (!run_info_.parameters.empty()) {
        out << "Application\n";
        for (const auto& [key, value] : run_info_.parameters) key_value(out, key, value);
    }

    out << "Execution\n";
    key_value(out, "MPI processes", std::to_string(size()));
    key_value(out, "Devices", std::to_string(global_devices_.size()));
    if (partition_.has_value()) {
        key_value(out, "Domain", detail::format_count(partition_->global_elements) + " elements, granularity " +
                                     detail::format_count(partition_->granularity));
    }
    std::size_t field_bytes = 0;
    for (const auto& kv : fields_) field_bytes += kv.second.total_bytes();
    key_value(out, "Data per device",
              detail::format_bytes(field_bytes) + " (" + std::to_string(fields_.size()) +
                  (fields_.size() == 1 ? " field)" : " fields)"));

    std::string kernels;
    for (const KernelInvocation& ki : step.invocations) {
        auto it = kernels_.find(ki.binding.kernel.value);
        if (!kernels.empty()) kernels += ", ";
        kernels += it != kernels_.end() ? it->second.spec.entry_point : "?";
    }
    key_value(out, "Step", step.name + ": " + kernels);

    if (step.halos.empty()) {
        key_value(out, "Halo exchange", "none");
    } else {
        for (const HaloSpec& hs : step.halos) {
            std::string names;
            for (FieldHandle h : hs.fields) {
                auto it = fields_.find(h.value);
                if (!names.empty()) names += ", ";
                names += it != fields_.end() ? it->second.spec.name : "?";
            }
            key_value(out, "Halo exchange", detail::format_count(hs.width_elements) + " elements: " + names);
        }
        key_value(out, "Halo synchronization", halo_sync_name(step.halo_sync));
    }

    const AutoBalancePolicy& p = step.balance;
    key_value(out, "Load balancing", policy_name(p.mode));
    if (p.mode != BalanceMode::off) {
        key_value(out, "Algorithm", p.algorithm == BalanceAlgorithm::hwtopolb ? "hwtopolb" : "erad");
        if (p.algorithm == BalanceAlgorithm::hwtopolb) {
            key_value(out, "Perturbation", detail::format_number(p.perturbation_factor, 4));
            key_value(out, "Seed", std::to_string(p.seed));
        }
        if (p.use_contention_adjustment) key_value(out, "Contention", "on");
        if (p.use_power_cap) {
            key_value(out, "Power cap",
                      p.power_budget_watts > 0.0
                          ? "on (" + detail::format_number(p.power_budget_watts, 1) + " W)"
                          : "on");
        }
        const std::string interval = detail::format_count(static_cast<std::size_t>(std::max(1, p.interval)));
        const std::size_t effective_warmup =
            p.warmup > 0 ? static_cast<std::size_t>(p.warmup)
                         : (p.mode == BalanceMode::adaptive ? std::size_t{10} : std::size_t{0});
        key_value(out, "Warm-up probe",
                  effective_warmup > 0
                      ? "iteration " + detail::format_count(effective_warmup) +
                            (p.warmup == 0 ? " (default)" : "")
                      : "none");
        key_value(out, "Balancing schedule",
                  p.mode == BalanceMode::adaptive
                      ? "AIMD geometric (warmup -> polish -> backoff)"
                      : (is_dynamic(p.mode) ? "every " + interval + " iterations" : "iteration " + interval));
        if (p.mode == BalanceMode::hierarchical) {
            key_value(out, "Inter-node gain gate", "5%");
        } else if (is_threshold(p.mode)) {
            key_value(out, "Threshold", detail::format_number(p.threshold, 4));
        } else {
            key_value(out, "Migration profile", p.profiling_file.empty() ? "default" : p.profiling_file);
        }
    }

    out << "Devices\n";
    device_table(true).print(out, "  ");
    out << rule() << "\n";
    std::cout << out.str() << std::flush;
}

// ---------------------------------------------------------------------------
// Balancing log
// ---------------------------------------------------------------------------

// One entry per decision:
//   [HARMONY] Iteration I | <Warm-up probe | Balancing N> (policy) | applied/kept | reason
//             Time per iteration: ...
//             (table and migration line when applied)
void Runtime::Impl::print_balance_interval_metrics(BalanceRecord record) {
    record.number = record.warmup_probe ? 0 : ++balance_attempts_;

    if (verbose_ && rank_ == 0) {
        std::ostringstream out;
        out << "[HARMONY] Iteration " << detail::format_count(record.iteration) << " | "
            << (record.warmup_probe ? std::string("Warm-up probe") : "Balancing " + std::to_string(record.number))
            << " (" << record.policy << ") | " << (record.applied ? "applied" : "kept") << " | " << record.reason
            << "\n";

        const std::size_t devices = record.elements_after.size();
        const bool measured = record.window_iterations > 0 && record.window_seconds.size() == devices;
        if (measured) {
            out << kEventIndent << "Time per iteration: " << detail::format_seconds(record.iteration_seconds_before)
                << " measured over " << detail::format_count(record.window_iterations) << " iterations, "
                << detail::format_seconds(record.iteration_seconds_after)
                << (record.applied ? " predicted" : " with the proposed division") << "\n";
        }

        if (record.applied) {
            const std::size_t slow = measured ? slowest_device(record.window_seconds) : devices;
            std::vector<detail::Table::Column> columns = {{"Dev", false}, {"Type", false}, {"Name", false}};
            if (measured) columns.push_back({"Kernel time/iteration", true});
            columns.insert(columns.end(), {{"Elements before", true}, {"Elements after", true},
                                           {"Share before", true}, {"Share after", true}});
            if (measured) columns.push_back({"", false});
            detail::Table table(columns);

            const double n = static_cast<double>(std::max<std::size_t>(record.window_iterations, 1));
            for (std::size_t i = 0; i < devices; ++i) {
                const std::size_t before = i < record.elements_before.size() ? record.elements_before[i] : 0;
                std::vector<std::string> row = {std::to_string(i), device_type(global_devices_, i),
                                                device_name(global_devices_, i)};
                if (measured) row.push_back(detail::format_seconds(record.window_seconds[i] / n));
                row.insert(row.end(), {detail::format_count(before), detail::format_count(record.elements_after[i]),
                                       share(record.elements_before, i), share(record.elements_after, i)});
                if (measured) row.push_back(i == slow ? "slowest" : "");
                table.add_row(row);
            }
            table.print(out, kEventIndent);
        }
        if (record.applied) {
            out << kEventIndent << "Migration: " << detail::format_bytes(record.bytes_moved) << " in "
                << detail::format_seconds(record.migration_seconds) << " | Decision: "
                << detail::format_seconds(record.decision_seconds) << "\n";
        }
        std::cout << out.str() << std::flush;
    }
    balance_log_.push_back(std::move(record));
}

// ---------------------------------------------------------------------------
// Statistics (periodic and in the summary)
// ---------------------------------------------------------------------------

// Every table of the statistics of `r`: one interval of the run, or the whole
// run in the summary. Percentages are of r.wall_seconds.
void Runtime::Impl::print_statistics_tables(std::ostream& out, const TimingReport& r, const std::string& indent) const {
    const std::string table_indent = indent + "  ";
    const double wall = r.wall_seconds;
    const double iters = static_cast<double>(std::max<std::size_t>(r.iterations, 1));

    // ---- Processes ----------------------------------------------------------
    bool any_gather = false, any_stats = false;
    for (const RankReport& p : r.ranks) {
        any_gather = any_gather || p.gather_seconds > 0.0;
        any_stats = any_stats || p.statistics_seconds > 0.0;
    }
    out << indent << "Processes (exclusive phases of the CPU of each MPI process)\n";
    std::vector<detail::Table::Column> pcols = {
        {"Rank", false},          {"Host", false},           {"Launch", true},        {"Device wait", true},
        {"Halo prep", true},      {"MPI halo", true},        {"MPI migration", true}, {"MPI balancing", true},
        {"MPI sync", true},       {"Migration", true},       {"Balancing", true}};
    if (any_gather) pcols.push_back({"Gather", true});
    if (any_stats) pcols.push_back({"Statistics", true});
    pcols.insert(pcols.end(), {{"Outside", true}, {"Peak RAM", true}});
    detail::Table procs(pcols);
    for (const RankReport& p : r.ranks) {
        std::vector<std::string> row = {std::to_string(p.rank), p.host,
                                        seconds_and_share(p.launch_seconds, wall),
                                        seconds_and_share(p.device_wait_seconds, wall),
                                        seconds_and_share(p.halo_seconds, wall),
                                        seconds_and_share(p.mpi_halo_seconds, wall),
                                        seconds_and_share(p.mpi_migration_seconds, wall),
                                        seconds_and_share(p.mpi_balance_seconds, wall),
                                        seconds_and_share(p.mpi_sync_seconds, wall),
                                        seconds_and_share(p.migration_seconds, wall),
                                        seconds_and_share(p.balance_seconds, wall)};
        if (any_gather) row.push_back(seconds_and_share(p.gather_seconds, wall));
        if (any_stats) row.push_back(seconds_and_share(p.statistics_seconds, wall));
        row.push_back(seconds_and_share(p.unmeasured_seconds, wall));
        row.push_back(detail::format_bytes(p.peak_memory_bytes));
        procs.add_row(row);
    }
    procs.print(out, table_indent);

    // ---- Devices ------------------------------------------------------------
    double total_elements = 0.0;
    for (const DeviceReport& d : r.devices) total_elements += static_cast<double>(d.elements);
    out << indent << "Devices (exclusive parts of the time of each device)\n";
    detail::Table devices({{"Dev", false},
                           {"Rank", false},
                           {"Type", false},
                           {"Name", false},
                           {"Elements", true},
                           {"Share", true},
                           {"OpenCL kernels", true},
                           {"OpenCL copies", true},
                           {"Wait OpenCL", true},
                           {"Wait MPI halo", true},
                           {"Wait MPI other", true},
                           {"Wait host", true},
                           {"Kernel time/iteration", true}});
    for (const DeviceReport& d : r.devices) {
        const DeviceTimeBreakdown t = time_breakdown(d);
        devices.add_row({std::to_string(d.global_index), std::to_string(d.rank), detail::device_kind_name(d.kind),
                         detail::truncate(d.name, kNameWidth), detail::format_count(d.elements),
                         detail::format_percent(total_elements > 0 ? d.elements / total_elements : 0.0),
                         seconds_and_share(t.kernel_seconds, wall), seconds_and_share(t.copy_seconds, wall),
                         seconds_and_share(t.wait_opencl_seconds, wall), seconds_and_share(t.wait_mpi_halo_seconds, wall),
                         seconds_and_share(t.wait_mpi_other_seconds, wall), seconds_and_share(t.wait_host_seconds, wall),
                         detail::format_seconds(t.kernel_seconds / iters)});
    }
    devices.print(out, table_indent);

    // ---- Kernels ------------------------------------------------------------
    out << indent << "Kernels\n";
    detail::Table kernels({{"Dev", false}, {"Kernel", false}, {"Launches", true}, {"Total", true},
                           {"Mean", true}, {"Share of elapsed", true}});
    for (const DeviceReport& d : r.devices) {
        for (const KernelStats& k : d.kernels) {
            kernels.add_row({std::to_string(d.global_index), k.name, detail::format_count(k.launches),
                             detail::format_seconds(k.seconds),
                             detail::format_seconds(k.launches > 0 ? k.seconds / static_cast<double>(k.launches) : 0.0),
                             detail::format_percent(wall > 0.0 ? k.seconds / wall : 0.0)});
        }
    }
    kernels.print(out, table_indent);

    // ---- Copies -------------------------------------------------------------
    bool any_copy = false;
    for (const DeviceReport& d : r.devices) any_copy = any_copy || !d.copies.empty();
    if (any_copy) {
        out << indent << "Copies\n";
        detail::Table copies({{"Dev", false}, {"Kind", false}, {"Count", true}, {"Volume", true},
                              {"Total", true}, {"Mean", true}, {"Bandwidth", true}});
        for (const DeviceReport& d : r.devices) {
            for (const CopyStats& c : d.copies) {
                copies.add_row({std::to_string(d.global_index), copy_kind_name(c.kind), detail::format_count(c.count),
                                detail::format_bytes(c.bytes), detail::format_seconds(c.seconds),
                                detail::format_seconds(c.count > 0 ? c.seconds / static_cast<double>(c.count) : 0.0),
                                bandwidth(c.bytes, c.seconds)});
            }
        }
        copies.print(out, table_indent);
    }

    // ---- Command queues -----------------------------------------------------
    out << indent << "Command queues (time from enqueue to start, including the wait for dependencies)\n";
    detail::Table queues({{"Dev", false}, {"Commands", true}, {"Mean", true}, {"Max", true}, {"Total", true}});
    for (const DeviceReport& d : r.devices) {
        queues.add_row({std::to_string(d.global_index), detail::format_count(d.commands),
                        detail::format_seconds(d.commands > 0 ? d.queue_seconds / static_cast<double>(d.commands) : 0.0),
                        detail::format_seconds(d.queue_max_seconds), detail::format_seconds(d.queue_seconds)});
    }
    queues.print(out, table_indent);

    // ---- MPI traffic --------------------------------------------------------
    if (r.ranks.size() > 1) {
        out << indent << "MPI traffic\n";
        detail::Table traffic({{"Rank", false}, {"Halo messages sent", true}, {"Halo sent", true},
                               {"Halo received", true}, {"Migration sent", true}, {"Migration received", true},
                               {"Gather sent", true}, {"Gather received", true}});
        for (const RankReport& p : r.ranks) {
            const MpiTraffic& t = p.traffic;
            traffic.add_row({std::to_string(p.rank), detail::format_count(t.halo_messages_sent),
                             detail::format_bytes(t.halo_bytes_sent), detail::format_bytes(t.halo_bytes_received),
                             detail::format_bytes(t.migration_bytes_sent),
                             detail::format_bytes(t.migration_bytes_received), detail::format_bytes(t.gather_bytes_sent),
                             detail::format_bytes(t.gather_bytes_received)});
        }
        traffic.print(out, table_indent);
    }
}

// Closes the interval since the previous one (collective): appends it to
// progress_ and returns its statistics.
TimingReport Runtime::Impl::record_interval(const char* trigger) {
    PhaseTimer timer(*this, Phase::statistics);
    return append_interval(collect_report(true), trigger);
}

// Appends the interval from the previous record to `now` (cumulative).
TimingReport Runtime::Impl::append_interval(TimingReport now, const char* trigger) {
    TimingReport interval = interval_report(now, last_statistics_report_ ? &*last_statistics_report_ : nullptr);

    ProgressRecord rec;
    rec.first_iteration = last_statistics_report_ ? last_statistics_report_->iterations : 0;
    rec.last_iteration = now.iterations;
    rec.start_seconds = last_statistics_report_ ? last_statistics_report_->wall_seconds : 0.0;
    rec.wall_seconds = interval.wall_seconds;
    rec.trigger = trigger;
    rec.devices = interval.devices;
    rec.ranks = interval.ranks;
    progress_.push_back(rec);
    last_statistics_iteration_ = now.iterations;
    now.progress.clear();
    now.balance.clear();
    last_statistics_report_ = std::move(now);
    return interval;
}

void Runtime::Impl::print_statistics(const char* trigger) {
    const TimingReport interval = record_interval(trigger);
    PhaseTimer timer(*this, Phase::statistics);
    const ProgressRecord& rec = progress_.back();
    if (rank_ != 0) return;

    std::ostringstream out;
    const int total = balance_policy_ ? balance_policy_->total_iterations : 0;
    out << "[HARMONY] Statistics | iterations " << detail::format_count(rec.first_iteration + 1) << " to "
        << detail::format_count(rec.last_iteration);
    if (total > 0) out << " of " << detail::format_count(static_cast<std::size_t>(total));
    out << " | " << trigger << " | " << detail::format_seconds(rec.wall_seconds);
    if (interval.iterations > 0) {
        out << " (" << detail::format_seconds(rec.wall_seconds / static_cast<double>(interval.iterations))
            << " per iteration)";
    }
    out << " | elapsed " << detail::format_seconds(rec.start_seconds + rec.wall_seconds) << "\n";
    print_statistics_tables(out, interval, kEventIndent);
    std::cout << out.str() << std::flush;
}

// ---------------------------------------------------------------------------
// Summary
// ---------------------------------------------------------------------------

void Runtime::Impl::print_timing_report(std::ostream& os) {
    if (!execution_report_path_.empty()) write_execution_report(execution_report_path_);
    const TimingReport r = timing_report();
    if (rank_ != 0) return;

    const double wall = r.wall_seconds;
    const double iters = static_cast<double>(std::max<std::size_t>(r.iterations, 1));
    std::ostringstream out;

    // The warm-up probe is reported apart from the balancing attempts.
    const BalanceRecord* probe = nullptr;
    std::size_t attempts = 0, attempts_applied = 0, bytes = 0;
    double migration = 0.0;
    for (const BalanceRecord& b : r.balance) {
        if (b.warmup_probe) {
            probe = &b;
        } else {
            ++attempts;
            attempts_applied += b.applied ? 1 : 0;
        }
        if (!b.applied) continue;
        bytes += b.bytes_moved;
        migration += b.migration_seconds;
    }

    title(out, "HARMONY  summary" + (run_info_.application.empty() ? std::string() : "  " + run_info_.application));
    out << "Run\n";
    key_value(out, "Wall time", detail::format_seconds(wall));
    key_value(out, "Iterations", detail::format_count(r.iterations) +
                                     (r.iterations > 0 ? " (" + detail::format_seconds(wall / iters) + " per iteration)"
                                                       : std::string()));
    if (balance_policy_ && balance_policy_->mode != BalanceMode::off) {
        std::string text = policy_name(balance_policy_->mode) + ": ";
        if (probe != nullptr) text += std::string("warm-up probe ") + (probe->applied ? "applied" : "kept") + ", ";
        text += std::to_string(attempts_applied) + " of " + std::to_string(attempts) +
                (attempts == 1 ? " attempt applied, " : " attempts applied, ") + detail::format_bytes(bytes) +
                " moved in " + detail::format_seconds(migration);
        key_value(out, "Load balancing", text);

        std::string controls = std::string("algorithm=") +
                               (balance_policy_->algorithm == BalanceAlgorithm::hwtopolb ? "hwtopolb" : "erad");
        if (balance_policy_->algorithm == BalanceAlgorithm::hwtopolb) {
            controls += ", perturbation=" + detail::format_number(balance_policy_->perturbation_factor, 4) +
                        ", seed=" + std::to_string(balance_policy_->seed);
        }
        bool any_contention = balance_policy_->use_contention_adjustment;
        bool any_power_cap = balance_policy_->use_power_cap;
        for (const BalanceRecord& b : r.balance) {
            any_contention = any_contention || b.contention_adjusted;
            any_power_cap = any_power_cap || b.power_capped;
        }
        if (any_contention) controls += ", contention=on";
        if (any_power_cap) {
            controls += ", power cap=on";
            if (balance_policy_->power_budget_watts > 0.0) {
                controls += " (budget=" + detail::format_number(balance_policy_->power_budget_watts, 1) + "W)";
            }
        }
        key_value(out, "Balancing controls", controls);
    } else {
        key_value(out, "Load balancing", "off");
    }

    // ---- Critical path ------------------------------------------------------
    const TimelineReport& tl = r.timeline;
    out << "Critical path (time of the slowest device):";
    if (tl.device >= 0) {
        const std::size_t dev = static_cast<std::size_t>(tl.device);
        out << " device " << tl.device << " (" << device_type(global_devices_, dev) << ", "
            << device_name(global_devices_, dev) << "), rank " << tl.rank;
    }
    out << "\n";
    {
        const DeviceTimeBreakdown& t = tl.time;
        detail::Table line({{"Wall", true},
                            {"OpenCL kernels", true},
                            {"OpenCL copies", true},
                            {"Wait OpenCL", true},
                            {"Wait MPI halo", true},
                            {"Wait MPI other", true},
                            {"Wait host", true}});
        line.add_row({detail::format_seconds(wall), seconds_and_share(t.kernel_seconds, wall),
                      seconds_and_share(t.copy_seconds, wall), seconds_and_share(t.wait_opencl_seconds, wall),
                      seconds_and_share(t.wait_mpi_halo_seconds, wall), seconds_and_share(t.wait_mpi_other_seconds, wall),
                      seconds_and_share(t.wait_host_seconds, wall)});
        line.print(out, "  ");
    }

    print_statistics_tables(out, r, "");

    // ---- Load balancing -----------------------------------------------------
    if (!r.balance.empty()) {
        bool mixed_policies = false;
        for (const BalanceRecord& b : r.balance) mixed_policies = mixed_policies || b.policy != r.balance.front().policy;

        out << "Load balancing\n";
        const bool show_all = r.balance.size() <= kMaxSummaryRows;
        std::vector<detail::Table::Column> cols = {{"Decision", false}, {"Iteration", true}};
        if (mixed_policies) cols.push_back({"Policy", false});
        cols.insert(cols.end(), {{"Result", false}, {"Time/iteration", true}, {"Migration", true},
                                 {"Migration time", true}, {"Decision time", true}, {"Reason", false}});
        detail::Table bal(cols);
        std::size_t hidden = 0;
        for (const BalanceRecord& b : r.balance) {
            if (!show_all && !b.applied) {
                ++hidden;
                continue;
            }
            std::vector<std::string> row = {b.warmup_probe ? "warm-up" : std::to_string(b.number),
                                            detail::format_count(b.iteration)};
            if (mixed_policies) row.push_back(b.policy);
            row.push_back(b.applied ? "applied" : "kept");
            row.push_back(b.window_iterations > 0 ? detail::format_seconds(b.iteration_seconds_before) + " -> " +
                                                        detail::format_seconds(b.iteration_seconds_after)
                                                  : "-");
            row.push_back(b.applied ? detail::format_bytes(b.bytes_moved) : "-");
            row.push_back(b.applied ? detail::format_seconds(b.migration_seconds) : "-");
            row.push_back(detail::format_seconds(b.decision_seconds));
            row.push_back(b.reason);
            bal.add_row(row);
        }
        bal.print(out, "  ");
        if (hidden > 0) out << "  " << hidden << " decisions that kept the division are not listed\n";

        std::vector<const BalanceRecord*> changes;
        for (const BalanceRecord& b : r.balance) {
            if (b.applied) changes.push_back(&b);
        }
        if (!changes.empty()) {
            const std::size_t first = changes.size() > kMaxDivisionColumns ? changes.size() - kMaxDivisionColumns : 0;
            out << "Division (share of the domain per device)\n";
            std::vector<detail::Table::Column> dcols = {{"Dev", false}, {"Type", false},
                                                        {first > 0 ? "Before" : "Start", true}};
            for (std::size_t c = first; c < changes.size(); ++c) {
                dcols.push_back({(changes[c]->warmup_probe ? std::string("warm-up") : "#" + std::to_string(changes[c]->number)) +
                                     " @" + detail::format_count(changes[c]->iteration),
                                 true});
            }
            detail::Table div(dcols);
            const std::size_t count = changes.front()->elements_before.size();
            for (std::size_t i = 0; i < count; ++i) {
                std::vector<std::string> row = {std::to_string(i), device_type(global_devices_, i),
                                                share(changes[first]->elements_before, i)};
                for (std::size_t c = first; c < changes.size(); ++c) row.push_back(share(changes[c]->elements_after, i));
                div.add_row(row);
            }
            div.print(out, "  ");
            if (first > 0) out << "  last " << kMaxDivisionColumns << " changes shown\n";
        }
    }

    // ---- Application results ------------------------------------------------
    if (!r.results.empty()) {
        out << "Results\n";
        for (const ApplicationResult& res : r.results) key_value(out, res.name, res.value);
    }
    out << rule() << "\n";
    os << out.str() << std::flush;
}

// ---------------------------------------------------------------------------
// CSV report
// ---------------------------------------------------------------------------

void Runtime::Impl::write_timing_report(const std::string& path) {
    const TimingReport r = timing_report();
    if (rank_ != 0) return;

    std::ofstream out(path);
    if (!out) {
        std::cerr << "[HARMONY] warning: cannot write the timing report to '" << path << "'" << std::endl;
        return;
    }
    // Commas would break the columns.
    auto clean = [](std::string text) {
        for (char& c : text) {
            if (c == ',' || c == '\n' || c == '\r') c = ';';
        }
        return text;
    };

    // Warm-up probes and balancing attempts are counted apart.
    std::size_t probes = 0, probes_applied = 0, attempts = 0, attempts_applied = 0, bytes = 0;
    for (const BalanceRecord& b : r.balance) {
        (b.warmup_probe ? probes : attempts) += 1;
        if (!b.applied) continue;
        (b.warmup_probe ? probes_applied : attempts_applied) += 1;
        bytes += b.bytes_moved;
    }

    out << std::setprecision(9);
    out << "#run,wall_s,iterations,mpi_processes,devices,warmup_probes,warmup_probes_applied,balance_attempts,"
           "balance_attempts_applied,bytes_moved\n"
        << "run," << r.wall_seconds << "," << r.iterations << "," << r.ranks.size() << "," << r.devices.size()
        << "," << probes << "," << probes_applied << "," << attempts << "," << attempts_applied << "," << bytes << "\n";

    const TimelineReport& tl = r.timeline;
    const DeviceTimeBreakdown& t = tl.time;
    out << "#timeline,rank,device,wall_s,opencl_kernels_s,opencl_copies_s,wait_opencl_s,wait_mpi_halo_s,wait_mpi_other_s,wait_host_s\n"
        << "timeline," << tl.rank << "," << tl.device << "," << r.wall_seconds << "," << t.kernel_seconds << ","
        << t.copy_seconds << "," << t.wait_opencl_seconds << "," << t.wait_mpi_halo_seconds << "," << t.wait_mpi_other_seconds
        << "," << t.wait_host_seconds << "\n";

    auto device_row = [&](const char* kind, const std::string& prefix, const DeviceReport& d) {
        const DeviceActivityTimes& a = d.activity;
        const DeviceTimeBreakdown b = time_breakdown(d);
        out << kind << "," << prefix << d.global_index << "," << d.rank << "," << detail::device_kind_name(d.kind)
            << "," << clean(d.name) << "," << d.elements << "," << d.compute_seconds << "," << d.transfer_seconds
            << "," << d.idle_seconds << "," << a.kernel_seconds << "," << a.halo_seconds << ","
            << a.migration_seconds << "," << a.gather_seconds << "," << a.other_seconds << "," << a.wait_seconds
            << "," << d.commands << "," << d.queue_seconds << "," << d.queue_max_seconds << "," << b.kernel_seconds
            << "," << b.copy_seconds << "," << b.wait_opencl_seconds << "," << b.wait_mpi_halo_seconds << ","
            << b.wait_mpi_other_seconds << "," << b.wait_host_seconds << "\n";
    };
    auto process_row = [&](const char* kind, const std::string& prefix, const RankReport& p) {
        const MpiTraffic& t = p.traffic;
        out << kind << "," << prefix << p.rank << "," << clean(p.host) << "," << p.launch_seconds << ","
            << p.device_wait_seconds << "," << p.halo_seconds << "," << p.mpi_halo_seconds << ","
            << p.mpi_migration_seconds << "," << p.mpi_balance_seconds << "," << p.mpi_sync_seconds << ","
            << p.migration_seconds << "," << p.balance_seconds << "," << p.gather_seconds << ","
            << p.unmeasured_seconds << "," << p.peak_memory_bytes << "," << p.statistics_seconds << ","
            << t.halo_messages_sent << "," << t.halo_bytes_sent << "," << t.halo_bytes_received << ","
            << t.migration_bytes_sent << "," << t.migration_bytes_received << "," << t.gather_bytes_sent << ","
            << t.gather_bytes_received << "\n";
    };
    const char* device_cols = "index,rank,type,name,elements,compute_s,transfer_s,idle_s,kernel_s,halo_s,"
                              "migration_s,gather_s,other_s,wait_s,commands,queue_s,queue_max_s,opencl_kernels_s,"
                              "opencl_copies_s,wait_opencl_s,wait_mpi_halo_s,wait_mpi_other_s,wait_host_s";
    const char* process_cols = "rank,host,launch_s,device_wait_s,halo_s,mpi_halo_s,mpi_migration_s,mpi_balance_s,"
                               "mpi_sync_s,migration_s,balance_s,gather_s,unmeasured_s,peak_ram_bytes,statistics_s,"
                               "halo_messages_sent,halo_bytes_sent,halo_bytes_received,migration_bytes_sent,"
                               "migration_bytes_received,gather_bytes_sent,gather_bytes_received";

    out << "#device," << device_cols << "\n";
    for (const DeviceReport& d : r.devices) device_row("device", "", d);

    out << "#kernel,device,name,launches,seconds\n";
    for (const DeviceReport& d : r.devices) {
        for (const KernelStats& k : d.kernels) {
            out << "kernel," << d.global_index << "," << clean(k.name) << "," << k.launches << "," << k.seconds
                << "\n";
        }
    }

    out << "#copy,device,kind,count,bytes,seconds\n";
    for (const DeviceReport& d : r.devices) {
        for (const CopyStats& c : d.copies) {
            out << "copy," << d.global_index << "," << clean(copy_kind_name(c.kind)) << "," << c.count << ","
                << c.bytes << "," << c.seconds << "\n";
        }
    }

    out << "#process," << process_cols << "\n";
    for (const RankReport& p : r.ranks) process_row("process", "", p);

    out << "#balance,number,iteration,policy,applied,iteration_s_before,iteration_s_after,bytes_moved,"
           "migration_s,decision_s,warmup_probe,reason,algorithm,perturbation_factor,seed,"
           "contention_adjusted,power_capped,power_budget_watts,throttle_factor\n";
    for (const BalanceRecord& b : r.balance) {
        out << "balance," << b.number << "," << b.iteration << "," << clean(b.policy) << "," << (b.applied ? 1 : 0)
            << "," << b.iteration_seconds_before << "," << b.iteration_seconds_after << "," << b.bytes_moved << ","
            << b.migration_seconds << "," << b.decision_seconds << "," << (b.warmup_probe ? 1 : 0) << ","
            << clean(b.reason) << "," << clean(b.algorithm) << "," << b.perturbation_factor << "," << b.seed << ","
            << (b.contention_adjusted ? 1 : 0) << "," << (b.power_capped ? 1 : 0) << ","
            << b.power_budget_watts << "," << b.throttle_factor << "\n";
    }

    // Statistics of every interval printed during the run (set_statistics_interval):
    // iterations (first_iteration, last_iteration], times of that interval only.
    const char* interval_cols = "first_iteration,last_iteration,trigger,start_s,interval_s,";
    auto interval_prefix = [&](const ProgressRecord& pr) {
        std::ostringstream prefix;
        prefix << std::setprecision(9) << pr.first_iteration << "," << pr.last_iteration << "," << clean(pr.trigger)
               << "," << pr.start_seconds << "," << pr.wall_seconds << ",";
        return prefix.str();
    };
    out << "#progress_device," << interval_cols << device_cols << "\n";
    for (const ProgressRecord& pr : r.progress) {
        for (const DeviceReport& d : pr.devices) device_row("progress_device", interval_prefix(pr), d);
    }
    out << "#progress_process," << interval_cols << process_cols << "\n";
    for (const ProgressRecord& pr : r.progress) {
        for (const RankReport& p : pr.ranks) process_row("progress_process", interval_prefix(pr), p);
    }
    out << "#progress_kernel," << interval_cols << "device,name,launches,seconds\n";
    for (const ProgressRecord& pr : r.progress) {
        for (const DeviceReport& d : pr.devices) {
            for (const KernelStats& k : d.kernels) {
                out << "progress_kernel," << interval_prefix(pr) << d.global_index << "," << clean(k.name) << ","
                    << k.launches << "," << k.seconds << "\n";
            }
        }
    }
    out << "#progress_copy," << interval_cols << "device,kind,count,bytes,seconds\n";
    for (const ProgressRecord& pr : r.progress) {
        for (const DeviceReport& d : pr.devices) {
            for (const CopyStats& c : d.copies) {
                out << "progress_copy," << interval_prefix(pr) << d.global_index << ","
                    << clean(copy_kind_name(c.kind)) << "," << c.count << "," << c.bytes << "," << c.seconds << "\n";
            }
        }
    }

    out << "#result,name,value\n";
    for (const ApplicationResult& res : r.results) {
        out << "result," << clean(res.name) << "," << clean(res.value) << "\n";
    }
}

} // namespace harmony
