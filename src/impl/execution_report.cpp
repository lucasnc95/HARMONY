// Execution report: one JSON file with every measurement of a run
// (Runtime::set_execution_report / write_execution_report). The format is
// described in README.md ("Execution report") and read by tools/harmony_plot.py.
//
// Every time is in seconds, every size in bytes, every count in elements
// unless the key says otherwise. Times of the whole run cover
// start_timing() .. stop_timing(); "intervals" splits the same run in
// consecutive intervals whose times add up to the whole run.

#include "runtime_impl.hpp"
#include "detail/format.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <iostream>
#include <sstream>

namespace harmony {

namespace {

constexpr int kFormatVersion = 2;

// Minimal streaming JSON writer: objects and arrays with automatic commas.
class Json {
public:
    explicit Json(std::ostream& out) : out_(out) {}

    Json& begin_object(const char* key = nullptr) { return open(key, '{'); }
    Json& end_object() { return close('}'); }
    Json& begin_array(const char* key = nullptr) { return open(key, '['); }
    Json& end_array() { return close(']'); }

    Json& value(const char* key, const std::string& v) {
        item(key);
        string(v);
        return *this;
    }
    Json& value(const char* key, const char* v) { return value(key, std::string(v)); }
    Json& value(const char* key, bool v) {
        item(key);
        out_ << (v ? "true" : "false");
        return *this;
    }
    Json& value(const char* key, double v) {
        item(key);
        number(v);
        return *this;
    }
    Json& value(const char* key, int v) {
        item(key);
        out_ << v;
        return *this;
    }
    Json& value(const char* key, std::size_t v) {
        item(key);
        out_ << v;
        return *this;
    }
    Json& value(const char* key, std::uint64_t v, bool) {
        item(key);
        out_ << v;
        return *this;
    }
    template <typename T>
    Json& array(const char* key, const std::vector<T>& values) {
        begin_array(key);
        for (const T& v : values) value(nullptr, v);
        return end_array();
    }

private:
    Json& open(const char* key, char bracket) {
        item(key);
        out_ << bracket;
        first_.push_back(true);
        return *this;
    }
    Json& close(char bracket) {
        const bool empty = first_.back();
        first_.pop_back();
        if (!empty) newline();
        out_ << bracket;
        return *this;
    }
    void item(const char* key) {
        if (!first_.empty()) {
            if (!first_.back()) out_ << ",";
            first_.back() = false;
            newline();
        }
        if (key != nullptr) {
            string(key);
            out_ << ": ";
        }
    }
    void newline() {
        out_ << "\n";
        for (std::size_t i = 0; i < first_.size(); ++i) out_ << "  ";
    }
    void number(double v) {
        if (!std::isfinite(v)) {
            out_ << "null";
            return;
        }
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.9g", v);
        out_ << buf;
    }
    void string(const std::string& s) {
        out_ << '"';
        for (unsigned char c : s) {
            switch (c) {
                case '"': out_ << "\\\""; break;
                case '\\': out_ << "\\\\"; break;
                case '\n': out_ << "\\n"; break;
                case '\r': out_ << "\\r"; break;
                case '\t': out_ << "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                        out_ << buf;
                    } else {
                        out_ << c;
                    }
            }
        }
        out_ << '"';
    }

    std::ostream& out_;
    std::vector<bool> first_;
};

const char* copy_kind_key(CopyKind k) {
    switch (k) {
        case CopyKind::halo_read: return "halo_read";
        case CopyKind::halo_write: return "halo_write";
        case CopyKind::halo_copy: return "halo_copy";
        case CopyKind::migration_read: return "migration_read";
        case CopyKind::migration_write: return "migration_write";
        case CopyKind::gather_read: return "gather_read";
        default: return "other";
    }
}

const char* balance_mode_key(BalanceMode m) {
    switch (m) {
        case BalanceMode::off: return "off";
        case BalanceMode::static_threshold: return "static_threshold";
        case BalanceMode::dynamic_threshold: return "dynamic_threshold";
        case BalanceMode::static_profiled: return "static_profiled";
        case BalanceMode::dynamic_profiled: return "dynamic_profiled";
        case BalanceMode::hierarchical: return "hierarchical";
        case BalanceMode::adaptive: return "adaptive";
    }
    return "off";
}

const char* halo_sync_key(HaloSync s) {
    switch (s) {
        case HaloSync::overlap: return "overlap";
        case HaloSync::local: return "local";
        case HaloSync::global: return "global";
    }
    return "overlap";
}

const char* kind_key(DeviceKind k) {
    switch (k) {
        case DeviceKind::cpu: return "cpu";
        case DeviceKind::gpu: return "gpu";
        case DeviceKind::accelerator: return "accelerator";
        default: return "other";
    }
}

// Command line of this process (Linux), arguments separated by spaces.
std::vector<std::string> command_line() {
    std::vector<std::string> args;
    std::ifstream in("/proc/self/cmdline", std::ios::binary);
    std::string arg;
    while (std::getline(in, arg, '\0')) args.push_back(arg);
    return args;
}

std::string utc_now() {
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
    gmtime_r(&t, &tm);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buf;
}

void write_activity(Json& j, const DeviceActivityTimes& a) {
    j.begin_object("activity")
        .value("kernel_s", a.kernel_seconds)
        .value("halo_s", a.halo_seconds)
        .value("migration_s", a.migration_seconds)
        .value("gather_s", a.gather_seconds)
        .value("other_copies_s", a.other_seconds)
        .value("idle_s", a.wait_seconds)
        .end_object();
}

void write_breakdown(Json& j, const char* key, const DeviceTimeBreakdown& t) {
    j.begin_object(key)
        .value("opencl_kernels_s", t.kernel_seconds)
        .value("opencl_copies_s", t.copy_seconds)
        .value("wait_opencl_s", t.wait_opencl_seconds)
        .value("wait_mpi_halo_s", t.wait_mpi_halo_seconds)
        .value("wait_mpi_other_s", t.wait_mpi_other_seconds)
        .value("wait_host_s", t.wait_host_seconds)
        .end_object();
}

void write_device_counters(Json& j, const DeviceReport& d) {
    j.value("elements", d.elements);
    // the time of the device in six parts (see DeviceTimeBreakdown)
    write_breakdown(j, "time", time_breakdown(d));
    write_activity(j, d.activity);
    // activity.idle_s split by what the MPI process of the device was doing
    const DeviceIdleTimes& i = d.idle;
    j.begin_object("idle_while")
        .value("opencl_launch_s", i.launch_seconds)
        .value("opencl_wait_s", i.device_wait_seconds)
        .value("halo_s", i.halo_seconds)
        .value("mpi_halo_s", i.mpi_halo_seconds)
        .value("mpi_migration_s", i.mpi_migration_seconds)
        .value("mpi_balance_s", i.mpi_balance_seconds)
        .value("mpi_sync_s", i.mpi_sync_seconds)
        .value("migration_s", i.migration_seconds)
        .value("balance_s", i.balance_seconds)
        .value("gather_s", i.gather_seconds)
        .value("statistics_s", i.statistics_seconds)
        .value("outside_harmony_s", i.unmeasured_seconds)
        .end_object();
    j.value("commands", d.commands).value("queue_s", d.queue_seconds).value("queue_max_s", d.queue_max_seconds);
    j.begin_array("kernels");
    for (const KernelStats& k : d.kernels) {
        j.begin_object().value("name", k.name).value("launches", k.launches).value("seconds", k.seconds).end_object();
    }
    j.end_array();
    j.begin_array("copies");
    for (const CopyStats& c : d.copies) {
        j.begin_object()
            .value("kind", copy_kind_key(c.kind))
            .value("count", c.count)
            .value("bytes", c.bytes)
            .value("seconds", c.seconds)
            .end_object();
    }
    j.end_array();
}

void write_process_counters(Json& j, const RankReport& p) {
    j.begin_object("phases")
        .value("opencl_launch_s", p.launch_seconds)
        .value("opencl_wait_s", p.device_wait_seconds)
        .value("halo_s", p.halo_seconds)
        .value("mpi_halo_s", p.mpi_halo_seconds)
        .value("mpi_migration_s", p.mpi_migration_seconds)
        .value("mpi_balance_s", p.mpi_balance_seconds)
        .value("mpi_sync_s", p.mpi_sync_seconds)
        .value("migration_s", p.migration_seconds)
        .value("balance_s", p.balance_seconds)
        .value("gather_s", p.gather_seconds)
        .value("statistics_s", p.statistics_seconds)
        .value("outside_harmony_s", p.unmeasured_seconds)
        .end_object();
    j.value("cpu_s", p.cpu_seconds).value("cpu_cores", p.cpu_cores).value("peak_ram_bytes", p.peak_memory_bytes);
    const MpiTraffic& t = p.traffic;
    j.begin_object("mpi_traffic")
        .value("halo_messages_sent", t.halo_messages_sent)
        .value("halo_bytes_sent", t.halo_bytes_sent)
        .value("halo_bytes_received", t.halo_bytes_received)
        .value("migration_bytes_sent", t.migration_bytes_sent)
        .value("migration_bytes_received", t.migration_bytes_received)
        .value("gather_bytes_sent", t.gather_bytes_sent)
        .value("gather_bytes_received", t.gather_bytes_received)
        .end_object();
}

void write_partitions(Json& j, const char* key, const std::vector<DevicePartition>& parts) {
    j.begin_array(key);
    for (const DevicePartition& p : parts) {
        j.begin_object()
            .value("device", p.device_global_index)
            .value("rank", p.owning_rank)
            .value("offset", p.global_offset)
            .value("elements", p.element_count)
            .end_object();
    }
    j.end_array();
}

} // namespace

void Runtime::Impl::write_execution_report(const std::string& path) {
    const TimingReport r = timing_report();

    // The last interval: from the last recorded one to the end of the run.
    std::vector<ProgressRecord> intervals = r.progress;
    // It may hold no iteration: the wait for the last commands in stop_timing().
    const std::size_t recorded = intervals.empty() ? 0 : intervals.back().last_iteration;
    const double recorded_end = intervals.empty() ? 0.0 : intervals.back().start_seconds + intervals.back().wall_seconds;
    if (intervals.empty() || r.iterations > recorded || r.wall_seconds > recorded_end) {
        ProgressRecord last;
        last.first_iteration = recorded;
        last.last_iteration = r.iterations;
        last.start_seconds = recorded_end;
        last.wall_seconds = std::max(0.0, r.wall_seconds - last.start_seconds);
        last.trigger = "end";
        const TimingReport now = collect_report(true);
        const TimingReport tail =
            detail::interval_statistics(now, intervals.empty() ? nullptr : last_statistics_report_ ? &*last_statistics_report_ : nullptr);
        last.devices = tail.devices;
        last.ranks = tail.ranks;
        intervals.push_back(std::move(last));
    }

    if (rank_ != 0) return;

    std::ofstream file(path);
    if (!file) {
        std::cerr << "[HARMONY] warning: cannot write the execution report to '" << path << "'" << std::endl;
        return;
    }
    Json j(file);
    j.begin_object();
    j.value("format", "harmony-execution-report").value("version", kFormatVersion).value("created", utc_now());

    // ---- Application ---------------------------------------------------------
    j.begin_object("application");
    j.value("name", run_info_.application);
    j.array("command_line", command_line());
    j.begin_object("parameters");
    for (const auto& [key, val] : run_info_.parameters) j.value(key.c_str(), val);
    j.end_object();
    j.begin_object("results");
    for (const ApplicationResult& res : r.results) j.value(res.name.c_str(), res.value);
    j.end_object();
    j.end_object();

    // ---- Configuration of the run --------------------------------------------
    std::size_t probes = 0, probes_applied = 0, attempts_applied = 0, bytes = 0;
    double migration = 0.0;
    for (const BalanceRecord& b : r.balance) {
        probes += b.warmup_probe ? 1 : 0;
        if (!b.applied) continue;
        (b.warmup_probe ? probes_applied : attempts_applied) += 1;
        bytes += b.bytes_moved;
        migration += b.migration_seconds;
    }

    j.begin_object("run");
    j.value("wall_s", r.wall_seconds).value("iterations", r.iterations);
    j.value("iteration_s", r.iterations > 0 ? r.wall_seconds / static_cast<double>(r.iterations) : 0.0);
    j.value("mpi_processes", size()).value("devices", global_devices_.size());
    if (partition_) {
        j.value("domain_elements", partition_->global_elements).value("granularity", partition_->granularity);
    }
    j.value("balancing_decisions", r.balance.size())
        .value("balancing_applied", probes_applied + attempts_applied)
        .value("warmup_probes", probes)
        .value("warmup_probes_applied", probes_applied)
        .value("balancing_attempts", r.balance.size() - probes)
        .value("balancing_attempts_applied", attempts_applied)
        .value("bytes_migrated", bytes)
        .value("migration_s", migration);
    j.end_object();

    j.begin_array("fields");
    {
        std::vector<int> ids;
        for (const auto& kv : fields_) ids.push_back(kv.first);
        std::sort(ids.begin(), ids.end());
        for (int id : ids) {
            const detail::RegisteredField& f = fields_.at(id);
            j.begin_object()
                .value("name", f.spec.name)
                .value("elements", f.spec.global_elements)
                .value("bytes_per_element", f.element_bytes())
                .value("bytes", f.total_bytes())
                .value("redistribution",
                       f.spec.redistribution == RedistributionDependency::none ? "replicated" : "partitioned")
                .end_object();
        }
    }
    j.end_array();

    if (report_step_) {
        const ExecutionStep& step = *report_step_;
        j.begin_object("step");
        j.value("name", step.name);
        j.begin_array("kernels");
        for (const KernelInvocation& ki : step.invocations) {
            auto it = kernels_.find(ki.binding.kernel.value);
            j.begin_object()
                .value("name", it != kernels_.end() ? it->second.spec.entry_point : std::string("?"))
                .value("source", it != kernels_.end() ? it->second.spec.source_file : std::string())
                .value("global_offset", ki.geometry.global_offset)
                .value("global_size", ki.geometry.global_size)
                .end_object();
        }
        j.end_array();
        j.begin_array("halos");
        for (const HaloSpec& hs : step.halos) {
            j.begin_object().value("width_elements", hs.width_elements);
            j.begin_array("fields");
            for (FieldHandle h : hs.fields) {
                auto it = fields_.find(h.value);
                j.value(nullptr, it != fields_.end() ? it->second.spec.name : std::string("?"));
            }
            j.end_array().end_object();
        }
        j.end_array();
        j.value("halo_sync", halo_sync_key(step.halo_sync));
        const AutoBalancePolicy& p = step.balance;
        j.begin_object("balancing")
            .value("mode", balance_mode_key(p.mode))
            .value("interval", p.interval)
            .value("threshold", static_cast<double>(p.threshold))
            .value("warmup", p.warmup)
            .value("total_iterations", p.total_iterations)
            .value("migration_profile", p.profiling_file)
            .end_object();
        j.end_object();
    }

    // ---- Processes -------------------------------------------------------------
    j.begin_array("processes");
    for (const RankReport& p : r.ranks) {
        j.begin_object().value("rank", p.rank).value("host", p.host);
        write_process_counters(j, p);
        j.end_object();
    }
    j.end_array();

    // ---- Devices ---------------------------------------------------------------
    j.begin_array("devices");
    for (const DeviceReport& d : r.devices) {
        const DeviceInfo* info = nullptr;
        for (const DeviceInfo& g : global_devices_) {
            if (g.global_index == d.global_index) info = &g;
        }
        std::size_t start = d.elements;
        for (const DevicePartition& p : initial_partitions_) {
            if (p.device_global_index == d.global_index) start = p.element_count;
        }
        j.begin_object()
            .value("index", d.global_index)
            .value("rank", d.rank)
            .value("host", info ? info->host : std::string())
            .value("local_index", info ? info->local_index : -1)
            .value("type", kind_key(d.kind))
            .value("name", d.name)
            .value("compute_units", info ? static_cast<int>(info->compute_units) : 0)
            .value("memory_bytes", info ? info->global_memory : 0, true)
            .value("max_buffer_bytes", info ? info->max_buffer : 0, true)
            .value("elements_start", start);
        write_device_counters(j, d);
        j.end_object();
    }
    j.end_array();

    write_partitions(j, "partitions_start", initial_partitions_);
    write_partitions(j, "partitions_end", partitions_);

    // ---- Critical path -----------------------------------------------------------
    const TimelineReport& tl = r.timeline;
    j.begin_object("critical_path").value("rank", tl.rank).value("device", tl.device).value("wall_s", r.wall_seconds);
    write_breakdown(j, "time", tl.time);
    j.end_object();

    // ---- Balancing decisions -------------------------------------------------------
    j.begin_array("balancing");
    for (const BalanceRecord& b : r.balance) {
        j.begin_object()
            .value("number", b.number)
            .value("iteration", b.iteration)
            .value("warmup_probe", b.warmup_probe)
            .value("policy", b.policy)
            .value("applied", b.applied)
            .value("reason", b.reason)
            .value("window_iterations", b.window_iterations)
            .array("window_kernel_s", b.window_seconds)
            .value("iteration_s_before", b.iteration_seconds_before)
            .value("iteration_s_after", b.iteration_seconds_after)
            .array("elements_before", b.elements_before)
            .array("elements_after", b.elements_after)
            .value("bytes_moved", b.bytes_moved)
            .value("decision_s", b.decision_seconds)
            .value("migration_s", b.migration_seconds)
            .end_object();
    }
    j.end_array();

    // ---- Intervals ---------------------------------------------------------------
    j.begin_array("intervals");
    for (const ProgressRecord& pr : intervals) {
        j.begin_object()
            .value("first_iteration", pr.first_iteration + 1)
            .value("last_iteration", pr.last_iteration)
            .value("trigger", pr.trigger)
            .value("start_s", pr.start_seconds)
            .value("wall_s", pr.wall_seconds);
        j.begin_array("processes");
        for (const RankReport& p : pr.ranks) {
            j.begin_object().value("rank", p.rank);
            write_process_counters(j, p);
            j.end_object();
        }
        j.end_array();
        j.begin_array("devices");
        for (const DeviceReport& d : pr.devices) {
            j.begin_object().value("index", d.global_index);
            write_device_counters(j, d);
            j.end_object();
        }
        j.end_array();
        j.end_object();
    }
    j.end_array();

    j.end_object();
    file << "\n";
}

} // namespace harmony
