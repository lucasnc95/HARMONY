// Domain decomposition: mapping between cumulative loads and partitions.

#include "runtime_impl.hpp"
#include "detail/format.hpp"
#include "detail/load_math.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <sstream>

namespace harmony {

void Runtime::Impl::set_partition(const PartitionSpec& spec) {
    if (spec.global_elements == 0) throw Error("PartitionSpec.global_elements must be > 0");
    if (spec.units_per_element == 0) throw Error("PartitionSpec.units_per_element must be > 0");
    if (spec.bytes_per_unit == 0) throw Error("PartitionSpec.bytes_per_unit must be > 0");
    if (spec.granularity == 0) throw Error("PartitionSpec.granularity must be > 0");

    partition_ = spec;
    rebuild_partitions_equal_like_wrapper();
    current_loads_ = detail::equal_cumulative_loads(partitions_.size());
    reset_balance_window_events();
}

// Global devices are numbered rank by rank, so the owner of global device g
// is found by walking the per-rank device counts.
int Runtime::Impl::owner_rank_of_global_device(int g) const {
    const int n_ranks = size();
    int acc = 0;
    for (int r = 0; r < n_ranks && static_cast<std::size_t>(r) < all_device_counts_.size(); ++r) {
        if (g < acc + all_device_counts_[static_cast<std::size_t>(r)]) return r;
        acc += all_device_counts_[static_cast<std::size_t>(r)];
    }
    return n_ranks - 1;
}

// Local index of global device g on this rank, or -1 if another rank owns it.
int Runtime::Impl::local_index_of_global_device(int g) const {
    const int n_ranks = size();
    int acc = 0;
    for (int r = 0; r < n_ranks && static_cast<std::size_t>(r) < all_device_counts_.size(); ++r) {
        if (g < acc + all_device_counts_[static_cast<std::size_t>(r)]) {
            return (r == rank_) ? (g - acc) : -1;
        }
        acc += all_device_counts_[static_cast<std::size_t>(r)];
    }
    return -1;
}

// Splits the domain evenly (same cut rules as any other division).
void Runtime::Impl::rebuild_partitions_equal_like_wrapper() {
    partitions_.clear();
    bump_partition_generation();
    if (!partition_.has_value()) return;

    int total_devices = 0;
    for (int c : all_device_counts_) total_devices += c;
    if (total_devices <= 0) return;

    partitions_ = partitions_from_loads(detail::equal_cumulative_loads(static_cast<std::size_t>(total_devices)));
}

// Elements between two possible cuts. Cuts are always multiples of the
// granularity; when the granularity divides kLaunchAlignment they are also
// multiples of kLaunchAlignment, so every partition but the last is a whole
// number of work-groups (see Runtime::Impl::enqueue_range).
std::size_t Runtime::Impl::cut_unit(std::size_t parts) const {
    constexpr std::size_t kLaunchAlignment = 256;
    const std::size_t n = partition_->global_elements;
    const std::size_t gran = std::max<std::size_t>(1, partition_->granularity);
    if (gran < kLaunchAlignment && kLaunchAlignment % gran == 0 && n / kLaunchAlignment >= parts) {
        return kLaunchAlignment;
    }
    return gran;
}

void Runtime::Impl::fill_partitions_from_loads(const std::vector<float>& loads,
                                               std::vector<DevicePartition>& out,
                                               bool allow_empty) const {
    out.clear();
    if (!partition_.has_value() || loads.empty()) return;

    const std::size_t n = partition_->global_elements;
    const std::size_t gran = std::max<std::size_t>(1, partition_->granularity);

    // Sanitize: finite, in [0, 1], non-decreasing, last == 1.
    auto& cum_loads = adaptive_.scratch.cum_loads;
    auto& part_cuts = adaptive_.scratch.part_cuts;
    cum_loads.assign(loads.begin(), loads.end());
    float prev = 0.0f;
    for (float& c : cum_loads) {
        if (!std::isfinite(c)) return;
        c = std::clamp(std::max(c, prev), 0.0f, 1.0f);
        prev = c;
    }
    cum_loads.back() = 1.0f;

    const std::size_t parts = cum_loads.size();
    part_cuts.assign(parts + 1, 0);
    const std::size_t unit = cut_unit(parts);
    const std::size_t total_units = n / unit;

    if (total_units >= parts) {
        // Cuts in whole units, at least one unit per partition unless empty
        // partitions are allowed; the last partition also takes the elements
        // after the last whole unit.
        const std::size_t total_aligned = detail::align_down(n, unit);
        for (std::size_t i = 0; i + 1 < parts; ++i) {
            if (allow_empty && (cum_loads[i] >= 1.0f || part_cuts[i] == n)) {
                part_cuts[i + 1] = n;
                continue;
            }
            const double raw = static_cast<double>(cum_loads[i]) * static_cast<double>(total_units);
            const std::size_t min_cut = allow_empty ? part_cuts[i] : (part_cuts[i] + unit);
            const std::size_t max_cut = allow_empty ? total_aligned : (total_aligned - (parts - (i + 1)) * unit);
            part_cuts[i + 1] =
                std::clamp<std::size_t>(static_cast<std::size_t>(std::llround(raw)) * unit, min_cut, max_cut);
        }
    } else {
        // Fewer units than devices: cuts rounded down to the granularity (some
        // partitions are empty).
        for (std::size_t i = 0; i + 1 < parts; ++i) {
            if (allow_empty && (cum_loads[i] >= 1.0f || part_cuts[i] == n)) {
                part_cuts[i + 1] = n;
                continue;
            }
            const double raw = static_cast<double>(cum_loads[i]) * static_cast<double>(n);
            const std::size_t cut = detail::align_down(static_cast<std::size_t>(std::llround(raw)), gran);
            part_cuts[i + 1] = std::clamp(cut, part_cuts[i], n);
        }
    }
    part_cuts.back() = n;

    out.resize(parts);
    for (std::size_t g = 0; g < parts; ++g) {
        DevicePartition& dp = out[g];
        dp.device_global_index = static_cast<int>(g);
        dp.owning_rank = owner_rank_of_global_device(static_cast<int>(g));
        dp.local_index = (dp.owning_rank == rank_) ? local_index_of_global_device(static_cast<int>(g)) : -1;
        dp.global_offset = part_cuts[g];
        dp.element_count = part_cuts[g + 1] - part_cuts[g];
    }
}

std::vector<DevicePartition> Runtime::Impl::partitions_from_loads(const std::vector<float>& loads,
                                                                  bool allow_empty) const {
    std::vector<DevicePartition> out;
    fill_partitions_from_loads(loads, out, allow_empty);
    return out;
}

void Runtime::Impl::fill_loads_from_partitions(const std::vector<DevicePartition>& parts,
                                               std::vector<float>& out) const {
    out.assign(parts.size(), 1.0f);
    if (!partition_.has_value() || partition_->global_elements == 0 || parts.empty()) {
        return;
    }

    const double total = static_cast<double>(partition_->global_elements);
    for (std::size_t i = 0; i < parts.size(); ++i) {
        const std::size_t end = parts[i].global_offset + parts[i].element_count;
        out[i] = static_cast<float>(static_cast<double>(end) / total);
        if (i > 0 && out[i] < out[i - 1]) out[i] = out[i - 1];
        if (out[i] > 1.0f) out[i] = 1.0f;
    }
    out.back() = 1.0f;
}

std::vector<float> Runtime::Impl::loads_from_partitions(const std::vector<DevicePartition>& parts) const {
    std::vector<float> loads;
    fill_loads_from_partitions(parts, loads);
    return loads;
}

void Runtime::Impl::print_partitions(const std::string& title, std::ostream& os) const {
    if (rank_ != 0) return;
    const double total = partition_.has_value() ? static_cast<double>(partition_->global_elements) : 0.0;

    detail::Table table({{"Dev", false}, {"Rank", false}, {"Name", false}, {"First element", true},
                         {"Elements", true}, {"Share", true}});
    for (const DevicePartition& p : partitions_) {
        std::string name = "?";
        for (const DeviceInfo& d : global_devices_) {
            if (d.global_index == p.device_global_index) name = d.name;
        }
        table.add_row({std::to_string(p.device_global_index), std::to_string(p.owning_rank),
                       detail::truncate(name, 32), detail::format_count(p.global_offset),
                       detail::format_count(p.element_count),
                       detail::format_percent(total > 0.0 ? p.element_count / total : 0.0)});
    }
    std::ostringstream out;
    out << title << "\n";
    table.print(out, "  ");
    os << out.str() << std::flush;
}

} // namespace harmony
