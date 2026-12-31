// Automatic load-balancing policies.
//
// Both policies measure the kernel time of every partition since the last
// decision (the "balance window") and propose new cumulative loads
// proportional to each device's throughput. They differ in how they accept
// the proposal:
//
//   threshold: accept if the L2 distance between the current and the
//              proposed loads is at least `threshold`.
//   profiled:  accept if the estimated time saved over the remaining
//              iterations exceeds the estimated migration cost, given by a
//              piecewise-linear profile (see tools/migration_profiler).

#include "runtime_impl.hpp"
#include "detail/format.hpp"
#include "detail/load_math.hpp"
#include "harmony/algorithms.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>

namespace harmony {

// Kernel seconds of every partition in the current window, known by all ranks.
std::vector<double> Runtime::Impl::collect_global_balance_times_from_window(const char* context) {
    if (!simulated_times_.empty()) {
        if (!devices_.empty() && simulated_times_.size() == partitions_.size()) {
            std::vector<double> local_elapsed(devices_.size(), 0.0);
            for (std::size_t i = 0; i < partitions_.size(); ++i) {
                const DevicePartition& dp = partitions_[i];
                if (dp.owning_rank == rank_ && dp.local_index >= 0 &&
                    static_cast<std::size_t>(dp.local_index) < local_elapsed.size()) {
                    local_elapsed[static_cast<std::size_t>(dp.local_index)] = simulated_times_[i];
                }
            }
            update_device_timings(local_elapsed);
        }
        return simulated_times_;
    }

    const std::vector<double> measured = compute_balance_window_elapsed_local();

    std::vector<double> local_times(partitions_.size(), 0.0);
    for (std::size_t i = 0; i < partitions_.size(); ++i) {
        const DevicePartition& dp = partitions_[i];
        if (dp.owning_rank == rank_ && dp.local_index >= 0 &&
            static_cast<std::size_t>(dp.local_index) < measured.size()) {
            local_times[i] = measured[static_cast<std::size_t>(dp.local_index)];
        }
    }

    std::vector<double> global_times(partitions_.size(), 0.0);
    PhaseTimer timer(*this, Phase::mpi_balance);
    detail::check_mpi(MPI_Allreduce(local_times.data(), global_times.data(),
                                    static_cast<int>(global_times.size()), MPI_DOUBLE, MPI_SUM, comm_),
                      context);
    return global_times;
}

void Runtime::Impl::collect_adaptive_times_and_validate(const std::vector<FieldHandle>& fields,
                                                        const char* context,
                                                        bool& window_drained,
                                                        bool collect_times) {
    // Pack two independent 16-bit FNV-1a/SplitMix hashes of the collective input state
    // as (h, h^2) pairs inside the single MPI_Allreduce(MPI_SUM) timing buffer.
    // Because h <= 65535, P * h^2 <= 2^53 is exact in IEEE-754 double for up to 2M ranks,
    // and sum(h_r) == P*h && sum(h_r^2) == P*h^2 holds iff every rank matches identically.
    constexpr int kValidationSlots = 4;
    unsigned long long sig0 = 1469598103934665603ULL;
    unsigned long long sig1 = 0x9e3779b97f4a7c15ULL;
    auto mix_val = [&](unsigned long long v) {
        sig0 ^= v;
        sig0 *= 1099511628211ULL;
        unsigned long long z = sig1 ^ (v + 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        sig1 = z ^ (z >> 31);
    };
    unsigned long long field_signature = 1469598103934665603ULL;
    for (FieldHandle fh : fields) {
        field_signature ^= static_cast<unsigned long long>(fh.value);
        field_signature *= 1099511628211ULL;
    }
    mix_val(partition_.has_value() ? 1ULL : 0ULL);
    mix_val(static_cast<unsigned long long>(partitions_.size()));
    mix_val(static_cast<unsigned long long>(simulated_times_.size()));
    mix_val(static_cast<unsigned long long>(simulated_halo_times_.size()));
    mix_val(static_cast<unsigned long long>(fields.size()));
    mix_val(static_cast<unsigned long long>(current_loads_.size()));
    mix_val(field_signature);

    const std::size_t n = partitions_.size();
    const bool use_sim = !simulated_times_.empty();
    mix_val(use_sim ? 1ULL : 0ULL);
    mix_val(collect_times ? 1ULL : 0ULL);
    window_drained = false;

    const double h0 = static_cast<double>(sig0 & 0xFFFFULL);
    const double h1 = static_cast<double>(sig1 & 0xFFFFULL);

    auto pack_validation = [&](std::vector<double>& send_buf, std::size_t offset) {
        send_buf[offset + 0] = h0;
        send_buf[offset + 1] = h0 * h0;
        send_buf[offset + 2] = h1;
        send_buf[offset + 3] = h1 * h1;
    };
    auto verify_validation = [&](const std::vector<double>& recv_buf, std::size_t offset) {
        const double p = static_cast<double>(std::max(1, mpi_size_));
        if (recv_buf[offset + 0] != p * h0 ||
            recv_buf[offset + 1] != p * h0 * h0 ||
            recv_buf[offset + 2] != p * h1 ||
            recv_buf[offset + 3] != p * h1 * h1) {
            throw Error(std::string(context) + ": inconsistent balance inputs across ranks");
        }
    };

    // Always allocate uniform (2 * n + kValidationSlots) across both use_sim and non-use_sim,
    // and regardless of collect_times (e.g., fields.empty()), so rank divergence in local flags
    // still executes a single matching-count MPI_Allreduce and throws cleanly on hash mismatch.
    const std::size_t time_slots = 2 * n;
    const std::size_t total_slots = time_slots + static_cast<std::size_t>(kValidationSlots);
    auto& send = adaptive_.scratch.allreduce_send;
    auto& recv = adaptive_.scratch.allreduce_recv;
    auto& local_elapsed = adaptive_.scratch.local_elapsed;
    auto& local_with_halo = adaptive_.scratch.local_elapsed_with_halo;
    auto& global_times = adaptive_.scratch.global_times;
    auto& global_kernel = adaptive_.scratch.global_kernel_times;
    auto& global_exposed_halo = adaptive_.scratch.global_exposed_halo;
    send.assign(total_slots, 0.0);
    recv.assign(total_slots, 0.0);

    if (use_sim) {
        if (collect_times) {
            if (!devices_.empty() && simulated_times_.size() == n) {
                local_elapsed.assign(devices_.size(), 0.0);
                for (std::size_t i = 0; i < n; ++i) {
                    const DevicePartition& dp = partitions_[i];
                    if (dp.owning_rank == rank_ && dp.local_index >= 0 &&
                        static_cast<std::size_t>(dp.local_index) < local_elapsed.size()) {
                        local_elapsed[static_cast<std::size_t>(dp.local_index)] =
                            simulated_times_[i];
                    }
                }
                update_device_timings(local_elapsed);
            }
            global_kernel.assign(simulated_times_.begin(), simulated_times_.end());
            adaptive_.has_halo_telemetry = !simulated_halo_times_.empty();
            global_times.resize(simulated_times_.size());
            global_exposed_halo.assign(simulated_times_.size(), 0.0);
            for (std::size_t i = 0; i < simulated_times_.size(); ++i) {
                const double k_t = simulated_times_[i];
                const double h_t =
                    (i < simulated_halo_times_.size() && std::isfinite(simulated_halo_times_[i]) &&
                     simulated_halo_times_[i] > 0.0)
                        ? simulated_halo_times_[i]
                        : 0.0;
                global_exposed_halo[i] = h_t;
                global_times[i] = std::isfinite(k_t) ? (k_t + h_t) : k_t;
            }
        }
    } else if (collect_times) {
        // Collect both window[1] (kernel + halo) in [0..n-1] and window[0] (pure kernel) in [n..2n-1]
        // inside the single MPI_Allreduce(MPI_SUM) timing buffer.
        fill_balance_window_elapsed_local(local_elapsed, &local_with_halo);
        window_drained = true;
        for (std::size_t i = 0; i < n; ++i) {
            const DevicePartition& dp = partitions_[i];
            if (dp.owning_rank == rank_ && dp.local_index >= 0 &&
                static_cast<std::size_t>(dp.local_index) < local_elapsed.size()) {
                const std::size_t li = static_cast<std::size_t>(dp.local_index);
                send[i] = local_with_halo[li];
                send[n + i] = local_elapsed[li];
            }
        }
    }

    pack_validation(send, time_slots);
    {
        PhaseTimer timer(*this, Phase::mpi_balance);
        detail::check_mpi(MPI_Allreduce(send.data(),
                                        recv.data(),
                                        static_cast<int>(total_slots), MPI_DOUBLE, MPI_SUM, comm_),
                          context);
    }
    verify_validation(recv, time_slots);

    if (!use_sim && collect_times) {
        global_times.assign(recv.begin(), recv.begin() + static_cast<std::ptrdiff_t>(n));
        global_kernel.assign(recv.begin() + static_cast<std::ptrdiff_t>(n),
                             recv.begin() + static_cast<std::ptrdiff_t>(2 * n));
        global_exposed_halo.assign(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            const double w1 = global_times[i];
            const double w0 = global_kernel[i];
            if (std::isfinite(w1) && std::isfinite(w0) && w1 > w0) {
                global_exposed_halo[i] = w1 - w0;
            }
        }
        adaptive_.has_halo_telemetry = true;
    }
}

namespace {

// Time per iteration of the slowest device now (measured) and after moving
// to `new_parts` (expected, assuming every device keeps the throughput
// measured in the window: elements per second).
void estimate_iteration_times(const std::vector<double>& times, const std::vector<DevicePartition>& old_parts,
                              const std::vector<DevicePartition>& new_parts, std::size_t window_iterations,
                              double& now, double& after,
                              const std::vector<double>* override_capacities = nullptr) {
    now = 0.0;
    for (std::size_t i = 0; i < old_parts.size() && i < times.size(); ++i) {
        if (old_parts[i].element_count == 0 || !std::isfinite(times[i])) continue;
        now = std::max(now, times[i]);
    }
    std::vector<double> computed_capacity;
    const std::vector<double>* capacity_ptr = override_capacities;
    if (capacity_ptr == nullptr || capacity_ptr->size() != old_parts.size()) {
        (void)detail::compute_partition_capacities(times, old_parts, nullptr, false, computed_capacity);
        capacity_ptr = &computed_capacity;
    }
    const std::vector<double>& capacity = *capacity_ptr;

    bool all_measured = true;
    after = 0.0;
    for (std::size_t i = 0; i < new_parts.size(); ++i) {
        if (new_parts[i].element_count == 0) continue;
        if (i >= capacity.size() || !std::isfinite(capacity[i]) || capacity[i] <= 0.0) {
            all_measured = false;
            break;
        }
        after = std::max(after, static_cast<double>(new_parts[i].element_count) / capacity[i]);
    }
    if (!all_measured) after = now;

    const double n = static_cast<double>(std::max<std::size_t>(window_iterations, 1));
    now /= n;
    after /= n;
}

} // namespace

unsigned int Runtime::Impl::synchronize_hwtopolb_seed(unsigned int policy_seed) {
    unsigned int attempt_seed = policy_seed;
    if (rank_ == 0) {
        if (attempt_seed == 0) {
            std::random_device rd;
            attempt_seed = rd();
            if (attempt_seed == 0) attempt_seed = 1u;
        } else if (balance_attempts_ > 0) {
            attempt_seed = policy_seed + static_cast<unsigned int>(balance_attempts_);
            if (attempt_seed == 0) attempt_seed = 1u;
        }
    }
    PhaseTimer mpi_timer(*this, Phase::mpi_balance);
    detail::check_mpi(MPI_Bcast(&attempt_seed, 1, MPI_UNSIGNED, 0, comm_), "MPI_Bcast(hwtopolb seed)");
    return attempt_seed;
}

unsigned int Runtime::Impl::adaptive_hwtopolb_seed(unsigned int policy_seed) const {
    if (policy_seed != 0u && balance_attempts_ == 0) {
        return policy_seed;
    }
    return detail::splitmix32_seed(policy_seed, iteration_counter_);
}

void Runtime::Impl::apply_collective_power_cap(std::vector<float>& proposed,
                                               const AutoBalancePolicy& policy,
                                               BalanceRecord& record) {
    int power_cap_error = 0;
    std::string power_cap_msg;
    double throttle = 1.0;
    int has_power_metrics = 0;
    if (rank_ == 0 && !proposed.empty()) {
        try {
            if (!topo_metrics_.has_value()) {
                throw Error("Power cap requires topology power measurements");
            }
            has_power_metrics = (!topo_metrics_->current_power_watts.empty() &&
                                 !topo_metrics_->thermal_tdp_watts.empty()) ? 1 : 0;
            proposed = apply_power_cap(
                proposed, *topo_metrics_, policy.power_budget_watts, &throttle, &current_loads_);
        } catch (const std::exception& e) {
            power_cap_error = 1;
            power_cap_msg = e.what();
        } catch (...) {
            power_cap_error = 1;
            power_cap_msg = "Power cap infeasible or measurements unavailable";
        }
    }
    {
        PhaseTimer mpi_timer(*this, Phase::mpi_balance);
        detail::check_mpi(MPI_Bcast(&power_cap_error, 1, MPI_INT, 0, comm_), "MPI_Bcast(power cap status)");
    }
    if (power_cap_error != 0) {
        int msg_len = (rank_ == 0) ? static_cast<int>(power_cap_msg.size()) : 0;
        {
            PhaseTimer mpi_timer(*this, Phase::mpi_balance);
            detail::check_mpi(MPI_Bcast(&msg_len, 1, MPI_INT, 0, comm_), "MPI_Bcast(power cap error length)");
            if (rank_ != 0) power_cap_msg.resize(static_cast<std::size_t>(msg_len));
            if (msg_len > 0) {
                detail::check_mpi(MPI_Bcast(power_cap_msg.data(), msg_len, MPI_CHAR, 0, comm_),
                                  "MPI_Bcast(power cap error message)");
            }
        }
        throw Error(power_cap_msg.empty() ? "Power cap infeasible or measurements unavailable" : power_cap_msg);
    }
    {
        PhaseTimer mpi_timer(*this, Phase::mpi_balance);
        detail::check_mpi(MPI_Bcast(&has_power_metrics, 1, MPI_INT, 0, comm_), "MPI_Bcast(power cap active)");
        detail::check_mpi(MPI_Bcast(&throttle, 1, MPI_DOUBLE, 0, comm_), "MPI_Bcast(power cap throttle)");
    }
    record.power_capped = (has_power_metrics != 0);
    record.throttle_factor = throttle;
}

// Measures the window, proposes a division proportional to each device's
// throughput and fills the measured part of the record. Returns false (and
// the reason) when there is nothing to decide.
bool Runtime::Impl::propose_division(std::vector<DevicePartition>& new_parts,
                                     const AutoBalancePolicy& policy, BalanceRecord& record,
                                     const char* context,
                                     const std::vector<double>* precollected_times) {
    record.window_iterations = iteration_counter_ - balance_window_start_iteration_;
    const std::vector<double> times = precollected_times
                                          ? *precollected_times
                                          : collect_global_balance_times_from_window(context);
    record.window_seconds = times;

    const bool apply_contention = policy.use_contention_adjustment && topo_metrics_.has_value() &&
                                  !topo_metrics_->memory_contention_factor.empty();
    record.contention_adjusted = apply_contention;
    record.algorithm = (policy.algorithm == BalanceAlgorithm::hwtopolb) ? "hwtopolb" : "erad";
    record.perturbation_factor =
        (policy.algorithm == BalanceAlgorithm::hwtopolb) ? policy.perturbation_factor : 0.0f;
    record.seed = policy.seed;
    record.power_capped = false;
    record.power_budget_watts = policy.use_power_cap ? policy.power_budget_watts : 0.0;
    record.throttle_factor = 1.0;

    std::vector<float> proposed;
    if (policy.algorithm == BalanceAlgorithm::hwtopolb && policy.perturbation_factor > 0.0f) {
        const unsigned int attempt_seed = synchronize_hwtopolb_seed(policy.seed);
        record.seed = attempt_seed;
        proposed = apply_contention
            ? hwtopolb_loads(times, partitions_, policy.perturbation_factor, attempt_seed,
                             *topo_metrics_, true)
            : hwtopolb_loads(times, partitions_, policy.perturbation_factor, attempt_seed);
    } else {
        proposed = apply_contention
            ? erad_loads(times, partitions_, *topo_metrics_, true)
            : erad_loads(times, partitions_);
    }

    if (policy.use_power_cap) {
        apply_collective_power_cap(proposed, policy, record);
    }

    int proposed_count = (rank_ == 0) ? static_cast<int>(proposed.size()) : 0;
    {
        PhaseTimer mpi_timer(*this, Phase::mpi_balance);
        detail::check_mpi(MPI_Bcast(&proposed_count, 1, MPI_INT, 0, comm_),
                          "MPI_Bcast(balance proposal size)");
        if (rank_ != 0) {
            proposed.resize(static_cast<std::size_t>(proposed_count));
        }
        if (proposed_count > 0) {
            detail::check_mpi(MPI_Bcast(proposed.data(), proposed_count, MPI_FLOAT, 0, comm_),
                              "MPI_Bcast(balance proposal)");
        }
    }

    new_parts = partitions_from_loads(proposed);
    if (proposed.empty() || new_parts.size() != partitions_.size()) {
        reset_balance_window_events();
        record.reason = "no valid division proposed";
        return false;
    }

    estimate_iteration_times(times, partitions_, new_parts, record.window_iterations,
                             record.iteration_seconds_before, record.iteration_seconds_after);

    if (detail::same_partition_layout(partitions_, new_parts)) {
        current_loads_ = loads_from_partitions(partitions_);
        reset_balance_window_events();
        record.iteration_seconds_after = record.iteration_seconds_before;
        record.reason = "proposed division equals the current one";
        return false;
    }
    return true;
}

void Runtime::Impl::validate_collective_balance_inputs(const std::vector<FieldHandle>& fields,
                                                         const char* context) {
    unsigned long long field_signature = 1469598103934665603ULL;
    for (FieldHandle fh : fields) {
        field_signature ^= static_cast<unsigned long long>(fh.value);
        field_signature *= 1099511628211ULL;
    }

    const unsigned long long local_state[6] = {
        partition_.has_value() ? 1ULL : 0ULL,
        static_cast<unsigned long long>(partitions_.size()),
        static_cast<unsigned long long>(simulated_times_.size()),
        static_cast<unsigned long long>(fields.size()),
        static_cast<unsigned long long>(current_loads_.size()),
        field_signature
    };
    unsigned long long min_state[6] = {};
    unsigned long long max_state[6] = {};
    {
        PhaseTimer mpi_timer(*this, Phase::mpi_balance);
        detail::check_mpi(
            MPI_Allreduce(local_state, min_state, 6, MPI_UNSIGNED_LONG_LONG, MPI_MIN, comm_),
            "MPI_Allreduce(balance input minima)");
        detail::check_mpi(
            MPI_Allreduce(local_state, max_state, 6, MPI_UNSIGNED_LONG_LONG, MPI_MAX, comm_),
            "MPI_Allreduce(balance input maxima)");
    }
    for (int i = 0; i < 6; ++i) {
        if (min_state[i] != max_state[i]) {
            throw Error(std::string(context) + ": inconsistent balance inputs across ranks");
        }
    }
}

double Runtime::Impl::estimate_total_migration_cost_seconds(
    const std::vector<FieldHandle>& fields,
    const std::vector<DevicePartition>& old_parts,
    const std::vector<DevicePartition>& new_parts) const {
    if (!topo_metrics_.has_value()) return 0.0;

    double total_cost_s = 0.0;
    for (FieldHandle fh : fields) {
        auto fit = fields_.find(fh.value);
        if (fit == fields_.end()) continue;
        const std::size_t elem_bytes = fit->second.element_bytes();

        std::size_t src_idx = 0;
        std::size_t dst_idx = 0;
        while (src_idx < old_parts.size() && dst_idx < new_parts.size()) {
            const DevicePartition& src = old_parts[src_idx];
            const DevicePartition& dst = new_parts[dst_idx];
            const std::size_t src_end = src.global_offset + src.element_count;
            const std::size_t dst_end = dst.global_offset + dst.element_count;

            std::size_t start = 0;
            std::size_t len = 0;
            if (detail::intersect_1d(src.global_offset, src.element_count,
                                     dst.global_offset, dst.element_count, start, len)) {
                const int src_dev = (src.device_global_index >= 0)
                    ? src.device_global_index : static_cast<int>(src_idx);
                const int dst_dev = (dst.device_global_index >= 0)
                    ? dst.device_global_index : static_cast<int>(dst_idx);
                if (src_dev != dst_dev) {
                    total_cost_s += estimate_migration_cost_bytes(
                        *topo_metrics_, src_dev, dst_dev,
                        src.owning_rank, dst.owning_rank, len * elem_bytes);
                }
            }

            if (src_end <= dst_end) ++src_idx;
            if (dst_end <= src_end) ++dst_idx;
        }
    }
    return total_cost_s;
}

bool Runtime::Impl::passes_numa_cost_gate(const std::vector<FieldHandle>& fields,
                                          const std::vector<DevicePartition>& old_parts,
                                          const std::vector<DevicePartition>& new_parts,
                                          const AutoBalancePolicy& policy,
                                          BalanceRecord& record) {
    int local_skip = 0;
    double total_migration_cost_s = 0.0;
    double expected_gain_s = 0.0;

    if (topo_metrics_.has_value() && !policy.use_power_cap) {
        const double numa_ratio_limit = (policy.numa_cost_gain_ratio_threshold >= 0.0)
            ? policy.numa_cost_gain_ratio_threshold
            : numa_cost_gain_ratio_threshold_;
        total_migration_cost_s = estimate_total_migration_cost_seconds(fields, old_parts, new_parts);

        const std::vector<double>& times = record.window_seconds;
        double t_max_current = 0.0;
        for (std::size_t i = 0; i < old_parts.size() && i < times.size(); ++i) {
            t_max_current = std::max(t_max_current, times[i]);
        }
        std::vector<double> capacity;
        const double total_cap = detail::compute_partition_capacities(
            times, old_parts, &(*topo_metrics_), policy.use_contention_adjustment, capacity);

        double t_max_projected = t_max_current;
        if (total_cap > 0.0) {
            t_max_projected = 0.0;
            for (std::size_t i = 0; i < new_parts.size(); ++i) {
                if (new_parts[i].element_count == 0) continue;
                if (i >= capacity.size() || capacity[i] <= 0.0) {
                    t_max_projected = t_max_current;
                    break;
                }
                t_max_projected = std::max(
                    t_max_projected, static_cast<double>(new_parts[i].element_count) / capacity[i]);
            }
        }
        expected_gain_s = std::max(0.0, t_max_current - t_max_projected);
        local_skip = (total_migration_cost_s > numa_ratio_limit * expected_gain_s) ? 1 : 0;
    }

    int global_skip = 0;
    {
        PhaseTimer mpi_timer(*this, Phase::mpi_balance);
        detail::check_mpi(
            MPI_Allreduce(&local_skip, &global_skip, 1, MPI_INT, MPI_LOR, comm_),
            "MPI_Allreduce(NUMA decision to skip rebalance)");
    }

    if (global_skip != 0) {
        if (verbose_ && rank_ == 0) {
            std::cout << "[NUMA] migration cost exceeds gain threshold, skipping rebalance" << std::endl;
        }
        record.reason = "[NUMA] migration cost exceeds gain threshold (cost=" +
                        detail::format_seconds(total_migration_cost_s) +
                        ", gain=" + detail::format_seconds(expected_gain_s) + ")";
        reset_balance_window_events();
        return false;
    }
    return true;
}

bool Runtime::Impl::maybe_rebalance_from_timings(const std::vector<FieldHandle>& requested_fields,
                                                 const AutoBalancePolicy& policy, BalanceRecord& record) {
    if (!partition_.has_value() || partitions_.empty()) {
        record.reason = "no partition defined";
        return false;
    }
    const std::vector<FieldHandle> fields = unique_existing_proportional_fields(requested_fields);

    std::vector<DevicePartition> new_parts;
    if (!propose_division(new_parts, policy, record, "MPI_Allreduce(balance times)")) return false;
    const std::vector<DevicePartition> old_parts = partitions_;

    const double distance = detail::l2_norm_diff(current_loads_, loads_from_partitions(new_parts));
    const bool accept = distance >= static_cast<double>(policy.threshold);
    record.reason = "change " + detail::format_number(distance, 3) + (accept ? " >= " : " < ") + "threshold " +
                    detail::format_number(policy.threshold, 4);
    if (!accept) {
        reset_balance_window_events();
        return false;
    }

    if (!passes_numa_cost_gate(fields, old_parts, new_parts, policy, record)) {
        return false;
    }

    apply_partitions(fields, old_parts, new_parts, record);
    return true;
}

namespace {

constexpr double kHierarchicalHysteresisMinGain = 0.05;

void compute_rank_cuts(const std::vector<float>& inter_cum_loads,
                       const std::vector<int>& rank_device_counts,
                       std::size_t global_elements,
                       std::size_t gran,
                       std::vector<std::size_t>& rank_cuts) {
    const std::size_t n_ranks = inter_cum_loads.size();
    const std::size_t total_units = global_elements / gran;
    rank_cuts.assign(n_ranks + 1, 0);

    std::size_t last_active = n_ranks;
    for (std::size_t r = n_ranks; r > 0; --r) {
        if (rank_device_counts[r - 1] > 0) {
            last_active = r - 1;
            break;
        }
    }

    for (std::size_t r = 0; r + 1 < n_ranks; ++r) {
        if (rank_device_counts[r] == 0) {
            rank_cuts[r + 1] = rank_cuts[r];
            continue;
        }
        if (r >= last_active) {
            rank_cuts[r + 1] = global_elements;
            continue;
        }
        const double raw = static_cast<double>(inter_cum_loads[r]) * static_cast<double>(total_units);
        std::size_t cut = static_cast<std::size_t>(std::llround(raw)) * gran;
        rank_cuts[r + 1] = std::clamp(cut, rank_cuts[r], global_elements);
    }
    rank_cuts.back() = global_elements;
}

void compute_local_device_cuts(std::size_t rank_start,
                               std::size_t rank_end,
                               std::size_t gran,
                               const std::vector<double>& p_local,
                               std::vector<unsigned long long>& local_offsets,
                               std::vector<unsigned long long>& local_counts) {
    const std::size_t n_local = p_local.size();
    const std::size_t rank_elements = rank_end - rank_start;
    const std::size_t rank_units = rank_elements / gran;

    std::vector<std::size_t> dev_cuts(n_local + 1, rank_start);
    double cum_p = 0.0;
    for (std::size_t li = 0; li + 1 < n_local; ++li) {
        cum_p += p_local[li];
        const double raw = cum_p * static_cast<double>(rank_units);
        const std::size_t cut = rank_start + static_cast<std::size_t>(std::llround(raw)) * gran;
        dev_cuts[li + 1] = std::clamp(cut, dev_cuts[li], rank_end);
    }
    dev_cuts.back() = rank_end;

    local_offsets.resize(n_local);
    local_counts.resize(n_local);
    for (std::size_t li = 0; li < n_local; ++li) {
        local_offsets[li] = static_cast<unsigned long long>(dev_cuts[li]);
        local_counts[li] = static_cast<unsigned long long>(dev_cuts[li + 1] - dev_cuts[li]);
    }
}

struct RankPhase1Result {
    std::vector<std::size_t> part_indices;
    std::vector<double> p_local;
    double local_capacity{0.0};
    double local_max_time{0.0};
    std::size_t rank_elements{0};
};

void compute_inter_node_loads(int num_ranks,
                              std::size_t global_elements,
                              const std::vector<double>& rank_data,
                              const std::vector<int>& rank_device_counts,
                              BalanceAlgorithm algorithm,
                              float perturbation_factor,
                              unsigned int attempt_seed,
                              bool verbose,
                              std::vector<float>& inter_cum_loads,
                              int& abort_migration_flag,
                              double& global_max_time,
                              double& projected_time) {
    double total_capacity = 0.0;
    global_max_time = 0.0;
    double inter_baseline_time = 0.0;
    projected_time = 0.0;
    std::vector<double> capacities(static_cast<std::size_t>(num_ranks), 0.0);
    for (int r = 0; r < num_ranks; ++r) {
        const double r_elements = rank_data[static_cast<std::size_t>(r * 3 + 0)];
        const double r_max_time = rank_data[static_cast<std::size_t>(r * 3 + 1)];
        const double r_capacity = rank_data[static_cast<std::size_t>(r * 3 + 2)];
        total_capacity += r_capacity;
        global_max_time = std::max(global_max_time, r_max_time);
        const double r_intra_time = (r_capacity > 0.0) ? (r_elements / r_capacity) : r_max_time;
        inter_baseline_time = std::max(inter_baseline_time, r_intra_time);
        capacities[static_cast<std::size_t>(r)] = r_capacity;
    }

    if (total_capacity > 0.0) {
        projected_time = static_cast<double>(global_elements) / total_capacity;
    }

    abort_migration_flag = 0;
    if (inter_baseline_time > 0.0 && projected_time > 0.0 &&
        (inter_baseline_time - projected_time) < kHierarchicalHysteresisMinGain * inter_baseline_time) {
        abort_migration_flag = 1;
        if (verbose) {
            std::cout << "[HIER] Inter-node migration aborted due to hysteresis (gain < 5%). projected_time="
                      << projected_time << " global_max_time=" << global_max_time << std::endl;
        }
    }

    inter_cum_loads.assign(static_cast<std::size_t>(num_ranks), 1.0f);
    if (abort_migration_flag != 0) {
        double elements_accum = 0.0;
        for (int r = 0; r < num_ranks; ++r) {
            elements_accum += rank_data[static_cast<std::size_t>(r * 3)];
            inter_cum_loads[static_cast<std::size_t>(r)] = static_cast<float>(
                elements_accum / static_cast<double>(global_elements));
        }
        inter_cum_loads.back() = 1.0f;
    } else {
        std::vector<double> shares(static_cast<std::size_t>(num_ranks), 0.0);
        if (total_capacity <= 0.0) {
            int active_ranks = 0;
            for (int r = 0; r < num_ranks; ++r) {
                if (static_cast<std::size_t>(r) < rank_device_counts.size() &&
                    rank_device_counts[static_cast<std::size_t>(r)] > 0) {
                    ++active_ranks;
                }
            }
            if (active_ranks == 0) {
                std::fill(shares.begin(), shares.end(), 1.0 / static_cast<double>(num_ranks));
            } else {
                for (int r = 0; r < num_ranks; ++r) {
                    if (static_cast<std::size_t>(r) < rank_device_counts.size() &&
                        rank_device_counts[static_cast<std::size_t>(r)] > 0) {
                        shares[static_cast<std::size_t>(r)] = 1.0 / static_cast<double>(active_ranks);
                    }
                }
            }
        } else {
            for (int r = 0; r < num_ranks; ++r) {
                shares[static_cast<std::size_t>(r)] = capacities[static_cast<std::size_t>(r)] / total_capacity;
            }
        }

        if (algorithm == BalanceAlgorithm::hwtopolb && perturbation_factor > 0.0f) {
            std::vector<std::size_t> active_indices;
            std::vector<double> active_shares;
            for (int r = 0; r < num_ranks; ++r) {
                const bool active = static_cast<std::size_t>(r) >= rank_device_counts.size() ||
                                    rank_device_counts[static_cast<std::size_t>(r)] > 0;
                if (active) {
                    active_indices.push_back(static_cast<std::size_t>(r));
                    active_shares.push_back(shares[static_cast<std::size_t>(r)]);
                }
            }
            detail::perturb_shares(active_shares, perturbation_factor, attempt_seed);
            for (std::size_t k = 0; k < active_indices.size(); ++k) {
                shares[active_indices[k]] = active_shares[k];
            }
        }

        double cum_cap = 0.0;
        for (int r = 0; r < num_ranks; ++r) {
            cum_cap += shares[static_cast<std::size_t>(r)];
            inter_cum_loads[static_cast<std::size_t>(r)] = static_cast<float>(cum_cap);
        }
        inter_cum_loads.back() = 1.0f;
    }

    if (verbose) {
        const std::vector<float> inter_rank_loads = detail::cumulative_to_individual(inter_cum_loads);
        std::cout << "[HIER] inter-node loads: [";
        for (std::size_t r = 0; r < inter_rank_loads.size(); ++r) {
            if (r > 0) std::cout << ", ";
            std::cout << inter_rank_loads[r];
        }
        std::cout << "]" << std::endl;
    }
}

} // namespace

bool Runtime::Impl::maybe_rebalance_hierarchical(const std::vector<FieldHandle>& requested_fields,
                                                 const AutoBalancePolicy& policy,
                                                 BalanceRecord& record) {
    if (!partition_.has_value() || partitions_.empty()) {
        record.reason = "no partition defined yet";
        return false;
    }

    record.window_iterations = iteration_counter_ - balance_window_start_iteration_;
    const std::vector<FieldHandle> fields = unique_existing_proportional_fields(requested_fields);
    const std::vector<DevicePartition> old_parts = partitions_;
    const bool apply_contention = policy.use_contention_adjustment && topo_metrics_.has_value() &&
                                  !topo_metrics_->memory_contention_factor.empty();
    record.contention_adjusted = apply_contention;
    record.algorithm = (policy.algorithm == BalanceAlgorithm::hwtopolb) ? "hwtopolb" : "erad";
    record.perturbation_factor =
        (policy.algorithm == BalanceAlgorithm::hwtopolb) ? policy.perturbation_factor : 0.0f;
    record.seed = policy.seed;
    record.power_capped = false;
    record.power_budget_watts = policy.use_power_cap ? policy.power_budget_watts : 0.0;
    record.throttle_factor = 1.0;

    const bool use_hwtopolb =
        (policy.algorithm == BalanceAlgorithm::hwtopolb && policy.perturbation_factor > 0.0f);
    unsigned int attempt_seed = policy.seed;
    if (use_hwtopolb) {
        attempt_seed = synchronize_hwtopolb_seed(policy.seed);
        record.seed = attempt_seed;
    }

    const int num_ranks = std::max(1, size());
    const bool in_process_sim_ranks = (mpi_size_ == 1 && simulated_ranks_ > 1);
    const std::vector<double> window_elapsed = simulated_times_.empty()
        ? compute_balance_window_elapsed_local()
        : std::vector<double>{};

    auto evaluate_phase1 = [&](int target_rank, bool update_timings) {
        RankPhase1Result res;
        for (std::size_t i = 0; i < old_parts.size(); ++i) {
            if (old_parts[i].owning_rank == target_rank) res.part_indices.push_back(i);
        }
        const std::size_t n_local = res.part_indices.size();
        std::vector<double> local_times(n_local, 0.0);
        for (std::size_t li = 0; li < n_local; ++li) {
            const std::size_t p_idx = res.part_indices[li];
            const int g = old_parts[p_idx].device_global_index;
            if (!simulated_times_.empty()) {
                if (g >= 0 && static_cast<std::size_t>(g) < simulated_times_.size()) {
                    local_times[li] = simulated_times_[static_cast<std::size_t>(g)];
                } else if (li < simulated_times_.size()) {
                    local_times[li] = simulated_times_[li];
                }
            } else if (li < window_elapsed.size() && window_elapsed[li] > 1.0e-12) {
                local_times[li] = window_elapsed[li];
            } else if (li < device_timings_.size()) {
                if (device_timings_[li].kernel_seconds_last > 1.0e-12) {
                    local_times[li] = device_timings_[li].kernel_seconds_last;
                } else if (device_timings_[li].kernel_seconds_avg > 1.0e-12) {
                    local_times[li] = device_timings_[li].kernel_seconds_avg;
                }
            }
            if (local_times[li] <= 1.0e-12) local_times[li] = 1.0;
            local_times[li] = std::max(local_times[li], 1.0e-9);
        }
        if (update_timings && !simulated_times_.empty()) {
            update_device_timings(local_times);
        }

        // Unit-element floor on active devices prevents permanent starvation of 0-element ranks.
        res.p_local.assign(n_local, 0.0);
        for (std::size_t li = 0; li < n_local; ++li) {
            const std::size_t p_idx = res.part_indices[li];
            const double elements = std::max(1.0, static_cast<double>(old_parts[p_idx].element_count));
            double cap = elements / local_times[li];
            if (apply_contention) {
                const int dev_idx = (old_parts[p_idx].device_global_index >= 0)
                    ? old_parts[p_idx].device_global_index
                    : static_cast<int>(p_idx);
                cap = adjusted_capacity(*topo_metrics_, dev_idx, cap);
            }
            res.p_local[li] = cap;
            res.local_capacity += cap;
            res.rank_elements += old_parts[p_idx].element_count;
        }
        if (n_local > 0) {
            if (res.local_capacity > 0.0) {
                for (double& share : res.p_local) share /= res.local_capacity;
            } else {
                std::fill(res.p_local.begin(), res.p_local.end(), 1.0 / static_cast<double>(n_local));
            }
            if (use_hwtopolb && n_local > 1) {
                unsigned int local_seed =
                    attempt_seed ^ (static_cast<unsigned int>(target_rank) * 0x9e3779b9u);
                if (local_seed == 0) local_seed = 1u;
                detail::perturb_shares(res.p_local, policy.perturbation_factor, local_seed);
            }
            res.local_max_time = std::max(*std::max_element(local_times.begin(), local_times.end()), 1.0e-9);
        }
        return res;
    };

    const RankPhase1Result my_phase1 = evaluate_phase1(rank_, true);

    if (verbose_ && rank_ == 0) {
        std::cout << "[HIER] intra-node loads: [";
        for (std::size_t li = 0; li < my_phase1.p_local.size(); ++li) {
            if (li > 0) std::cout << ", ";
            std::cout << my_phase1.p_local[li];
        }
        std::cout << "]" << std::endl;
    }

    {
        PhaseTimer wait_timer(*this, Phase::device_wait);
        synchronize_all_local_devices(false);
    }

    std::vector<int> rank_device_counts = all_device_counts_;
    if (rank_device_counts.size() != static_cast<std::size_t>(num_ranks)) {
        rank_device_counts.assign(static_cast<std::size_t>(num_ranks), 0);
        for (const DevicePartition& dp : old_parts) {
            if (dp.owning_rank >= 0 && dp.owning_rank < num_ranks) {
                ++rank_device_counts[static_cast<std::size_t>(dp.owning_rank)];
            }
        }
    }

    const std::size_t gran = std::max<std::size_t>(1, partition_->granularity);
    std::vector<DevicePartition> new_parts = old_parts;
    int abort_migration_flag = 0;
    double global_max_time = 0.0;
    double projected_time = 0.0;

    if (in_process_sim_ranks) {
        std::vector<RankPhase1Result> all_phase1(static_cast<std::size_t>(num_ranks));
        std::vector<double> rank_data(static_cast<std::size_t>(num_ranks) * 3, 0.0);
        for (int r = 0; r < num_ranks; ++r) {
            all_phase1[static_cast<std::size_t>(r)] = (r == rank_) ? my_phase1 : evaluate_phase1(r, false);
            rank_data[static_cast<std::size_t>(r * 3 + 0)] = static_cast<double>(all_phase1[r].rank_elements);
            rank_data[static_cast<std::size_t>(r * 3 + 1)] = all_phase1[r].local_max_time;
            rank_data[static_cast<std::size_t>(r * 3 + 2)] = all_phase1[r].local_capacity;
        }
        std::vector<float> inter_cum_loads;
        compute_inter_node_loads(num_ranks, partition_->global_elements, rank_data, rank_device_counts,
                                 policy.algorithm, policy.perturbation_factor, attempt_seed, verbose_,
                                 inter_cum_loads, abort_migration_flag, global_max_time, projected_time);
        std::vector<std::size_t> rank_cuts;
        compute_rank_cuts(inter_cum_loads, rank_device_counts, partition_->global_elements, gran, rank_cuts);

        for (int r = 0; r < num_ranks; ++r) {
            const RankPhase1Result& rp = all_phase1[static_cast<std::size_t>(r)];
            std::size_t r_start = 0;
            std::size_t r_end = 0;
            if (abort_migration_flag != 0 && !rp.part_indices.empty()) {
                r_start = old_parts[rp.part_indices.front()].global_offset;
                r_end = old_parts[rp.part_indices.back()].global_offset +
                        old_parts[rp.part_indices.back()].element_count;
            } else {
                r_start = rank_cuts[static_cast<std::size_t>(r)];
                r_end = rank_cuts[static_cast<std::size_t>(r) + 1];
            }
            std::vector<unsigned long long> offs;
            std::vector<unsigned long long> cnts;
            compute_local_device_cuts(r_start, r_end, gran, rp.p_local, offs, cnts);
            for (std::size_t li = 0; li < rp.part_indices.size(); ++li) {
                const std::size_t p_idx = rp.part_indices[li];
                new_parts[p_idx].global_offset = static_cast<std::size_t>(offs[li]);
                new_parts[p_idx].element_count = static_cast<std::size_t>(cnts[li]);
            }
        }
    } else {
        double local_data[3] = {
            static_cast<double>(my_phase1.rank_elements), my_phase1.local_max_time, my_phase1.local_capacity
        };
        std::vector<double> rank_data(static_cast<std::size_t>(mpi_size_) * 3, 0.0);
        {
            PhaseTimer mpi_timer(*this, Phase::mpi_balance);
            detail::check_mpi(
                MPI_Gather(local_data, 3, MPI_DOUBLE, rank_data.data(), 3, MPI_DOUBLE, 0, comm_),
                "MPI_Gather(hierarchical rank capacities)");
        }

        std::vector<float> inter_cum_loads(static_cast<std::size_t>(mpi_size_), 0.0f);
        if (rank_ == 0) {
            compute_inter_node_loads(mpi_size_, partition_->global_elements, rank_data, rank_device_counts,
                                     policy.algorithm, policy.perturbation_factor, attempt_seed, verbose_,
                                     inter_cum_loads, abort_migration_flag, global_max_time, projected_time);
        }

        {
            PhaseTimer mpi_timer(*this, Phase::mpi_balance);
            detail::check_mpi(
                MPI_Bcast(inter_cum_loads.data(), mpi_size_, MPI_FLOAT, 0, comm_),
                "MPI_Bcast(hierarchical inter_cum_loads)");
            detail::check_mpi(
                MPI_Bcast(&abort_migration_flag, 1, MPI_INT, 0, comm_),
                "MPI_Bcast(hierarchical abort_migration_flag)");
        }

        std::vector<std::size_t> rank_cuts;
        compute_rank_cuts(inter_cum_loads, rank_device_counts, partition_->global_elements, gran, rank_cuts);

        const std::size_t n_local = my_phase1.part_indices.size();
        std::size_t rank_start = 0;
        std::size_t rank_end = 0;
        if (abort_migration_flag != 0 && n_local > 0) {
            rank_start = old_parts[my_phase1.part_indices.front()].global_offset;
            rank_end = old_parts[my_phase1.part_indices.back()].global_offset +
                       old_parts[my_phase1.part_indices.back()].element_count;
        } else {
            rank_start = rank_cuts[static_cast<std::size_t>(rank_)];
            rank_end = rank_cuts[static_cast<std::size_t>(rank_) + 1];
        }

        std::vector<unsigned long long> local_offsets;
        std::vector<unsigned long long> local_counts;
        compute_local_device_cuts(rank_start, rank_end, gran, my_phase1.p_local, local_offsets, local_counts);

        const std::size_t total_devices = old_parts.size();
        if (abort_migration_flag == 0) {
            std::vector<int> displs(static_cast<std::size_t>(mpi_size_), 0);
            for (int r = 1; r < mpi_size_; ++r) {
                displs[static_cast<std::size_t>(r)] =
                    displs[static_cast<std::size_t>(r - 1)] + rank_device_counts[static_cast<std::size_t>(r - 1)];
            }
            std::vector<unsigned long long> all_offsets(total_devices, 0ULL);
            std::vector<unsigned long long> all_counts(total_devices, 0ULL);
            {
                PhaseTimer mpi_timer(*this, Phase::mpi_balance);
                detail::check_mpi(
                    MPI_Allgatherv(local_offsets.data(), static_cast<int>(n_local), MPI_UNSIGNED_LONG_LONG,
                                   all_offsets.data(), rank_device_counts.data(), displs.data(),
                                   MPI_UNSIGNED_LONG_LONG, comm_),
                    "MPI_Allgatherv(hierarchical all_offsets)");
                detail::check_mpi(
                    MPI_Allgatherv(local_counts.data(), static_cast<int>(n_local), MPI_UNSIGNED_LONG_LONG,
                                   all_counts.data(), rank_device_counts.data(), displs.data(),
                                   MPI_UNSIGNED_LONG_LONG, comm_),
                    "MPI_Allgatherv(hierarchical all_counts)");
            }
            for (std::size_t g = 0; g < total_devices; ++g) {
                new_parts[g].global_offset = static_cast<std::size_t>(all_offsets[g]);
                new_parts[g].element_count = static_cast<std::size_t>(all_counts[g]);
            }

            // C1 collective partition conservation check.
            std::size_t covered = 0;
            for (const DevicePartition& dp : new_parts) covered += dp.element_count;
            unsigned long long covered_ull = static_cast<unsigned long long>(covered);
            unsigned long long min_covered = 0;
            unsigned long long max_covered = 0;
            {
                PhaseTimer mpi_timer(*this, Phase::mpi_balance);
                detail::check_mpi(
                    MPI_Allreduce(&covered_ull, &min_covered, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, comm_),
                    "MPI_Allreduce(C1 partition conservation min)");
                detail::check_mpi(
                    MPI_Allreduce(&covered_ull, &max_covered, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, comm_),
                    "MPI_Allreduce(C1 partition conservation max)");
            }
            if (min_covered != static_cast<unsigned long long>(partition_->global_elements) ||
                max_covered != static_cast<unsigned long long>(partition_->global_elements)) {
                reset_balance_window_events();
                record.reason = "hierarchical partition conservation check failed";
                return false;
            }
        } else {
            const int max_devs_per_rank = rank_device_counts.empty()
                ? 0
                : *std::max_element(rank_device_counts.begin(), rank_device_counts.end());
            if (max_devs_per_rank > 1) {
                // Multiple devices on at least one rank: publish intra-node cuts cleanly via one Allreduce.
                std::vector<unsigned long long> local_metadata(total_devices * 2, 0ULL);
                std::vector<unsigned long long> global_metadata(total_devices * 2, 0ULL);
                for (std::size_t li = 0; li < n_local; ++li) {
                    const std::size_t p_idx = my_phase1.part_indices[li];
                    local_metadata[p_idx * 2] = local_offsets[li];
                    local_metadata[p_idx * 2 + 1] = local_counts[li];
                }
                {
                    PhaseTimer mpi_timer(*this, Phase::mpi_balance);
                    detail::check_mpi(
                        MPI_Allreduce(local_metadata.data(), global_metadata.data(),
                                      static_cast<int>(global_metadata.size()), MPI_UNSIGNED_LONG_LONG,
                                      MPI_SUM, comm_),
                        "MPI_Allreduce(hierarchical local partition metadata)");
                }
                for (std::size_t g = 0; g < total_devices; ++g) {
                    new_parts[g].global_offset = static_cast<std::size_t>(global_metadata[g * 2]);
                    new_parts[g].element_count = static_cast<std::size_t>(global_metadata[g * 2 + 1]);
                }
            }
        }
    }

    if (policy.use_power_cap) {
        std::vector<float> proposed = loads_from_partitions(new_parts);
        apply_collective_power_cap(proposed, policy, record);
        int proposed_count = (rank_ == 0) ? static_cast<int>(proposed.size()) : 0;
        {
            PhaseTimer mpi_timer(*this, Phase::mpi_balance);
            detail::check_mpi(MPI_Bcast(&proposed_count, 1, MPI_INT, 0, comm_),
                              "MPI_Bcast(hierarchical power cap size)");
            if (rank_ != 0) {
                proposed.resize(static_cast<std::size_t>(proposed_count));
            }
            if (proposed_count > 0) {
                detail::check_mpi(MPI_Bcast(proposed.data(), proposed_count, MPI_FLOAT, 0, comm_),
                                  "MPI_Bcast(hierarchical power cap loads)");
            }
        }
        std::vector<DevicePartition> capped_parts = partitions_from_loads(proposed, /*allow_empty=*/true);
        if (!capped_parts.empty() && capped_parts.size() == new_parts.size()) {
            new_parts = std::move(capped_parts);
        }
    }

    if (!in_process_sim_ranks && mpi_size_ > 1) {
        double timing_pair[2] = {global_max_time, projected_time};
        PhaseTimer mpi_timer(*this, Phase::mpi_balance);
        detail::check_mpi(MPI_Bcast(timing_pair, 2, MPI_DOUBLE, 0, comm_),
                          "MPI_Bcast(hierarchical timing estimates)");
        global_max_time = timing_pair[0];
        projected_time = timing_pair[1];
    }
    {
        const double window_n = static_cast<double>(std::max<std::size_t>(record.window_iterations, 1));
        record.iteration_seconds_before = global_max_time / window_n;
        record.iteration_seconds_after = (abort_migration_flag != 0 && !record.power_capped)
            ? record.iteration_seconds_before
            : (projected_time / window_n);
    }

    int local_invalid_partition = 0;
    std::size_t covered_elements = 0;
    for (const DevicePartition& part : new_parts) {
        if (part.global_offset != covered_elements ||
            part.element_count > partition_->global_elements - covered_elements) {
            local_invalid_partition = 1;
            break;
        }
        covered_elements += part.element_count;
    }
    if (covered_elements != partition_->global_elements) local_invalid_partition = 1;
    if ((abort_migration_flag == 0 || policy.use_power_cap) && !in_process_sim_ranks) {
        int any_invalid_partition = 0;
        {
            PhaseTimer mpi_timer(*this, Phase::mpi_balance);
            detail::check_mpi(
                MPI_Allreduce(&local_invalid_partition, &any_invalid_partition, 1, MPI_INT, MPI_MAX, comm_),
                "MPI_Allreduce(hierarchical partition coverage)");
        }
        if (any_invalid_partition != 0) {
            throw Error("Hierarchical partition has a gap, overlap, or missing elements");
        }
    } else if (local_invalid_partition != 0) {
        throw Error("Hierarchical partition has a gap, overlap, or missing elements");
    }

    const bool unchanged = detail::same_partition_layout(old_parts, new_parts);
    if (unchanged) {
        current_loads_ = loads_from_partitions(partitions_);
        {
            PhaseTimer wait_timer(*this, Phase::device_wait);
            synchronize_all_local_devices(true);
        }
        reset_balance_window_events();
        record.reason = (abort_migration_flag != 0 && !record.power_capped)
            ? "inter-node migration aborted due to hysteresis (gain < 5%)"
            : "the division is already balanced";
    } else {
        apply_partitions(fields, old_parts, new_parts, record,
                         /*synchronize_ranks=*/(!in_process_sim_ranks &&
                                                (abort_migration_flag == 0 || policy.use_power_cap)));
        record.reason = (abort_migration_flag != 0 && !record.power_capped)
            ? "intra-node rebalance applied (inter-node migration aborted due to hysteresis)"
            : "hierarchical two-phase rebalance applied";
    }

    if (verbose_ && rank_ == 0) {
        std::cout << "[HIER] final partition: [";
        for (std::size_t i = 0; i < partitions_.size(); ++i) {
            if (i > 0) std::cout << ", ";
            std::cout << "dev " << partitions_[i].device_global_index
                      << ": offset=" << partitions_[i].global_offset
                      << " count=" << partitions_[i].element_count;
        }
        std::cout << "]" << std::endl;
    }

    return !unchanged;
}

bool Runtime::Impl::maybe_rebalance_profiled(const std::vector<FieldHandle>& requested_fields,
                                             const AutoBalancePolicy& policy, BalanceRecord& record) {
    if (!partition_.has_value() || partitions_.empty()) {
        record.reason = "no partition defined";
        return false;
    }
    if (policy.total_iterations <= 0) {
        reset_balance_window_events();
        record.reason = "total_iterations not set";
        return false;
    }
    const std::vector<FieldHandle> fields = unique_existing_proportional_fields(requested_fields);

    if (!profiling_loaded_ || profiling_file_loaded_ != policy.profiling_file) {
        load_profiling_data(policy.profiling_file);
    }

    // 1. Measure and propose.
    std::vector<DevicePartition> new_parts;
    if (!propose_division(new_parts, policy, record, "MPI_Allreduce(profiled balance times)")) return false;
    const std::vector<DevicePartition> old_parts = partitions_;

    // 2. Cost model: migration cost vs. time saved until the end of the run.
    const MigrationVolume critical_volume = critical_migration_volume(fields, old_parts, new_parts);
    const double migration_cost = get_migration_overhead(critical_volume, fields.size());

    const std::size_t total_iterations = static_cast<std::size_t>(policy.total_iterations);
    const std::size_t remaining_iterations =
        (iteration_counter_ < total_iterations) ? (total_iterations - iteration_counter_) : 0;

    const double gain_per_iteration =
        std::max(0.0, record.iteration_seconds_before - record.iteration_seconds_after);
    const double estimated_gain = gain_per_iteration * static_cast<double>(remaining_iterations);

    // 3. Decision (must be identical on every rank).
    const int local_decision = (remaining_iterations != 0 && migration_cost < estimated_gain) ? 1 : 0;
    int min_decision = 0;
    int max_decision = 0;
    {
        PhaseTimer mpi_timer(*this, Phase::mpi_balance);
        detail::check_mpi(MPI_Allreduce(&local_decision, &min_decision, 1, MPI_INT, MPI_MIN, comm_),
                          "MPI_Allreduce(profiled rebalance decision min)");
        detail::check_mpi(MPI_Allreduce(&local_decision, &max_decision, 1, MPI_INT, MPI_MAX, comm_),
                          "MPI_Allreduce(profiled rebalance decision max)");
    }
    if (min_decision != max_decision) {
        throw Error("maybe_rebalance_profiled(): inconsistent rebalance decision across ranks");
    }

    if (remaining_iterations == 0) {
        record.reason = "no iterations left";
    } else {
        record.reason = "gain " + detail::format_seconds(estimated_gain) + (local_decision ? " > " : " <= ") +
                        "cost " + detail::format_seconds(migration_cost) + " (" +
                        detail::format_count(remaining_iterations) + " iterations left)";
    }

    if (local_decision == 0) {
        reset_balance_window_events();
        return false;
    }

    apply_partitions(fields, old_parts, new_parts, record);
    return true;
}

namespace {

constexpr std::size_t kAdaptiveMaxHorizon = (1ull << 24);         // cap when total_iterations <= 0
constexpr double kAdaptiveKernelSplitOverheadSeconds = 1.0e-4;    // baseline interior+border split overhead for halo steps
constexpr double kAdaptiveHaloFreeLaunchOverheadSeconds = 5.0e-6; // baseline per-device enqueue overhead for halo-free steps
constexpr double kMigrationEwmaAlpha = 0.5;                       // EWMA smoothing factor for online calibration

void sync_pruned_mask(const std::vector<DevicePartition>& parts,
                      std::uint64_t& mask,
                      std::vector<std::uint8_t>& fallback) {
    mask = 0;
    if (parts.size() > 64) {
        fallback.assign(parts.size(), 0);
        for (std::size_t i = 0; i < parts.size(); ++i) {
            if (parts[i].element_count == 0) fallback[i] = 1;
        }
        return;
    }
    fallback.clear();
    for (std::size_t i = 0; i < parts.size(); ++i) {
        if (parts[i].element_count == 0) {
            mask |= (std::uint64_t{1} << i);
        }
    }
}

bool is_pruned_in_mask(std::size_t i,
                       std::size_t n,
                       std::uint64_t mask,
                       const std::vector<std::uint8_t>& fallback) {
    if (n > 64) {
        return i < fallback.size() && fallback[i] != 0;
    }
    return i < 64 && ((mask & (std::uint64_t{1} << i)) != 0);
}

void fill_cumulative_from_shares_adaptive(const std::vector<double>& shares,
                                          std::vector<float>& loads) {
    loads.assign(shares.size(), 0.0f);
    if (shares.empty()) return;

    double cumulative = 0.0;
    float prev = 0.0f;
    for (std::size_t i = 0; i < shares.size(); ++i) {
        const double s = (std::isfinite(shares[i]) && shares[i] > 0.0) ? shares[i] : 0.0;
        cumulative += s;
        const float val = std::clamp(static_cast<float>(cumulative), prev, 1.0f);
        loads[i] = val;
        prev = val;
    }
    loads.back() = 1.0f;
}

void fill_shares_from_partitions(const std::vector<DevicePartition>& parts,
                                 std::vector<double>& shares) {
    shares.assign(parts.size(), 0.0);
    std::size_t total = 0;
    for (const DevicePartition& dp : parts) total += dp.element_count;
    if (total == 0) return;
    const double inv_total = 1.0 / static_cast<double>(total);
    for (std::size_t i = 0; i < parts.size(); ++i) {
        shares[i] = static_cast<double>(parts[i].element_count) * inv_total;
    }
}

void fill_per_iter_times_for_sensitivity(const std::vector<double>& times,
                                         const std::vector<DevicePartition>& parts,
                                         std::size_t window_iterations,
                                         std::vector<double>& per_iter_times) {
    const std::size_t n = parts.size();
    per_iter_times.assign(n, 0.0);
    const double win_n = static_cast<double>(std::max<std::size_t>(window_iterations, 1));
    for (std::size_t i = 0; i < n && i < times.size(); ++i) {
        if (parts[i].element_count == 0 || !std::isfinite(times[i]) || times[i] <= 0.0) continue;
        per_iter_times[i] = times[i] / win_n;
    }
}

// Records the direction in which each boundary moved during a rolled-back migration
// in compact uint64_t directional bitmasks (with fallback vector when n > 64)
// so the same offending shift cannot immediately repeat.
void record_boundary_cooldown(const std::vector<DevicePartition>& from_parts,
                              const std::vector<DevicePartition>& to_parts,
                              std::size_t cooldown_until_iteration,
                              std::uint64_t& neg_mask,
                              std::uint64_t& pos_mask,
                              std::vector<std::int8_t>& dir_fallback,
                              std::vector<std::size_t>& cooldown_until) {
    const std::size_t n = from_parts.size();
    if (n < 2 || to_parts.size() != n) return;
    const std::size_t num_bounds = n - 1;
    if (cooldown_until.size() != num_bounds) {
        cooldown_until.assign(num_bounds, 0);
    }
    const bool use_fallback = (num_bounds > 64);
    if (use_fallback && dir_fallback.size() != num_bounds) {
        dir_fallback.assign(num_bounds, 0);
    }
    std::size_t from_cut = 0;
    std::size_t to_cut = 0;
    for (std::size_t b = 0; b < num_bounds; ++b) {
        from_cut += from_parts[b].element_count;
        to_cut += to_parts[b].element_count;
        if (to_cut < from_cut) {
            if (b < 64) {
                neg_mask |= (std::uint64_t{1} << b);
                pos_mask &= ~(std::uint64_t{1} << b);
            } else {
                dir_fallback[b] = -1;
            }
            cooldown_until[b] = cooldown_until_iteration;
        } else if (to_cut > from_cut) {
            if (b < 64) {
                pos_mask |= (std::uint64_t{1} << b);
                neg_mask &= ~(std::uint64_t{1} << b);
            } else {
                dir_fallback[b] = 1;
            }
            cooldown_until[b] = cooldown_until_iteration;
        }
    }
}

// Returns the maximum active halo width across HaloSpecs with at least one field.
std::size_t max_halo_width_from_specs(const std::vector<HaloSpec>& halos) {
    std::size_t width = 0;
    for (const HaloSpec& hs : halos) {
        if (!hs.fields.empty() && hs.width_elements > width) {
            width = hs.width_elements;
        }
    }
    return width;
}

// Clamps boundaries whose active directional cooldown opposes the proposed move.
// Uses compact uint64_t bitmasks for up to 64 boundaries with vector fallback beyond.
// If clamping breaks strict ordering of cuts or introduces a new sub-halo
// micro-partition, reverts the proposal to old_parts.
bool apply_boundary_cooldown(const std::vector<DevicePartition>& old_parts,
                             std::vector<DevicePartition>& new_parts,
                             std::uint64_t& neg_mask,
                             std::uint64_t& pos_mask,
                             std::vector<std::int8_t>& dir_fallback,
                             const std::vector<std::size_t>& cooldown_until,
                             std::size_t current_iteration,
                             std::size_t max_halo_width,
                             std::vector<std::size_t>& old_cuts,
                             std::vector<std::size_t>& cuts,
                             std::string& annotation) {
    const std::size_t n = old_parts.size();
    if (n < 2 || new_parts.size() != n) return false;
    const std::size_t num_bounds = n - 1;
    if (cooldown_until.size() != num_bounds) return false;
    if (num_bounds <= 64 && (neg_mask | pos_mask) == 0) return false;

    old_cuts.assign(num_bounds, 0);
    cuts.assign(num_bounds, 0);
    std::size_t total = 0;
    std::size_t old_acc = 0;
    std::size_t new_acc = 0;
    for (std::size_t i = 0; i < n; ++i) {
        total += old_parts[i].element_count;
        if (i + 1 < n) {
            old_acc += old_parts[i].element_count;
            new_acc += new_parts[i].element_count;
            old_cuts[i] = old_acc;
            cuts[i] = new_acc;
        }
    }

    bool blocked = false;
    int first_boundary = -1;
    std::size_t first_until = 0;
    for (std::size_t b = 0; b < num_bounds; ++b) {
        int dir = 0;
        if (b < 64) {
            const std::uint64_t bit = (std::uint64_t{1} << b);
            if ((neg_mask & bit) != 0) dir = -1;
            else if ((pos_mask & bit) != 0) dir = 1;
        } else if (b < dir_fallback.size()) {
            dir = static_cast<int>(dir_fallback[b]);
        }
        if (dir == 0) continue;

        if (current_iteration > cooldown_until[b]) {
            if (b < 64) {
                const std::uint64_t bit = (std::uint64_t{1} << b);
                neg_mask &= ~bit;
                pos_mask &= ~bit;
            } else if (b < dir_fallback.size()) {
                dir_fallback[b] = 0;
            }
            continue;
        }

        if (dir < 0 && cuts[b] < old_cuts[b]) {
            cuts[b] = old_cuts[b];
            blocked = true;
        } else if (dir > 0 && cuts[b] > old_cuts[b]) {
            cuts[b] = old_cuts[b];
            blocked = true;
        }
        if (blocked && first_boundary < 0) {
            first_boundary = static_cast<int>(b);
            first_until = cooldown_until[b];
        }
    }

    if (!blocked) return false;

    bool valid = true;
    std::size_t prev_cut = 0;
    for (std::size_t b = 0; b < num_bounds; ++b) {
        if (cuts[b] < prev_cut || cuts[b] > total) {
            valid = false;
            break;
        }
        prev_cut = cuts[b];
    }
    if (valid && prev_cut > total) valid = false;
    if (valid && max_halo_width > 0) {
        std::size_t offset = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t end = (i + 1 < n) ? cuts[i] : total;
            const std::size_t cnt = end - offset;
            if (cnt > 0 && cnt < max_halo_width &&
                (old_parts[i].element_count == 0 || old_parts[i].element_count >= max_halo_width)) {
                valid = false;
                break;
            }
            offset = end;
        }
    }

    if (!valid) {
        new_parts = old_parts;
    } else {
        std::size_t offset = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t end = (i + 1 < n) ? cuts[i] : total;
            new_parts[i].global_offset = offset;
            new_parts[i].element_count = end - offset;
            offset = end;
        }
    }

    annotation = "boundary cooldown active on cut " + std::to_string(first_boundary) +
                 " (until it " + detail::format_count(first_until) + ")";
    return true;
}

struct ShareSensitivityResult {
    bool secant_damped{false};
    bool elasticity_clamped{false};
    bool pinned_wavefront{false};
    std::string note{"beta=1.00"};
};

// Unified continuous share-space local sensitivity applied before partitions_from_loads():
// - Full gain 1.0 on initial probe, exogenous drift (delta_s == 0 or sub-quantum), or linear response.
// - 1D Secant Damping on genuine sign-reversing overshoot / cache-cliff bounce
//   (delta_s * delta_s_hat < 0 && delta_s * (s_hat_now - s_cur) < 0).
// - Reference-stiffness normalized Marginal Elasticity clamping on repeated shrink under
//   capacity collapse (normalizing device duration against non-self per-element stiffness).
ShareSensitivityResult apply_share_space_sensitivity(
    const std::vector<double>& s_cur,
    const std::vector<double>& s_hat_now,
    const std::vector<double>& t_now,
    const std::vector<double>& s_prev,
    const std::vector<double>& s_hat_prev,
    const std::vector<double>& t_prev,
    double quantum_share,
    double jitter_tol,
    bool allow_elasticity_clamp,
    std::vector<double>& s_adj,
    std::vector<std::uint8_t>& clamped) {
    ShareSensitivityResult result;
    const std::size_t n = s_hat_now.size();
    s_adj.assign(s_hat_now.begin(), s_hat_now.end());
    if (n == 0 || s_cur.size() != n || t_now.size() != n ||
        s_prev.size() != n || s_hat_prev.size() != n || t_prev.size() != n) {
        return result;
    }

    const double min_ds = std::max(0.0, 2.0 * quantum_share);
    clamped.assign(n, 0);
    double withheld = 0.0;
    bool all_frozen = true;
    int first_elast_dev = -1;
    double first_e_tilde = 0.0;
    double first_lambda = 1.0;

    int first_secant_dev = -1;
    double min_secant_beta = 1.0;

    for (std::size_t i = 0; i < n; ++i) {
        if (s_cur[i] <= 0.0 || s_prev[i] <= 0.0 || t_prev[i] <= 0.0 || t_now[i] <= 0.0) continue;
        const double ds = s_cur[i] - s_prev[i];
        if (!std::isfinite(ds) || std::abs(ds) <= min_ds) continue;

        const double dsh = s_hat_now[i] - s_hat_prev[i];
        const double proposed_move = s_hat_now[i] - s_cur[i];
        if (!std::isfinite(dsh) || !std::isfinite(proposed_move)) continue;

        if (ds * dsh < 0.0 && ds * proposed_move < 0.0) {
            // Genuine sign-reversing overshoot (e.g., cache cliff bounce across s_cur)
            // -> 1D Secant Damping.
            const double abs_ds = std::abs(ds);
            const double abs_dsh = std::abs(dsh);
            const double beta_i = abs_ds / (abs_ds + abs_dsh);
            s_adj[i] = s_cur[i] + beta_i * proposed_move;
            result.secant_damped = true;
            if (first_secant_dev < 0 || beta_i < min_secant_beta) {
                first_secant_dev = static_cast<int>(i);
                min_secant_beta = beta_i;
            }
        } else if (allow_elasticity_clamp && ds < 0.0 && proposed_move < 0.0) {
            // Repeated shrink under capacity collapse -> Marginal Elasticity normalized by
            // capacity-weighted non-self reference stiffness so linear heterogeneous GPU+CPU
            // splits and uniform global stiffening both yield E_tilde ~= 1.0 without slow
            // devices dominating alpha.
            double sum_cap_prev = 0.0;
            double sum_cap_now = 0.0;
            for (std::size_t j = 0; j < n; ++j) {
                if (j == i) continue;
                if (s_cur[j] > 0.0 && s_prev[j] > 0.0 && t_now[j] > 0.0 && t_prev[j] > 0.0 &&
                    std::isfinite(t_now[j]) && std::isfinite(t_prev[j])) {
                    sum_cap_prev += s_prev[j] / t_prev[j];
                    sum_cap_now += s_cur[j] / t_now[j];
                }
            }
            const double raw_alpha =
                (sum_cap_prev > 0.0 && sum_cap_now > 0.0 &&
                 std::isfinite(sum_cap_prev / sum_cap_now))
                    ? (sum_cap_prev / sum_cap_now)
                    : 1.0;
            // Only normalize global stiffening (alpha >= 1.0, mirroring rollback gamma >= 1.0)
            // so peer GPU clock boost / speedup (raw_alpha < 1.0) never inflates t_tilde_now
            // and freezes a linearly scaling CPU.
            const double alpha = (std::isfinite(raw_alpha) && raw_alpha >= 1.0) ? raw_alpha : 1.0;
            const double t_tilde_now = (alpha > 0.0) ? (t_now[i] / alpha) : t_now[i];
            const double rel_ds = ds / s_prev[i]; // strictly < 0
            const double rel_dt = (t_tilde_now - t_prev[i]) / t_prev[i];
            const double e_tilde = rel_dt / rel_ds;
            if (std::isfinite(e_tilde)) {
                const double lambda = std::clamp(e_tilde, 0.0, 1.0);
                if (lambda < 1.0) {
                    const double adj = s_cur[i] - lambda * (s_cur[i] - s_hat_now[i]);
                    if (adj > s_hat_now[i]) {
                        clamped[i] = 1;
                        withheld += (adj - s_hat_now[i]);
                        s_adj[i] = adj;
                        if (lambda > 0.0) all_frozen = false;
                        // Parameter-free pinned-wavefront criterion: duration is invariant
                        // to share shrinkage within self-measured online timing jitter,
                        // distinguishing a pinned constant-time wavefront from a device that
                        // genuinely slowed down (E_tilde < 0 beyond online timing jitter).
                        const double inv_tol =
                            (std::isfinite(jitter_tol) && jitter_tol > 0.0) ? jitter_tol : 0.0;
                        if (lambda == 0.0 && t_tilde_now <= t_prev[i] + inv_tol) {
                            result.pinned_wavefront = true;
                        }
                        result.elasticity_clamped = true;
                        if (first_elast_dev < 0) {
                            first_elast_dev = static_cast<int>(i);
                            first_e_tilde = (e_tilde == 0.0) ? 0.0 : e_tilde;
                            first_lambda = (lambda == 0.0) ? 0.0 : lambda;
                        }
                    }
                }
            }
        }
    }

    // Redistribute withheld share proportionally across non-clamped growing partitions.
    if (withheld > 0.0) {
        double total_grow_room = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            if (!clamped[j] && s_adj[j] > s_cur[j]) {
                total_grow_room += (s_adj[j] - s_cur[j]);
            }
        }
        if (total_grow_room > 0.0) {
            for (std::size_t j = 0; j < n; ++j) {
                if (!clamped[j] && s_adj[j] > s_cur[j]) {
                    const double room = s_adj[j] - s_cur[j];
                    const double take = std::min(room, withheld * (room / total_grow_room));
                    s_adj[j] -= take;
                }
            }
        }
    }

    // Renormalize active shares to 1.0 before discretization, keeping clamped shares
    // protected whenever non-clamped shares can absorb the residual.
    double clamped_sum = 0.0;
    double free_sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(s_adj[i]) || s_adj[i] < 0.0) {
            s_adj[i] = 0.0;
        }
        if (clamped[i]) {
            clamped_sum += s_adj[i];
        } else {
            free_sum += s_adj[i];
        }
    }
    const double sum = clamped_sum + free_sum;
    if (clamped_sum > 0.0 && clamped_sum < 1.0 && free_sum > 0.0) {
        const double scale = (1.0 - clamped_sum) / free_sum;
        for (std::size_t i = 0; i < n; ++i) {
            if (!clamped[i]) s_adj[i] *= scale;
        }
    } else if (sum > 0.0) {
        for (double& s : s_adj) s /= sum;
    }

    std::ostringstream oss;
    oss.setf(std::ios::fixed);
    oss.precision(2);
    if (result.elasticity_clamped) {
        oss << "elasticity " << (all_frozen ? "froze" : "damped")
            << " dev " << first_elast_dev
            << " (E~=" << first_e_tilde << ", lambda=" << first_lambda << ")";
    } else if (result.secant_damped) {
        oss << "secant beta=" << min_secant_beta << " (dev " << first_secant_dev << ")";
    } else {
        oss << "beta=1.00";
    }
    result.note = oss.str();
    return result;
}


std::string format_horizon_suffix(std::size_t h_eff,
                                  std::size_t h_coh,
                                  std::size_t remaining_iterations,
                                  bool unbounded_total) {
    return " (H_eff=" + detail::format_count(h_eff) +
           ", H_coh=" + detail::format_count(h_coh) +
           (unbounded_total ? ", R=unbounded)"
                            : ", R=" + detail::format_count(remaining_iterations) + ")");
}

void update_ewma(double& value, bool& calibrated, double sample) {
    if (!calibrated) {
        value = sample;
        calibrated = true;
    } else {
        value = (1.0 - kMigrationEwmaAlpha) * value + kMigrationEwmaAlpha * sample;
    }
}

void commit_sensitivity_history(bool hold_sensitivity_history,
                                bool allow_update,
                                const std::vector<double>& s_cur,
                                const std::vector<double>& s_hat,
                                const std::vector<double>& per_iter_times,
                                std::vector<double>& prev_applied_shares,
                                std::vector<double>& prev_capacity_shares,
                                std::vector<double>& prev_per_iter_times,
                                std::size_t& hold_streak) {
    if (!hold_sensitivity_history && allow_update) {
        prev_applied_shares.assign(s_cur.begin(), s_cur.end());
        prev_capacity_shares.assign(s_hat.begin(), s_hat.end());
        prev_per_iter_times.assign(per_iter_times.begin(), per_iter_times.end());
        hold_streak = 0;
    } else if (hold_sensitivity_history) {
        ++hold_streak;
    }
}

} // namespace

std::size_t Runtime::Impl::update_adaptive_coherence_horizon(
    const std::vector<double>& unperturbed_s_hat,
    std::size_t current_window,
    std::size_t remaining_iterations,
    bool unbounded_total) {
    const std::size_t window_steps = std::max<std::size_t>(1, current_window);
    const std::size_t horizon_cap =
        unbounded_total ? kAdaptiveMaxHorizon : std::max<std::size_t>(1, remaining_iterations);

    double drift_rate = 0.0;
    if (adaptive_.horizon_polish_skip) {
        // Initial exit from equal split triggers cache/working-set residency shifts;
        // suppress drift once on the polish window so early horizon does not collapse.
        adaptive_.horizon_polish_skip = false;
        drift_rate = 0.0;
    } else if (!unperturbed_s_hat.empty() &&
               adaptive_.prev_shares.size() == unperturbed_s_hat.size()) {
        double tv_shift = 0.0;
        for (std::size_t i = 0; i < unperturbed_s_hat.size(); ++i) {
            const double cur = std::isfinite(unperturbed_s_hat[i]) ? unperturbed_s_hat[i] : 0.0;
            const double prev = std::isfinite(adaptive_.prev_shares[i]) ? adaptive_.prev_shares[i] : 0.0;
            tv_shift += std::abs(cur - prev);
        }
        tv_shift *= 0.5;
        drift_rate = tv_shift / static_cast<double>(window_steps);
    }

    std::size_t h_coh = horizon_cap;
    std::size_t h_eff = horizon_cap;
    if (drift_rate > 0.0 && std::isfinite(drift_rate)) {
        const double raw_coh = std::min(static_cast<double>(horizon_cap), 1.0 / drift_rate);
        h_coh = std::max<std::size_t>(
            1, std::min(horizon_cap, static_cast<std::size_t>(std::floor(raw_coh + 1.0e-12))));
        const double inv_r = unbounded_total ? 0.0 : (1.0 / static_cast<double>(horizon_cap));
        const double raw_eff = std::min(static_cast<double>(horizon_cap), 1.0 / (inv_r + drift_rate));
        h_eff = std::max<std::size_t>(
            1, std::min(horizon_cap, static_cast<std::size_t>(std::floor(raw_eff + 1.0e-12))));
    }

    adaptive_.coherence_horizon = h_coh;
    adaptive_.prev_shares.assign(unperturbed_s_hat.begin(), unperturbed_s_hat.end());
    return h_eff;
}

bool Runtime::Impl::evaluate_adaptive_pruning(std::size_t n,
                                              const std::vector<double>& times,
                                              std::size_t window_iterations,
                                              const std::vector<double>& effective_capacities,
                                              const std::vector<double>& unperturbed_s_hat,
                                              const std::vector<HaloSpec>& halos,
                                              HaloSync halo_sync,
                                              std::size_t halo_bytes_per_boundary,
                                              std::size_t halo_field_count,
                                              std::vector<float>& proposed) {
    auto& scratch = adaptive_.scratch;
    auto& work_shares = scratch.work_shares;
    auto& ind_loads = scratch.ind_loads;
    auto& prune_candidates = scratch.prune_candidates;
    auto& eq_shares = scratch.eq_shares;
    auto& eq_pruned_shares = scratch.eq_pruned_shares;
    auto& pruned_shares = scratch.pruned_shares;
    auto& kept_loads = scratch.kept_loads;
    auto& pruned_loads = scratch.pruned_loads;
    auto& kept_parts = scratch.kept_parts;
    auto& pruned_parts = scratch.pruned_parts;

    work_shares.assign(n, 0.0);
    scratch.proposed_pruned_halo.assign(n, 0.0);
    ind_loads.assign(n, 0.0f);
    float prev_cum = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        ind_loads[i] = proposed[i] - prev_cum;
        prev_cum = proposed[i];
    }
    double share_sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const float v = ind_loads[i];
        work_shares[i] = (std::isfinite(v) && v > 0.0f) ? static_cast<double>(v) : 0.0;
        share_sum += work_shares[i];
    }
    if (share_sum > 0.0) {
        for (double& s : work_shares) s /= share_sum;
    }

    // Overlap-aware reversible device pruning across all active partitions
    // (no hardcoded 2% share cap): price boundary tax using measured Exposed
    // Halo Overhead when HaloSync::overlap has telemetry, or the two-tier
    // (PCIe, MPI) transfer model otherwise.
    bool pruned_any = false;
    std::size_t active_count = 0;
    for (double s : work_shares) {
        if (s > 0.0) ++active_count;
    }
    if (active_count < n) pruned_any = true;

    if (n >= 2 && active_count > 1) {
        const std::size_t max_halo_elems = max_halo_width_from_specs(halos);
        const std::size_t total_elems = partition_->global_elements;
        prune_candidates.clear();
        for (std::size_t i = 0; i < n; ++i) {
            const bool clamped_by_elasticity =
                (i < scratch.sens_clamped.size() && scratch.sens_clamped[i] != 0) ||
                (i < scratch.prune_blocked.size() && scratch.prune_blocked[i] != 0);
            const bool below_halo =
                (max_halo_elems > 0 && total_elems > 0 &&
                 work_shares[i] * static_cast<double>(total_elems) <
                     static_cast<double>(max_halo_elems));
            if (work_shares[i] > 0.0 && (!clamped_by_elasticity || below_halo)) {
                prune_candidates.push_back(i);
            }
        }
        if (!prune_candidates.empty()) {
            std::sort(prune_candidates.begin(), prune_candidates.end(),
                      [&](std::size_t a, std::size_t b) {
                          if (work_shares[a] != work_shares[b]) {
                              return work_shares[a] < work_shares[b];
                          }
                          return a < b;
                      });

            const bool use_exposed_halo =
                (halo_sync == HaloSync::overlap && adaptive_.has_halo_telemetry);
            const double win_n = static_cast<double>(std::max<std::size_t>(window_iterations, 1));
            const double inv_win_n = 1.0 / win_n;

            // Evaluate equilibrium compute gain against undamped capacity shares
            // among active partitions so transient Secant/Elasticity damping never
            // makes 0% pruning appear faster than keeping a profitable device.
            eq_shares.assign(n, 0.0);
            double eq_sum = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                if (work_shares[i] > 0.0 &&
                    i < unperturbed_s_hat.size() &&
                    std::isfinite(unperturbed_s_hat[i]) &&
                    unperturbed_s_hat[i] > 0.0) {
                    eq_shares[i] = unperturbed_s_hat[i];
                    eq_sum += unperturbed_s_hat[i];
                }
            }
            if (eq_sum > 0.0) {
                for (double& s : eq_shares) s /= eq_sum;
            } else {
                eq_shares.assign(work_shares.begin(), work_shares.end());
            }

            auto find_left_active = [&](std::size_t pos) -> int {
                for (std::size_t j = pos; j > 0; --j) {
                    if (work_shares[j - 1] > 0.0) return static_cast<int>(j - 1);
                }
                return -1;
            };
            auto find_right_active = [&](std::size_t pos) -> int {
                for (std::size_t j = pos + 1; j < n; ++j) {
                    if (work_shares[j] > 0.0) return static_cast<int>(j);
                }
                return -1;
            };
            auto active_boundary_degree = [&](int pos) -> int {
                if (pos < 0) return 0;
                const std::size_t u = static_cast<std::size_t>(pos);
                return (find_left_active(u) >= 0 ? 1 : 0) + (find_right_active(u) >= 0 ? 1 : 0);
            };
            auto exposed_halo_per_iter = [&](int pos) -> double {
                if (pos < 0) return 0.0;
                const std::size_t u = static_cast<std::size_t>(pos);
                const bool pruned_now =
                    (u < partitions_.size() && partitions_[u].element_count == 0) ||
                    is_pruned_in_mask(u, n, adaptive_.pruned_mask, adaptive_.pruned_fallback);
                if (pruned_now) {
                    if (u < adaptive_.cached_exposed_halo.size()) {
                        const double h_cached = adaptive_.cached_exposed_halo[u];
                        if (std::isfinite(h_cached) && h_cached > 0.0) return h_cached;
                    }
                    return 0.0;
                }
                if (u >= scratch.global_exposed_halo.size()) return 0.0;
                const double h = scratch.global_exposed_halo[u];
                return (std::isfinite(h) && h > 0.0) ? (h * inv_win_n) : 0.0;
            };
            auto boundary_transfer_cost = [&](int a, int b) -> double {
                if (a < 0 || b < 0) return 0.0;
                const std::size_t bytes = 2 * halo_bytes_per_boundary;
                MigrationVolume vol{};
                if (partitions_[static_cast<std::size_t>(a)].owning_rank ==
                    partitions_[static_cast<std::size_t>(b)].owning_rank) {
                    vol.intra_bytes = bytes;
                } else {
                    vol.inter_bytes = bytes;
                }
                return get_migration_overhead(vol, halo_field_count);
            };

            for (std::size_t idx : prune_candidates) {
                if (active_count <= 1) break;
                fill_cumulative_from_shares_adaptive(work_shares, kept_loads);
                fill_partitions_from_loads(kept_loads, kept_parts, /*allow_empty=*/pruned_any);
                const bool sub_halo =
                    (max_halo_elems > 0 &&
                     ((total_elems > 0 &&
                       work_shares[idx] * static_cast<double>(total_elems) <
                           static_cast<double>(max_halo_elems)) ||
                      (kept_parts.size() == n && kept_parts[idx].element_count < max_halo_elems)));

                pruned_shares.assign(work_shares.begin(), work_shares.end());
                pruned_shares[idx] = 0.0;
                double rem_sum = 0.0;
                for (double s : pruned_shares) rem_sum += s;
                if (rem_sum <= 0.0) continue;
                for (double& s : pruned_shares) s /= rem_sum;

                eq_pruned_shares.assign(eq_shares.begin(), eq_shares.end());
                eq_pruned_shares[idx] = 0.0;
                double eq_rem_sum = 0.0;
                for (double s : eq_pruned_shares) eq_rem_sum += s;
                if (eq_rem_sum <= 0.0 && !sub_halo) continue;

                double compute_gain = 0.0;
                if (eq_rem_sum > 0.0) {
                    for (double& s : eq_pruned_shares) s /= eq_rem_sum;
                    fill_cumulative_from_shares_adaptive(eq_shares, kept_loads);
                    fill_partitions_from_loads(kept_loads, kept_parts, /*allow_empty=*/true);
                    fill_cumulative_from_shares_adaptive(eq_pruned_shares, pruned_loads);
                    fill_partitions_from_loads(pruned_loads, pruned_parts, /*allow_empty=*/true);

                    double t_now = 0.0;
                    double t_kept = 0.0;
                    double t_pruned = 0.0;
                    estimate_iteration_times(times, partitions_, kept_parts, window_iterations,
                                             t_now, t_kept, &effective_capacities);
                    estimate_iteration_times(times, partitions_, pruned_parts, window_iterations,
                                             t_now, t_pruned, &effective_capacities);
                    compute_gain = std::max(0.0, t_pruned - t_kept);
                }

                double boundary_tax = kAdaptiveHaloFreeLaunchOverheadSeconds;
                double recorded_exposed_tax = 0.0;
                if (halo_bytes_per_boundary > 0) {
                    const int left_idx = find_left_active(idx);
                    const int right_idx = find_right_active(idx);
                    if (use_exposed_halo) {
                        // Endpoint pruning eliminates the sole surviving neighbor's incident
                        // boundary; interior pruning merges left <-> idx <-> right into
                        // left <-> right, so credit only the eliminated interior partition's
                        // own exposed halo (never surviving neighbor border halos).
                        // For already-pruned devices, fall back to cached Exposed Halo Overhead
                        // so re-admission cannot flip-flop against a zero live measurement.
                        double exposed_tax = 0.0;
                        if ((left_idx >= 0) != (right_idx >= 0)) {
                            const int neighbor = (left_idx >= 0) ? left_idx : right_idx;
                            const int deg = std::max(1, active_boundary_degree(neighbor));
                            exposed_tax =
                                exposed_halo_per_iter(neighbor) / static_cast<double>(deg);
                            const bool pruned_now =
                                (idx < partitions_.size() && partitions_[idx].element_count == 0) ||
                                is_pruned_in_mask(idx, n, adaptive_.pruned_mask,
                                                  adaptive_.pruned_fallback);
                            if (pruned_now && idx < adaptive_.cached_exposed_halo.size()) {
                                const double h_cached = adaptive_.cached_exposed_halo[idx];
                                if (std::isfinite(h_cached) && h_cached > exposed_tax) {
                                    exposed_tax = h_cached;
                                }
                            }
                        } else if (left_idx >= 0 && right_idx >= 0) {
                            exposed_tax = exposed_halo_per_iter(static_cast<int>(idx));
                        }
                        recorded_exposed_tax = exposed_tax;
                        boundary_tax = std::max(kAdaptiveHaloFreeLaunchOverheadSeconds, exposed_tax);
                    } else {
                        const double cost_before =
                            boundary_transfer_cost(left_idx, static_cast<int>(idx)) +
                            boundary_transfer_cost(static_cast<int>(idx), right_idx);
                        const double cost_after =
                            (left_idx >= 0 && right_idx >= 0)
                                ? boundary_transfer_cost(left_idx, right_idx)
                                : 0.0;
                        boundary_tax =
                            std::max(kAdaptiveKernelSplitOverheadSeconds, cost_before - cost_after);
                    }
                }

                const bool clamped_by_elasticity =
                    (idx < scratch.sens_clamped.size() && scratch.sens_clamped[idx] != 0) ||
                    (idx < scratch.prune_blocked.size() && scratch.prune_blocked[idx] != 0);
                if (sub_halo || (!clamped_by_elasticity && boundary_tax > compute_gain)) {
                    if (use_exposed_halo && recorded_exposed_tax > 0.0 &&
                        idx < scratch.proposed_pruned_halo.size()) {
                        scratch.proposed_pruned_halo[idx] = recorded_exposed_tax;
                    }
                    work_shares.swap(pruned_shares);
                    if (eq_rem_sum > 0.0) {
                        eq_shares.swap(eq_pruned_shares);
                    } else {
                        eq_shares[idx] = 0.0;
                    }
                    pruned_any = true;
                    --active_count;
                }
            }
        }
    }

    fill_cumulative_from_shares_adaptive(work_shares, proposed);
    return pruned_any;
}

bool Runtime::Impl::evaluate_adaptive_rollback(const std::vector<FieldHandle>& fields,
                                               const std::vector<double>& times,
                                               std::size_t window_iterations,
                                               std::size_t current_window,
                                               double current_jitter,
                                               std::size_t remaining_iterations,
                                               bool unbounded_total,
                                               BalanceRecord& record) {
    if (!adaptive_.verify_pending || adaptive_.prev_partitions.size() != partitions_.size() ||
        adaptive_.t_max_before <= 0.0) {
        return false;
    }

    const double win_n = static_cast<double>(std::max<std::size_t>(window_iterations, 1));
    // Capacity-weighted non-recipient reference stiffness (matching Marginal Elasticity alpha):
    // sum(cap_before) / sum(cap_now), so slow CPUs do not dominate gamma on heterogeneous nodes.
    double sum_non_rec_cap_before = 0.0;
    double sum_non_rec_cap_now = 0.0;
    double t_max_now = 0.0;
    int bottleneck_idx = -1;
    bool bottleneck_is_recipient = false;

    for (std::size_t j = 0; j < partitions_.size() && j < times.size(); ++j) {
        const std::size_t cur_start = partitions_[j].global_offset;
        const std::size_t cur_end = cur_start + partitions_[j].element_count;
        const std::size_t prev_start = adaptive_.prev_partitions[j].global_offset;
        const std::size_t prev_end = prev_start + adaptive_.prev_partitions[j].element_count;
        const bool is_recipient = (partitions_[j].element_count > 0) &&
                                  (cur_start < prev_start || cur_end > prev_end);

        const double t_j = times[j] / win_n;
        if (partitions_[j].element_count > 0 && std::isfinite(t_j)) {
            if (bottleneck_idx < 0 || t_j > t_max_now ||
                (t_j == t_max_now && is_recipient && !bottleneck_is_recipient)) {
                t_max_now = t_j;
                bottleneck_idx = static_cast<int>(j);
                bottleneck_is_recipient = is_recipient;
            }
            if (!is_recipient && j < adaptive_.prev_iter_times.size()) {
                const double t_before = adaptive_.prev_iter_times[j];
                const std::size_t n_before = adaptive_.prev_partitions[j].element_count;
                const std::size_t n_now = partitions_[j].element_count;
                if (std::isfinite(t_before) && t_before > 0.0 && t_j > 0.0 &&
                    n_before > 0 && n_now > 0) {
                    sum_non_rec_cap_before += static_cast<double>(n_before) / t_before;
                    sum_non_rec_cap_now += static_cast<double>(n_now) / t_j;
                }
            }
        }
    }

    // Keep gamma >= 1.0 so shrinking a donor partition or improving a non-recipient's
    // cache residency never falsely rolls back an overall speedup (e.g., heterogeneous GPU+CPU
    // and harmonic_horizon_polish_exit: 0.008 -> 0.00524 s/it).
    const double raw_gamma = (sum_non_rec_cap_before > 0.0 && sum_non_rec_cap_now > 0.0)
                                 ? (sum_non_rec_cap_before / sum_non_rec_cap_now)
                                 : 1.0;
    const double gamma = (std::isfinite(raw_gamma) && raw_gamma >= 1.0) ? raw_gamma : 1.0;
    const double t_mig_amortized = adaptive_.last_migration_cost / win_n;
    const double noise_margin = std::max(t_mig_amortized, current_jitter);
    const double degrade_limit = gamma * adaptive_.t_max_before + noise_margin;

    // Require super-linear per-element degradation on the bottleneck recipient relative to
    // reference evolution gamma (always true for re-admitted devices with prev_elems == 0).
    bool recipient_superlinear = false;
    if (bottleneck_idx >= 0) {
        const std::size_t b = static_cast<std::size_t>(bottleneck_idx);
        const std::size_t prev_n = adaptive_.prev_partitions[b].element_count;
        const std::size_t cur_n = partitions_[b].element_count;
        if (prev_n == 0) {
            recipient_superlinear = true;
        } else if (cur_n > 0 && b < adaptive_.prev_iter_times.size()) {
            const double t_b_before = adaptive_.prev_iter_times[b];
            if (std::isfinite(t_b_before) && t_b_before > 0.0) {
                const double rate_now = t_max_now / static_cast<double>(cur_n);
                const double rate_before = t_b_before / static_cast<double>(prev_n);
                recipient_superlinear = (rate_now > gamma * rate_before);
            }
        }
    }
    const bool should_rollback = (bottleneck_idx >= 0 && bottleneck_is_recipient &&
                                  recipient_superlinear && t_max_now > degrade_limit);

    adaptive_.verify_pending = false;
    const double t_max_before = adaptive_.t_max_before;
    adaptive_.prev_iter_times.clear();
    adaptive_.t_max_before = 0.0;
    adaptive_.last_migration_cost = 0.0;

    if (!should_rollback) {
        adaptive_.prev_partitions.clear();
        return false;
    }

    auto& restore_parts = adaptive_.scratch.new_parts;
    auto& bad_parts = adaptive_.scratch.old_parts;
    restore_parts.swap(adaptive_.prev_partitions);
    adaptive_.prev_partitions.clear();
    bad_parts.assign(partitions_.begin(), partitions_.end());

    const std::size_t cooldown_base =
        std::max<std::size_t>(1, std::max(current_window, adaptive_.pre_verify_window));
    const std::size_t cooldown_steps = 2 * cooldown_base;
    const std::size_t cooldown_until = iteration_counter_ + cooldown_steps;
    record_boundary_cooldown(restore_parts, bad_parts, cooldown_until,
                             adaptive_.cooldown.neg_mask, adaptive_.cooldown.pos_mask,
                             adaptive_.cooldown.dir_fallback, adaptive_.cooldown.until);
    std::ostringstream gss;
    gss.setf(std::ios::fixed);
    gss.precision(2);
    gss << gamma;

    record.window_iterations = window_iterations;
    record.window_seconds = times;
    record.iteration_seconds_before = t_max_now;
    record.iteration_seconds_after = t_max_before;
    record.reason = "rollback to previous layout: recipient dev " +
                    std::to_string(bottleneck_idx) + " degraded to " +
                    detail::format_seconds(t_max_now) + "/it (limit " +
                    detail::format_seconds(degrade_limit) + "/it, gamma=" + gss.str() +
                    ", " + detail::format_seconds(t_max_before) + "/it before + mig " +
                    detail::format_seconds(t_mig_amortized) + "/it" +
                    (current_jitter > 0.0
                         ? ", jitter " + detail::format_seconds(current_jitter) + "/it"
                         : std::string()) +
                    "; cooldown until it " + detail::format_count(cooldown_until) +
                    (unbounded_total ? ", R=unbounded)"
                                     : ", R=" + detail::format_count(remaining_iterations) + ")");

    adaptive_.coherence_horizon =
        std::min(std::max<std::size_t>(1, current_window),
                 std::max<std::size_t>(1, adaptive_.coherence_horizon));
    adaptive_.horizon_polish_skip = false;
    adaptive_.sensitivity.reset();
    adaptive_.prev_checked_iter_times.clear();
    adaptive_.prev_checked_elements.clear();
    adaptive_.last_was_rollback = true;
    adaptive_.last_gain_per_iter = 0.0;
    adaptive_.last_needs_fast_verify = false;
    adaptive_.last_was_hold_release = false;

    apply_partitions(fields, bad_parts, restore_parts, record);
    sync_pruned_mask(partitions_, adaptive_.pruned_mask, adaptive_.pruned_fallback);
    return true;
}

bool Runtime::Impl::propose_adaptive_division(std::vector<DevicePartition>& new_parts,
                                              const AutoBalancePolicy& policy,
                                              BalanceRecord& record,
                                              const std::vector<double>& times,
                                              const std::vector<HaloSpec>& halos,
                                              HaloSync halo_sync,
                                              double current_jitter,
                                              std::vector<double>& effective_capacities,
                                              std::vector<double>& unperturbed_s_hat,
                                              std::vector<double>& per_iter_times,
                                              bool& hold_sensitivity_history,
                                              std::string& proposal_note) {
    const std::size_t n = partitions_.size();
    auto& scratch = adaptive_.scratch;
    auto& sens_state = adaptive_.sensitivity;
    record.window_seconds = times;
    hold_sensitivity_history = false;

    const bool apply_contention = policy.use_contention_adjustment && topo_metrics_.has_value() &&
                                  !topo_metrics_->memory_contention_factor.empty();
    record.contention_adjusted = apply_contention;
    record.algorithm = (policy.algorithm == BalanceAlgorithm::hwtopolb) ? "hwtopolb" : "erad";
    record.perturbation_factor =
        (policy.algorithm == BalanceAlgorithm::hwtopolb) ? policy.perturbation_factor : 0.0f;
    record.seed = policy.seed;
    record.power_capped = false;
    record.power_budget_watts = policy.use_power_cap ? policy.power_budget_watts : 0.0;
    record.throttle_factor = 1.0;

    // Update cached last measured non-zero capacities (normalized per iteration so
    // values stay comparable across varying AIMD window sizes) for active partitions,
    // and retain cached values for pruned zero-element partitions so pruning stays reversible.
    const double win_n = static_cast<double>(std::max<std::size_t>(record.window_iterations, 1));
    (void)detail::compute_partition_capacities(
        times, partitions_, apply_contention ? &*topo_metrics_ : nullptr, apply_contention,
        scratch.measured_cap);
    if (adaptive_.cached_capacities.size() != n) {
        adaptive_.cached_capacities.assign(n, 0.0);
    }
    if (adaptive_.cached_exposed_halo.size() != n) {
        adaptive_.cached_exposed_halo.assign(n, 0.0);
    }
    effective_capacities.assign(n, 0.0);
    double total_effective_cap = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double cap = (i < scratch.measured_cap.size()) ? scratch.measured_cap[i] : 0.0;
        if (partitions_[i].element_count > 0 && std::isfinite(cap) && cap > 0.0) {
            adaptive_.cached_capacities[i] = cap * win_n;
            effective_capacities[i] = cap;
        } else if ((partitions_[i].element_count == 0 ||
                    is_pruned_in_mask(i, n, adaptive_.pruned_mask, adaptive_.pruned_fallback)) &&
                   std::isfinite(adaptive_.cached_capacities[i]) &&
                   adaptive_.cached_capacities[i] > 0.0) {
            effective_capacities[i] = adaptive_.cached_capacities[i] / win_n;
        }
        if (partitions_[i].element_count > 0 && adaptive_.has_halo_telemetry &&
            i < scratch.global_exposed_halo.size()) {
            const double h = scratch.global_exposed_halo[i];
            adaptive_.cached_exposed_halo[i] =
                (std::isfinite(h) && h > 0.0) ? (h / win_n) : 0.0;
        }
        total_effective_cap += effective_capacities[i];
    }

    // Compute unperturbed apparent capacity shares and per-iteration durations identically on all ranks.
    fill_shares_from_partitions(partitions_, scratch.s_cur);
    fill_per_iter_times_for_sensitivity(times, partitions_, record.window_iterations, per_iter_times);
    unperturbed_s_hat.assign(n, 0.0);
    if (total_effective_cap > 0.0) {
        for (std::size_t i = 0; i < n; ++i) {
            unperturbed_s_hat[i] = effective_capacities[i] / total_effective_cap;
        }
    } else if (n > 0) {
        const double equal_share = 1.0 / static_cast<double>(n);
        std::fill(unperturbed_s_hat.begin(), unperturbed_s_hat.end(), equal_share);
    }

    const double quantum_share =
        (partition_.has_value() && partition_->global_elements > 0 && n > 0)
            ? (static_cast<double>(cut_unit(n)) / static_cast<double>(partition_->global_elements))
            : 0.0;

    // Unified continuous share-space sensitivity (Secant Damping + normalized Marginal Elasticity)
    // applied before discretization so fill_partitions_from_loads() owns conservation and alignment.
    scratch.prune_blocked.assign(n, 0);
    ShareSensitivityResult sens = apply_share_space_sensitivity(
        scratch.s_cur, unperturbed_s_hat, per_iter_times,
        sens_state.prev_applied_shares, sens_state.prev_capacity_shares,
        sens_state.prev_per_iter_times, quantum_share, current_jitter,
        /*allow_elasticity_clamp=*/true,
        scratch.adj_shares, scratch.sens_clamped);
    if (sens.elasticity_clamped) {
        if (sens_state.hold_streak == 0 || sens.pinned_wavefront) {
            hold_sensitivity_history = true;
        } else {
            // Release a stale non-pinned elasticity hold after one held verification window
            // while re-evaluating Secant Damping on sibling partitions and blocking immediate
            // Device Pruning on the released device until it proves elastic scaling on a
            // non-zero partition.
            scratch.prune_blocked.assign(scratch.sens_clamped.begin(), scratch.sens_clamped.end());
            sens = apply_share_space_sensitivity(
                scratch.s_cur, unperturbed_s_hat, per_iter_times,
                sens_state.prev_applied_shares, sens_state.prev_capacity_shares,
                sens_state.prev_per_iter_times, quantum_share, current_jitter,
                /*allow_elasticity_clamp=*/false,
                scratch.adj_shares, scratch.sens_clamped);
            hold_sensitivity_history = false;
        }
    } else {
        hold_sensitivity_history = false;
    }
    const std::string& sens_note = sens.note;
    const bool sens_elasticity_clamped = sens.elasticity_clamped;

    std::size_t halo_bytes_per_boundary = 0;
    std::size_t halo_field_count = 0;
    for (const HaloSpec& hs : halos) {
        if (hs.width_elements == 0) continue;
        for (FieldHandle fh : hs.fields) {
            auto fit = fields_.find(fh.value);
            if (fit == fields_.end()) continue;
            if (fit->second.spec.redistribution != RedistributionDependency::proportional) continue;
            halo_bytes_per_boundary += hs.width_elements * fit->second.element_bytes();
            ++halo_field_count;
        }
    }

    std::vector<float>& proposed = scratch.proposed_loads;
    proposed.clear();
    bool allow_empty = false;

    if (policy.algorithm == BalanceAlgorithm::hwtopolb && policy.perturbation_factor > 0.0f) {
        record.seed = adaptive_hwtopolb_seed(policy.seed);
    }

    // Replicate deterministic proposal construction identically across all ranks directly
    // from the single MPI_Allreduce(MPI_SUM) timing vector (zero proposal MPI_Bcasts).
    // Perturbation is applied AFTER computing unperturbed sensitivity and coherence quantities
    // so closed-loop history stays clean.
    if (n > 0) {
        scratch.work_shares.assign(scratch.adj_shares.begin(), scratch.adj_shares.end());
        if (policy.algorithm == BalanceAlgorithm::hwtopolb && policy.perturbation_factor > 0.0f) {
            detail::perturb_shares(scratch.work_shares, policy.perturbation_factor, record.seed);
        }
        fill_cumulative_from_shares_adaptive(scratch.work_shares, proposed);
    }

    if (policy.use_power_cap) {
        apply_collective_power_cap(proposed, policy, record);
        int proposed_count = static_cast<int>(proposed.size());
        if (mpi_size_ > 1) {
            PhaseTimer mpi_timer(*this, Phase::mpi_balance);
            detail::check_mpi(MPI_Bcast(&proposed_count, 1, MPI_INT, 0, comm_),
                              "MPI_Bcast(adaptive power-cap proposal size)");
            if (rank_ != 0) proposed.resize(static_cast<std::size_t>(proposed_count));
            if (proposed_count > 0) {
                detail::check_mpi(MPI_Bcast(proposed.data(), proposed_count, MPI_FLOAT, 0, comm_),
                                  "MPI_Bcast(adaptive power-cap proposal)");
            }
        }
    }

    if (n > 0 && proposed.size() == n) {
        allow_empty = evaluate_adaptive_pruning(n, times, record.window_iterations,
                                                effective_capacities, unperturbed_s_hat,
                                                halos, halo_sync, halo_bytes_per_boundary,
                                                halo_field_count, proposed);
    }

    fill_partitions_from_loads(proposed, new_parts, allow_empty);
    if (proposed.empty() || new_parts.size() != n) {
        record.reason = "no valid division proposed";
        return false;
    }

    estimate_iteration_times(times, partitions_, new_parts, record.window_iterations,
                             record.iteration_seconds_before, record.iteration_seconds_after,
                             &effective_capacities);

    proposal_note = sens_note;

    if (detail::same_partition_layout(partitions_, new_parts)) {
        fill_loads_from_partitions(partitions_, current_loads_);
        record.iteration_seconds_after = record.iteration_seconds_before;
        if (sens_elasticity_clamped) {
            record.reason = sens_note;
        } else {
            record.reason = "proposed division equals the current one (" + proposal_note + ")";
        }
        return false;
    }
    return true;
}

bool Runtime::Impl::maybe_rebalance_adaptive(const std::vector<FieldHandle>& requested_fields,
                                             const AutoBalancePolicy& policy,
                                             BalanceRecord& record,
                                             std::size_t current_window,
                                             const std::vector<HaloSpec>& halos,
                                             HaloSync halo_sync) {
    if (!partition_.has_value() || partitions_.empty()) {
        record.reason = "no partition defined";
        return false;
    }
    sync_pruned_mask(partitions_, adaptive_.pruned_mask, adaptive_.pruned_fallback);

    const bool unbounded_total = (policy.total_iterations <= 0);
    const std::size_t remaining_iterations = unbounded_total
        ? std::numeric_limits<std::size_t>::max()
        : ((iteration_counter_ < static_cast<std::size_t>(policy.total_iterations))
               ? (static_cast<std::size_t>(policy.total_iterations) - iteration_counter_)
               : 0);
    if (!unbounded_total && remaining_iterations == 0) {
        reset_balance_window_events();
        record.reason = "no iterations left";
        return false;
    }

    const std::vector<FieldHandle>& fields = requested_fields;
    if (!profiling_loaded_ || profiling_file_loaded_ != policy.profiling_file) {
        load_profiling_data(policy.profiling_file);
    }

    auto& scratch = adaptive_.scratch;
    auto& sens_state = adaptive_.sensitivity;
    adaptive_.last_was_rollback = false;
    adaptive_.last_was_hold_release = false;
    const std::size_t window_iterations = iteration_counter_ - balance_window_start_iteration_;
    record.window_iterations = window_iterations;
    bool window_drained = false;
    collect_adaptive_times_and_validate(fields, "MPI_Allreduce(adaptive balance times)", window_drained);
    const std::vector<double>& times = scratch.global_times;
    const double win_n_cur = static_cast<double>(std::max<std::size_t>(window_iterations, 1));
    // Capture prior jitter and skip flag before rollback, horizon update, or EWMA update
    // so a sudden uniform jump is not pre-absorbed into its own gate.
    const double current_jitter = adaptive_.step_jitter;
    const bool skip_jitter_update = adaptive_.prev_shares.empty() || adaptive_.horizon_polish_skip;
    auto update_checked_timing_baseline = [&]() {
        if (times.empty()) return;
        adaptive_.prev_checked_iter_times.resize(partitions_.size());
        adaptive_.prev_checked_elements.resize(partitions_.size());
        for (std::size_t i = 0; i < partitions_.size(); ++i) {
            adaptive_.prev_checked_elements[i] = partitions_[i].element_count;
            adaptive_.prev_checked_iter_times[i] =
                (i < times.size()) ? (times[i] / win_n_cur) : 0.0;
        }
    };

    if (evaluate_adaptive_rollback(fields, times, window_iterations, current_window,
                                   current_jitter, remaining_iterations, unbounded_total, record)) {
        return true;
    }

    // Update online per-iteration timing jitter (sigma_T) from the active-device lower-median
    // absolute residual against prior linear capacity predictions (zero extra collectives).
    // For <= 2 active devices, index (count - 1) / 2 == 0 reduces identically to the minimum;
    // for >= 3 devices (e.g., 6-device n3), the lower median eliminates multi-device minimum
    // downward bias while remaining immune to single-device drift or wavefront outliers.
    if (!skip_jitter_update &&
        adaptive_.prev_checked_iter_times.size() == partitions_.size() &&
        adaptive_.prev_checked_elements.size() == partitions_.size()) {
        auto& residuals = adaptive_.scratch.jitter_residuals;
        residuals.clear();
        for (std::size_t i = 0; i < partitions_.size() && i < times.size(); ++i) {
            const std::size_t cur_n = partitions_[i].element_count;
            const std::size_t prev_n = adaptive_.prev_checked_elements[i];
            const double t_now = times[i] / win_n_cur;
            const double t_prev = adaptive_.prev_checked_iter_times[i];
            if (cur_n == 0 || prev_n == 0) continue;
            if (!std::isfinite(t_now) || t_now <= 0.0 || !std::isfinite(t_prev) || t_prev <= 0.0) {
                continue;
            }
            const double t_pred = t_prev * (static_cast<double>(cur_n) / static_cast<double>(prev_n));
            const double res = std::abs(t_now - t_pred);
            if (std::isfinite(res)) {
                residuals.push_back(res);
            }
        }
        if (!residuals.empty()) {
            const std::size_t mid = (residuals.size() - 1) / 2;
            std::nth_element(residuals.begin(),
                             residuals.begin() + static_cast<std::ptrdiff_t>(mid),
                             residuals.end());
            const double sample_res = residuals[mid];
            if (adaptive_.step_jitter <= 0.0) {
                adaptive_.step_jitter = sample_res;
            } else {
                adaptive_.step_jitter = (1.0 - kMigrationEwmaAlpha) * adaptive_.step_jitter +
                                        kMigrationEwmaAlpha * sample_res;
            }
        }
    }

    scratch.new_parts.clear();
    bool hold_sensitivity_history = false;
    std::string proposal_note;
    const bool was_initial_horizon_sample = adaptive_.prev_shares.empty();
    if (!propose_adaptive_division(scratch.new_parts, policy, record, times, halos, halo_sync,
                                   current_jitter, scratch.eff_cap, scratch.s_hat,
                                   scratch.per_iter_times, hold_sensitivity_history,
                                   proposal_note)) {
        commit_sensitivity_history(hold_sensitivity_history, /*allow_update=*/true,
                                   scratch.s_cur, scratch.s_hat, scratch.per_iter_times,
                                   sens_state.prev_applied_shares, sens_state.prev_capacity_shares,
                                   sens_state.prev_per_iter_times, sens_state.hold_streak);
        if (!record.window_seconds.empty()) {
            const std::size_t h_eff = update_adaptive_coherence_horizon(
                scratch.s_hat, current_window, remaining_iterations, unbounded_total);
            record.reason += format_horizon_suffix(
                h_eff, adaptive_.coherence_horizon, remaining_iterations, unbounded_total);
        }
        update_checked_timing_baseline();
        reset_balance_window_events(!window_drained);
        return false;
    }

    const std::size_t max_halo_width = max_halo_width_from_specs(halos);

    scratch.old_parts.assign(partitions_.begin(), partitions_.end());
    std::vector<DevicePartition>& old_parts = scratch.old_parts;
    std::vector<DevicePartition>& new_parts = scratch.new_parts;
    std::string guard_note;
    std::string cooldown_note;
    const bool cooldown_blocked = apply_boundary_cooldown(
        old_parts, new_parts, adaptive_.cooldown.neg_mask, adaptive_.cooldown.pos_mask,
        adaptive_.cooldown.dir_fallback, adaptive_.cooldown.until,
        iteration_counter_, max_halo_width, scratch.old_cuts, scratch.cuts, cooldown_note);
    if (cooldown_blocked) {
        guard_note = cooldown_note;
        if (detail::same_partition_layout(old_parts, new_parts)) {
            const std::size_t h_eff = update_adaptive_coherence_horizon(
                scratch.s_hat, current_window, remaining_iterations, unbounded_total);
            update_checked_timing_baseline();
            reset_balance_window_events(!window_drained);
            record.iteration_seconds_after = record.iteration_seconds_before;
            record.reason = guard_note + "; " + proposal_note +
                            format_horizon_suffix(h_eff, adaptive_.coherence_horizon,
                                                  remaining_iterations, unbounded_total);
            return false;
        }
        estimate_iteration_times(times, old_parts, new_parts, record.window_iterations,
                                 record.iteration_seconds_before, record.iteration_seconds_after,
                                 &scratch.eff_cap);
    }

    // Report actual pruned / re-admitted devices below after the elasticity guard
    // and boundary cooldown have finalized new_parts.
    auto append_partition_state_note = [&](std::string& dst) {
        bool first_pruned = true;
        for (std::size_t i = 0; i < old_parts.size() && i < new_parts.size(); ++i) {
            if (new_parts[i].element_count != 0) continue;
            dst += first_pruned ? "; pruned dev " : ",";
            dst += std::to_string(i);
            first_pruned = false;
        }
        bool first_readmitted = true;
        for (std::size_t i = 0; i < old_parts.size() && i < new_parts.size(); ++i) {
            if (!(old_parts[i].element_count == 0 && new_parts[i].element_count > 0)) continue;
            dst += first_readmitted ? "; re-admitted dev " : ",";
            dst += std::to_string(i);
            first_readmitted = false;
        }
    };

    const std::size_t effective_horizon = update_adaptive_coherence_horizon(
        scratch.s_hat, current_window, remaining_iterations, unbounded_total);

    const MigrationVolume critical_volume = critical_migration_volume(fields, old_parts, new_parts);
    const double migration_cost = get_migration_overhead(critical_volume, fields.size());
    const double gain_per_iteration =
        std::max(0.0, record.iteration_seconds_before - record.iteration_seconds_after);
    const double estimated_gain = gain_per_iteration * static_cast<double>(effective_horizon);

    // Allow structural topology changes (pruning, re-admission, sub-halo safety moves)
    // to bypass the timing-jitter gate.
    bool is_structural_topology_change = false;
    for (std::size_t i = 0; i < old_parts.size() && i < new_parts.size(); ++i) {
        const std::size_t old_n = old_parts[i].element_count;
        const std::size_t new_n = new_parts[i].element_count;
        if ((old_n == 0) != (new_n == 0)) {
            is_structural_topology_change = true;
            break;
        }
        if (max_halo_width > 0 && old_n > 0 && old_n < max_halo_width &&
            (new_n == 0 || new_n >= max_halo_width)) {
            is_structural_topology_change = true;
            break;
        }
    }

    // Every rank computes this deterministically from rank-identical inputs and the single
    // consolidated MPI_Allreduce(MPI_SUM) timing vector — no extra decision collectives needed.
    const bool beats_jitter = is_structural_topology_change || (gain_per_iteration > current_jitter);
    const bool apply_migration =
        (effective_horizon != 0 && migration_cost < estimated_gain && beats_jitter);

    std::string final_note = proposal_note;
    append_partition_state_note(final_note);
    record.reason = (guard_note.empty() ? std::string() : guard_note + "; ") +
                    final_note + "; gain " + detail::format_seconds(estimated_gain) +
                    ((effective_horizon != 0 && migration_cost < estimated_gain) ? " > " : " <= ") +
                    "cost " + detail::format_seconds(migration_cost) +
                    (!beats_jitter
                         ? ("; gain/it " + detail::format_seconds(gain_per_iteration) +
                            " <= jitter " + detail::format_seconds(current_jitter))
                         : std::string()) +
                    format_horizon_suffix(effective_horizon, adaptive_.coherence_horizon,
                                          remaining_iterations, unbounded_total);

    if (!apply_migration) {
        commit_sensitivity_history(hold_sensitivity_history, /*allow_update=*/!cooldown_blocked,
                                   scratch.s_cur, scratch.s_hat, scratch.per_iter_times,
                                   sens_state.prev_applied_shares, sens_state.prev_capacity_shares,
                                   sens_state.prev_per_iter_times, sens_state.hold_streak);
        update_checked_timing_baseline();
        reset_balance_window_events(!window_drained);
        return false;
    }

    adaptive_.prev_partitions.assign(old_parts.begin(), old_parts.end());
    {
        const std::size_t n_parts = old_parts.size();
        const double quantum_share =
            (partition_.has_value() && partition_->global_elements > 0 && n_parts > 0)
                ? (static_cast<double>(cut_unit(n_parts)) /
                   static_cast<double>(partition_->global_elements))
                : 0.0;
        const double inv_total =
            (partition_.has_value() && partition_->global_elements > 0)
                ? (1.0 / static_cast<double>(partition_->global_elements))
                : 0.0;
        if (sens_state.prev_applied_shares.size() != n_parts ||
            sens_state.prev_capacity_shares.size() != n_parts ||
            sens_state.prev_per_iter_times.size() != n_parts) {
            sens_state.prev_applied_shares.assign(scratch.s_cur.begin(), scratch.s_cur.end());
            sens_state.prev_capacity_shares.assign(scratch.s_hat.begin(), scratch.s_hat.end());
            sens_state.prev_per_iter_times.assign(scratch.per_iter_times.begin(),
                                                  scratch.per_iter_times.end());
        } else {
            for (std::size_t i = 0; i < n_parts && i < new_parts.size(); ++i) {
                const double s_new = static_cast<double>(new_parts[i].element_count) * inv_total;
                const double step_move = s_new - scratch.s_cur[i];
                const double anchored_move = s_new - sens_state.prev_applied_shares[i];
                // Keep the anchored baseline across 1-2 quantum same-direction polish nudges
                // so noisy finite differences never divide by a tiny rounding step.
                if (std::abs(step_move) > 2.0 * quantum_share ||
                    step_move * anchored_move <= 0.0) {
                    sens_state.prev_applied_shares[i] = scratch.s_cur[i];
                    sens_state.prev_capacity_shares[i] = scratch.s_hat[i];
                    sens_state.prev_per_iter_times[i] = scratch.per_iter_times[i];
                }
            }
        }
    }
    sens_state.hold_streak = 0;
    adaptive_.prev_iter_times.resize(old_parts.size());
    const double win_n = static_cast<double>(std::max<std::size_t>(record.window_iterations, 1));
    double t_max_before = 0.0;
    for (std::size_t i = 0; i < old_parts.size(); ++i) {
        const double t_i = (i < times.size()) ? (times[i] / win_n) : 0.0;
        adaptive_.prev_iter_times[i] = t_i;
        if (old_parts[i].element_count > 0 && std::isfinite(t_i)) {
            t_max_before = std::max(t_max_before, t_i);
        }
    }
    if (was_initial_horizon_sample) {
        adaptive_.horizon_polish_skip = true;
    }
    bool readmitted_any = false;
    for (std::size_t i = 0; i < old_parts.size() && i < new_parts.size(); ++i) {
        if (old_parts[i].element_count == 0 && new_parts[i].element_count > 0) {
            readmitted_any = true;
            break;
        }
    }
    adaptive_.t_max_before = t_max_before;
    adaptive_.last_migration_cost = migration_cost;
    adaptive_.last_gain_per_iter = gain_per_iteration;
    adaptive_.last_needs_fast_verify = hold_sensitivity_history || readmitted_any;
    adaptive_.last_was_hold_release =
        std::any_of(scratch.prune_blocked.begin(), scratch.prune_blocked.end(),
                    [](std::uint8_t v) { return v != 0; });
    adaptive_.verify_pending = true;
    if (adaptive_.cached_exposed_halo.size() == new_parts.size()) {
        for (std::size_t i = 0; i < new_parts.size() && i < scratch.proposed_pruned_halo.size();
             ++i) {
            if (new_parts[i].element_count == 0 && scratch.proposed_pruned_halo[i] > 0.0) {
                adaptive_.cached_exposed_halo[i] = scratch.proposed_pruned_halo[i];
            }
        }
    }

    update_checked_timing_baseline();
    apply_partitions(fields, old_parts, new_parts, record);
    sync_pruned_mask(partitions_, adaptive_.pruned_mask, adaptive_.pruned_fallback);
    return true;
}

// Decompose critical-path migration traffic across participating ranks into
// intra-rank PCIe host-staged volume (same owning_rank across distinct devices)
// and inter-rank MPI volume (different owning_rank, counted on sender and
// receiver). Selects the bottleneck rank maximizing estimated two-tier
// transfer cost. Old and new partitions are both sorted by offset, so a linear
// sweep finds every overlap.
Runtime::Impl::MigrationVolume Runtime::Impl::critical_migration_volume(
    const std::vector<FieldHandle>& fields,
    const std::vector<DevicePartition>& old_parts,
    const std::vector<DevicePartition>& new_parts) const {
    const std::size_t num_ranks = static_cast<std::size_t>(std::max(1, size()));
    auto& rank_intra_bytes = adaptive_.scratch.rank_intra_bytes;
    auto& rank_inter_bytes = adaptive_.scratch.rank_inter_bytes;
    rank_intra_bytes.assign(num_ranks, 0);
    rank_inter_bytes.assign(num_ranks, 0);

    for (FieldHandle fh : fields) {
        auto fit = fields_.find(fh.value);
        if (fit == fields_.end()) continue;
        const std::size_t elem_bytes = fit->second.element_bytes();

        std::size_t src_idx = 0;
        std::size_t dst_idx = 0;
        while (src_idx < old_parts.size() && dst_idx < new_parts.size()) {
            const DevicePartition& src = old_parts[src_idx];
            const DevicePartition& dst = new_parts[dst_idx];
            const std::size_t src_end = src.global_offset + src.element_count;
            const std::size_t dst_end = dst.global_offset + dst.element_count;

            const std::size_t start = std::max(src.global_offset, dst.global_offset);
            const std::size_t end = std::min(src_end, dst_end);
            if (start < end) {
                const int src_dev = (src.device_global_index >= 0)
                    ? src.device_global_index : static_cast<int>(src_idx);
                const int dst_dev = (dst.device_global_index >= 0)
                    ? dst.device_global_index : static_cast<int>(dst_idx);
                if (src_dev != dst_dev) {
                    const std::size_t bytes = (end - start) * elem_bytes;
                    const int src_r = src.owning_rank;
                    const int dst_r = dst.owning_rank;
                    const bool src_valid = (src_r >= 0 && static_cast<std::size_t>(src_r) < num_ranks);
                    const bool dst_valid = (dst_r >= 0 && static_cast<std::size_t>(dst_r) < num_ranks);
                    if (src_valid && dst_valid && src_r == dst_r) {
                        rank_intra_bytes[static_cast<std::size_t>(src_r)] += bytes;
                    } else {
                        if (src_valid) {
                            rank_inter_bytes[static_cast<std::size_t>(src_r)] += bytes;
                        }
                        if (dst_valid && dst_r != src_r) {
                            rank_inter_bytes[static_cast<std::size_t>(dst_r)] += bytes;
                        }
                    }
                }
            }

            if (src_end <= dst_end) ++src_idx;
            if (dst_end <= src_end) ++dst_idx;
        }
    }

    std::size_t best_rank = 0;
    double best_time = -1.0;
    MigrationVolume best_vol{};
    for (std::size_t r = 0; r < num_ranks; ++r) {
        const MigrationVolume rv{rank_intra_bytes[r], rank_inter_bytes[r]};
        if (rv.empty()) continue;
        const std::size_t total_r = rv.intra_bytes + rv.inter_bytes;
        const double est_time =
            effective_intra_slope(total_r) * static_cast<double>(rv.intra_bytes) +
            effective_inter_slope(total_r) * static_cast<double>(rv.inter_bytes);
        const bool better =
            (est_time > best_time) ||
            (est_time == best_time &&
             (rv.inter_bytes > best_vol.inter_bytes ||
              (rv.inter_bytes == best_vol.inter_bytes &&
               (rv.intra_bytes > best_vol.intra_bytes ||
                (rv.intra_bytes == best_vol.intra_bytes && r < best_rank)))));
        if (better) {
            best_time = est_time;
            best_vol = rv;
            best_rank = r;
        }
    }
    return best_vol;
}

// ---------------------------------------------------------------------------
// Migration-cost profile
// ---------------------------------------------------------------------------

namespace {

constexpr double kDefaultIntraMigrationSlopeSeconds = 1.0e-9;   // 1.0 GB/s conservative PCIe default
constexpr double kDefaultInterMigrationSlopeSeconds = 2.0e-9;   // 0.5 GB/s conservative MPI default (slope_intra <= slope_inter)
constexpr double kDefaultFieldSyncLatencySeconds = 1.0e-4;      // 100 us per-field barrier/sync latency

} // namespace

// File format (tools/migration_profiler output), one header line then:
//   <max_volume_bytes> <seconds_per_byte> <latency_seconds>
void Runtime::Impl::load_profiling_data(const std::string& profiling_file) {
    if (profiling_file.empty()) {
        profiling_data_.assign(1, detail::ProfileSegment{
            16777216ull, kDefaultIntraMigrationSlopeSeconds, kDefaultFieldSyncLatencySeconds});
        profiling_loaded_ = true;
        profiling_data_has_file_ = false;
        profiling_file_loaded_.clear();
        return;
    }

    int n_points = 0;
    int has_file = 0;

    if (rank_ == 0) {
        profiling_data_.clear();

        if (!profiling_file.empty()) {
            std::ifstream file(profiling_file);
            if (file.is_open()) {
                std::string header;
                std::getline(file, header);

                std::size_t v = 0;
                double m = 0.0;
                double b = 0.0;
                while (file >> v >> m >> b) {
                    profiling_data_.push_back(detail::ProfileSegment{v, m, b});
                }
                has_file = profiling_data_.empty() ? 0 : 1;
            } else {
                std::cerr << "[HARMONY] warning: cannot open the migration profile '" << profiling_file
                          << "'; using the default cost model" << std::endl;
            }
        }

        if (profiling_data_.empty()) {
            profiling_data_.push_back(detail::ProfileSegment{
                16777216ull, kDefaultIntraMigrationSlopeSeconds, kDefaultFieldSyncLatencySeconds});
        }

        std::sort(profiling_data_.begin(), profiling_data_.end(),
                  [](const detail::ProfileSegment& a, const detail::ProfileSegment& b) {
                      return a.max_volume < b.max_volume;
                  });
        n_points = static_cast<int>(profiling_data_.size());
    }

    PhaseTimer timer(*this, Phase::mpi_balance);
    detail::check_mpi(MPI_Bcast(&n_points, 1, MPI_INT, 0, comm_), "MPI_Bcast(n_points)");
    detail::check_mpi(MPI_Bcast(&has_file, 1, MPI_INT, 0, comm_), "MPI_Bcast(has_file)");
    if (rank_ != 0) {
        profiling_data_.resize(static_cast<std::size_t>(n_points));
    }
    if (n_points > 0) {
        detail::check_mpi(
            MPI_Bcast(profiling_data_.data(), static_cast<int>(n_points * sizeof(detail::ProfileSegment)),
                      MPI_BYTE, 0, comm_),
            "MPI_Bcast(profiling_data)");
    }

    profiling_loaded_ = true;
    profiling_data_has_file_ = (has_file != 0);
    profiling_file_loaded_ = profiling_file;
}

void Runtime::Impl::seed_migration_priors_from_topo(const TopoMetrics& metrics) {
    double min_pcie_bw = std::numeric_limits<double>::infinity();
    for (double bw : metrics.pcie_bandwidth_gbps) {
        if (std::isfinite(bw) && bw > 0.0 && bw < min_pcie_bw) {
            min_pcie_bw = bw;
        }
    }

    double min_mpi_bw = std::numeric_limits<double>::infinity();
    const std::size_t n_mpi = metrics.mpi_bandwidth_gbps.size();
    const std::size_t num_ranks =
        static_cast<std::size_t>(std::llround(std::sqrt(static_cast<double>(n_mpi))));
    if (num_ranks >= 2 && num_ranks * num_ranks == n_mpi) {
        for (std::size_t src = 0; src < num_ranks; ++src) {
            for (std::size_t dst = 0; dst < num_ranks; ++dst) {
                if (src == dst) continue;
                const double bw = metrics.mpi_bandwidth_gbps[src * num_ranks + dst];
                if (std::isfinite(bw) && bw > 0.0 && bw < min_mpi_bw) {
                    min_mpi_bw = bw;
                }
            }
        }
    }

    migration_topo_intra_prior_ = std::isfinite(min_pcie_bw)
        ? (1.0e-9 / min_pcie_bw)
        : 0.0;

    if (std::isfinite(min_mpi_bw)) {
        const double mpi_slope = 1.0e-9 / min_mpi_bw;
        const double intra_floor = (migration_topo_intra_prior_ > 0.0)
            ? migration_topo_intra_prior_
            : kDefaultIntraMigrationSlopeSeconds;
        migration_topo_inter_prior_ = std::max(mpi_slope, intra_floor);
    } else {
        migration_topo_inter_prior_ = 0.0;
    }
}

const detail::ProfileSegment* Runtime::Impl::lookup_profile_segment(std::size_t total_bytes) const {
    if (profiling_data_.empty()) return nullptr;
    auto it = std::lower_bound(profiling_data_.begin(), profiling_data_.end(), total_bytes,
                               [](const detail::ProfileSegment& p, std::size_t v) { return p.max_volume < v; });
    if (it == profiling_data_.end()) it = std::prev(profiling_data_.end());
    return &*it;
}

double Runtime::Impl::profile_segment_slope(std::size_t total_bytes) const {
    const detail::ProfileSegment* seg = lookup_profile_segment(total_bytes);
    if (!seg) return kDefaultIntraMigrationSlopeSeconds;
    return (seg->m > 0.0) ? seg->m : 0.0;
}

double Runtime::Impl::effective_intra_slope(std::size_t total_bytes) const {
    if (migration_intra_calibrated_) {
        return migration_slope_intra_;
    }
    if (migration_topo_intra_prior_ > 0.0) {
        return migration_topo_intra_prior_;
    }
    if (profiling_data_has_file_ && !profiling_data_.empty()) {
        const double prof_slope = profile_segment_slope(total_bytes);
        // On single-rank runs the profile measures local host-staged copies directly;
        // on multi-rank runs migration_profiler records worst-case inter-rank MPI slopes,
        // so never price intra-rank PCIe slower than the conservative PCIe default.
        return (size() <= 1) ? prof_slope : std::min(kDefaultIntraMigrationSlopeSeconds, prof_slope);
    }
    return kDefaultIntraMigrationSlopeSeconds;
}

double Runtime::Impl::effective_inter_slope(std::size_t total_bytes) const {
    if (migration_inter_calibrated_) {
        return migration_slope_inter_;
    }
    if (migration_topo_inter_prior_ > 0.0) {
        return migration_topo_inter_prior_;
    }
    if (profiling_data_has_file_ && !profiling_data_.empty()) {
        return std::max(profile_segment_slope(total_bytes), effective_intra_slope(total_bytes));
    }
    return std::max(kDefaultInterMigrationSlopeSeconds, migration_topo_intra_prior_);
}

void Runtime::Impl::update_migration_cost_model(const MigrationVolume& volume,
                                                std::size_t field_count,
                                                double migration_seconds) {
    if (volume.empty() || !std::isfinite(migration_seconds) || migration_seconds <= 0.0) {
        return;
    }

    const std::size_t effective_fields = std::max<std::size_t>(1, field_count);
    const double fields_d = static_cast<double>(effective_fields);
    const std::size_t total_bytes = volume.intra_bytes + volume.inter_bytes;

    // Cap per-field intercept to at most 10% of the observed per-field duration so
    // the affine model tracks both fast/tiny and slow/large transfers accurately,
    // while allowing the EWMA intercept to recover upward after a tiny/fast transfer.
    const double sync_cap = 0.1 * (migration_seconds / fields_d);
    const double sample_b = std::min(kDefaultFieldSyncLatencySeconds, sync_cap);
    update_ewma(migration_sync_latency_, migration_cost_calibrated_, sample_b);

    const double transfer_seconds = std::max(0.0, migration_seconds - sample_b * fields_d);
    if (volume.inter_bytes == 0) {
        // Pure intra-rank PCIe transfer: calibrate intra slope only.
        const double sample_m_intra = transfer_seconds / static_cast<double>(volume.intra_bytes);
        update_ewma(migration_slope_intra_, migration_intra_calibrated_, sample_m_intra);
        ++migration_intra_samples_;
    } else {
        // Migration with inter-rank MPI traffic: subtract estimated intra-rank share
        // (if mixed) and calibrate inter slope from positive residuals; if an uncalibrated
        // prior overestimated fast hardware on a mixed transfer, seed uncalibrated tiers
        // from the joint transfer rate instead of deadlocking at uncalibrated defaults.
        const double prior_intra = effective_intra_slope(total_bytes);
        const double intra_share = (volume.intra_bytes > 0)
            ? (prior_intra * static_cast<double>(volume.intra_bytes))
            : 0.0;
        const double inter_seconds = transfer_seconds - intra_share;
        const double m_joint = (total_bytes > 0)
            ? (transfer_seconds / static_cast<double>(total_bytes))
            : 0.0;
        if (inter_seconds > 0.0) {
            double sample_m_inter = inter_seconds / static_cast<double>(volume.inter_bytes);
            if (volume.intra_bytes > 0 && !migration_intra_calibrated_ && sample_m_inter < prior_intra) {
                migration_slope_intra_ = m_joint;
                migration_intra_calibrated_ = true;
                ++migration_intra_samples_;
                sample_m_inter = m_joint;
            } else if (volume.intra_bytes > 0 && migration_intra_calibrated_) {
                sample_m_inter = std::max(sample_m_inter, migration_slope_intra_);
            }
            update_ewma(migration_slope_inter_, migration_inter_calibrated_, sample_m_inter);
            ++migration_inter_samples_;
        } else if (volume.intra_bytes > 0 && (!migration_intra_calibrated_ || !migration_inter_calibrated_)) {
            if (!migration_intra_calibrated_) {
                migration_slope_intra_ = std::min(prior_intra, m_joint);
                migration_intra_calibrated_ = true;
                ++migration_intra_samples_;
            }
            const double rem = std::max(
                0.0, transfer_seconds - migration_slope_intra_ * static_cast<double>(volume.intra_bytes));
            const double sample_m_inter = std::max(
                migration_slope_intra_,
                (rem > 0.0) ? (rem / static_cast<double>(volume.inter_bytes)) : m_joint);
            update_ewma(migration_slope_inter_, migration_inter_calibrated_, sample_m_inter);
            ++migration_inter_samples_;
        }
    }
    ++migration_calibration_samples_;
}

double Runtime::Impl::get_migration_overhead(const MigrationVolume& volume, std::size_t field_count) const {
    if (volume.empty()) return 0.0;

    const std::size_t effective_fields = std::max<std::size_t>(1, field_count);
    const std::size_t total_bytes = volume.intra_bytes + volume.inter_bytes;
    const double transfer_overhead =
        effective_intra_slope(total_bytes) * static_cast<double>(volume.intra_bytes) +
        effective_inter_slope(total_bytes) * static_cast<double>(volume.inter_bytes);

    double sync_overhead = 0.0;
    if (migration_cost_calibrated_) {
        sync_overhead = static_cast<double>(effective_fields) * migration_sync_latency_;
    } else if (const detail::ProfileSegment* seg =
                   (profiling_data_has_file_ && (size() <= 1 || volume.inter_bytes > 0))
                       ? lookup_profile_segment(total_bytes)
                       : nullptr) {
        // Supplied profile segment intercept covers one field transfer; add per-field sync latency beyond the first.
        sync_overhead = seg->b + static_cast<double>(effective_fields - 1) * kDefaultFieldSyncLatencySeconds;
    } else {
        sync_overhead = static_cast<double>(effective_fields) * kDefaultFieldSyncLatencySeconds;
    }

    const double overhead = transfer_overhead + sync_overhead;
    return (overhead > 0.0) ? overhead : 0.0;
}

double Runtime::Impl::get_migration_overhead(std::size_t volume, std::size_t field_count) const {
    return get_migration_overhead(MigrationVolume{volume, 0}, field_count);
}

} // namespace harmony
