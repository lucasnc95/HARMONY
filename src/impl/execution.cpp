// execute(): runs the kernel invocations of a step.
//
// A step has sequential semantics: its invocations behave as if run one
// after another, in order. From the access of every field argument the
// runtime derives:
//   - dependencies (read-after-write, write-after-read, write-after-write),
//     enforced with OpenCL events, so independent kernels can run at the
//     same time on different kernel queues of a device;
//   - which halos are out of date before a kernel reads them: a field's halo
//     becomes stale when the field is written and is exchanged only when a
//     later kernel reads it (the field is in one of the step's HaloSpecs).
//
// A kernel that needs a halo exchange runs in three phases per partition:
//   interior (no neighbour data) -> halo exchange -> border.
// Otherwise it is launched once over each partition ("full").

#include "runtime_impl.hpp"
#include "detail/load_math.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>

namespace harmony {

namespace {

bool reads(Access a) { return a != Access::write; }
bool writes(Access a) { return a != Access::read; }

const char* access_name(Access a) {
    switch (a) {
        case Access::read: return "read";
        case Access::write: return "write";
        case Access::read_write: return "read_write";
    }
    return "?";
}

using ResolvedArgs = std::vector<detail::ResolvedFieldArg>;

// Two invocations conflict when they share a field and at least one writes it.
bool invocations_conflict(const ResolvedArgs& a, const ResolvedArgs& b) {
    for (const auto& fa : a) {
        for (const auto& fb : b) {
            if (fb.field.value != fa.field.value) continue;
            if (writes(fa.access) || writes(fb.access)) return true;
        }
    }
    return false;
}

void append_unique(std::vector<cl_event>& out, const std::vector<cl_event>& events) {
    for (cl_event ev : events) {
        if (ev != nullptr && std::find(out.begin(), out.end(), ev) == out.end()) out.push_back(ev);
    }
}

} // namespace

void Runtime::Impl::prune_micro_partitions_for_halos(std::size_t max_halo_width) {
    if (max_halo_width == 0 || partitions_.size() < 2 || !partition_.has_value()) return;
    if (partition_generation_ == verified_halo_generation_ &&
        max_halo_width <= verified_safe_halo_width_) {
        return;
    }

    auto has_unsafe_micro = [&](const std::vector<DevicePartition>& parts) {
        std::size_t active = 0;
        for (const DevicePartition& p : parts) {
            if (p.element_count > 0) ++active;
        }
        if (active < 2) return false;
        for (const DevicePartition& p : parts) {
            if (p.element_count > 0 && p.element_count < max_halo_width) return true;
        }
        return false;
    };

    std::vector<DevicePartition> projected = partitions_;
    std::vector<float> new_cum;
    for (std::size_t pass = 0; pass < partitions_.size() && has_unsafe_micro(projected); ++pass) {
        std::vector<std::size_t> counts;
        counts.reserve(projected.size());
        for (const DevicePartition& p : projected) counts.push_back(p.element_count);

        for (std::size_t p = 0; p < counts.size(); ++p) {
            if (counts[p] == 0 || counts[p] >= max_halo_width) continue;
            std::size_t recipient = counts.size();
            for (std::size_t q = p; q > 0; --q) {
                if (counts[q - 1] > 0) {
                    recipient = q - 1;
                    break;
                }
            }
            if (recipient == counts.size()) {
                for (std::size_t q = p + 1; q < counts.size(); ++q) {
                    if (counts[q] > 0) {
                        recipient = q;
                        break;
                    }
                }
            }
            if (recipient == counts.size()) break;
            counts[recipient] += counts[p];
            counts[p] = 0;
        }

        new_cum.resize(counts.size());
        std::size_t covered = 0;
        for (std::size_t p = 0; p < counts.size(); ++p) {
            covered += counts[p];
            new_cum[p] = static_cast<float>(
                static_cast<double>(covered) / static_cast<double>(partition_->global_elements));
        }
        new_cum.back() = 1.0f;
        projected = partitions_from_loads(new_cum, /*allow_empty=*/true);
    }

    const int local_invalid =
        (projected.size() != partitions_.size() || has_unsafe_micro(projected)) ? 1 : 0;
    const int local_rebalance =
        (!local_invalid && !detail::same_partition_layout(partitions_, projected)) ? 1 : 0;
    const int local_state[2] = {local_invalid, local_rebalance};
    int min_state[2] = {};
    int max_state[2] = {};
    {
        PhaseTimer mpi_timer(*this, Phase::mpi_balance);
        detail::check_mpi(
            MPI_Allreduce(local_state, min_state, 2, MPI_INT, MPI_MIN, comm_),
            "MPI_Allreduce(halo state minimum)");
        detail::check_mpi(
            MPI_Allreduce(local_state, max_state, 2, MPI_INT, MPI_MAX, comm_),
            "MPI_Allreduce(halo state maximum)");
    }
    if (max_state[0] != 0) {
        throw Error("execute(): halo partitions cannot satisfy the minimum width");
    }
    if (min_state[1] != max_state[1]) {
        throw Error("execute(): inconsistent halo partitions across ranks");
    }
    if (local_rebalance != 0) {
        rebalance_to(new_cum);
    }
    verified_halo_generation_ = partition_generation_;
    verified_safe_halo_width_ = max_halo_width;
}

void Runtime::Impl::execute(const ExecutionStep& step) {
    const bool simulated_step =
        step.invocations.empty() && simulated_devices_ && devices_discovered_;
    if (step.invocations.empty() && !simulated_step) return;
    if (!report_step_) report_step_ = step;
    if (!run_header_printed_) print_run_header(step);
    PhaseTimer timer(*this, Phase::launch);

    std::size_t max_halo_width = 0;
    for (const HaloSpec& hs : step.halos) {
        if (!hs.fields.empty() && hs.width_elements > max_halo_width) {
            max_halo_width = hs.width_elements;
        }
    }
    if (max_halo_width > 0) {
        prune_micro_partitions_for_halos(max_halo_width);
    }

    std::vector<ResolvedArgs> fields;
    fields.reserve(step.invocations.size());
    for (const KernelInvocation& ki : step.invocations) {
        fields.push_back(resolve_field_args(ki, step));
        validate_invocation(ki, fields.back());
    }
    const std::vector<std::size_t> queues = assign_queues(fields);

    for (std::size_t i = 0; i < step.invocations.size(); ++i) {
        run_invocation(step.invocations[i], fields[i], queues[i], step.halo_sync);
    }

    ++iteration_counter_;
    const std::size_t decisions_before = balance_log_.size();
    if (step.balance.mode != BalanceMode::off) {
        maybe_balance_after_step(step);
        if (max_halo_width > 0) {
            prune_micro_partitions_for_halos(max_halo_width);
        }
    }

    // Statistics of the interval since the previous one: every
    // statistics_interval_ iterations (or the report sample interval) and
    // after every balancing decision (the same iterations on every rank),
    // whatever the balancing policy. In BalanceMode::adaptive with automatic
    // report sampling (statistics_interval_ == 0 and execution_report_interval_ == 0),
    // samples align strictly to lockstep balancing decisions to avoid injecting
    // unaligned fixed-modulus pipeline drains. Printed only when the statistics are on.
    if (statistics_interval_ > 0 || !execution_report_path_.empty()) {
        const std::size_t it = iteration_counter_ - timing_start_iteration_;
        const bool decision = balance_log_.size() != decisions_before;
        const bool adaptive_auto_report =
            statistics_interval_ == 0 && execution_report_interval_ == 0 &&
            step.balance.mode == BalanceMode::adaptive;
        const bool scheduled =
            !adaptive_auto_report &&
            (it % static_cast<std::size_t>(sample_interval(step)) == 0);
        if ((scheduled || decision) && it != last_statistics_iteration_) {
            const char* trigger =
                decision ? (balance_log_.back().warmup_probe ? "warm-up probe" : "balancing") : "interval";
            if (statistics_interval_ > 0) {
                print_statistics(trigger);
            } else {
                record_sample(trigger);
            }
        }
    }

    if (step.synchronize_at_end) {
        PhaseTimer sync_timer(*this, Phase::device_wait);
        synchronize_all_local_devices(false);
    }
}

// Access and halo of every field argument (see FieldArg for the defaults).
std::vector<detail::ResolvedFieldArg> Runtime::Impl::resolve_field_args(const KernelInvocation& ki,
                                                                                const ExecutionStep& step) const {
    std::vector<ResolvedFieldArg> out;
    for (const auto& item : ki.binding.args) {
        const FieldArg* fa = std::get_if<FieldArg>(&item.second);
        if (fa == nullptr) continue;

        auto it = fields_.find(fa->field.value);
        if (it == fields_.end()) {
            throw Error("execute(" + step.name + "): unknown field in kernel argument " + std::to_string(item.first));
        }
        const bool replicated = it->second.spec.redistribution != RedistributionDependency::proportional;

        std::size_t halo = 0;
        for (const HaloSpec& hs : step.halos) {
            for (FieldHandle h : hs.fields) {
                if (h.value == fa->field.value) halo = std::max(halo, hs.width_elements);
            }
        }

        ResolvedFieldArg r;
        r.field = fa->field;
        r.access = fa->access ? *fa->access : ((replicated || halo > 0) ? Access::read : Access::read_write);
        if (r.access == Access::read_write && halo > 0) {
            throw Error("execute(" + step.name + "): field '" + it->second.spec.name +
                        "' is in a halo exchange and is read_write in kernel argument " +
                        std::to_string(item.first) +
                        ": a kernel cannot read the neighbours of a field it overwrites; use two buffers");
        }
        r.halo = (r.access == Access::read) ? halo : 0;
        out.push_back(r);
    }
    return out;
}

void Runtime::Impl::validate_invocation(const KernelInvocation& ki, const ResolvedArgs& fields) const {
    auto kit = kernels_.find(ki.binding.kernel.value);
    if (kit == kernels_.end()) throw Error("execute(): unknown kernel");
    const std::string& kernel_name = kit->second.spec.entry_point;

    if (ki.geometry.global_size != 0 && partition_.has_value() &&
        ki.geometry.global_size != partition_->global_elements) {
        throw Error("execute(): kernel '" + kernel_name + "': LaunchGeometry::global_size must be 0 or " +
                    std::to_string(partition_->global_elements) +
                    " (the elements of the partition; each device runs its own part)");
    }

    for (const ResolvedFieldArg& fa : fields) {
        const FieldSpec& spec = fields_.at(fa.field.value).spec;
        if (spec.redistribution != RedistributionDependency::proportional && writes(fa.access)) {
            throw Error("execute(): kernel '" + kernel_name + "': field '" + spec.name +
                        "' is replicated on every device and cannot be " + access_name(fa.access));
        }
        // Reading neighbours of a field that the same kernel writes would
        // depend on the order the devices run; use two buffers instead.
        if (fa.halo == 0) continue;
        for (const ResolvedFieldArg& fb : fields) {
            if (fb.field.value == fa.field.value && writes(fb.access)) {
                throw Error("execute(): kernel '" + kernel_name + "': field '" + spec.name +
                            "' is read with a halo and written by the same kernel; use two buffers");
            }
        }
    }
}

// Kernels that depend on an earlier kernel of the step share its queue (the
// chain runs in order); independent kernels start on the next free queue.
// Dependencies across queues are still enforced by events.
std::vector<std::size_t> Runtime::Impl::assign_queues(const std::vector<ResolvedArgs>& fields) const {
    std::vector<std::size_t> queue(fields.size(), 0);
    std::size_t next_free = 0;
    for (std::size_t i = 0; i < fields.size(); ++i) {
        std::optional<std::size_t> parent;
        for (std::size_t j = 0; j < i; ++j) {
            if (invocations_conflict(fields[i], fields[j])) parent = j;
        }
        queue[i] = parent ? queue[*parent] : next_free++;
    }
    return queue;
}

void Runtime::Impl::run_invocation(const KernelInvocation& ki, const ResolvedArgs& fields, std::size_t queue_slot,
                                   HaloSync sync) {
    detail::RegisteredKernel& rk = kernels_.at(ki.binding.kernel.value);

    // Halos this kernel reads that are out of date (one entry per field).
    std::vector<std::pair<FieldHandle, std::size_t>> stale;
    if (partitions_.size() > 1) {
        for (const ResolvedFieldArg& fa : fields) {
            if (fa.halo == 0) continue;
            if (fields_.at(fa.field.value).valid_halo >= fa.halo) continue;

            auto it = std::find_if(stale.begin(), stale.end(),
                                   [&](const auto& s) { return s.first.value == fa.field.value; });
            if (it == stale.end()) stale.emplace_back(fa.field, fa.halo);
            else it->second = std::max(it->second, fa.halo);
        }
    }

    if (simulated_devices_) {
        if (!stale.empty() && sync == HaloSync::global) {
            wait_before_halo_exchange(sync);
        }
    } else if (stale.empty()) {
        run_full_phase(rk, ki, fields, queue_slot);
    } else {
        std::size_t halo = 0;
        for (const auto& s : stale) halo = std::max(halo, s.second);

        run_interior_phase(rk, ki, fields, queue_slot, halo);
        wait_before_halo_exchange(sync);
        exchange_halo_set(stale);
        run_border_phase(rk, ki, fields, queue_slot, halo);
    }

    // Written fields: their neighbours' copies are now out of date.
    for (const ResolvedFieldArg& fa : fields) {
        if (writes(fa.access)) fields_.at(fa.field.value).valid_halo = 0;
    }
}

void Runtime::Impl::wait_before_halo_exchange(HaloSync sync) {
    if (sync == HaloSync::overlap) return;
    {
        PhaseTimer timer(*this, Phase::device_wait);
        synchronize_all_local_devices(false);
    }
    if (sync == HaloSync::global) {
        PhaseTimer timer(*this, Phase::mpi_sync);
        detail::check_mpi(MPI_Barrier(comm_), "MPI_Barrier(halo sync)");
    }
}

// ---------------------------------------------------------------------------
// Phases: full, interior and border launches over this rank's partitions
// ---------------------------------------------------------------------------

void Runtime::Impl::run_full_phase(detail::RegisteredKernel& rk, const KernelInvocation& ki,
                                   const ResolvedArgs& fields, std::size_t queue_slot) {
    for (const DevicePartition& dp : partitions_) {
        if (dp.owning_rank != rank_ || dp.local_index < 0 || dp.element_count == 0) continue;
        const std::size_t d = static_cast<std::size_t>(dp.local_index);
        cl_kernel kernel = rk.kernels_per_local_device[d];
        bind_kernel_args(d, kernel, ki.binding);
        enqueue_range(d, kernel, ki, fields, queue_slot, LaunchPart::full, dp.global_offset, dp.element_count);
    }
}

// Elements that do not need neighbour data: [offset + halo, end - halo).
void Runtime::Impl::run_interior_phase(detail::RegisteredKernel& rk, const KernelInvocation& ki,
                                       const ResolvedArgs& fields, std::size_t queue_slot, std::size_t halo) {
    for (const DevicePartition& dp : partitions_) {
        if (dp.owning_rank != rank_ || dp.local_index < 0 || dp.element_count <= 2 * halo) continue;
        const std::size_t d = static_cast<std::size_t>(dp.local_index);
        cl_kernel kernel = rk.kernels_per_local_device[d];
        bind_kernel_args(d, kernel, ki.binding);
        enqueue_range(d, kernel, ki, fields, queue_slot, LaunchPart::interior, dp.global_offset + halo,
                      dp.element_count - 2 * halo);
    }
}

// The first and last `halo` elements (small partitions are all border).
void Runtime::Impl::run_border_phase(detail::RegisteredKernel& rk, const KernelInvocation& ki,
                                     const ResolvedArgs& fields, std::size_t queue_slot, std::size_t halo) {
    for (const DevicePartition& dp : partitions_) {
        if (dp.owning_rank != rank_ || dp.local_index < 0 || dp.element_count == 0) continue;
        const std::size_t d = static_cast<std::size_t>(dp.local_index);
        cl_kernel kernel = rk.kernels_per_local_device[d];
        bind_kernel_args(d, kernel, ki.binding);

        const std::size_t left = std::min(halo, dp.element_count);
        const std::size_t right = (dp.element_count > halo) ? std::min(halo, dp.element_count - left) : 0;
        enqueue_range(d, kernel, ki, fields, queue_slot, LaunchPart::border, dp.global_offset, left);
        enqueue_range(d, kernel, ki, fields, queue_slot, LaunchPart::border,
                      dp.global_offset + dp.element_count - right, right);
    }
}

// Work-group size for launches without LaunchGeometry::local_size.
//
// Without a local size, an OpenCL 1.x driver must pick one that divides the
// number of work-items exactly, so a range of awkward size (e.g. 2 x a prime)
// would run in work-groups of 1 or 2 items. The runtime instead chooses the
// size once per kernel and device: the largest multiple of the preferred
// multiple up to 256 and to the kernel's limit.
std::size_t Runtime::Impl::default_group_size(const KernelInvocation& ki, std::size_t d, cl_kernel kernel) {
    detail::RegisteredKernel& rk = kernels_.at(ki.binding.kernel.value);
    if (rk.group_size_per_local_device.size() != local_devices_.size()) {
        rk.group_size_per_local_device.assign(local_devices_.size(), 0);
    }
    std::size_t& size = rk.group_size_per_local_device[d];
    if (size != 0) return size;

    std::size_t max_size = 0;
    std::size_t multiple = 0;
    const cl_device_id dev = local_devices_[d].device;
    if (clGetKernelWorkGroupInfo(kernel, dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof(max_size), &max_size, nullptr) !=
            CL_SUCCESS || max_size == 0) {
        max_size = 1;
    }
    if (clGetKernelWorkGroupInfo(kernel, dev, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, sizeof(multiple),
                                 &multiple, nullptr) != CL_SUCCESS || multiple == 0) {
        multiple = 1;
    }
    const std::size_t limit = std::min<std::size_t>(256, max_size);
    size = (limit >= multiple) ? (limit / multiple) * multiple : limit;
    if (size == 0) size = 1;
    return size;
}

void Runtime::Impl::enqueue_range(std::size_t d, cl_kernel kernel, const KernelInvocation& ki,
                                  const ResolvedArgs& fields, std::size_t queue_slot, LaunchPart part,
                                  std::size_t offset, std::size_t count) {
    if (count == 0) return;

    const std::vector<cl_event> deps = field_dependencies_for_binding(fields, d, part);
    const std::vector<cl_command_queue>& queues = local_devices_[d].kernel_queues;
    cl_command_queue queue = queues[queue_slot % queues.size()];
    const char* what = part == LaunchPart::full       ? "clEnqueueNDRangeKernel(full)"
                       : part == LaunchPart::interior ? "clEnqueueNDRangeKernel(interior)"
                                                      : "clEnqueueNDRangeKernel(border)";

    // The events are recorded only after every launch: recording releases
    // the previous writers/readers, which `deps` still refers to.
    detail::ScopedEvent events[2];
    int launched = 0;
    auto launch = [&](std::size_t first, std::size_t items, const std::size_t* lws) {
        const std::size_t gwo = first + ki.geometry.global_offset;
        detail::check_cl(clEnqueueNDRangeKernel(queue, kernel, 1, &gwo, &items, lws,
                                                static_cast<cl_uint>(deps.size()),
                                                deps.empty() ? nullptr : deps.data(), events[launched].out_ptr()),
                         what);
        ++launched;
    };

    if (ki.geometry.local_size) {
        const std::size_t lws = *ki.geometry.local_size;  // the application's choice
        launch(offset, count, &lws);
    } else {
        // Whole work-groups, then the remainder as a single smaller group.
        // Partition cuts are aligned to 256 elements whenever the granularity
        // allows it (Runtime::Impl::cut_unit), so the remainder is usually
        // empty except in the last partition and in halo borders.
        const std::size_t group = default_group_size(ki, d, kernel);
        const std::size_t bulk = (count / group) * group;
        const std::size_t rest = count - bulk;
        if (bulk > 0) launch(offset, bulk, &group);
        if (rest > 0) launch(offset + bulk, rest, &rest);
    }

    // Both launches are on the same in-order queue: the last one finishes last.
    for (int k = 0; k < launched; ++k) {
        cl_event ev = events[k].get();
        record_field_events(fields, d, part, ev);
        append_balance_window_kernel_events(d, ev, ki.binding.kernel.value);
    }
}

// Events a launch must wait for. The interior never touches the ghost
// region, so it does not wait for a halo exchange in progress.
std::vector<cl_event> Runtime::Impl::field_dependencies_for_binding(const ResolvedArgs& fields, std::size_t d,
                                                                    LaunchPart part) const {
    std::vector<cl_event> deps;
    for (const ResolvedFieldArg& fa : fields) {
        const detail::RegisteredField& rf = fields_.at(fa.field.value);
        append_unique(deps, rf.core[d].writers);
        if (writes(fa.access)) append_unique(deps, rf.core[d].readers);
        if (fa.halo > 0 && part != LaunchPart::interior) append_unique(deps, rf.ghost[d].writers);
    }
    return deps;
}

// Reads are recorded before writes, so a field passed twice ends as written.
void Runtime::Impl::record_field_events(const ResolvedArgs& fields, std::size_t d, LaunchPart part, cl_event ev) {
    for (const ResolvedFieldArg& fa : fields) {
        if (!reads(fa.access)) continue;
        detail::RegisteredField& rf = fields_.at(fa.field.value);
        set_field_read_event(rf.core[d], ev);
        if (fa.halo > 0 && part != LaunchPart::interior) set_field_read_event(rf.ghost[d], ev);
    }
    for (const ResolvedFieldArg& fa : fields) {
        if (writes(fa.access)) set_field_write_event(fields_.at(fa.field.value).core[d], ev);
    }
}

void Runtime::Impl::bind_kernel_args(std::size_t d, cl_kernel kernel, const KernelBinding& binding) {
    for (const auto& [index, arg] : binding.args) {
        if (const ScalarArg* sa = std::get_if<ScalarArg>(&arg)) {
            detail::check_cl(clSetKernelArg(kernel, index, sa->bytes.size(), sa->bytes.data()),
                             "clSetKernelArg(scalar)");
        } else {
            cl_mem mem = fields_.at(std::get<FieldArg>(arg).field.value).replicas[d];
            detail::check_cl(clSetKernelArg(kernel, index, sizeof(cl_mem), &mem), "clSetKernelArg(field)");
        }
    }
}

// ---------------------------------------------------------------------------
// Load balancing trigger
// ---------------------------------------------------------------------------

std::vector<FieldHandle> Runtime::Impl::fields_with_role(const ExecutionStep& step, StepFieldRole role) const {
    std::vector<FieldHandle> out;
    for (const StepFieldTag& tag : step.field_tags) {
        if (tag.role == role) out.push_back(tag.field);
    }
    return out;
}

std::vector<FieldHandle> Runtime::Impl::fields_used_by(const ExecutionStep& step) const {
    std::vector<FieldHandle> out;
    for (const KernelInvocation& ki : step.invocations) {
        for (const auto& item : ki.binding.args) {
            if (const FieldArg* fa = std::get_if<FieldArg>(&item.second)) out.push_back(fa->field);
        }
    }
    return unique_existing_proportional_fields(out);
}

namespace {

constexpr std::size_t kAdaptiveAutoWarmupSteps = 2; // one double-buffer structural cycle after discarding step 1
constexpr double kAdaptivePaybackEps = 1.0e-12;

std::size_t double_adaptive_window(std::size_t current,
                                   bool unbounded_total,
                                   std::size_t remaining_iterations) {
    constexpr std::size_t kHalfMax = std::numeric_limits<std::size_t>::max() / 2;
    const std::size_t base = std::max<std::size_t>(1, current);
    std::size_t next = (base <= kHalfMax) ? (base << 1) : std::numeric_limits<std::size_t>::max();
    if (!unbounded_total && remaining_iterations > 0) {
        next = std::min(next, remaining_iterations);
    }
    return std::max<std::size_t>(1, next);
}

} // namespace

// Schedule (iterations counted from the creation of the runtime):
//   warm-up probe at iteration `warmup` (if > 0): measures and adjusts the
//   division, but is not a balancing attempt;
//   attempts at multiples of `interval`: every one in dynamic modes, only the
//   first one in static modes; none at or after the last iteration.
//   adaptive mode replaces fixed intervals with lockstep AIMD scheduling:
//   early warm-up probe -> post-warmup polish (2 * warmup) -> geometric
//   backoff on no-op decisions (W <<= 1) -> reset to W_verify on migration.
// Each probe or attempt measures the iterations since the previous one.
void Runtime::Impl::maybe_balance_after_step(const ExecutionStep& step) {
    const AutoBalancePolicy& policy = step.balance;
    const std::size_t interval = static_cast<std::size_t>(std::max(1, policy.interval));
    const std::size_t warmup = static_cast<std::size_t>(std::max(0, policy.warmup));
    const std::size_t it = iteration_counter_;

    if (!balance_policy_) balance_policy_ = policy;

    const bool is_adaptive = policy.mode == BalanceMode::adaptive;
    const bool is_hierarchical = policy.mode == BalanceMode::hierarchical;
    const bool is_threshold = policy.mode == BalanceMode::dynamic_threshold ||
                              policy.mode == BalanceMode::static_threshold;
    const bool is_dynamic = is_adaptive || is_hierarchical ||
                            policy.mode == BalanceMode::dynamic_threshold ||
                            policy.mode == BalanceMode::dynamic_profiled;

    // Moving data for iterations that will not run is pointless.
    if (policy.total_iterations > 0 && it >= static_cast<std::size_t>(policy.total_iterations)) return;

    bool scheduled = false;
    bool probe = false;
    std::size_t adaptive_elapsed_window = 0;

    if (is_adaptive) {
        if (!adaptive_.schedule_initialized) {
            if (warmup > 0) {
                adaptive_.warmup_steps = warmup;
                adaptive_.window = warmup;
                adaptive_.last_check_iteration = 0;
                adaptive_.next_check_iteration = warmup;
                adaptive_.discard_cold_start_pending = false;
            } else {
                // Structural auto-warmup: discard cold-start iteration 1 timing overhead
                // without migrating, then probe after one full two-step double-buffer cycle.
                adaptive_.warmup_steps = kAdaptiveAutoWarmupSteps;
                adaptive_.window = kAdaptiveAutoWarmupSteps;
                adaptive_.last_check_iteration = 1;
                adaptive_.next_check_iteration = 1 + kAdaptiveAutoWarmupSteps;
                adaptive_.discard_cold_start_pending = true;
            }
            adaptive_.first_probe_done = false;
            adaptive_.coherence_horizon = 0;
            adaptive_.horizon_polish_skip = false;
            adaptive_.prev_shares.clear();
            adaptive_.schedule_initialized = true;
        }
        if (adaptive_.discard_cold_start_pending) {
            reset_balance_window_events();
            adaptive_.discard_cold_start_pending = false;
            adaptive_.last_check_iteration = it;
            adaptive_.next_check_iteration = it + adaptive_.warmup_steps;
            return;
        }
        adaptive_elapsed_window = it - adaptive_.last_check_iteration;
        scheduled = (it >= adaptive_.next_check_iteration);
        probe = scheduled && !adaptive_.first_probe_done;
        if (!scheduled) return;
        adaptive_.first_probe_done = true;
    } else {
        scheduled = (it % interval == 0) && (is_dynamic || !static_balance_attempted_);
        probe = !scheduled && warmup > 0 && it == warmup;
        if (!scheduled && !probe) return;
        if (scheduled && !is_dynamic) static_balance_attempted_ = true;
    }

    std::vector<FieldHandle> requested = fields_with_role(step, StepFieldRole::rebalance_source);
    if (requested.empty()) requested = fields_used_by(step);
    const std::vector<FieldHandle> fields = unique_existing_proportional_fields(requested);

    PhaseTimer timer(*this, Phase::balance);
    const double decision0 = decision_seconds_now();

    BalanceRecord record;
    record.iteration = it;
    record.warmup_probe = probe;
    record.policy = is_adaptive
        ? std::string("adaptive")
        : (is_hierarchical
               ? std::string("hierarchical")
               : std::string(is_dynamic ? "dynamic " : "static ") + (is_threshold ? "threshold" : "profiled"));
    record.algorithm = (policy.algorithm == BalanceAlgorithm::hwtopolb) ? "hwtopolb" : "erad";
    record.perturbation_factor =
        (policy.algorithm == BalanceAlgorithm::hwtopolb) ? policy.perturbation_factor : 0.0f;
    record.seed = policy.seed;
    record.power_budget_watts = policy.use_power_cap ? policy.power_budget_watts : 0.0;
    for (const DevicePartition& p : partitions_) record.elements_before.push_back(p.element_count);

    if (!is_adaptive) {
        validate_collective_balance_inputs(fields, "maybe_balance_after_step()");
    }
    if (is_hierarchical) {
        record.applied = maybe_rebalance_hierarchical(fields, policy, record);
    } else if (fields.empty()) {
        if (is_adaptive) {
            bool window_drained = false;
            collect_adaptive_times_and_validate(fields, "maybe_balance_after_step()", window_drained,
                                                /*collect_times=*/false);
            reset_balance_window_events(!window_drained);
        } else {
            reset_balance_window_events();
        }
        record.reason = "no proportional field to move";
    } else if (is_adaptive) {
        record.applied = maybe_rebalance_adaptive(fields, policy, record, adaptive_elapsed_window,
                                                  step.halos, step.halo_sync);
    } else {
        record.applied = is_threshold ? maybe_rebalance_from_timings(fields, policy, record)
                                      : maybe_rebalance_profiled(fields, policy, record);
    }

    if (is_adaptive) {
        adaptive_.last_check_iteration = it;
        const bool unbounded_total = (policy.total_iterations <= 0);
        const std::size_t remaining_iterations = unbounded_total
            ? std::numeric_limits<std::size_t>::max()
            : ((it < static_cast<std::size_t>(policy.total_iterations))
                   ? (static_cast<std::size_t>(policy.total_iterations) - it)
                   : 0);
        const std::size_t resume_window = std::max(adaptive_.window, adaptive_.pre_verify_window);
        if (record.applied && !adaptive_.last_was_rollback) {
            const double denom = std::max(kAdaptivePaybackEps, adaptive_.last_gain_per_iter);
            const double raw_payback = std::ceil(adaptive_.last_migration_cost / denom);
            if (adaptive_.last_was_hold_release) {
                const std::size_t upper =
                    std::max(adaptive_.warmup_steps, kAdaptiveAutoWarmupSteps);
                const std::size_t lower = std::min(kAdaptiveAutoWarmupSteps, upper);
                std::size_t payback_steps = upper;
                if (std::isfinite(raw_payback) && raw_payback < static_cast<double>(upper)) {
                    payback_steps =
                        std::max<std::size_t>(1, static_cast<std::size_t>(raw_payback));
                }
                const std::size_t verify_window = std::clamp(payback_steps, lower, upper);
                adaptive_.pre_verify_window =
                    (verify_window < resume_window) ? resume_window : 0;
                adaptive_.window = verify_window;
            } else if (adaptive_.last_needs_fast_verify) {
                adaptive_.pre_verify_window = 0;
                adaptive_.window = adaptive_.warmup_steps;
            } else {
                adaptive_.pre_verify_window = 0;
                const std::size_t upper = std::max(adaptive_.warmup_steps, resume_window);
                std::size_t payback_steps = upper;
                if (std::isfinite(raw_payback) && raw_payback < static_cast<double>(upper)) {
                    payback_steps =
                        std::max<std::size_t>(1, static_cast<std::size_t>(raw_payback));
                }
                adaptive_.window = std::clamp(payback_steps, adaptive_.warmup_steps, upper);
            }
        } else {
            adaptive_.window =
                double_adaptive_window(resume_window, unbounded_total, remaining_iterations);
            adaptive_.pre_verify_window = 0;
        }
        if (!unbounded_total && remaining_iterations > 0) {
            adaptive_.window = std::min(adaptive_.window, remaining_iterations);
        }
        adaptive_.window = std::max<std::size_t>(1, adaptive_.window);
        adaptive_.last_was_rollback = false;
        adaptive_.last_needs_fast_verify = false;
        adaptive_.last_was_hold_release = false;
        adaptive_.next_check_iteration = it + adaptive_.window;
    }

    for (const DevicePartition& p : partitions_) record.elements_after.push_back(p.element_count);
    record.decision_seconds = decision_seconds_now() - decision0;
    print_balance_interval_metrics(std::move(record));
}

// Keeps only registered, proportional fields; sorted and without duplicates.
std::vector<FieldHandle> Runtime::Impl::unique_existing_proportional_fields(
    const std::vector<FieldHandle>& input) const {
    std::vector<int> ids;
    for (FieldHandle fh : input) {
        auto it = fields_.find(fh.value);
        if (it != fields_.end() && it->second.spec.redistribution == RedistributionDependency::proportional) {
            ids.push_back(fh.value);
        }
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());

    std::vector<FieldHandle> out;
    for (int id : ids) out.push_back(FieldHandle{id});
    return out;
}

// Iterations between interval statistics: the statistics interval, else the
// report sample interval, else 1/20 of the iterations of the policy, else 100.
int Runtime::Impl::sample_interval(const ExecutionStep& step) const {
    if (statistics_interval_ > 0) return statistics_interval_;
    if (execution_report_interval_ > 0) return execution_report_interval_;
    if (step.balance.total_iterations > 0) return std::max(1, step.balance.total_iterations / 20);
    return 100;
}

} // namespace harmony
