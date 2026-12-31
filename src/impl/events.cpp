// Dependency tracking, kernel statistics and synchronization.

#include "runtime_impl.hpp"

#include <algorithm>

namespace harmony {

namespace {

// Kernel events kept per device before finished ones are collected.
constexpr std::size_t kHarvestThreshold = 256;
// Readers kept per tracker before finished ones are dropped.
constexpr std::size_t kReaderPruneThreshold = 32;

bool is_complete(cl_event ev) {
    cl_int status = CL_QUEUED;
    if (clGetEventInfo(ev, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(status), &status, nullptr) != CL_SUCCESS) {
        return false;
    }
    return status <= CL_COMPLETE;  // complete, or terminated with an error
}

} // namespace

// ---------------------------------------------------------------------------
// Access trackers
// ---------------------------------------------------------------------------

void Runtime::Impl::set_field_read_event(detail::AccessTracker& tracker, cl_event ev) {
    if (tracker.readers.size() >= kReaderPruneThreshold) {
        // Fields that are only read (e.g. coefficients) would grow forever.
        auto done = std::stable_partition(tracker.readers.begin(), tracker.readers.end(),
                                          [](cl_event e) { return !is_complete(e); });
        for (auto it = done; it != tracker.readers.end(); ++it) clReleaseEvent(*it);
        tracker.readers.erase(done, tracker.readers.end());
    }
    detail::check_cl(clRetainEvent(ev), "clRetainEvent(read)");
    tracker.readers.push_back(ev);
}

// The new writer waited for every previous writer and reader, so it replaces them.
void Runtime::Impl::set_field_write_event(detail::AccessTracker& tracker, cl_event ev) {
    detail::release_events(tracker.writers);
    detail::release_events(tracker.readers);
    detail::check_cl(clRetainEvent(ev), "clRetainEvent(write)");
    tracker.writers.push_back(ev);
}

void Runtime::Impl::release_tracked_field_events() {
    for (auto& kv : fields_) {
        for (detail::AccessTracker& t : kv.second.core) {
            detail::release_events(t.writers);
            detail::release_events(t.readers);
        }
        for (detail::AccessTracker& t : kv.second.ghost) {
            detail::release_events(t.writers);
            detail::release_events(t.readers);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel statistics and balance window
// ---------------------------------------------------------------------------

void Runtime::Impl::append_balance_window_kernel_events(std::size_t d, cl_event ev, int kernel) {
    if (ev == nullptr || d >= pending_kernel_events_.size()) return;
    detail::check_cl(clRetainEvent(ev), "clRetainEvent(kernel statistics)");
    detail::PendingCommand cmd;
    cmd.event = ev;
    cmd.enqueued = MPI_Wtime();
    cmd.kernel = kernel;
    pending_kernel_events_[d].push_back(cmd);
    if (pending_kernel_events_[d].size() >= kHarvestThreshold) update_balance_window_events(false);
}

void Runtime::Impl::track_transfer_event(std::size_t d, cl_event ev, CopyKind kind, std::size_t bytes) {
    if (ev == nullptr || d >= pending_transfer_events_.size()) return;
    detail::check_cl(clRetainEvent(ev), "clRetainEvent(transfer statistics)");
    detail::PendingCommand cmd;
    cmd.event = ev;
    cmd.enqueued = MPI_Wtime();
    cmd.copy = kind;
    cmd.bytes = bytes;
    pending_transfer_events_[d].push_back(cmd);
    if (pending_transfer_events_[d].size() >= kHarvestThreshold) update_balance_window_events(false);
}

// Moves finished commands into the counters of their device. With wait=true
// every pending command is waited for; otherwise each queue stops at its
// first command still running. Each interval is added to the nested unions it
// belongs to (see detail::DeviceActivity), and to the statistics of its
// kernel or kind of copy.
void Runtime::Impl::update_balance_window_events(bool wait) {
    if (wait) {
        for (detail::LocalDevice& ld : local_devices_) {
            for (cl_command_queue q : ld.kernel_queues) {
                if (q != nullptr) detail::check_cl(clFlush(q), "clFlush(statistics kernel queue)");
            }
            if (ld.transfer_queue != nullptr) {
                detail::check_cl(clFlush(ld.transfer_queue), "clFlush(statistics transfer queue)");
            }
        }
    }

    struct Interval {
        double start;
        double end;
        int category;  // first union of the command
    };
    std::vector<Interval> done;

    for (std::size_t d = 0; d < pending_kernel_events_.size(); ++d) {
        done.clear();
        detail::DeviceActivity& act = activity_[d];

        auto harvest = [&](std::deque<detail::PendingCommand>& pending) {
            while (!pending.empty()) {
                detail::PendingCommand& cmd = pending.front();
                if (wait) {
                    detail::check_cl(clWaitForEvents(1, &cmd.event), "clWaitForEvents(statistics)");
                } else if (!is_complete(cmd.event)) {
                    break;
                }
                const double seen = MPI_Wtime();  // the command had finished by now
                double queued = 0.0, start = 0.0, end = 0.0;
                if (detail::event_times(cmd.event, queued, start, end)) {
                    // A command ends before the host sees it finished: the
                    // largest end - seen is the best lower bound of the offset
                    // between the device and host clocks.
                    const double offset = end - seen;
                    if (!act.has_clock_offset || offset > act.clock_offset) act.clock_offset = offset;
                    act.has_clock_offset = true;
                    const double duration = end - start;
                    const double in_queue = std::max(0.0, start - queued);
                    ++act.commands;
                    act.queue_seconds += in_queue;
                    act.queue_max_seconds = std::max(act.queue_max_seconds, in_queue);
                    act.queue_max_interval_seconds = std::max(act.queue_max_interval_seconds, in_queue);
                    if (cmd.kernel >= 0) {
                        const std::size_t k = static_cast<std::size_t>(cmd.kernel);
                        if (act.kernel_launches.size() <= k) {
                            act.kernel_launches.resize(k + 1, 0);
                            act.kernel_seconds.resize(k + 1, 0.0);
                        }
                        ++act.kernel_launches[k];
                        act.kernel_seconds[k] += duration;
                        done.push_back({start, end, 0});
                    } else {
                        const std::size_t c = static_cast<std::size_t>(cmd.copy);
                        ++act.copy_count[c];
                        act.copy_bytes[c] += cmd.bytes;
                        act.copy_seconds[c] += duration;
                        done.push_back({start, end, detail::copy_category(cmd.copy)});
                    }
                }
                clReleaseEvent(cmd.event);
                pending.pop_front();
            }
        };
        harvest(pending_kernel_events_[d]);
        harvest(pending_transfer_events_[d]);
        std::sort(done.begin(), done.end(), [](const Interval& a, const Interval& b) { return a.start < b.start; });

        for (const Interval& it : done) {
            for (int u = it.category; u < detail::DeviceActivity::kUnions; ++u) {
                const double from = std::max(it.start, act.until[u]);
                if (it.end > from) {
                    act.total[u] += it.end - from;
                    act.window[u] += it.end - from;
                }
                act.until[u] = std::max(act.until[u], it.end);
            }
        }

        // Idle time by host phase, up to the earliest moment a command still
        // pending could have started (its enqueue), or now.
        if (phase_log_active_) {
            for (const Interval& it : done) act.busy_host.emplace_back(it.start - act.clock_offset, it.end - act.clock_offset);
            double horizon = MPI_Wtime();
            if (!pending_kernel_events_[d].empty()) horizon = std::min(horizon, pending_kernel_events_[d].front().enqueued);
            if (!pending_transfer_events_[d].empty()) {
                horizon = std::min(horizon, pending_transfer_events_[d].front().enqueued);
            }
            attribute_idle(d, horizon);
        }
    }
}

void Runtime::Impl::reset_balance_window_events(bool wait_for_events) {
    if (wait_for_events) {
        PhaseTimer timer(*this, Phase::device_wait);
        update_balance_window_events(true);
    }
    for (detail::DeviceActivity& act : activity_) act.window.fill(0.0);
    balance_window_start_iteration_ = iteration_counter_;
    balance_window_start_time_ = MPI_Wtime();
}

// Busy seconds per local device since the window started (writes into reusable buffer).
// When elapsed_with_halo is non-null, also records window[1] (kernel + halo union).
void Runtime::Impl::fill_balance_window_elapsed_local(std::vector<double>& elapsed,
                                                      std::vector<double>* elapsed_with_halo) {
    {
        PhaseTimer timer(*this, Phase::device_wait);
        update_balance_window_events(true);
    }
    elapsed.resize(activity_.size());
    if (elapsed_with_halo != nullptr) {
        elapsed_with_halo->resize(activity_.size());
    }
    for (std::size_t d = 0; d < activity_.size(); ++d) {
        elapsed[d] = activity_[d].window[0];
        if (elapsed_with_halo != nullptr) {
            (*elapsed_with_halo)[d] = std::max(activity_[d].window[0], activity_[d].window[1]);
        }
    }
    update_device_timings(elapsed);
}

std::vector<double> Runtime::Impl::compute_balance_window_elapsed_local() {
    std::vector<double> elapsed;
    fill_balance_window_elapsed_local(elapsed);
    return elapsed;
}

void Runtime::Impl::update_device_timings(const std::vector<double>& elapsed_local) {
    if (device_timings_.size() != elapsed_local.size()) {
        device_timings_.assign(elapsed_local.size(), DeviceTiming{});
    }
    for (std::size_t d = 0; d < elapsed_local.size(); ++d) {
        DeviceTiming& dt = device_timings_[d];
        dt.kernel_seconds_last = elapsed_local[d];
        dt.kernel_seconds_avg =
            (dt.kernel_seconds_avg * static_cast<double>(dt.samples) + elapsed_local[d]) /
            static_cast<double>(dt.samples + 1);
        ++dt.samples;
    }
}

// ---------------------------------------------------------------------------
// Synchronization
// ---------------------------------------------------------------------------

void Runtime::Impl::synchronize(bool force_finish) {
    synchronize_untimed(force_finish);
}

// Waiting for the devices and the barrier are charged to their own phases,
// inside whatever phase called this.
void Runtime::Impl::synchronize_untimed(bool force_finish) {
    {
        PhaseTimer timer(*this, Phase::device_wait);
        synchronize_all_local_devices(force_finish);
    }
    PhaseTimer timer(*this, Phase::mpi_sync);
    detail::check_mpi(MPI_Barrier(comm_), "MPI_Barrier(synchronize)");
}

// Waits for every command already submitted to the local queues.
// force_finish uses clFinish; otherwise a marker is enqueued and awaited.
void Runtime::Impl::synchronize_all_local_devices(bool force_finish) {
    std::vector<cl_command_queue> queues;
    for (detail::LocalDevice& ld : local_devices_) {
        for (cl_command_queue q : ld.kernel_queues) queues.push_back(q);
        queues.push_back(ld.transfer_queue);
    }

    if (force_finish) {
        for (cl_command_queue q : queues) {
            if (q != nullptr) detail::check_cl(clFinish(q), "clFinish");
        }
    } else {
        detail::ScopedEventList markers;
        markers.reserve(queues.size());
        for (cl_command_queue q : queues) {
            if (q == nullptr) continue;
            detail::ScopedEvent ev;
#if CL_TARGET_OPENCL_VERSION >= 120
            detail::check_cl(clEnqueueMarkerWithWaitList(q, 0, nullptr, ev.out_ptr()), "enqueue marker");
#else
            detail::check_cl(clEnqueueMarker(q, ev.out_ptr()), "enqueue marker");
#endif
            markers.push_back(std::move(ev));
            detail::check_cl(clFlush(q), "clFlush(queue marker)");
        }
        for (detail::ScopedEvent& ev : markers) {
            if (!ev) continue;
            cl_event raw = ev.get();
            detail::check_cl(clWaitForEvents(1, &raw), "clWaitForEvents(queue marker)");
            ev.reset();
        }
    }

    release_tracked_field_events();
    update_balance_window_events(false);  // everything is finished: collects all
}

} // namespace harmony
