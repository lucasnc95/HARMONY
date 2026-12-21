// Behavioral tests for full-path PCIe+MPI migration cost, per-field sync
// latency, deterministic simulated migration duration, and online EWMA
// self-calibration on the public harmony::Runtime facade.

#include "harmony/runtime.hpp"

#include <mpi.h>

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

double parse_cost_seconds(const std::string& reason) {
    const std::string key = "cost ";
    const std::size_t pos = reason.find(key);
    assert(pos != std::string::npos);
    std::istringstream iss(reason.substr(pos + key.size()));
    double value = 0.0;
    std::string unit;
    assert(iss >> value >> unit);
    if (unit == "s") return value;
    if (unit == "ms") return value * 1.0e-3;
    if (unit == "us") return value * 1.0e-6;
    assert(false && "unexpected time unit in balance record reason");
    return 0.0;
}

void test_single_rank_pcie_cost_rejects_spurious_migration(int argc, char** argv) {
    int comm_size = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);
    if (comm_size != 1) return;

    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(2);

    // 16M floats = 64 MiB total (32 MiB per device).
    constexpr std::size_t kElems = 16ull * 1024ull * 1024ull;
    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    // Small imbalance with only 4 iterations left: expected gain ~0.20 ms.
    // Moving ~0.25% of 64 MiB (~167 KiB) intra-rank over PCIe + sync latency
    // must have a strictly positive cost exceeding ~0.20 ms, rejecting migration.
    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::dynamic_profiled;
    policy.interval = 1;
    policy.warmup = 0;
    policy.total_iterations = 5;

    auto step = rt.step("single_rank_pcie")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.set_simulated_times({0.0100, 0.0101});
    rt.start_timing();
    rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 1);
    const double cost_s = parse_cost_seconds(report.balance[0].reason);
    std::cout << "  [single_rank_pcie] reason='" << report.balance[0].reason
              << "' applied=" << report.balance[0].applied << " cost_s=" << cost_s << "\n";
    assert(cost_s > 0.0);
    assert(!report.balance[0].applied);
    assert(rt.partitions()[0].element_count == kElems / 2);
    assert(rt.partitions()[1].element_count == kElems / 2);
}

void test_simulated_migration_seconds_and_online_ewma_calibration(int argc, char** argv) {
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(2);

    constexpr std::size_t kElems = 10240;
    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::dynamic_profiled;
    policy.interval = 2;
    policy.warmup = 1;
    policy.total_iterations = 30;
    policy.profiling_file = "";

    auto step = rt.step("online_ewma")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    // Warm-up migration at iteration 1 with injected 500 ms transfer duration.
    // Prior to the first observed transfer, default cost is ~0.11 ms << 190 ms gain.
    rt.set_simulated_times({0.01, 0.03});
    rt.set_simulated_migration_seconds(0.500);
    rt.start_timing();
    rt.execute(step);  // iter 1 (warm-up probe)
    assert(rt.partitions()[0].element_count == 7680);
    assert(rt.partitions()[1].element_count == 2560);

    // Reset back to equal layout with the same 500 ms duration for this volume.
    rt.rebalance_to({0.5f, 1.0f});
    assert(rt.partitions()[0].element_count == 5120);

    // Iteration 2: gain is 18 * 10 ms = 180 ms <= calibrated cost ~500 ms -> rejected.
    rt.execute(step);  // iter 2
    assert(rt.partitions()[0].element_count == 5120);

    // Now feed two fast transfers (2 ms) of the exact same volume (10 KiB).
    // EWMA must move smoothly between 500 ms and 2 ms (neither stuck nor instantly reset).
    rt.set_simulated_migration_seconds(0.002);
    rt.rebalance_to({0.75f, 1.0f});
    rt.rebalance_to({0.5f, 1.0f});

    rt.execute(step);  // iter 3 (non-check)
    rt.execute(step);  // iter 4 (check: 16 * 10 ms = 160 ms gain > damped EWMA cost < 160 ms)
    assert(rt.partitions()[0].element_count == 7680);

    // Clearing the hook restores wall-clock migration timing.
    rt.clear_simulated_migration_seconds();
    rt.rebalance_to({0.5f, 1.0f});
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() >= 7);
    assert(report.balance[0].warmup_probe);
    assert(report.balance[0].applied);
    assert(std::fabs(report.balance[0].migration_seconds - 0.500) < 1e-12);

    // Record 2 is the rejected iter-2 profiled attempt.
    assert(!report.balance[2].applied);
    const double calibrated_cost = parse_cost_seconds(report.balance[2].reason);
    assert(std::fabs(calibrated_cost - 0.500) < 0.02);

    // Record 5 is the accepted iter-4 profiled attempt after two fast EWMA samples.
    assert(report.balance[5].applied);
    const double ewma_cost = parse_cost_seconds(report.balance[5].reason);
    assert(ewma_cost > 0.002 && ewma_cost < 0.450);

    // Final manual rebalance used real wall-clock timing rather than the cleared 0.500 s sentinel.
    const double wall_mig_s = report.balance.back().migration_seconds;
    assert(std::isfinite(wall_mig_s) && wall_mig_s >= 0.0 && wall_mig_s < 0.400);

    if (rank == 0) {
        std::cout << "  [online_ewma] warmup_cost=" << parse_cost_seconds(report.balance[0].reason)
                  << " calibrated=" << calibrated_cost << " ewma=" << ewma_cost << "\n";
    }
}

void test_multirank_hybrid_bottleneck_and_field_sync_latency(int argc, char** argv) {
    int comm_size = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);
    if (comm_size != 1) return;

    // Part A: Hybrid 2-rank / 4-device bottleneck path (rank 0 MPI rx + local PCIe).
    {
        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        rt.set_simulated_ranks_for_testing(2);
        rt.set_simulated_devices_count(4);

        // 40M floats = 160 MB (40 MB per device across 2 ranks).
        constexpr std::size_t kElems = 40000000ull;
        rt.set_partition({kElems, 1, sizeof(float), 1});
        auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                      nullptr, harmony::RedistributionDependency::proportional});

        harmony::AutoBalancePolicy policy;
        policy.mode = harmony::BalanceMode::static_profiled;
        policy.interval = 1;
        policy.warmup = 0;
        policy.total_iterations = 2;

        auto step = rt.step("hybrid_bottleneck")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        // New layout: dev0=16M, dev1=8M, dev2=8M, dev3=8M.
        // Rank 0 touches: 6M local PCIe (dev1->dev0) + 4M MPI rx (dev2->dev1) = 10M floats = 40 MB.
        // Rank 1 touches: 4M MPI tx (dev2->dev1) + 2M local PCIe (dev3->dev2) = 6M floats = 24 MB.
        // An MPI-recv-only model would only count 4M floats = 16 MB (~16 ms).
        rt.set_simulated_times({0.01, 0.02, 0.02, 0.02});
        rt.start_timing();
        rt.execute(step);
        rt.stop_timing();

        const auto report = rt.timing_report();
        assert(report.balance.size() == 1);
        const double cost_s = parse_cost_seconds(report.balance[0].reason);
        std::cout << "  [hybrid_bottleneck] reason='" << report.balance[0].reason
                  << "' cost_s=" << cost_s << "\n";
        assert(cost_s > 0.035);
    }

    // Part B: Per-field synchronization latency increases cost when moving the
    // same total bytes across multiple proportional fields.
    auto run_with_fields = [&](int num_fields) -> double {
        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        rt.set_simulated_devices_count(2);

        const std::size_t elems_per_field = 10240ull / static_cast<std::size_t>(num_fields);
        rt.set_partition({elems_per_field, 1, sizeof(float), 1});

        auto sb = rt.step("field_sync");
        harmony::AutoBalancePolicy policy;
        policy.mode = harmony::BalanceMode::static_profiled;
        policy.interval = 1;
        policy.warmup = 0;
        policy.total_iterations = 2;
        sb.with_balance(policy);
        for (int i = 0; i < num_fields; ++i) {
            auto f = rt.create_field({"f" + std::to_string(i), elems_per_field, 1, sizeof(float),
                                      harmony::BufferUsage::read_write, nullptr,
                                      harmony::RedistributionDependency::proportional});
            sb.tag_field(f, harmony::StepFieldRole::rebalance_source);
        }
        auto step = sb.build();

        rt.set_simulated_times({0.01, 0.03});
        rt.start_timing();
        rt.execute(step);
        rt.stop_timing();
        const auto report = rt.timing_report();
        assert(report.balance.size() == 1);
        return parse_cost_seconds(report.balance[0].reason);
    };

    const double cost_1field = run_with_fields(1);
    const double cost_2fields = run_with_fields(2);
    std::cout << "  [field_sync] cost_1field=" << cost_1field << " cost_2fields=" << cost_2fields << "\n";
    assert(cost_2fields > cost_1field);
}

void test_ewma_intercept_recovers_upward_after_fast_sample(int argc, char** argv) {
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(2);

    constexpr std::size_t kElems = 100000;
    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::dynamic_profiled;
    policy.interval = 1;
    policy.warmup = 0;
    policy.total_iterations = 10;
    policy.profiling_file = "";

    auto step = rt.step("ewma_intercept_recovery")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // Sample 1: tiny fast transfer (10 us) clamps sync_cap = 1 us -> migration_sync_latency_ = 1 us.
    rt.set_simulated_migration_seconds(1.0e-5);
    rt.rebalance_to({0.75f, 1.0f});

    // Samples 2-5: slower transfers (1 ms) allow sync_cap = 100 us so the EWMA intercept
    // must recover upward toward 100 us instead of remaining latched at 1 us.
    rt.set_simulated_migration_seconds(1.0e-3);
    rt.rebalance_to({0.50f, 1.0f});
    rt.rebalance_to({0.75f, 1.0f});
    rt.rebalance_to({0.50f, 1.0f});
    rt.rebalance_to({0.75f, 1.0f});
    rt.rebalance_to({0.50f, 1.0f});
    rt.clear_simulated_migration_seconds();

    // Small proposed move (~0.5% of kElems = 500 floats = 2000 bytes, ~2% of calibration volume).
    // With recovered intercept (~94 us), predicted cost is ~110 us; if latched at 1 us, ~20 us.
    rt.set_simulated_times({0.505, 0.495});
    rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(!report.balance.empty());
    const double predicted_cost = parse_cost_seconds(report.balance.back().reason);
    if (rank == 0) {
        std::cout << "  [ewma_intercept_recovery] predicted_cost=" << predicted_cost
                  << " reason='" << report.balance.back().reason << "'\n";
    }
    assert(predicted_cost > 6.0e-5);
}

void test_profiling_file_fallback_before_first_transfer(int argc, char** argv) {
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    int pid = 0;
    if (rank == 0) pid = static_cast<int>(getpid());
    MPI_Bcast(&pid, 1, MPI_INT, 0, MPI_COMM_WORLD);
    const std::string profile_path = "/tmp/harmony_test_cost_profile_" + std::to_string(pid) + ".txt";
    if (rank == 0) {
        std::ofstream pf(profile_path);
        pf << "max_volume seconds_per_byte latency_seconds\n";
        pf << "16777216 1.0e-5 0.500\n";
    }
    MPI_Barrier(MPI_COMM_WORLD);

    {
        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        rt.set_simulated_devices_count(2);
        constexpr std::size_t kElems = 10240;
        rt.set_partition({kElems, 1, sizeof(float), 1});
        auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                      nullptr, harmony::RedistributionDependency::proportional});

        harmony::AutoBalancePolicy policy;
        policy.mode = harmony::BalanceMode::dynamic_profiled;
        policy.interval = 1;
        policy.warmup = 0;
        policy.total_iterations = 20;
        policy.profiling_file = profile_path;

        auto step = rt.step("profile_fallback")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        rt.set_simulated_times({0.01, 0.03});
        rt.start_timing();
        rt.execute(step);  // iter 1: no live transfer yet -> uses profiling_file (>= 0.5 s) -> rejected
        assert(rt.partitions()[0].element_count == 5120);

        // Execute live transfers with a fast duration (1 ms) -> overrides stale profile file.
        rt.set_simulated_migration_seconds(0.001);
        rt.rebalance_to({0.75f, 1.0f});
        rt.rebalance_to({0.5f, 1.0f});

        rt.execute(step);  // iter 2: online calibrated cost ~1 ms << 180 ms gain -> applied
        assert(rt.partitions()[0].element_count == 7680);
        rt.stop_timing();

        const auto report = rt.timing_report();
        assert(report.balance.size() == 4);
        assert(!report.balance[0].applied);
        assert(parse_cost_seconds(report.balance[0].reason) >= 0.500);
        assert(report.balance[3].applied);
        assert(parse_cost_seconds(report.balance[3].reason) < 0.050);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) std::remove(profile_path.c_str());
}

} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    test_single_rank_pcie_cost_rejects_spurious_migration(argc, argv);
    test_simulated_migration_seconds_and_online_ewma_calibration(argc, argv);
    test_ewma_intercept_recovers_upward_after_fast_sample(argc, argv);
    test_multirank_hybrid_bottleneck_and_field_sync_latency(argc, argv);
    test_profiling_file_fallback_before_first_transfer(argc, argv);

    if (rank == 0) {
        std::cout << "[PASS] test_migration_cost\n";
    }

    MPI_Finalize();
    return 0;
}
