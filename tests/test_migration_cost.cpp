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

void test_intra_rank_calibration_does_not_underprice_inter_rank(int argc, char** argv) {
    int rank = 0;
    int comm_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);

    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    if (comm_size == 1) {
        rt.set_simulated_ranks_for_testing(2);
    }
    rt.set_simulated_devices_count(4);

    // 4M floats = 16 MB total across 2 ranks (rank 0: dev0, dev1; rank 1: dev2, dev3).
    constexpr std::size_t kElems = 4000000ull;
    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::dynamic_profiled;
    policy.interval = 1;
    policy.warmup = 0;
    policy.total_iterations = 2;
    policy.profiling_file = "";

    auto step = rt.step("two_tier_intra_isolation")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // Execute fast pure intra-rank moves on rank 0 (dev1 -> dev0, 1 MB, V_inter == 0).
    // Measured duration 200 us for 1 MB => intra slope ~ 1.8e-10 s/B (~5.5 GB/s).
    rt.set_simulated_migration_seconds(0.0002);
    rt.rebalance_to({0.3125f, 0.50f, 0.75f, 1.0f});
    rt.rebalance_to({0.25f, 0.50f, 0.75f, 1.0f});
    rt.clear_simulated_migration_seconds();

    // Now propose a cross-rank shift: rank 0 grows from 0.50 to 0.625 (2 MB inter-rank MPI rx
    // dev2->dev1 + 1 MB intra-rank PCIe dev1->dev0). A lumped single-tier model would price all
    // 3 MB at the fast intra-rank slope (~0.56 ms), collapsing the inter-rank cost estimate.
    // With independent two-tier slopes, the 2 MB inter-rank portion stays at its uncalibrated
    // conservative default (>= 1.0e-9 s/B => >= 2.0 ms for inter-rank alone).
    rt.set_simulated_times({0.015, 0.015, 0.025, 0.025});
    rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 3);
    const double cost_s = parse_cost_seconds(report.balance.back().reason);
    if (rank == 0) {
        std::cout << "  [two_tier_intra_isolation np=" << comm_size
                  << "] reason='" << report.balance.back().reason
                  << "' cost_s=" << cost_s << "\n";
    }
    assert(cost_s > 0.0020);
}

void test_inter_rank_and_mixed_calibration_preserve_intra_slope(int argc, char** argv) {
    int rank = 0;
    int comm_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);

    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    if (comm_size == 1) {
        rt.set_simulated_ranks_for_testing(2);
    }
    rt.set_simulated_devices_count(4);

    // 4M floats = 16 MB total across 2 ranks (rank 0: dev0, dev1; rank 1: dev2, dev3).
    // Power-of-two domain size aligns cleanly with device boundaries.
    constexpr std::size_t kElems = 4ull * 1024ull * 1024ull;  // 16 MiB total, 4 MiB/device
    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::dynamic_profiled;
    policy.interval = 1;
    policy.warmup = 0;
    policy.total_iterations = 20;
    policy.profiling_file = "";

    auto step = rt.step("two_tier_inter_mixed")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // 1. Calibrate pure intra-rank move (dev1 -> dev0, 1 MiB, V_inter == 0):
    //    sync = 100 us, transfer = 1.0 ms => slope_intra = 1.0 ms/MiB.
    rt.set_simulated_migration_seconds(0.0011);
    rt.rebalance_to({0.3125f, 0.50f, 0.75f, 1.0f});
    rt.rebalance_to({0.25f, 0.50f, 0.75f, 1.0f});

    // 2. Calibrate slow pure inter-rank move (dev2 -> dev1, 1 MiB, V_intra == 0):
    //    sync = 100 us, transfer = 50.0 ms => slope_inter = 50.0 ms/MiB.
    rt.set_simulated_migration_seconds(0.0501);
    rt.rebalance_to({0.25f, 0.5625f, 0.75f, 1.0f});
    rt.rebalance_to({0.25f, 0.50f, 0.75f, 1.0f});
    rt.clear_simulated_migration_seconds();

    // 3. Propose a pure intra-rank adjustment on rank 0 (dev1 -> dev0, 2 MiB, V_inter == 0).
    //    Times produce exact shares (3/8, 1/8, 1/4, 1/4) -> rank 0 stays at 0.50.
    //    Cost must reflect intra slope (~2.1 ms) and be applied (gain ~15 ms/it > 2.1 ms),
    //    NOT inflated by 50 ms/MiB inter slope (~100 ms).
    rt.set_simulated_times({0.010, 0.030, 0.015, 0.015});
    rt.execute(step);
    const auto report_after_inter = rt.timing_report();
    const double intra_cost_after_inter = parse_cost_seconds(report_after_inter.balance.back().reason);
    assert(report_after_inter.balance.back().applied);
    assert(intra_cost_after_inter > 0.0015 && intra_cost_after_inter < 0.0050);

    // Reset back to equal layout with exact same 1.0 ms/MiB intra slope (2 MiB => 2.1 ms).
    rt.set_simulated_migration_seconds(0.0021);
    rt.rebalance_to({0.25f, 0.50f, 0.75f, 1.0f});

    // 4. Execute two mixed migrations on rank 0 (1 MiB intra dev1->dev0 + 1 MiB inter dev2->dev1)
    //    with total duration 21.1 ms (= 0.1 ms sync + 1.0 ms intra share + 20.0 ms inter share).
    //    Subtracting intra share gives sample_m_inter = 20.0 ms/MiB; two EWMA steps (alpha=0.5)
    //    move slope_inter: 50 -> 35 -> 27.5 ms/MiB, while leaving slope_intra at 1.0 ms/MiB.
    rt.set_simulated_migration_seconds(0.0211);
    rt.rebalance_to({0.3125f, 0.5625f, 0.75f, 1.0f});
    rt.rebalance_to({0.25f, 0.50f, 0.75f, 1.0f});
    rt.clear_simulated_migration_seconds();

    // Re-check pure intra-rank proposal (2 MiB): must still be ~2.1 ms (not inflated by mixed move).
    rt.set_simulated_times({0.010, 0.030, 0.015, 0.015});
    rt.execute(step);
    const auto report_intra_after_mixed = rt.timing_report();
    const double intra_cost_after_mixed = parse_cost_seconds(report_intra_after_mixed.balance.back().reason);
    assert(intra_cost_after_mixed > 0.0015 && intra_cost_after_mixed < 0.0050);

    // Reset back with exact 1.0 ms/MiB intra slope (2 MiB => 2.1 ms).
    rt.set_simulated_migration_seconds(0.0021);
    rt.rebalance_to({0.25f, 0.50f, 0.75f, 1.0f});
    rt.clear_simulated_migration_seconds();

    // Check cross-rank proposal: rank 0 grows from 0.50 to 0.625 (2 MiB inter + 1 MiB intra).
    // Expected: 1.0 ms (intra) + 2 * 27.5 ms (inter) + 0.1 ms (sync) = 56.1 ms
    // (clearly below 101.1 ms before mixed update and far above 3.1 ms if intra-priced).
    rt.set_simulated_times({0.015, 0.015, 0.025, 0.025});
    rt.execute(step);
    rt.stop_timing();

    const auto report_final = rt.timing_report();
    const double mixed_proposal_cost = parse_cost_seconds(report_final.balance.back().reason);
    if (rank == 0) {
        std::cout << "  [two_tier_inter_mixed np=" << comm_size
                  << "] intra_after_inter=" << intra_cost_after_inter
                  << " intra_after_mixed=" << intra_cost_after_mixed
                  << " mixed_proposal_cost=" << mixed_proposal_cost
                  << " (expected ~0.0561)\n";
    }
    assert(mixed_proposal_cost > 0.045 && mixed_proposal_cost < 0.070);
}

void test_topo_metrics_seeds_two_tier_priors_and_preserves_contention(int argc, char** argv) {
    int rank = 0;
    int comm_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);

    auto run_case = [&](double pcie_bw_gbps, double mpi_bw_gbps,
                        const std::vector<double>& times,
                        harmony::BalanceMode mode,
                        bool use_contention,
                        const std::vector<double>& contention,
                        double& out_cost_s,
                        std::size_t& out_dev0_elems) {
        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        if (comm_size == 1) {
            rt.set_simulated_ranks_for_testing(2);
        }
        rt.set_simulated_devices_count(4);

        constexpr std::size_t kElems = 4ull * 1024ull * 1024ull;  // 16 MiB total
        rt.set_partition({kElems, 1, sizeof(float), 1});
        auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                      nullptr, harmony::RedistributionDependency::proportional});

        harmony::TopoMetrics metrics;
        metrics.pcie_bandwidth_gbps = {pcie_bw_gbps, pcie_bw_gbps, pcie_bw_gbps, pcie_bw_gbps};
        metrics.pcie_latency_ns = {1000.0, 1000.0, 1000.0, 1000.0};
        metrics.mpi_bandwidth_gbps = {0.0, mpi_bw_gbps, mpi_bw_gbps, 0.0};
        metrics.mpi_latency_ns = {0.0, 5000.0, 5000.0, 0.0};
        metrics.memory_contention_factor = contention;
        rt.set_topo_metrics(metrics);

        harmony::AutoBalancePolicy policy;
        policy.mode = mode;
        policy.interval = 1;
        policy.warmup = 0;
        policy.total_iterations = 1000;
        policy.profiling_file = "";
        policy.use_contention_adjustment = use_contention;
        policy.threshold = 0.0f;

        auto step = rt.step("topo_priors")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        rt.set_simulated_times(times);
        rt.start_timing();
        rt.execute(step);
        rt.stop_timing();

        const auto report = rt.timing_report();
        assert(report.balance.size() == 1);
        out_cost_s = (mode == harmony::BalanceMode::dynamic_profiled)
            ? parse_cost_seconds(report.balance[0].reason)
            : 0.0;
        out_dev0_elems = rt.partitions()[0].element_count;
    };

    double cost_intra_fast = 0.0;
    double cost_inter_slow = 0.0;
    double cost_mpi_faster_than_pcie = 0.0;
    std::size_t dev0_no_cont = 0;
    std::size_t dev0_with_cont = 0;

    // Fast PCIe (10 GB/s -> 1e-10 s/B) vs slow MPI (0.2 GB/s -> 5e-9 s/B) prior to any live move.
    // Pure intra-rank move (2 MiB): ~0.21 ms + 0.1 ms sync = ~0.31 ms.
    run_case(10.0, 0.2, {0.010, 0.030, 0.015, 0.015}, harmony::BalanceMode::dynamic_profiled,
             false, {1.0, 1.0, 1.0, 1.0}, cost_intra_fast, dev0_no_cont);
    // Cross-rank move (2 MiB inter + 1 MiB intra): ~10.5 ms + 0.1 ms + 0.1 ms = ~10.7 ms.
    run_case(10.0, 0.2, {0.015, 0.015, 0.025, 0.025}, harmony::BalanceMode::dynamic_profiled,
             false, {1.0, 1.0, 1.0, 1.0}, cost_inter_slow, dev0_no_cont);
    // When MPI bandwidth (20 GB/s) exceeds PCIe (1 GB/s), host-staged inter prior keeps
    // slope_inter >= slope_intra (1e-9 s/B): 3 MiB * 1e-9 + 0.1 ms = ~3.25 ms.
    run_case(1.0, 20.0, {0.015, 0.015, 0.025, 0.025}, harmony::BalanceMode::dynamic_profiled,
             false, {1.0, 1.0, 1.0, 1.0}, cost_mpi_faster_than_pcie, dev0_no_cont);

    // Memory contention adjustment remains active when use_contention_adjustment=true:
    // dev0 is slow (30 ms) and contended (2.0), so it gets strictly fewer elements than without contention adjustment.
    double cost_cont = 0.0;
    run_case(10.0, 1.0, {0.030, 0.010, 0.010, 0.010}, harmony::BalanceMode::dynamic_threshold,
             false, {2.0, 1.0, 1.0, 1.0}, cost_cont, dev0_no_cont);
    run_case(10.0, 1.0, {0.030, 0.010, 0.010, 0.010}, harmony::BalanceMode::dynamic_threshold,
             true, {2.0, 1.0, 1.0, 1.0}, cost_cont, dev0_with_cont);

    if (rank == 0) {
        std::cout << "  [topo_priors np=" << comm_size
                  << "] intra_fast=" << cost_intra_fast
                  << " inter_slow=" << cost_inter_slow
                  << " mpi_gt_pcie=" << cost_mpi_faster_than_pcie
                  << " dev0_no_cont=" << dev0_no_cont
                  << " dev0_with_cont=" << dev0_with_cont << "\n";
    }
    assert(cost_intra_fast > 0.0002 && cost_intra_fast < 0.0010);
    assert(cost_inter_slow > 0.0090 && cost_inter_slow < 0.0130);
    assert(cost_mpi_faster_than_pcie > 0.0028 && cost_mpi_faster_than_pcie < 0.0040);
    assert(dev0_with_cont < dev0_no_cont);
}

void test_adaptive_mode_two_tier_and_default_ordering(int argc, char** argv) {
    int rank = 0;
    int comm_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);

    auto measure_uncalibrated = [&](const std::vector<double>& times,
                                    harmony::BalanceMode mode) -> double {
        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        if (comm_size == 1) {
            rt.set_simulated_ranks_for_testing(2);
        }
        rt.set_simulated_devices_count(4);

        constexpr std::size_t kElems = 4ull * 1024ull * 1024ull;  // 16 MiB total
        rt.set_partition({kElems, 1, sizeof(float), 1});
        auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                      nullptr, harmony::RedistributionDependency::proportional});

        harmony::AutoBalancePolicy policy;
        policy.mode = mode;
        policy.interval = 1;
        policy.warmup = 0;
        policy.total_iterations = 100;
        policy.profiling_file = "";

        auto step = rt.step("default_ordering")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        rt.set_simulated_times(times);
        rt.start_timing();
        if (mode == harmony::BalanceMode::adaptive) {
            // Adaptive runs auto-warmup before its first cost-checked proposal.
            for (int i = 0; i < 16; ++i) {
                rt.execute(step);
                if (!rt.timing_report().balance.empty() &&
                    rt.timing_report().balance.back().reason.find("cost ") != std::string::npos) {
                    break;
                }
            }
        } else {
            rt.execute(step);
        }
        rt.stop_timing();

        const auto report = rt.timing_report();
        assert(!report.balance.empty());
        return parse_cost_seconds(report.balance.back().reason);
    };

    // Without TopoMetrics or profiling file, conservative defaults satisfy slope_intra <= slope_inter:
    // pure intra-rank 2 MiB move: 2 MiB * 1e-9 + 0.1 ms = ~2.20 ms.
    // cross-rank 2 MiB inter + 1 MiB intra: (1 MiB * 1e-9 + 2 MiB * 2e-9) + 0.1 ms = ~5.34 ms.
    const double cost_intra_default =
        measure_uncalibrated({0.010, 0.030, 0.015, 0.015}, harmony::BalanceMode::dynamic_profiled);
    const double cost_inter_default =
        measure_uncalibrated({0.015, 0.015, 0.025, 0.025}, harmony::BalanceMode::dynamic_profiled);
    const double cost_inter_adaptive =
        measure_uncalibrated({0.015, 0.015, 0.025, 0.025}, harmony::BalanceMode::adaptive);

    if (rank == 0) {
        std::cout << "  [default_ordering np=" << comm_size
                  << "] intra_default=" << cost_intra_default
                  << " inter_default=" << cost_inter_default
                  << " inter_adaptive=" << cost_inter_adaptive << "\n";
    }
    assert(cost_intra_default > 0.0018 && cost_intra_default < 0.0026);
    assert(cost_inter_default > cost_intra_default * 2.0);
    assert(cost_inter_adaptive > 0.0040);
}

void test_mixed_ewma_negative_residual_preserves_inter_slope(int argc, char** argv) {
    int rank = 0;
    int comm_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);

    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    if (comm_size == 1) {
        rt.set_simulated_ranks_for_testing(2);
    }
    rt.set_simulated_devices_count(4);

    constexpr std::size_t kElems = 4ull * 1024ull * 1024ull; // 16 MiB total, 4 MiB/device
    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::dynamic_profiled;
    policy.interval = 1;
    policy.warmup = 0;
    policy.total_iterations = 20;
    policy.profiling_file = "";

    auto step = rt.step("mixed_neg_residual")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // 1. Calibrate intra slope = 2.0 ms/MiB (1 MiB pure intra, 2.1 ms total with 0.1 ms sync).
    rt.set_simulated_migration_seconds(0.0021);
    rt.rebalance_to({0.3125f, 0.50f, 0.75f, 1.0f});
    rt.rebalance_to({0.25f, 0.50f, 0.75f, 1.0f});

    // 2. Calibrate inter slope = 50.0 ms/MiB (1 MiB pure inter, 50.1 ms total with 0.1 ms sync).
    rt.set_simulated_migration_seconds(0.0501);
    rt.rebalance_to({0.25f, 0.5625f, 0.75f, 1.0f});
    rt.rebalance_to({0.25f, 0.50f, 0.75f, 1.0f});

    // 3. Execute two mixed migrations (1 MiB intra + 1 MiB inter) taking only 0.5 ms total,
    //    so intra_share (~2.0 ms) overestimates transfer_seconds -> inter_seconds <= 0.
    //    MUST NOT drag migration_slope_inter_ down toward 0.
    rt.set_simulated_migration_seconds(0.0005);
    rt.rebalance_to({0.3125f, 0.5625f, 0.75f, 1.0f});
    rt.rebalance_to({0.25f, 0.50f, 0.75f, 1.0f});
    rt.clear_simulated_migration_seconds();

    // 4. Check cross-rank proposal (2 MiB inter + 1 MiB intra).
    //    With inter slope preserved at ~50 ms/MiB, cost must remain > 80 ms
    //    (collapsing to 0 via max(0.0, ...) would drop it to ~12.5 ms/MiB -> ~27 ms).
    rt.set_simulated_times({0.015, 0.015, 0.025, 0.025});
    rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    const double cost_after = parse_cost_seconds(report.balance.back().reason);
    if (rank == 0) {
        std::cout << "  [mixed_neg_residual np=" << comm_size
                  << "] cost_after=" << cost_after << "\n";
    }
    assert(cost_after > 0.080);
}

void test_multirank_profiling_file_preserves_fast_intra_and_calibrates_mixed(int argc, char** argv) {
    int rank = 0;
    int comm_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);

    int pid = 0;
    if (rank == 0) pid = static_cast<int>(getpid());
    MPI_Bcast(&pid, 1, MPI_INT, 0, MPI_COMM_WORLD);
    const std::string profile_path =
        "/tmp/harmony_test_multirank_profile_" + std::to_string(pid) + ".txt";
    if (rank == 0) {
        // Simulate multi-node migration_profiler file recording slow 1GbE MPI slope
        // (~50 ns/B = ~52.4 ms/MiB) and 5 ms network latency.
        std::ofstream pf(profile_path);
        pf << "max_volume seconds_per_byte latency_seconds\n";
        pf << "67108864 5.0e-8 0.005\n";
    }
    MPI_Barrier(MPI_COMM_WORLD);

    {
        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        if (comm_size == 1) {
            rt.set_simulated_ranks_for_testing(2);
        }
        rt.set_simulated_devices_count(4);

        // 16 MiB total across 2 ranks (rank 0: dev0, dev1; rank 1: dev2, dev3).
        constexpr std::size_t kElems = 4ull * 1024ull * 1024ull;
        rt.set_partition({kElems, 1, sizeof(float), 1});
        auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                      nullptr, harmony::RedistributionDependency::proportional});

        harmony::AutoBalancePolicy policy;
        policy.mode = harmony::BalanceMode::dynamic_profiled;
        policy.interval = 1;
        policy.warmup = 0;
        policy.total_iterations = 20;
        policy.profiling_file = profile_path;

        auto step = rt.step("multirank_profile_two_tier")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        rt.start_timing();

        // 1. Before any live calibration, propose a pure intra-rank adjustment on rank 0
        //    (dev1 -> dev0, 2 MiB, V_inter == 0). Must be priced at fast PCIe prior (~2.2 ms),
        //    NOT the slow 50 ns/B + 5 ms inter-node MPI profile (~110 ms), so a ~15 ms/it
        //    local GPU<->CPU gain is applied rather than blocked.
        rt.set_simulated_times({0.010, 0.030, 0.015, 0.015});
        rt.execute(step);
        const auto rep1 = rt.timing_report();
        assert(rep1.balance.size() == 1);
        const double pure_intra_uncal_cost = parse_cost_seconds(rep1.balance.back().reason);
        if (rank == 0) {
            std::cout << "  [multirank_profile np=" << comm_size
                      << "] pure_intra_uncal_cost=" << pure_intra_uncal_cost
                      << " applied=" << rep1.balance.back().applied << "\n";
        }
        assert(pure_intra_uncal_cost < 0.010);
        assert(rep1.balance.back().applied);

        // 2. Fresh runtime with the same slow multi-node profiling file executing ONLY mixed
        //    (PCIe + MPI) migrations on a fast interconnect (e.g. 2 MiB intra + 1 MiB inter
        //    completing in 0.6 ms total, faster than even the 1 GB/s PCIe default).
        //    Must calibrate both uncalibrated slopes instead of deadlocking at 50 ns/B (~160 ms).
        auto rt2 = harmony::Runtime::create(argc, argv);
        rt2.set_verbose(false);
        if (comm_size == 1) {
            rt2.set_simulated_ranks_for_testing(2);
        }
        rt2.set_simulated_devices_count(4);
        rt2.set_partition({kElems, 1, sizeof(float), 1});
        auto f2 = rt2.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                    nullptr, harmony::RedistributionDependency::proportional});
        auto step2 = rt2.step("multirank_profile_mixed_fast")
                         .with_balance(policy)
                         .tag_field(f2, harmony::StepFieldRole::rebalance_source)
                         .build();

        rt2.start_timing();
        rt2.set_simulated_migration_seconds(0.0006);
        rt2.rebalance_to({0.375f, 0.5625f, 0.78125f, 1.0f});
        rt2.rebalance_to({0.25f, 0.50f, 0.75f, 1.0f});
        rt2.clear_simulated_migration_seconds();

        // Propose cross-rank move (2 MiB inter + 1 MiB intra): must reflect fast calibrated
        // mixed transfers (< 5 ms), not remain deadlocked on the 50 ns/B profile (> 100 ms).
        rt2.set_simulated_times({0.015, 0.015, 0.025, 0.025});
        rt2.execute(step2);
        rt2.stop_timing();
        rt.stop_timing();

        const auto rep2 = rt2.timing_report();
        const double mixed_cal_cost = parse_cost_seconds(rep2.balance.back().reason);
        if (rank == 0) {
            std::cout << "  [multirank_profile_mixed np=" << comm_size
                      << "] mixed_cal_cost=" << mixed_cal_cost << "\n";
        }
        assert(mixed_cal_cost < 0.005);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) std::remove(profile_path.c_str());
}

} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int comm_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);

    test_single_rank_pcie_cost_rejects_spurious_migration(argc, argv);
    test_simulated_migration_seconds_and_online_ewma_calibration(argc, argv);
    test_ewma_intercept_recovers_upward_after_fast_sample(argc, argv);
    test_multirank_hybrid_bottleneck_and_field_sync_latency(argc, argv);
    test_profiling_file_fallback_before_first_transfer(argc, argv);
    // These fixtures encode four simulated devices as two ranks with two devices each.
    if (comm_size <= 2) {
        test_intra_rank_calibration_does_not_underprice_inter_rank(argc, argv);
        test_inter_rank_and_mixed_calibration_preserve_intra_slope(argc, argv);
        test_topo_metrics_seeds_two_tier_priors_and_preserves_contention(argc, argv);
        test_adaptive_mode_two_tier_and_default_ordering(argc, argv);
        test_mixed_ewma_negative_residual_preserves_inter_slope(argc, argv);
        test_multirank_profiling_file_preserves_fast_intra_and_calibrates_mixed(argc, argv);
    }

    if (rank == 0) {
        std::cout << "[PASS] test_migration_cost\n";
    }

    MPI_Finalize();
    return 0;
}
