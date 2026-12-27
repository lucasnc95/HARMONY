// Behavioral tests for BalanceMode::adaptive: lockstep AIMD geometric
// scheduling, coherence-bounded amortization horizon, open-ended loops
// (total_iterations == 0), halo safety caching, and granularity alignment on
// the public harmony::Runtime facade.

#include "harmony/runtime.hpp"

#include <mpi.h>

#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::size_t parse_named_count(const std::string& reason, const std::string& key) {
    const std::size_t pos = reason.find(key);
    assert(pos != std::string::npos);
    std::string raw;
    std::istringstream iss(reason.substr(pos + key.size()));
    char ch = '\0';
    while (iss.get(ch)) {
        if (ch >= '0' && ch <= '9') {
            raw.push_back(ch);
        } else if (ch == ',') {
            // format_count may insert thousands separators inside the number only
            // when followed by a digit; stop on comma delimiter before next key.
            const int next = iss.peek();
            if (next < '0' || next > '9') break;
        } else {
            break;
        }
    }
    assert(!raw.empty());
    return static_cast<std::size_t>(std::stoull(raw));
}

void assert_vector_equal_across_ranks(const std::vector<std::size_t>& values, MPI_Comm comm) {
    int count = static_cast<int>(values.size());
    int min_count = 0;
    int max_count = 0;
    MPI_Allreduce(&count, &min_count, 1, MPI_INT, MPI_MIN, comm);
    MPI_Allreduce(&count, &max_count, 1, MPI_INT, MPI_MAX, comm);
    assert(min_count == max_count);
    for (std::size_t i = 0; i < values.size(); ++i) {
        unsigned long long v = static_cast<unsigned long long>(values[i]);
        unsigned long long mn = 0;
        unsigned long long mx = 0;
        MPI_Allreduce(&v, &mn, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, comm);
        MPI_Allreduce(&v, &mx, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, comm);
        assert(mn == mx);
    }
}

void test_stationary_aimd_geometric_backoff_and_lockstep(int argc, char** argv) {
    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(2);

    constexpr std::size_t kElems = 4096;
    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.interval = 1;  // adaptive ignores fixed interval polling
    policy.total_iterations = 200;

    auto step = rt.step("stationary_aimd")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    // Perfectly balanced devices across every rank (1 or 2 ranks, 2 devices/rank).
    const std::size_t total_devs = rt.partitions().size();
    rt.set_simulated_times(std::vector<double>(total_devs, 0.010));
    rt.start_timing();
    for (int it = 0; it < 160; ++it) {
        rt.execute(step);
    }
    rt.stop_timing();

    const auto report = rt.timing_report();
    std::vector<std::size_t> iters;
    for (const auto& rec : report.balance) {
        iters.push_back(rec.iteration);
        assert(!rec.applied);
    }
    assert_vector_equal_across_ranks(iters, rt.communicator());

    // Expected AIMD schedule with warmup=5 on no-op decisions:
    //   probe at 5 (W=5) -> polish at 15 (+10) -> 35 (+20) -> 75 (+40) -> 155 (+80)
    const std::vector<std::size_t> expected = {5, 15, 35, 75, 155};
    assert(iters == expected);
    assert(report.balance[0].warmup_probe);
    assert(!report.balance[1].warmup_probe);
    assert(report.balance[0].policy == "adaptive");

    // Coherence horizon should double on each stationary window starting from 2*5=10.
    assert(parse_named_count(report.balance[0].reason, "H_coh=") == 10);
    assert(parse_named_count(report.balance[1].reason, "H_coh=") == 20);
    assert(parse_named_count(report.balance[2].reason, "H_coh=") == 40);
    assert(parse_named_count(report.balance[3].reason, "H_coh=") == 80);
    assert(parse_named_count(report.balance[4].reason, "H_coh=") == 45);  // clamped to R=200-155=45

    std::cout << "  [stationary_aimd] OK (checks:";
    for (std::size_t it : iters) std::cout << " " << it;
    std::cout << ")\n";
}

void test_post_migration_reset_and_unbounded_total_iterations(int argc, char** argv) {
    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(2);

    constexpr std::size_t kElems = 8192;
    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.total_iterations = 0;  // open-ended residual-driven loop

    auto step = rt.step("adaptive_unbounded")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // Probe 1 at it=5: strong imbalance -> applied; polish scheduled at it=15.
    rt.set_simulated_times({0.500, 0.100});
    for (int it = 1; it <= 5; ++it) rt.execute(step);

    // Polish at it=15: dev 0 drops to 0.015 s/it (vs dev 1 0.010 s/it), so tau_0 falls from 0.833 -> 0.600
    // (partial elasticity lambda ~= 0.42) while non-recipient dev 0 remains bottleneck (no rollback).
    // Forward migration is applied and resets W to W_verify=8 (next at it=23).
    rt.set_simulated_times({0.150, 0.100});
    for (int it = 6; it <= 15; ++it) rt.execute(step);

    // After it=15, equal simulated times keep apparent capacities proportional to
    // current element counts, so the division is stationary and checks back off
    // geometrically: 23 (+8), 39 (+16), 71 (+32).
    rt.set_simulated_times({0.010, 0.010});
    for (int it = 16; it <= 75; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    std::vector<std::size_t> iters;
    std::vector<bool> applied;
    for (const auto& rec : report.balance) {
        iters.push_back(rec.iteration);
        applied.push_back(rec.applied);
        assert(rec.reason.find("R=unbounded") != std::string::npos);
    }
    assert_vector_equal_across_ranks(iters, rt.communicator());

    const std::vector<std::size_t> expected_iters = {5, 15, 23, 39, 71};
    const std::vector<bool> expected_applied = {true, true, false, false, false};
    assert(iters == expected_iters);
    assert(applied == expected_applied);

    std::cout << "  [unbounded_and_reset] OK (checks:";
    for (std::size_t i = 0; i < iters.size(); ++i) {
        std::cout << " " << iters[i] << (applied[i] ? "*" : "");
    }
    std::cout << ")\n";
}

void test_coherence_horizon_expands_on_gradual_drift_without_l2_threshold(int argc, char** argv) {
    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(2);

    // 4 MiB total (2 MiB/dev). Moving ~0.5% (~20 KiB) costs ~120 us at default 1 GB/s + 100 us sync.
    constexpr std::size_t kElems = 1024ull * 1024ull;
    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.threshold = 0.99f;  // must be ignored in adaptive mode (no L2 gate)
    policy.total_iterations = 1000;

    auto step = rt.step("adaptive_drift")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // Window 1 (it=5, W=5, H_coh=10): gain ~= 10 us/it * 10 = 100 us <= cost ~120 us -> rejected.
    rt.set_simulated_times({0.00500, 0.00510});
    for (int it = 1; it <= 5; ++it) rt.execute(step);

    // Window 2 (it=15, W=10, H_coh=20): same gentle imbalance (share drift 0.0 < 0.03),
    // so H_coh doubles to 20 -> gain ~= 10 us/it * 20 = 200 us > cost ~120 us -> applied!
    rt.set_simulated_times({0.01000, 0.01020});
    for (int it = 6; it <= 15; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 2);
    assert(report.balance[0].iteration == 5);
    assert(!report.balance[0].applied);
    assert(parse_named_count(report.balance[0].reason, "H_coh=") == 10);

    assert(report.balance[1].iteration == 15);
    assert(report.balance[1].applied);
    assert(parse_named_count(report.balance[1].reason, "H_coh=") == 20);

    std::cout << "  [drift_expands_horizon] OK (it5=" << report.balance[0].reason
              << " | it15=" << report.balance[1].reason << ")\n";
}

void test_coherence_horizon_contracts_on_volatile_workload(int argc, char** argv) {
    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(2);

    // 40 MiB total (20 MiB/dev). A sharp jump at it=155 moves ~2 MiB (~2.1 ms cost).
    // With gain ~= 15 us/it:
    //   contracted H_coh = W = 80  -> gain = 1.2 ms <= 2.1 ms -> rejected!
    //   unbounded R = 1845         -> gain = 27.7 ms > 2.1 ms -> would wrongly migrate!
    //   doubled H_coh = 160        -> gain = 2.4 ms > 2.1 ms  -> would wrongly migrate!
    constexpr std::size_t kElems = 10ull * 1024ull * 1024ull;
    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.total_iterations = 2000;

    auto step = rt.step("adaptive_volatile")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // Balanced through checks at 5 (W=5, H_coh=10), 15 (W=10, H_coh=20),
    // 35 (W=20, H_coh=40), 75 (W=40, H_coh=80).
    rt.set_simulated_times({0.0100, 0.0100});
    for (int it = 1; it <= 75; ++it) rt.execute(step);

    // Volatile regime jump before check at it=155 (W=80): share shifts 0.50 -> 0.556 (+0.056 >= 0.03).
    // With times {0.0160, 0.0200} over W=80 on 40 MiB total:
    //   gain_per_it ~= 27.8 us/it, migration cost ~= 2.43 ms.
    //   contracted H_coh = W = 80 -> gain = 2.22 ms <= 2.43 ms -> rejected!
    //   doubled H_coh = 160       -> gain = 4.44 ms > 2.43 ms  -> would migrate!
    //   unbounded R = 1845        -> gain = 51.3 ms > 2.43 ms  -> would migrate!
    rt.set_simulated_times({0.0160, 0.0200});
    for (int it = 76; it <= 155; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 5);
    assert(report.balance[3].iteration == 75);
    assert(parse_named_count(report.balance[3].reason, "H_coh=") == 80);

    const auto& last = report.balance[4];
    assert(last.iteration == 155);
    assert(parse_named_count(last.reason, "H_coh=") == 80);
    assert(parse_named_count(last.reason, "H_eff=") == 80);
    assert(!last.applied);

    std::cout << "  [volatile_contracts_horizon] OK (it155=" << last.reason << ")\n";
}

void test_marginal_elasticity_guard_prevents_wavefront_starvation(int argc, char** argv) {
    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(4);

    // 65,536 elements (256 launch-aligned units of 256; 16,384/device initially)
    // so device 0 has ample room to shrink multiple times without hitting the 256 floor.
    constexpr std::size_t kElems = 65536;
    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.total_iterations = 200;

    auto step = rt.step("adaptive_elasticity_freeze")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // Check 1 (it=5, W=5): localized wavefront keeps device 0 at 0.040 s/it while 1-3 run at 0.004 s/it.
    // Initial migration shrinks device 0 sharply (~16,384 -> ~2,048, >5% shrink).
    rt.set_simulated_times({0.200, 0.020, 0.020, 0.020});
    for (int it = 1; it <= 5; ++it) rt.execute(step);

    // Check 2 (it=15, W=10): device 0 stays at 0.040 s/it despite the shrink (E_0 = 0.0 < 0.20).
    // Without the elasticity guard, ERAD shrinks device 0 from ~2,048 down to ~256.
    // Elasticity guard must freeze further shrinking of device 0.
    rt.set_simulated_times({0.400, 0.040, 0.040, 0.040});
    for (int it = 6; it <= 15; ++it) rt.execute(step);

    // Check 3 (it=35, W=20): still stuck at 0.040 s/it -> must remain frozen.
    rt.set_simulated_times({0.800, 0.080, 0.080, 0.080});
    for (int it = 16; it <= 35; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 3);
    assert(report.balance[0].iteration == 5);
    assert(report.balance[0].applied);
    const std::size_t dev0_after_first = report.balance[0].elements_after[0];
    assert(dev0_after_first > 512 && dev0_after_first < 4096);  // shrank >5% from 16,384 with room to spare

    // Check 2: frozen by marginal elasticity guard.
    assert(report.balance[1].iteration == 15);
    assert(!report.balance[1].applied);
    assert(report.balance[1].elements_after[0] == dev0_after_first);
    assert(report.balance[1].reason.find("elasticity") != std::string::npos);

    // Check 3: remains frozen.
    assert(report.balance[2].iteration == 35);
    assert(!report.balance[2].applied);
    assert(report.balance[2].elements_after[0] == dev0_after_first);

    std::size_t total = 0;
    std::vector<std::size_t> final_counts;
    for (const auto& p : rt.partitions()) {
        total += p.element_count;
        final_counts.push_back(p.element_count);
    }
    assert(total == kElems);
    assert_vector_equal_across_ranks(final_counts, rt.communicator());

    std::cout << "  [elasticity_freeze] OK (dev0=" << dev0_after_first
              << " reason=" << report.balance[1].reason << ")\n";
}

void test_circuit_breaker_rollback_and_directional_cooldown(int argc, char** argv) {
    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(4);

    constexpr std::size_t kElems = 65536;
    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 512;
    policy.total_iterations = 4000;

    auto step = rt.step("adaptive_rollback")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // Check 1 (it=512, W=512): device 0 heavy (0.040 s/it), 1-3 fast (0.004 s/it).
    // Migration moves elements from device 0 into recipients 1-3.
    rt.set_simulated_times({20.48, 2.048, 2.048, 2.048});
    for (int it = 1; it <= 512; ++it) rt.execute(step);

    // Check 2 (it=1536, W=1024): verification window sees recipient device 1 spike to 0.080 s/it,
    // exceeding gamma * T_max_before + T_mig / W -> must roll back and set 2 * W = 2048 cooldown (until it=3584).
    rt.set_simulated_times({4.096, 81.92, 4.096, 4.096});
    for (int it = 513; it <= 1536; ++it) rt.execute(step);

    // Check 3 (it=2560, W=1024 < 3584): replay the same heavy-dev-0 profile.
    // Directional uint64_t bitmask cooldown must block immediately repeating the offending move.
    rt.set_simulated_times({40.96, 4.096, 4.096, 4.096});
    for (int it = 1537; it <= 2560; ++it) rt.execute(step);

    // Check 4 (it=3584, W=1024 >= 3584): 2 * W cooldown has expired -> rebalance allowed again.
    rt.set_simulated_times({40.96, 4.096, 4.096, 4.096});
    for (int it = 2561; it <= 3584; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 4);
    const auto pre_migration = report.balance[0].elements_before;
    assert(report.balance[0].iteration == 512);
    assert(report.balance[0].applied);
    assert(report.balance[0].elements_after[0] < pre_migration[0]);

    // Rollback at it=1536 restores pre-migration layout and records 2 * W = 2048 cooldown until it 3,584.
    assert(report.balance[1].iteration == 1536);
    assert(report.balance[1].applied);
    assert(report.balance[1].bytes_moved > 0);
    assert(report.balance[1].elements_after == pre_migration);
    assert(report.balance[1].reason.find("rollback") != std::string::npos);
    assert(report.balance[1].reason.find("until it 3,584") != std::string::npos);

    // Cooldown blocks repeating the leftward move at it=2560.
    assert(report.balance[2].iteration == 2560);
    assert(!report.balance[2].applied);
    assert(report.balance[2].elements_after == pre_migration);
    assert(report.balance[2].reason.find("cooldown") != std::string::npos);

    // After 2 * W cooldown expires (it=3584 >= 3584), the boundary can move again.
    assert(report.balance[3].iteration == 3584);
    assert(report.balance[3].applied);
    assert(report.balance[3].elements_after[0] < pre_migration[0]);

    assert_vector_equal_across_ranks(report.balance[1].elements_after, rt.communicator());
    std::cout << "  [rollback_and_cooldown] OK (it1536=" << report.balance[1].reason
              << " | it2560=" << report.balance[2].reason << ")\n";
}

void test_rollback_cooldown_preserves_unrelated_boundary_cooldown(int argc, char** argv) {
    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(3);

    // Use 3 * 16384 so initial 1/3 splits and 1/6, 2/6, 3/6 targets align cleanly to 64-element blocks.
    constexpr std::size_t kElems = 49152;
    constexpr std::size_t kPart = kElems / 3;
    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 512;
    policy.total_iterations = 4000;

    auto step = rt.step("adaptive_cooldown_preserve")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // Check 1 (it=512, W=512): 1/t ratios 1:3:2 -> shares 1/6, 3/6, 2/6.
    // Boundary 0 moves left (-1); boundary 1 remains fixed at 2 * kPart (32768).
    rt.set_simulated_times({30.72, 10.24, 15.36});
    for (int it = 1; it <= 512; ++it) rt.execute(step);

    // Check 2 (it=1536, W=1024): dev 1 spikes -> rollback #1 sets cooldown on boundary 0
    // (-1, 2 * W = 2048 steps -> until it=3584).
    rt.set_simulated_times({4.096, 81.92, 4.096});
    for (int it = 513; it <= 1536; ++it) rt.execute(step);

    // Check 3 (it=2560, W=1024): 1/t ratios 2:3:1 -> shares 2/6, 3/6, 1/6.
    // Boundary 0 stays at kPart (16384, not blocked); boundary 1 moves right (+1).
    rt.set_simulated_times({30.72, 20.48, 61.44});
    for (int it = 1537; it <= 2560; ++it) rt.execute(step);

    // Check 4 (it=2568, W=8): dev 1 spikes -> rollback #2 moves boundary 1 only,
    // recording cooldown on boundary 1 (+1, 2 * W = 16 -> until it=2584) while preserving
    // boundary 0's cooldown (until it=3584).
    rt.set_simulated_times({0.032, 0.640, 0.032});
    for (int it = 2561; it <= 2568; ++it) rt.execute(step);

    // Check 5 (it=2584, W=16 < 3584): replay move 1 (boundary 0 wants left, -1).
    // Preserved cooldown on boundary 0 must block this move.
    rt.set_simulated_times({0.960, 0.320, 0.480});
    for (int it = 2569; it <= 2584; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 5);
    const auto initial_layout = report.balance[0].elements_before;
    assert(initial_layout[0] == kPart && initial_layout[1] == kPart && initial_layout[2] == kPart);

    // Move 1 moved boundary 0 only.
    assert(report.balance[0].applied);
    assert(report.balance[0].elements_after[0] < kPart);
    assert(report.balance[0].elements_after[2] == kPart);

    // Rollback 1 restored initial layout with 2 * W = 2048 cooldown (until it 3,584).
    assert(report.balance[1].iteration == 1536);
    assert(report.balance[1].applied);
    assert(report.balance[1].elements_after == initial_layout);
    assert(report.balance[1].reason.find("rollback") != std::string::npos);
    assert(report.balance[1].reason.find("until it 3,584") != std::string::npos);

    // Move 2 moved boundary 1 only (boundary 0 remained at kPart).
    assert(report.balance[2].iteration == 2560);
    assert(report.balance[2].applied);
    assert(report.balance[2].elements_after[0] == kPart);
    assert(report.balance[2].elements_after[2] < kPart);

    // Rollback 2 restored initial layout with 2 * W = 16 cooldown (until it 2,584).
    assert(report.balance[3].iteration == 2568);
    assert(report.balance[3].applied);
    assert(report.balance[3].elements_after == initial_layout);
    assert(report.balance[3].reason.find("rollback") != std::string::npos);
    assert(report.balance[3].reason.find("until it 2,584") != std::string::npos);

    // Boundary 0's cooldown (until it=3,584) must still be active at it=2584.
    assert(report.balance[4].iteration == 2584);
    assert(!report.balance[4].applied);
    assert(report.balance[4].elements_after == initial_layout);
    assert(report.balance[4].reason.find("cooldown") != std::string::npos);

    assert_vector_equal_across_ranks(report.balance[4].elements_after, rt.communicator());
    std::cout << "  [cooldown_preserves_unrelated] OK (it2584=" << report.balance[4].reason << ")\n";
}

void test_marginal_elasticity_guard_damps_weak_elasticity(int argc, char** argv) {
    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(4);

    constexpr std::size_t kElems = 65536;
    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.total_iterations = 200;

    auto step = rt.step("adaptive_elasticity_damp")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // Check 1 (it=5, W=5): shrink device 0 sharply (16,384 -> ~2,048).
    rt.set_simulated_times({0.200, 0.020, 0.020, 0.020});
    for (int it = 1; it <= 5; ++it) rt.execute(step);

    // Check 2 (it=15, W=10): time on device 0 drops from 0.040 -> 0.025 s/it after an ~87.5% shrink
    // -> normalized E_tilde_0 ~= 0.14 (weak elasticity).
    // Share-space clamping must damp the shrink severely rather than dropping dev 0 to ~256.
    rt.set_simulated_times({0.250, 0.040, 0.040, 0.040});
    for (int it = 6; it <= 15; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 2);
    assert(report.balance[0].applied);
    const std::size_t dev0_after_first = report.balance[0].elements_after[0];

    assert(report.balance[1].iteration == 15);
    assert(report.balance[1].applied);
    const std::size_t dev0_after_second = report.balance[1].elements_after[0];
    assert(dev0_after_second < dev0_after_first);  // damped, not frozen
    assert(dev0_after_second > 1500);              // strongly protected vs unclamped ~256
    assert(report.balance[1].reason.find("elasticity damped") != std::string::npos);

    std::size_t total = 0;
    for (std::size_t c : report.balance[1].elements_after) total += c;
    assert(total == kElems);
    assert_vector_equal_across_ranks(report.balance[1].elements_after, rt.communicator());

    std::cout << "  [elasticity_damp] OK (dev0: " << dev0_after_first << " -> " << dev0_after_second
              << " | " << report.balance[1].reason << ")\n";
}

void test_marginal_elasticity_guard_preserves_granularity_alignment(int argc, char** argv) {
    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(4);

    constexpr std::size_t kGran = 64;
    constexpr std::size_t kElems = 65536;
    rt.set_partition({kElems, 1, sizeof(float), kGran});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.total_iterations = 200;

    auto step = rt.step("adaptive_elasticity_granularity")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // Check 1 (it=5, W=5): shrink device 0 sharply (16,384 -> 2,048).
    rt.set_simulated_times({0.200, 0.020, 0.020, 0.020});
    for (int it = 1; it <= 5; ++it) rt.execute(step);

    // Check 2 (it=15, W=10): weak normalized elasticity triggers share-space damping on device 0.
    rt.set_simulated_times({0.250, 0.040, 0.040, 0.040});
    for (int it = 6; it <= 15; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 2);
    assert(report.balance[0].applied);
    const std::size_t dev0_after_first = report.balance[0].elements_after[0];
    assert(dev0_after_first % kGran == 0);

    assert(report.balance[1].iteration == 15);
    assert(report.balance[1].applied);
    const std::size_t dev0_after_second = report.balance[1].elements_after[0];
    assert(dev0_after_second < dev0_after_first);
    assert(dev0_after_second > 1500);
    assert(dev0_after_second % kGran == 0);
    assert(report.balance[1].reason.find("elasticity damped") != std::string::npos);

    std::size_t total = 0;
    for (std::size_t c : report.balance[1].elements_after) {
        assert(c % kGran == 0);
        total += c;
    }
    assert(total == kElems);
    for (const auto& p : rt.partitions()) {
        assert(p.element_count % kGran == 0);
        assert(p.global_offset % kGran == 0);
    }
    assert_vector_equal_across_ranks(report.balance[1].elements_after, rt.communicator());

    std::cout << "  [elasticity_granularity] OK (dev0: " << dev0_after_first << " -> " << dev0_after_second
              << " | " << report.balance[1].reason << ")\n";
}

void test_marginal_elasticity_guard_handles_trailing_remainder_and_halo(int argc, char** argv) {
    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(2);

    // 3628 = 100 * 36 + 28: trailing remainder of 28 sits on the last partition.
    constexpr std::size_t kGran = 36;
    constexpr std::size_t kHalo = 36;
    constexpr std::size_t kElems = 3628;
    rt.set_partition({kElems, 1, sizeof(float), kGran});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.total_iterations = 200;

    auto step = rt.step("adaptive_elasticity_remainder")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .with_halo_exchange({kHalo, {field}})
                    .build();

    rt.start_timing();
    // Check 1 (it=5, W=5): make dev 1 slower so it shrinks sharply while keeping remainder 28.
    rt.set_simulated_times({0.020, 0.140});
    for (int it = 1; it <= 5; ++it) rt.execute(step);

    // Check 2 (it=15, W=10): dev 1 time drops from 0.028 -> 0.014 s/it after shrinking
    // sharply -> weak normalized elasticity triggers share-space damping with trailing remainder (28) on dev 1.
    rt.set_simulated_times({0.040, 0.140});
    for (int it = 6; it <= 15; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 2);
    assert(report.balance[0].applied);
    assert(report.balance[1].iteration == 15);
    assert(report.balance[1].reason.find("elasticity") != std::string::npos);
    assert(report.balance[1].applied);
    assert(report.balance[1].reason.find("elasticity damped") != std::string::npos);

    const auto& parts = rt.partitions();
    std::size_t total = 0;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        assert(parts[i].global_offset % kGran == 0);
        if (i + 1 < parts.size()) {
            assert(parts[i].element_count % kGran == 0);
        }
        assert(parts[i].element_count == 0 || parts[i].element_count >= kHalo);
        total += parts[i].element_count;
    }
    assert(total == kElems);
    assert_vector_equal_across_ranks(report.balance[1].elements_after, rt.communicator());

    std::cout << "  [elasticity_remainder_halo] OK (parts="
              << parts[0].element_count << "," << parts[1].element_count
              << " | " << report.balance[1].reason << ")\n";
}

void test_halo_prune_last_partition_with_trailing_remainder(int argc, char** argv) {
    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(2);

    // 1000 = 27 * 36 + 28. When dev 1 is pruned under allow_empty=true, it must get
    // 0 elements rather than retaining the 28-element remainder and aborting execute().
    constexpr std::size_t kGran = 36;
    constexpr std::size_t kHalo = 36;
    constexpr std::size_t kElems = 1000;
    rt.set_partition({kElems, 1, sizeof(float), kGran});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.total_iterations = 200;

    auto step = rt.step("adaptive_halo_prune_tail")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .with_halo_exchange({kHalo, {field}})
                    .build();

    rt.start_timing();
    // Extreme asymmetry drives dev 1 share below s_min and prunes the last partition.
    rt.set_simulated_times({0.001, 5.000});
    for (int it = 1; it <= 6; ++it) rt.execute(step);
    rt.stop_timing();

    const auto& parts = rt.partitions();
    assert(parts.size() == 2);
    assert(parts[0].global_offset == 0);
    assert(parts[0].element_count == kElems);
    assert(parts[1].element_count == 0);
    assert_vector_equal_across_ranks({parts[0].element_count, parts[1].element_count}, rt.communicator());

    std::cout << "  [halo_prune_tail_remainder] OK (parts="
              << parts[0].element_count << "," << parts[1].element_count << ")\n";
}

void test_elasticity_halo_clamp_reports_froze_when_full_count_kept(int argc, char** argv) {
    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(2);

    // kGran=18, kHalo=108: when dev 1 is at n_cur=108 and proposed to be pruned to 0
    // with E_1 ~= 0.18, allowed_drop=18 would shrink below halo (90 < 108), so halo
    // clamping keeps all 108 elements and must report "froze" rather than "damped".
    constexpr std::size_t kGran = 18;
    constexpr std::size_t kHalo = 108;
    constexpr std::size_t kElems = 3240; // 180 * 18
    rt.set_partition({kElems, 1, sizeof(float), kGran});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.total_iterations = 200;

    auto step = rt.step("adaptive_elasticity_halo_froze")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .with_halo_exchange({kHalo, {field}})
                    .build();

    rt.start_timing();
    // Check 1 (it=5, W=5): shrink dev 1 from 1620 down to ~108 (ratio ~29:1).
    rt.set_simulated_times({0.005, 0.145});
    for (int it = 1; it <= 5; ++it) rt.execute(step);

    const auto after_1 = rt.partitions();
    assert(after_1[1].element_count == kHalo);

    // Check 2 (it=15, W=10): dev 1 shrunk ~93.3% (1620 -> 108); time drops ~16.8%
    // (0.029 -> 0.0241 s/it -> E_1 ~= 0.18 < 0.20, lambda * 108 ~= 19 -> allowed_drop=18),
    // while dev 0 gets 100x faster so dev 1 is proposed for pruning to 0.
    rt.set_simulated_times({0.0002, 0.241});
    for (int it = 6; it <= 15; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 2);
    assert(report.balance[1].iteration == 15);
    assert(!report.balance[1].applied);
    assert(report.balance[1].elements_after == report.balance[1].elements_before);
    assert(report.balance[1].reason.find("elasticity froze") != std::string::npos);

    std::cout << "  [elasticity_halo_froze] OK (" << report.balance[1].reason << ")\n";
}

void test_elasticity_donor_subtraction_avoids_sub_halo_partition(int argc, char** argv) {
    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(4);

    // kGran=18, kHalo=72: at check 1 dev 0 shrinks (900 -> ~702), dev 1 is pruned to 0,
    // dev 2 grows, and dev 3 grows. At check 2 dev 0 is frozen by the elasticity guard
    // while dev 3 shrinks unclamped, dev 1 re-admits just above kHalo (~90), and dev 2
    // grows; donor subtraction from dev 1 must not shrink dev 1 into (0, kHalo).
    constexpr std::size_t kGran = 18;
    constexpr std::size_t kHalo = 72;
    constexpr std::size_t kElems = 3600; // 200 * 18
    rt.set_partition({kElems, 1, sizeof(float), kGran});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.total_iterations = 200;

    auto step = rt.step("adaptive_elasticity_donor_halo")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .with_halo_exchange({kHalo, {field}})
                    .build();

    rt.start_timing();
    // Check 1 (it=5, W=5): dev 1 pruned (cached cap 3k); dev 0 shrinks (900 -> ~702);
    // dev 2 and dev 3 grow. Max step time is 0.300 s/it (rollback limit 0.345 s/it).
    rt.set_simulated_times({0.025, 1.500, 0.010, 0.015});
    for (int it = 1; it <= 5; ++it) rt.execute(step);

    const auto after_1 = rt.partitions();
    assert(after_1[1].element_count == 0);
    assert(after_1[0].element_count < 900);

    // Check 2 (it=15, W=10): dev 0 and dev 3 degrade heavily (while staying <= 0.345 s/it
    // to avoid circuit-breaker rollback) and dev 2 slows moderately; dev 1 re-admits (~90)
    // and dev 0 freezes via elasticity guard.
    const double t0 = 10.0 * static_cast<double>(after_1[0].element_count) / 3500.0;
    const double t2 = 10.0 * static_cast<double>(after_1[2].element_count) / 70000.0;
    const double t3 = 10.0 * static_cast<double>(after_1[3].element_count) / 3500.0;
    rt.set_simulated_times({t0, 0.0, t2, t3});
    for (int it = 6; it <= 15; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 2);
    assert(report.balance[1].iteration == 15);
    assert(report.balance[1].applied);
    assert(report.balance[1].reason.find("elasticity") != std::string::npos);

    const auto& parts = rt.partitions();
    // Under share-space clamping, dev 1 either stays cleanly pruned (0) or re-admits >= kHalo;
    // it must never land in the invalid sub-halo range (0, kHalo).
    assert(parts[1].element_count == 0 || parts[1].element_count >= kHalo);
    std::size_t total = 0;
    for (const auto& p : parts) {
        assert(p.global_offset % kGran == 0);
        assert(p.element_count % kGran == 0);
        assert(p.element_count == 0 || p.element_count >= kHalo);
        total += p.element_count;
    }
    assert(total == kElems);
    assert_vector_equal_across_ranks(report.balance[1].elements_after, rt.communicator());

    std::cout << "  [elasticity_donor_halo] OK (parts="
              << parts[0].element_count << "," << parts[1].element_count << ","
              << parts[2].element_count << "," << parts[3].element_count
              << " | " << report.balance[1].reason << ")\n";
}

void test_uniform_workload_elasticity_unaffected(int argc, char** argv) {
    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(4);

    constexpr std::size_t kElems = 65536;
    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.total_iterations = 200;

    auto step = rt.step("adaptive_uniform_elasticity")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // Check 1 (it=5, W=5): uniform work density; device 0 is 4x slower (0.040 vs 0.010 s/it).
    // Shrinks device 0 from 16,384 down to ~5,120.
    rt.set_simulated_times({0.200, 0.050, 0.050, 0.050});
    for (int it = 1; it <= 5; ++it) rt.execute(step);

    // Check 2 (it=15, W=10): dev 0 time scales strictly with N_0 (E_0 == 1.00 >= 0.20),
    // while devices 1-3 become 2x faster (0.005 s/it at baseline size).
    // Normal adaptive convergence must proceed with neither elasticity clamping nor rollback.
    const auto parts_after_1 = rt.partitions();
    std::vector<double> w2_times(4, 0.0);
    w2_times[0] = 10.0 * (static_cast<double>(parts_after_1[0].element_count) / 16384.0) * 0.040;
    for (std::size_t d = 1; d < 4; ++d) {
        w2_times[d] = 10.0 * (static_cast<double>(parts_after_1[d].element_count) / 16384.0) * 0.005;
    }
    rt.set_simulated_times(w2_times);
    for (int it = 6; it <= 15; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 2);
    assert(report.balance[0].applied);
    assert(report.balance[1].applied);
    // Peer speedup reduces normalized tau_0 drop so continuous lambda=clamp(E_tilde_0,0,1)
    // smoothly damps (not freezes) dev 0's shrink while avoiding rollback and cooldown.
    assert(report.balance[1].elements_after[0] < parts_after_1[0].element_count);
    assert(report.balance[1].reason.find("froze") == std::string::npos);
    assert(report.balance[1].reason.find("rollback") == std::string::npos);
    assert(report.balance[1].reason.find("cooldown") == std::string::npos);

    std::size_t total = 0;
    for (std::size_t c : report.balance[1].elements_after) total += c;
    assert(total == kElems);
    assert_vector_equal_across_ranks(report.balance[1].elements_after, rt.communicator());

    std::cout << "  [uniform_unaffected] OK (dev0: " << parts_after_1[0].element_count
              << " -> " << report.balance[1].elements_after[0]
              << " | " << report.balance[1].reason << ")\n";
}

void test_post_warmup_under_relaxation_damping(int argc, char** argv) {
    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(2);

    constexpr std::size_t kElems = 65536;
    constexpr std::size_t kUnit = 256;
    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.total_iterations = 200;

    auto step = rt.step("adaptive_damping")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // Check 1 (it=5, W=5): initial escape from equal split (32768/32768).
    // Dev 0 is 3x faster than dev 1 -> raw share {0.75, 0.25}.
    // Full proportional step (beta = 1.0) moves to exact {49152, 16384}.
    rt.set_simulated_times({0.050, 0.150});
    for (int it = 1; it <= 5; ++it) rt.execute(step);

    // Check 2 (it=15, W=10): cache-cliff transition where dev 1 throughput jumps to match dev 0
    // (cap = 3.2768e6 elems/s each, keeping step times <= 0.030 s/it so circuit breaker does not trip).
    // Raw share jumps to {0.50, 0.50}. Post-warmup under-relaxation (beta = 0.65) must yield
    // s_1 = 0.35 * 0.25 + 0.65 * 0.50 = 0.4125 (~27034 elems), NOT overshoot to 32768.
    constexpr double kPostCliffCap = 3276800.0;
    const auto after_1 = rt.partitions();
    std::vector<double> w2_times = {
        10.0 * static_cast<double>(after_1[0].element_count) / kPostCliffCap,
        10.0 * static_cast<double>(after_1[1].element_count) / kPostCliffCap,
    };
    rt.set_simulated_times(w2_times);
    for (int it = 6; it <= 15; ++it) rt.execute(step);

    // Check 3 (it=23, W=8): same equal-capacity regime continues damped approach toward 0.50.
    const auto after_2 = rt.partitions();
    std::vector<double> w3_times = {
        8.0 * static_cast<double>(after_2[0].element_count) / kPostCliffCap,
        8.0 * static_cast<double>(after_2[1].element_count) / kPostCliffCap,
    };
    rt.set_simulated_times(w3_times);
    for (int it = 16; it <= 23; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 3);
    assert(report.balance[0].iteration == 5);
    assert(report.balance[0].applied);
    assert(report.balance[0].elements_after[0] == 49152);
    assert(report.balance[0].elements_after[1] == 16384);
    assert(report.balance[0].reason.find("beta=1.00") != std::string::npos);

    assert(report.balance[1].iteration == 15);
    assert(report.balance[1].applied);
    const std::size_t expected_2 = static_cast<std::size_t>(std::llround(0.375 * static_cast<double>(kElems)));
    const std::size_t got_2 = report.balance[1].elements_after[1];
    assert(got_2 > 16384 && got_2 < 32768);
    assert((got_2 > expected_2 ? got_2 - expected_2 : expected_2 - got_2) <= kUnit);
    assert(report.balance[1].elements_after[0] + got_2 == kElems);
    assert(report.balance[1].reason.find("secant beta=0.50") != std::string::npos);

    assert(report.balance[2].iteration == 23);
    assert(report.balance[2].applied);
    const std::size_t got_3 = report.balance[2].elements_after[1];
    // At Check 3, apparent capacity share is steady (delta_s_hat == 0.0), so full gain 1.0
    // converges directly to the 50/50 equilibrium (32,768) without lingering under-relaxation.
    assert(got_3 == 32768);
    assert(report.balance[2].elements_after[0] + got_3 == kElems);
    assert(report.balance[2].reason.find("beta=1.00") != std::string::npos);
    assert_vector_equal_across_ranks(report.balance[2].elements_after, rt.communicator());

    std::cout << "  [under_relaxation_damping] OK (dev1: 32768 -> "
              << report.balance[0].elements_after[1] << " -> " << got_2 << " -> " << got_3 << ")\n";
}

void test_sub_threshold_pruning_halo_validity_and_readmission(int argc, char** argv) {
    int comm_size = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);

    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(4);

    constexpr std::size_t kElems = 65536;
    constexpr std::size_t kHaloWidth = 256;
    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.total_iterations = 200;

    auto step = rt.step("adaptive_prune_readmit")
                    .with_balance(policy)
                    .with_halo_exchange({kHaloWidth, {field}})
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // Check 1 (it=5, W=5): interior device 1 is 100x slower than peers 0, 2, 3
    // (raw share ~0.0033 < 0.02). Halo exchange overhead (~102 us/it) outweighs compute
    // contribution, so device 1 must be pruned to 0 elements while active peers conserve kElems.
    rt.set_simulated_times({0.005, 0.500, 0.005, 0.005});
    for (int it = 1; it <= 5; ++it) rt.execute(step);

    // Check 2 (it=15, W=10): pass NaN for pruned device 1; zero-element safety must
    // preserve its cached capacity without NaN/div-by-zero and keep it pruned.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    rt.set_simulated_times({0.0133, nan, 0.0133, 0.0133});
    for (int it = 6; it <= 15; ++it) rt.execute(step);

    // Check 3 (it=35, W=20): peers 0, 2, 3 degrade heavily (200,000 elems/s each), while
    // device 1's cached per-iteration capacity (16,384 / 0.100 = 163,840 elems/s from W=5)
    // stays normalized across window lengths -> full gain 1.0 (delta_s_1 == 0).
    const auto parts_pruned = rt.partitions();
    std::vector<double> w3_times(4, 0.0);
    for (std::size_t d = 0; d < 4; ++d) {
        w3_times[d] = (parts_pruned[d].element_count == 0)
            ? 0.0
            : (20.0 * static_cast<double>(parts_pruned[d].element_count) / 200000.0);
    }
    rt.set_simulated_times(w3_times);
    for (int it = 16; it <= 35; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 3);

    // Check 1: dev 1 pruned to 0, domain conserved and contiguous.
    assert(report.balance[0].iteration == 5);
    assert(report.balance[0].applied);
    assert(report.balance[0].elements_after[1] == 0);
    assert(report.balance[0].elements_after[0] >= kHaloWidth);
    assert(report.balance[0].elements_after[2] >= kHaloWidth);
    assert(report.balance[0].elements_after[3] >= kHaloWidth);
    assert(report.balance[0].reason.find("pruned dev 1") != std::string::npos);
    std::size_t sum_1 = 0;
    for (std::size_t c : report.balance[0].elements_after) sum_1 += c;
    assert(sum_1 == kElems);
    assert(parts_pruned[1].element_count == 0);
    assert(parts_pruned[0].global_offset + parts_pruned[0].element_count == parts_pruned[2].global_offset);

    // Check 2: remains safely pruned despite NaN timing on 0-element partition.
    assert(report.balance[1].iteration == 15);
    assert(!report.balance[1].applied);
    assert(report.balance[1].elements_after[1] == 0);
    assert(report.balance[1].reason.find("nan") == std::string::npos);
    assert(report.balance[1].reason.find("NaN") == std::string::npos);

    // Check 3: dev 1 re-admitted from window-normalized cached capacity after peer degradation.
    assert(report.balance[2].iteration == 35);
    assert(report.balance[2].applied);
    const std::size_t readmitted = report.balance[2].elements_after[1];
    assert(readmitted >= kHaloWidth);
    const double expected_share = 163840.0 / (3.0 * 200000.0 + 163840.0);
    const std::size_t expected_elems =
        static_cast<std::size_t>(std::llround(expected_share * static_cast<double>(kElems)));
    assert((readmitted > expected_elems ? readmitted - expected_elems : expected_elems - readmitted) <= 256);
    assert(report.balance[2].reason.find("re-admitted dev 1") != std::string::npos);
    std::size_t sum_3 = 0;
    for (std::size_t c : report.balance[2].elements_after) sum_3 += c;
    assert(sum_3 == kElems);
    assert_vector_equal_across_ranks(report.balance[2].elements_after, rt.communicator());

    std::cout << "  [prune_and_readmit] OK (ranks=" << comm_size
              << " dev1: 16384 -> 0 -> 0 -> " << report.balance[2].elements_after[1] << ")\n";
}

void test_sub_threshold_device_kept_when_compute_outweighs_overhead(int argc, char** argv) {
    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(2);

    constexpr std::size_t kElems = 65536;
    constexpr std::size_t kHaloWidth = 256;
    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.total_iterations = 200;

    auto step = rt.step("adaptive_keep_sub_threshold")
                    .with_balance(policy)
                    .with_halo_exchange({kHaloWidth, {field}})
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // Exact 63:1 capacity ratio (s_raw[1] = 1/64 = 0.015625 < 0.02) on a slow kernel:
    // cap_0 = 322,560 elems/s, cap_1 = 5,120 elems/s.
    // compute_gain = (65536 - 64512) / 322560 = 3.17 ms/it >> 102 us halo overhead.
    // Device 1 must NOT be pruned.
    constexpr double kCap0 = 322560.0;
    constexpr double kCap1 = 5120.0;
    rt.set_simulated_times({
        5.0 * 32768.0 / kCap0,
        5.0 * 32768.0 / kCap1,
    });
    for (int it = 1; it <= 5; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 1);
    assert(report.balance[0].applied);
    assert(report.balance[0].elements_after[0] == 64512);
    assert(report.balance[0].elements_after[1] == 1024);
    assert(report.balance[0].reason.find("pruned") == std::string::npos);
    assert_vector_equal_across_ranks(report.balance[0].elements_after, rt.communicator());

    std::cout << "  [keep_profitable_sub_threshold] OK (parts: "
              << report.balance[0].elements_after[0] << ", "
              << report.balance[0].elements_after[1] << ")\n";
}

void test_pruning_keeps_at_least_one_active_device(int argc, char** argv) {
    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(2);

    constexpr std::size_t kElems = 65536;
    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.total_iterations = 200;

    auto step = rt.step("adaptive_keep_one_active")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // Device 1 is 1000x slower than device 0 -> dev 1 pruned, dev 0 keeps entire domain.
    rt.set_simulated_times({0.005, 5.000});
    for (int it = 1; it <= 5; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 1);
    assert(report.balance[0].applied);
    assert(report.balance[0].elements_after[0] == kElems);
    assert(report.balance[0].elements_after[1] == 0);
    assert(report.balance[0].reason.find("pruned dev 1") != std::string::npos);
    assert_vector_equal_across_ranks(report.balance[0].elements_after, rt.communicator());

    std::cout << "  [keep_one_active] OK (parts: "
              << report.balance[0].elements_after[0] << ", "
              << report.balance[0].elements_after[1] << ")\n";
}

void test_sub_halo_device_pruned_despite_slow_kernel_compute_gain(int argc, char** argv) {
    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(2);

    // Slow kernel with large halo width: dev 1 share (~0.05) exceeds s_min=0.02 and
    // compute_gain >> split_overhead, yet 0.05 * 4096 = 205 < kHaloWidth (512).
    // propose_adaptive_division must prune dev 1 directly rather than emitting a
    // sub-halo partition and forcing an emergency rebalance_to() in execute().
    constexpr std::size_t kElems = 4096;
    constexpr std::size_t kHaloWidth = 512;
    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.total_iterations = 200;

    auto step = rt.step("adaptive_prune_sub_halo_slow_kernel")
                    .with_balance(policy)
                    .with_halo_exchange({kHaloWidth, {field}})
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // Cap ratio ~19:1 on a very slow kernel (t_0 = 0.05 s/it, t_1 = 0.95 s/it):
    // compute_gain (~47 ms/it) >> halo split overhead (~0.1 ms), but 205 < 512 halo.
    rt.set_simulated_times({0.250, 4.750});
    for (int it = 1; it <= 5; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 1);
    assert(report.balance[0].applied);
    assert(report.balance[0].policy == "adaptive");
    assert(report.balance[0].elements_after[0] == kElems);
    assert(report.balance[0].elements_after[1] == 0);
    assert(report.balance[0].reason.find("pruned dev 1") != std::string::npos);
    assert_vector_equal_across_ranks(report.balance[0].elements_after, rt.communicator());

    std::cout << "  [prune_sub_halo_slow_kernel] OK (parts: "
              << report.balance[0].elements_after[0] << ", "
              << report.balance[0].elements_after[1] << " | "
              << report.balance[0].reason << ")\n";
}

void test_halo_safety_cache_skips_steady_state_collectives_and_revalidates(int argc, char** argv) {
    int comm_size = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);

    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    const int total_devs = std::max(2, comm_size * 2);
    rt.set_simulated_devices_count(total_devs);

    constexpr std::size_t kElems = 3072;
    constexpr std::size_t kHaloSmall = 64;
    constexpr std::size_t kHaloLarge = 2048;

    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    auto step_small = rt.step("halo_cache_small")
                          .with_halo_exchange({kHaloSmall, {field}})
                          .build();
    auto step_large = rt.step("halo_cache_large")
                          .with_halo_exchange({kHaloLarge, {field}})
                          .build();

    // Prime the cache with one validated step on the initial equal layout.
    rt.execute(step_small);

    // Steady-state iterations with unchanged layout and same halo width must
    // incur zero halo-validation MPI_Allreduce calls (Phase::mpi_balance == 0).
    rt.start_timing();
    for (int it = 0; it < 100; ++it) {
        rt.execute(step_small);
    }
    rt.stop_timing();

    const auto steady_report = rt.timing_report();
    double steady_max_mpi_bal = 0.0;
    if (rt.rank() == 0) {
        assert(!steady_report.ranks.empty());
        for (const auto& rr : steady_report.ranks) {
            steady_max_mpi_bal = std::max(steady_max_mpi_bal, rr.mpi_balance_seconds);
        }
        assert(steady_max_mpi_bal == 0.0);
    }

    // Reset partition and validate initial layout against kHaloMid (equal split >= 512 for np<=2).
    rt.set_partition({kElems, 1, sizeof(float), 1});
    constexpr std::size_t kHaloMid = 512;
    auto step_mid = rt.step("halo_cache_mid")
                        .with_halo_exchange({kHaloMid, {field}})
                        .build();
    // Validate initial layout against kHaloMid (equal split >= 512 for np<=2).
    rt.execute(step_mid);

    // Explicitly create a 256-element micro-partition (< 512 halo width).
    std::vector<float> tiny_loads(static_cast<std::size_t>(total_devs), 1.0f);
    tiny_loads[0] = static_cast<float>(256.0 / static_cast<double>(kElems));
    for (int i = 1; i + 1 < total_devs; ++i) {
        tiny_loads[static_cast<std::size_t>(i)] =
            static_cast<float>((256.0 + static_cast<double>(i) * 512.0) / static_cast<double>(kElems));
    }
    rt.rebalance_to(tiny_loads);

    // Next execute() MUST re-validate and prune the sub-halo partition identically
    // across all MPI ranks.
    rt.execute(step_mid);
    std::vector<std::size_t> counts_after_rebal;
    std::size_t total_after_rebal = 0;
    for (const auto& p : rt.partitions()) {
        assert(p.element_count == 0 || p.element_count >= kHaloMid);
        counts_after_rebal.push_back(p.element_count);
        total_after_rebal += p.element_count;
    }
    assert(total_after_rebal == kElems);
    assert(counts_after_rebal[0] == 0);
    assert_vector_equal_across_ranks(counts_after_rebal, rt.communicator());

    // After pruning, steady-state steps again incur zero mpi_balance time.
    rt.start_timing();
    for (int it = 0; it < 50; ++it) {
        rt.execute(step_mid);
    }
    rt.stop_timing();
    const auto post_prune_report = rt.timing_report();
    if (rt.rank() == 0) {
        assert(!post_prune_report.ranks.empty());
        for (const auto& rr : post_prune_report.ranks) {
            assert(rr.mpi_balance_seconds == 0.0);
        }
    }

    // A larger halo width on the SAME partition layout MUST invalidate the cache
    // and re-validate (for kElems=3072, kHaloLarge=2048 forces a single active device).
    rt.set_partition({kElems, 1, sizeof(float), 1});
    rt.execute(step_small);  // warms cache at kHaloSmall=64
    rt.execute(step_large);  // must re-validate at kHaloLarge=2048
    std::vector<std::size_t> counts_after_large;
    std::size_t active_large = 0;
    std::size_t total_after_large = 0;
    for (const auto& p : rt.partitions()) {
        if (p.element_count > 0) {
            ++active_large;
            assert(p.element_count >= kHaloLarge);
        }
        counts_after_large.push_back(p.element_count);
        total_after_large += p.element_count;
    }
    assert(total_after_large == kElems);
    assert(active_large == 1);
    assert_vector_equal_across_ranks(counts_after_large, rt.communicator());

    if (rt.rank() == 0) {
        std::cout << "  [halo_safety_cache] OK (steady_mpi_bal=" << steady_max_mpi_bal << "s)\n";
    }
}

void test_power_of_two_and_non_power_of_two_granularity_alignment(int argc, char** argv) {
    struct Case {
        std::size_t elems;
        std::size_t gran;
        int devs;
    };
    const std::vector<Case> cases = {
        {1000, 64, 4},    // power-of-two, n / 256 < devs (hits granularity fallback cut path)
        {4300, 512, 4},   // power-of-two > kLaunchAlignment with trailing remainder 204
        {1057, 100, 4},   // non-power-of-two with trailing remainder 57
        {300, 17, 4},     // prime non-power-of-two with trailing remainder 11
    };
    const std::vector<std::vector<float>> load_schedules = {
        {0.13f, 0.41f, 0.77f, 1.0f},
        {0.0f, 0.33f, 0.67f, 1.0f},
        {0.55f, 0.55f, 0.99f, 1.0f},
        {0.25f, 0.50f, 0.75f, 1.0f},
    };

    for (const Case& tc : cases) {
        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        rt.set_simulated_devices_count(tc.devs);
        rt.set_partition({tc.elems, 1, sizeof(float), tc.gran});

        auto check_layout = [&]() {
            const auto& parts = rt.partitions();
            assert(parts.size() == static_cast<std::size_t>(tc.devs));
            std::size_t offset = 0;
            std::vector<std::size_t> counts;
            for (std::size_t i = 0; i < parts.size(); ++i) {
                assert(parts[i].global_offset == offset);
                assert((parts[i].global_offset % tc.gran) == 0);
                if (i + 1 < parts.size()) {
                    assert((parts[i].element_count % tc.gran) == 0);
                }
                offset += parts[i].element_count;
                counts.push_back(parts[i].element_count);
            }
            assert(offset == tc.elems);
            assert_vector_equal_across_ranks(counts, rt.communicator());
        };

        check_layout();
        for (const auto& loads : load_schedules) {
            rt.rebalance_to(loads);
            check_layout();
        }
    }

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "  [granularity_alignment] OK (pow2 + non-pow2 cases=" << cases.size() << ")\n";
    }
}

void test_global_stiffening_normalized_elasticity_and_no_false_rollback(int argc, char** argv) {
    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(2);

    constexpr std::size_t kElems = 65536;
    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.total_iterations = 200;

    auto step = rt.step("adaptive_global_stiffening")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // Check 1 (it=5, W=5): dev 0 slightly slower (0.022 s/it) than dev 1 (0.018 s/it).
    // Dev 0 shrinks ~10% (32768 -> ~29440); dev 1 grows ~10% (32768 -> ~36096).
    rt.set_simulated_times({0.110, 0.090});
    for (int it = 1; it <= 5; ++it) rt.execute(step);

    const auto after_1 = rt.partitions();
    assert(after_1[0].element_count < 32768);

    // Check 2 (it=15, W=10): uniform +25% global stiffening hits BOTH devices.
    // Raw step times jump from 0.022 s/it to ~0.0247 s/it (and recipient dev 1 jumps
    // from 0.018 to ~0.0248 s/it). Reference-normalized gamma ~= 1.25 absorbs the
    // global slowdown without triggering a false rollback.
    const double stiff = 1.25;
    const double base_rate = 0.022 / 32768.0; // old dev 0 seconds/element
    const double fast_rate = 0.018 / 32768.0; // old dev 1 seconds/element
    const double t0_w2 = 10.0 * static_cast<double>(after_1[0].element_count) * base_rate * stiff;
    const double t1_w2 = 10.0 * static_cast<double>(after_1[1].element_count) * fast_rate * stiff;
    rt.set_simulated_times({t0_w2, t1_w2});
    for (int it = 6; it <= 15; ++it) rt.execute(step);

    // Check 3 (it=35, W=20): uniform +35% global stiffening AND dev 0 drifts slower
    // by 15% relative to dev 1 -> must track drift without false rollback or elasticity freeze.
    const auto after_2 = rt.partitions();
    const double t0_w3 = 20.0 * static_cast<double>(after_2[0].element_count) * base_rate * 1.35 * 1.15;
    const double t1_w3 = 20.0 * static_cast<double>(after_2[1].element_count) * fast_rate * 1.35;
    rt.set_simulated_times({t0_w3, t1_w3});
    for (int it = 16; it <= 35; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 3);
    assert(report.balance[0].applied);

    // Check 2: no false rollback despite raw global slowdown exceeding 1.12x (or 1.25x with stronger factor).
    assert(report.balance[1].reason.find("rollback") == std::string::npos);
    assert(report.balance[1].reason.find("elasticity") == std::string::npos);

    // Check 3: normalized elasticity must not freeze global stiffening + drift tracking.
    assert(report.balance[2].reason.find("rollback") == std::string::npos);
    assert(report.balance[2].reason.find("froze") == std::string::npos);

    // Also test a severe +25% uniform global stiffening where recipient dev 1 exceeds
    // 1.15 * T_max_before (old hardcoded tolerance) — reference normalization must NOT roll back.
    auto rt2 = harmony::Runtime::create(argc, argv);
    rt2.set_verbose(false);
    rt2.set_simulated_devices_count(2);
    rt2.set_partition({kElems, 1, sizeof(float), 1});
    auto field2 = rt2.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                    nullptr, harmony::RedistributionDependency::proportional});
    auto step2 = rt2.step("adaptive_global_stiffening_severe")
                     .with_balance(policy)
                     .tag_field(field2, harmony::StepFieldRole::rebalance_source)
                     .build();
    rt2.start_timing();
    // Check 1 (it=5, W=5): {0.110, 0.090} -> T_max_before = 0.022 s/it; old limit 1.15*0.022 = 0.0253 s/it.
    rt2.set_simulated_times({0.110, 0.090});
    for (int it = 1; it <= 5; ++it) rt2.execute(step2);
    // Check 2 (it=15, W=10): both devices uniformly stiffen to 0.028 s/it (+27% over T_max_before).
    // gamma = 0.028 / 0.022 = 1.273, so limit >= 0.028 -> MUST NOT roll back!
    rt2.set_simulated_times({0.280, 0.280});
    for (int it = 6; it <= 15; ++it) rt2.execute(step2);
    rt2.stop_timing();

    const auto report2 = rt2.timing_report();
    assert(report2.balance.size() == 2);
    assert(report2.balance[0].applied);
    assert(report2.balance[1].reason.find("rollback") == std::string::npos);

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "  [global_stiffening] OK (it15=" << report2.balance[1].reason << ")\n";
    }
}

void test_secant_damping_cache_cliff_and_exogenous_drift_full_gain(int argc, char** argv) {
    // Part A: 4% -> 8% L3 cache cliff bounce damped locally via 1D Secant Damping (beta = 0.50 -> 6%).
    {
        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        rt.set_simulated_devices_count(2);

        constexpr std::size_t kElems = 65536;
        constexpr std::size_t kUnit = 256;
        rt.set_partition({kElems, 1, sizeof(float), 1});
        auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                      nullptr, harmony::RedistributionDependency::proportional});

        harmony::AutoBalancePolicy policy;
        policy.mode = harmony::BalanceMode::adaptive;
        policy.warmup = 5;
        policy.total_iterations = 200;

        auto step = rt.step("adaptive_secant_cliff")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        rt.start_timing();
        // Check 1 (it=5, W=5): equal split {0.50, 0.50}. Apparent share {0.08, 0.92}.
        // Initial probe (gain 1.0) moves dev 0 from 0.50 -> 0.08 (~5120).
        rt.set_simulated_times({0.460, 0.040});
        for (int it = 1; it <= 5; ++it) rt.execute(step);

        // Check 2 (it=15, W=10): steady at {0.08, 0.92} (no-op) so next move starts with s_prev=0.08.
        rt.set_simulated_times({0.100, 0.100});
        for (int it = 6; it <= 15; ++it) rt.execute(step);

        // Check 3 (it=35, W=20): exogenous drop to apparent share {0.04, 0.96} (delta_s == 0 -> gain 1.0).
        // Moves dev 0 cleanly from 0.08 -> 0.04 (~2560).
        const auto after_2 = rt.partitions();
        const double w3_t0 = 20.0 * static_cast<double>(after_2[0].element_count) / 400000.0;
        const double w3_t1 = 20.0 * static_cast<double>(after_2[1].element_count) / 9600000.0;
        rt.set_simulated_times({w3_t0, w3_t1});
        for (int it = 16; it <= 35; ++it) rt.execute(step);

        const auto after_3 = rt.partitions();
        assert(after_3[0].element_count > 2000 && after_3[0].element_count < 3200);

        // Check 4 (it=43, W=8): L3 cache cliff bounce! At 4% share, dev 0 fits in L3 cache and
        // its apparent capacity share jumps back from 0.04 -> 0.08!
        // delta_s_0 = 0.04 - 0.08 = -0.04, delta_s_hat_0 = 0.08 - 0.04 = +0.04.
        // Secant Damping: beta_0 = 0.04 / (0.04 + 0.04) = 0.50 -> dev 0 moves to ~0.06 (~3932),
        // NOT bouncing back to 0.08 (~5120).
        const double w4_t0 = 8.0 * static_cast<double>(after_3[0].element_count) / 800000.0;
        const double w4_t1 = 8.0 * static_cast<double>(after_3[1].element_count) / 9200000.0;
        rt.set_simulated_times({w4_t0, w4_t1});
        for (int it = 36; it <= 43; ++it) rt.execute(step);
        rt.stop_timing();

        const auto report = rt.timing_report();
        assert(report.balance.size() == 4);
        assert(report.balance[3].applied);
        const std::size_t got_dev0 = report.balance[3].elements_after[0];
        const std::size_t expected_dev0 = static_cast<std::size_t>(std::llround(0.06 * static_cast<double>(kElems)));
        assert(got_dev0 > 2800 && got_dev0 < 4800);
        assert((got_dev0 > expected_dev0 ? got_dev0 - expected_dev0 : expected_dev0 - got_dev0) <= 2 * kUnit);
        assert(report.balance[3].reason.find("secant") != std::string::npos);
        assert_vector_equal_across_ranks(report.balance[3].elements_after, rt.communicator());
    }

    // Part B: Exogenous drift with delta_s_i == 0 applies full gain 1.0 (no damping).
    {
        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        rt.set_simulated_devices_count(2);

        constexpr std::size_t kElems = 65536;
        constexpr std::size_t kUnit = 256;
        rt.set_partition({kElems, 1, sizeof(float), 1});
        auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                      nullptr, harmony::RedistributionDependency::proportional});

        harmony::AutoBalancePolicy policy;
        policy.mode = harmony::BalanceMode::adaptive;
        policy.warmup = 5;
        policy.total_iterations = 200;

        auto step = rt.step("adaptive_exogenous_drift")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        rt.start_timing();
        // Check 1 (it=5, W=5): stationary equal split -> no move (delta_s = 0).
        rt.set_simulated_times({0.050, 0.050});
        for (int it = 1; it <= 5; ++it) rt.execute(step);

        // Check 2 (it=15, W=10): exogenous drift drops dev 0 share from 0.50 -> 0.30.
        // Because delta_s_0 == 0, full gain 1.0 MUST apply -> dev 0 moves straight to ~0.30 (~19661).
        rt.set_simulated_times({0.700, 0.300});
        for (int it = 6; it <= 15; ++it) rt.execute(step);
        rt.stop_timing();

        const auto report = rt.timing_report();
        assert(report.balance.size() == 2);
        assert(!report.balance[0].applied);
        assert(report.balance[1].applied);
        const std::size_t got_dev0 = report.balance[1].elements_after[0];
        const std::size_t expected_dev0 = static_cast<std::size_t>(std::llround(0.30 * static_cast<double>(kElems)));
        assert((got_dev0 > expected_dev0 ? got_dev0 - expected_dev0 : expected_dev0 - got_dev0) <= kUnit);
        assert(report.balance[1].reason.find("beta=1.00") != std::string::npos);
        assert_vector_equal_across_ranks(report.balance[1].elements_after, rt.communicator());
    }

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "  [secant_and_exogenous_drift] OK\n";
    }
}

void test_reference_normalized_rollback_and_2w_bitmask_cooldown(int argc, char** argv) {
    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(3);

    constexpr std::size_t kElems = 49152;
    constexpr std::size_t kPart = kElems / 3;
    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.total_iterations = 400;

    auto step = rt.step("adaptive_rollback_2w")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // Check 1 (it=5, W=5): boundary 0 moves left (-1); boundary 1 stays at 2 * kPart.
    rt.set_simulated_times({0.300, 0.100, 0.150});
    for (int it = 1; it <= 5; ++it) rt.execute(step);

    // Check 2 (it=15, W=10): recipient dev 1 spikes to 0.080 s/it while non-recipient dev 0
    // drops to 0.040 s/it -> gamma = 0.040/0.060 = 0.667, limit ~= 0.040 + T_mig/10 < 0.080.
    // Must roll back and set directional cooldown for 2 * W = 20 steps (until it=35, NO 64 floor!).
    rt.set_simulated_times({0.400, 0.800, 0.200});
    for (int it = 6; it <= 15; ++it) rt.execute(step);

    // Check 3 (it=35, W=20 >= 35): 2 * W cooldown has expired (old 64-step floor would block until it=79).
    rt.set_simulated_times({1.200, 0.400, 0.600});
    for (int it = 16; it <= 35; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 3);
    const auto initial_layout = report.balance[0].elements_before;
    assert(initial_layout[0] == kPart && initial_layout[1] == kPart && initial_layout[2] == kPart);

    assert(report.balance[1].iteration == 15);
    assert(report.balance[1].applied);
    assert(report.balance[1].elements_after == initial_layout);
    assert(report.balance[1].reason.find("rollback") != std::string::npos);
    assert(report.balance[1].reason.find("until it 35") != std::string::npos);

    assert(report.balance[2].iteration == 35);
    assert(report.balance[2].applied);
    assert(report.balance[2].elements_after[0] < kPart);
    assert_vector_equal_across_ranks(report.balance[2].elements_after, rt.communicator());

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "  [rollback_2w_bitmask] OK (it15=" << report.balance[1].reason << ")\n";
    }
}

void test_hwtopolb_splitmix_seed_zero_determinism_and_no_state_pollution(int argc, char** argv) {
    auto run_adaptive = [&](harmony::BalanceAlgorithm algo, float perturb, unsigned int seed) {
        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        rt.set_simulated_devices_count(2);

        constexpr std::size_t kElems = 65536;
        rt.set_partition({kElems, 1, sizeof(float), 1});
        auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                      nullptr, harmony::RedistributionDependency::proportional});

        harmony::AutoBalancePolicy policy;
        policy.mode = harmony::BalanceMode::adaptive;
        policy.algorithm = algo;
        policy.perturbation_factor = perturb;
        policy.seed = seed;
        policy.warmup = 5;
        policy.total_iterations = 200;

        auto step = rt.step("adaptive_hwtopolb_det")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        rt.start_timing();
        // Equal measured capacities across two checks: hwtopolb perturbs the proposed
        // layout, but must NOT pollute Coherence history (H_coh must match erad).
        rt.set_simulated_times({0.050, 0.050});
        for (int it = 1; it <= 5; ++it) rt.execute(step);
        const auto after_1 = rt.partitions();
        rt.set_simulated_times({
            10.0 * static_cast<double>(after_1[0].element_count) / 655360.0,
            10.0 * static_cast<double>(after_1[1].element_count) / 655360.0,
        });
        for (int it = 6; it <= 15; ++it) rt.execute(step);
        rt.stop_timing();

        return rt.timing_report();
    };

    const auto erad_rep = run_adaptive(harmony::BalanceAlgorithm::erad, 0.0f, 0u);
    const auto hw_a = run_adaptive(harmony::BalanceAlgorithm::hwtopolb, 0.20f, 0u);
    const auto hw_b = run_adaptive(harmony::BalanceAlgorithm::hwtopolb, 0.20f, 0u);

    assert(hw_a.balance.size() >= 2);
    assert(hw_b.balance.size() == hw_a.balance.size());
    assert(hw_a.balance[0].seed != 0u);
    // Strict determinism with seed = 0 across repeated runs.
    assert(hw_a.balance[0].seed == hw_b.balance[0].seed);
    assert(hw_a.balance[0].elements_after == hw_b.balance[0].elements_after);
    assert(hw_a.balance[1].seed == hw_b.balance[1].seed);
    assert(hw_a.balance[1].elements_after == hw_b.balance[1].elements_after);

    // Identical across MPI ranks.
    assert_vector_equal_across_ranks(hw_a.balance[0].elements_after, MPI_COMM_WORLD);
    assert_vector_equal_across_ranks(hw_a.balance[1].elements_after, MPI_COMM_WORLD);

    // Unpolluted Coherence history: H_coh matches erad identically when measured times are uniform.
    const std::size_t erad_hcoh_0 = parse_named_count(erad_rep.balance[0].reason, "H_coh=");
    const std::size_t hw_hcoh_0 = parse_named_count(hw_a.balance[0].reason, "H_coh=");
    assert(hw_hcoh_0 == erad_hcoh_0);

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "  [hwtopolb_splitmix_det] OK (seed0=" << hw_a.balance[0].seed
                  << " seed1=" << hw_a.balance[1].seed
                  << " H_coh=" << hw_hcoh_0 << ")\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    test_stationary_aimd_geometric_backoff_and_lockstep(argc, argv);
    test_post_migration_reset_and_unbounded_total_iterations(argc, argv);
    test_coherence_horizon_expands_on_gradual_drift_without_l2_threshold(argc, argv);
    test_coherence_horizon_contracts_on_volatile_workload(argc, argv);
    test_marginal_elasticity_guard_prevents_wavefront_starvation(argc, argv);
    test_circuit_breaker_rollback_and_directional_cooldown(argc, argv);
    test_rollback_cooldown_preserves_unrelated_boundary_cooldown(argc, argv);
    test_marginal_elasticity_guard_damps_weak_elasticity(argc, argv);
    test_marginal_elasticity_guard_preserves_granularity_alignment(argc, argv);
    test_marginal_elasticity_guard_handles_trailing_remainder_and_halo(argc, argv);
    test_halo_prune_last_partition_with_trailing_remainder(argc, argv);
    test_elasticity_halo_clamp_reports_froze_when_full_count_kept(argc, argv);
    test_elasticity_donor_subtraction_avoids_sub_halo_partition(argc, argv);
    test_uniform_workload_elasticity_unaffected(argc, argv);
    test_post_warmup_under_relaxation_damping(argc, argv);
    test_sub_threshold_pruning_halo_validity_and_readmission(argc, argv);
    test_sub_threshold_device_kept_when_compute_outweighs_overhead(argc, argv);
    test_pruning_keeps_at_least_one_active_device(argc, argv);
    test_sub_halo_device_pruned_despite_slow_kernel_compute_gain(argc, argv);
    test_halo_safety_cache_skips_steady_state_collectives_and_revalidates(argc, argv);
    test_power_of_two_and_non_power_of_two_granularity_alignment(argc, argv);
    test_global_stiffening_normalized_elasticity_and_no_false_rollback(argc, argv);
    test_secant_damping_cache_cliff_and_exogenous_drift_full_gain(argc, argv);
    test_reference_normalized_rollback_and_2w_bitmask_cooldown(argc, argv);
    test_hwtopolb_splitmix_seed_zero_determinism_and_no_state_pollution(argc, argv);

    if (rank == 0) {
        std::cout << "[PASS] test_adaptive_balance\n";
    }

    MPI_Finalize();
    return 0;
}
