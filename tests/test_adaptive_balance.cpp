// Behavioral tests for BalanceMode::adaptive: lockstep AIMD geometric
// scheduling, coherence-bounded amortization horizon, open-ended loops
// (total_iterations == 0), halo safety caching, and granularity alignment on
// the public harmony::Runtime facade.

#include "harmony/runtime.hpp"

#include <mpi.h>

#include <cassert>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

bool g_count_mpi = false;
int g_allreduce_count = 0;
int g_bcast_count = 0;

void reset_mpi_counters(bool enable) {
    g_allreduce_count = 0;
    g_bcast_count = 0;
    g_count_mpi = enable;
}

} // namespace

extern "C" int MPI_Allreduce(const void* sendbuf, void* recvbuf, int count,
                             MPI_Datatype datatype, MPI_Op op, MPI_Comm comm) {
    if (g_count_mpi) ++g_allreduce_count;
    return PMPI_Allreduce(sendbuf, recvbuf, count, datatype, op, comm);
}

extern "C" int MPI_Bcast(void* buffer, int count, MPI_Datatype datatype,
                         int root, MPI_Comm comm) {
    if (g_count_mpi) ++g_bcast_count;
    return PMPI_Bcast(buffer, count, datatype, root, comm);
}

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

    // Continuous harmonic Coherence Horizon: stationary runs achieve H_eff == R immediately
    // with no 20->40->80 crawl.
    assert(parse_named_count(report.balance[0].reason, "H_eff=") == 195);
    assert(parse_named_count(report.balance[1].reason, "H_eff=") == 185);
    assert(parse_named_count(report.balance[2].reason, "H_eff=") == 165);
    assert(parse_named_count(report.balance[3].reason, "H_eff=") == 125);
    assert(parse_named_count(report.balance[4].reason, "H_eff=") == 45);
    assert(parse_named_count(report.balance[0].reason, "H_coh=") == 195);
    assert(parse_named_count(report.balance[4].reason, "H_coh=") == 45);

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
    // Probe 1 at it=5: strong imbalance -> applied; prompt post-warmup check scheduled at it=10 (W_0=5).
    rt.set_simulated_times({0.500, 0.100});
    for (int it = 1; it <= 5; ++it) rt.execute(step);

    // Check 2 at it=10: dev 0 drops to 0.015 s/it (vs dev 1 0.010 s/it), so tau_0 falls from 0.833 -> 0.600
    // (partial elasticity lambda ~= 0.42 < 1) while non-recipient dev 0 remains bottleneck (no rollback).
    // Forward migration is applied with elasticity risk active, so next check uses W_0=5 (next at it=15).
    rt.set_simulated_times({0.075, 0.050});
    for (int it = 6; it <= 10; ++it) rt.execute(step);

    // After it=10, equal simulated times keep apparent capacities proportional to
    // current element counts, so the division is stationary and checks back off
    // geometrically: 15 (+5), 25 (+10), 45 (+20).
    rt.set_simulated_times({0.010, 0.010});
    for (int it = 11; it <= 55; ++it) rt.execute(step);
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

    const std::vector<std::size_t> expected_iters = {5, 10, 15, 25, 45};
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
    // Window 1 (it=5, W=5, harmonic H_eff=R=995 immediately):
    // gentle imbalance (gain ~= 10 us/it * 995 = 9.95 ms > cost ~120 us) migrates immediately
    // without waiting for a 10->20 crawl or being blocked by L2 threshold=0.99.
    rt.set_simulated_times({0.00500, 0.00510});
    for (int it = 1; it <= 5; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 1);
    assert(report.balance[0].iteration == 5);
    assert(report.balance[0].applied);
    assert(parse_named_count(report.balance[0].reason, "H_eff=") == 995);
    assert(parse_named_count(report.balance[0].reason, "H_coh=") == 995);

    std::cout << "  [drift_expands_horizon] OK (it5=" << report.balance[0].reason << ")\n";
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
    // Stationary check at it=75 has H_eff == R = 1925 (no 20->40->80 crawl).
    assert(parse_named_count(report.balance[3].reason, "H_eff=") == 1925);
    assert(parse_named_count(report.balance[3].reason, "H_coh=") == 1925);

    // At it=155 (delta_k=80, R=1845): TV shift D = 0.5 * 2 * |5/9 - 1/2| = 1/18.
    // Continuous harmonic H_eff = floor(1 / (1/1845 + (1/18)/80)) < R (no 0.03 cliff).
    const auto& last = report.balance[4];
    assert(last.iteration == 155);
    const double tv = 1.0 / 18.0;
    const std::size_t expected_coh = static_cast<std::size_t>(std::floor((80.0 / tv) + 1e-12));
    const std::size_t expected_eff =
        static_cast<std::size_t>(std::floor((1.0 / (1.0 / 1845.0 + tv / 80.0)) + 1e-12));
    assert(parse_named_count(last.reason, "H_coh=") == expected_coh);
    assert(parse_named_count(last.reason, "H_eff=") == expected_eff);
    assert(expected_eff < 1845);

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

    // Check 2 (it=10, W=5): device 0 stays at 0.040 s/it despite the shrink (E_0 = 0.0 < 0.20).
    // Without the elasticity guard, ERAD shrinks device 0 from ~2,048 down to ~256.
    // Elasticity guard must freeze further shrinking of device 0.
    rt.set_simulated_times({0.200, 0.020, 0.020, 0.020});
    for (int it = 6; it <= 10; ++it) rt.execute(step);

    // Check 3 (it=20, W=10): still stuck at 0.040 s/it -> must remain frozen.
    rt.set_simulated_times({0.400, 0.040, 0.040, 0.040});
    for (int it = 11; it <= 20; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    if (report.balance.size() != 3) { std::cerr << "unoverlapped size=" << report.balance.size() << "\n"; for (const auto& r : report.balance) std::cerr << "  it=" << r.iteration << " app=" << r.applied << " reason=" << r.reason << "\n"; } assert(report.balance.size() == 3);
    assert(report.balance[0].iteration == 5);
    assert(report.balance[0].applied);
    const std::size_t dev0_after_first = report.balance[0].elements_after[0];
    assert(dev0_after_first > 512 && dev0_after_first < 4096);  // shrank >5% from 16,384 with room to spare

    // Check 2: frozen by marginal elasticity guard.
    assert(report.balance[1].iteration == 10);
    assert(!report.balance[1].applied);
    assert(report.balance[1].elements_after[0] == dev0_after_first);
    assert(report.balance[1].reason.find("elasticity") != std::string::npos);

    // Check 3: remains frozen.
    assert(report.balance[2].iteration == 20);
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
    policy.total_iterations = 5000;

    auto step = rt.step("adaptive_rollback")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // Check 1 (it=512, W=512): device 0 heavy (0.040 s/it), 1-3 fast (0.004 s/it).
    // Migration moves elements from device 0 into recipients 1-3.
    rt.set_simulated_times({20.48, 2.048, 2.048, 2.048});
    for (int it = 1; it <= 512; ++it) rt.execute(step);

    // Check 2 (it=1024, W=512): verification window sees recipient device 1 spike to 0.080 s/it,
    // exceeding gamma * T_max_before + T_mig / W -> must roll back, set 2 * W = 1024 cooldown
    // (until it=2048), and double W ceiling-free to 1024.
    rt.set_simulated_times({2.048, 40.96, 2.048, 2.048});
    for (int it = 513; it <= 1024; ++it) rt.execute(step);

    // Check 3 (it=2048, W=1024 == 2048): inclusive 2 * W cooldown blocks the repeated move.
    rt.set_simulated_times({40.96, 4.096, 4.096, 4.096});
    for (int it = 1025; it <= 2048; ++it) rt.execute(step);

    // Check 4 (it=4096, W=2048 > 2048): cooldown has expired -> rebalance allowed again.
    rt.set_simulated_times({81.92, 8.192, 8.192, 8.192});
    for (int it = 2049; it <= 4096; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    if (report.balance.size() != 4) { std::cerr << "unoverlapped size=" << report.balance.size() << "\n"; for (const auto& r : report.balance) std::cerr << "  it=" << r.iteration << " app=" << r.applied << " reason=" << r.reason << "\n"; } assert(report.balance.size() == 4);
    const auto pre_migration = report.balance[0].elements_before;
    assert(report.balance[0].iteration == 512);
    assert(report.balance[0].applied);
    assert(report.balance[0].elements_after[0] < pre_migration[0]);

    // Rollback at it=1024 restores pre-migration layout and records 2 * W = 1024 cooldown until it 2,048.
    assert(report.balance[1].iteration == 1024);
    assert(report.balance[1].applied);
    assert(report.balance[1].bytes_moved > 0);
    assert(report.balance[1].elements_after == pre_migration);
    assert(report.balance[1].reason.find("rollback") != std::string::npos);
    assert(report.balance[1].reason.find("until it 2,048") != std::string::npos);

    // Ceiling-free AIMD advances W from 512 -> 1024; Check 3 at it=2048 is blocked by inclusive cooldown.
    assert(report.balance[2].iteration == 2048);
    assert(report.balance[2].window_iterations == 1024);
    assert(!report.balance[2].applied);
    assert(report.balance[2].reason.find("boundary cooldown active") != std::string::npos);

    // Check 4 at it=4096 proceeds once cooldown has expired (4096 > 2048).
    assert(report.balance[3].iteration == 4096);
    assert(report.balance[3].window_iterations == 2048);
    assert(report.balance[3].applied);
    assert(report.balance[3].elements_after[0] < pre_migration[0]);

    assert_vector_equal_across_ranks(report.balance[1].elements_after, rt.communicator());
    std::cout << "  [rollback_and_cooldown] OK (it1024=" << report.balance[1].reason
              << " | it2048=" << report.balance[2].reason
              << " | it4096=" << report.balance[3].reason << ")\n";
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
    policy.total_iterations = 8000;

    auto step = rt.step("adaptive_cooldown_preserve")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // Check 1 (it=512, W=512): 1/t ratios 1:3:2 -> shares 1/6, 3/6, 2/6.
    // Boundary 0 moves left (-1); boundary 1 remains fixed at 2 * kPart (32768).
    rt.set_simulated_times({30.72, 10.24, 15.36});
    for (int it = 1; it <= 512; ++it) rt.execute(step);

    // Check 2 (it=1024, W=512): dev 1 spikes -> rollback #1 sets cooldown on boundary 0
    // (-1, 2 * W = 1024 steps -> until it=2048) and doubles W ceiling-free to 1024.
    rt.set_simulated_times({2.048, 40.96, 2.048});
    for (int it = 513; it <= 1024; ++it) rt.execute(step);

    // Check 3 (it=2048, W=1024): 1/t ratios 2:3:1 -> shares 2/6, 3/6, 1/6.
    // Boundary 0 stays at kPart (16384); boundary 1 moves right (+1).
    // Payback clamps to W_0=512 -> next check at it=2560 (NOT legacy W=8).
    rt.set_simulated_times({30.72, 20.48, 61.44});
    for (int it = 1025; it <= 2048; ++it) rt.execute(step);

    // Check 4 (it=2560, W=512): dev 1 spikes -> rollback #2 moves boundary 1 only,
    // recording cooldown on boundary 1 (+1, 2 * W = 1024 -> until it=3584) and doubling W to 1024.
    rt.set_simulated_times({2.048, 40.96, 2.048});
    for (int it = 2049; it <= 2560; ++it) rt.execute(step);

    // Check 5 (it=3584, W=1024 >= 3584): cooldown expired -> replay move 1 succeeds.
    rt.set_simulated_times({61.44, 20.48, 30.72});
    for (int it = 2561; it <= 3584; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 5);
    const auto initial_layout = report.balance[0].elements_before;
    assert(initial_layout[0] == kPart && initial_layout[1] == kPart && initial_layout[2] == kPart);

    // Move 1 moved boundary 0 only.
    assert(report.balance[0].applied);
    assert(report.balance[0].elements_after[0] < kPart);
    assert(report.balance[0].elements_after[2] == kPart);

    // Rollback 1 restored initial layout with 2 * W = 1024 cooldown (until it 2,048).
    assert(report.balance[1].iteration == 1024);
    assert(report.balance[1].applied);
    assert(report.balance[1].elements_after == initial_layout);
    assert(report.balance[1].reason.find("rollback") != std::string::npos);
    assert(report.balance[1].reason.find("until it 2,048") != std::string::npos);

    // Move 2 moved boundary 1 only (boundary 0 remained at kPart).
    assert(report.balance[2].iteration == 2048);
    assert(report.balance[2].applied);
    assert(report.balance[2].elements_after[0] == kPart);
    assert(report.balance[2].elements_after[2] < kPart);

    // Rollback 2 restored initial layout with 2 * W = 1024 cooldown (until it 3,584).
    assert(report.balance[3].iteration == 2560);
    assert(report.balance[3].applied);
    assert(report.balance[3].elements_after == initial_layout);
    assert(report.balance[3].reason.find("rollback") != std::string::npos);
    assert(report.balance[3].reason.find("until it 3,584") != std::string::npos);

    // Check 5 at it=3584 proceeds once cooldown expires.
    assert(report.balance[4].iteration == 3584);
    assert(report.balance[4].applied);
    assert(report.balance[4].elements_after[0] < kPart);

    assert_vector_equal_across_ranks(report.balance[4].elements_after, rt.communicator());
    std::cout << "  [cooldown_preserves_unrelated] OK (it3584=" << report.balance[4].reason << ")\n";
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

    // Check 2 (it=10, W=5): time on device 0 drops from 0.040 -> 0.025 s/it after an ~87.5% shrink
    // -> normalized E_tilde_0 ~= 0.43 (weak elasticity under alpha = 1.0).
    // Share-space clamping must damp the shrink severely rather than dropping dev 0 to ~256.
    rt.set_simulated_times({0.125, 0.020, 0.020, 0.020});
    for (int it = 6; it <= 10; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 2);
    assert(report.balance[0].applied);
    const std::size_t dev0_after_first = report.balance[0].elements_after[0];

    assert(report.balance[1].iteration == 10);
    assert(report.balance[1].applied);
    const std::size_t dev0_after_second = report.balance[1].elements_after[0];
    assert(dev0_after_second < dev0_after_first);  // damped, not frozen
    assert(dev0_after_second > 1000);              // strongly protected vs unclamped ~256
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

    // Check 2 (it=10, W=5): weak normalized elasticity triggers share-space damping on device 0.
    rt.set_simulated_times({0.125, 0.020, 0.020, 0.020});
    for (int it = 6; it <= 10; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 2);
    assert(report.balance[0].applied);
    const std::size_t dev0_after_first = report.balance[0].elements_after[0];
    assert(dev0_after_first % kGran == 0);

    assert(report.balance[1].iteration == 10);
    assert(report.balance[1].applied);
    const std::size_t dev0_after_second = report.balance[1].elements_after[0];
    assert(dev0_after_second < dev0_after_first);
    assert(dev0_after_second > 1000);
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

    // Check 2 (it=10, W=5): dev 1 time drops from 0.028 -> 0.014 s/it after shrinking
    // sharply -> weak normalized elasticity triggers share-space damping with trailing remainder (28) on dev 1.
    rt.set_simulated_times({0.020, 0.070});
    for (int it = 6; it <= 10; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 2);
    assert(report.balance[0].applied);
    assert(report.balance[1].iteration == 10);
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
    // Scaled so compute gain (~133 us/it) exceeds halo boundary tax (~101 us/it)
    // without relying on the retired 2% pruning share cap.
    rt.set_simulated_times({0.010, 0.290});
    for (int it = 1; it <= 5; ++it) rt.execute(step);

    const auto after_1 = rt.partitions();
    assert(after_1[1].element_count == kHalo);

    // Check 2 (it=10, W=5): dev 1 shrunk ~93.3% (1620 -> 108) with genuine inelastic response
    // (0.058 -> 0.058 s/it -> E~ = 0.0, lambda = 0.0 under alpha = max(1.0, raw_alpha)),
    // while dev 0 gets 100x faster so dev 1 is proposed for pruning to 0.
    rt.set_simulated_times({0.0001, 0.290});
    for (int it = 6; it <= 10; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 2);
    assert(report.balance[1].iteration == 10);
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

    // Check 2 (it=10, W=5): dev 0 and dev 3 degrade heavily (while staying <= 0.345 s/it
    // to avoid circuit-breaker rollback) and dev 2 slows moderately; dev 1 re-admits (~90)
    // and dev 0 freezes via elasticity guard.
    const double t0 = 5.0 * static_cast<double>(after_1[0].element_count) / 3500.0;
    const double t2 = 5.0 * static_cast<double>(after_1[2].element_count) / 70000.0;
    const double t3 = 5.0 * static_cast<double>(after_1[3].element_count) / 3500.0;
    rt.set_simulated_times({t0, 0.0, t2, t3});
    for (int it = 6; it <= 10; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 2);
    assert(report.balance[1].iteration == 10);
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

    // Check 2 (it=10, W=5): dev 0 time scales strictly with N_0 (E_0 == 1.00 >= 0.20),
    // while devices 1-3 become 2x faster (0.005 s/it at baseline size).
    // Normal adaptive convergence must proceed with neither elasticity clamping nor rollback.
    const auto parts_after_1 = rt.partitions();
    std::vector<double> w2_times(4, 0.0);
    w2_times[0] = 5.0 * (static_cast<double>(parts_after_1[0].element_count) / 16384.0) * 0.040;
    for (std::size_t d = 1; d < 4; ++d) {
        w2_times[d] = 5.0 * (static_cast<double>(parts_after_1[d].element_count) / 16384.0) * 0.005;
    }
    rt.set_simulated_times(w2_times);
    for (int it = 6; it <= 10; ++it) rt.execute(step);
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

    // Check 2 (it=10, W=5): cache-cliff transition where dev 1 throughput jumps to match dev 0
    // (cap = 3.2768e6 elems/s each, keeping step times <= 0.030 s/it so circuit breaker does not trip).
    // Raw share jumps to {0.50, 0.50}. Post-warmup under-relaxation (beta = 0.65) must yield
    // s_1 = 0.35 * 0.25 + 0.65 * 0.50 = 0.4125 (~27034 elems), NOT overshoot to 32768.
    constexpr double kPostCliffCap = 3276800.0;
    const auto after_1 = rt.partitions();
    std::vector<double> w2_times = {
        5.0 * static_cast<double>(after_1[0].element_count) / kPostCliffCap,
        5.0 * static_cast<double>(after_1[1].element_count) / kPostCliffCap,
    };
    rt.set_simulated_times(w2_times);
    for (int it = 6; it <= 10; ++it) rt.execute(step);

    // Check 3 (it=15, W_0=5): same equal-capacity regime continues damped approach toward 0.50.
    // Payback clamps to W_0=5 (replacing legacy fixed W_verify=8).
    const auto after_2 = rt.partitions();
    std::vector<double> w3_times = {
        5.0 * static_cast<double>(after_2[0].element_count) / kPostCliffCap,
        5.0 * static_cast<double>(after_2[1].element_count) / kPostCliffCap,
    };
    rt.set_simulated_times(w3_times);
    for (int it = 11; it <= 15; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    if (report.balance.size() != 3) { std::cerr << "unoverlapped size=" << report.balance.size() << "\n"; for (const auto& r : report.balance) std::cerr << "  it=" << r.iteration << " app=" << r.applied << " reason=" << r.reason << "\n"; } assert(report.balance.size() == 3);
    assert(report.balance[0].iteration == 5);
    assert(report.balance[0].applied);
    assert(report.balance[0].elements_after[0] == 49152);
    assert(report.balance[0].elements_after[1] == 16384);
    assert(report.balance[0].reason.find("beta=1.00") != std::string::npos);

    assert(report.balance[1].iteration == 10);
    assert(report.balance[1].applied);
    const std::size_t expected_2 = static_cast<std::size_t>(std::llround(0.375 * static_cast<double>(kElems)));
    const std::size_t got_2 = report.balance[1].elements_after[1];
    assert(got_2 > 16384 && got_2 < 32768);
    assert((got_2 > expected_2 ? got_2 - expected_2 : expected_2 - got_2) <= kUnit);
    assert(report.balance[1].elements_after[0] + got_2 == kElems);
    assert(report.balance[1].reason.find("secant beta=0.50") != std::string::npos);

    assert(report.balance[2].iteration == 15);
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

    // Check 2 (it=10, W=5): pass NaN for pruned device 1; zero-element safety must
    // preserve its cached capacity without NaN/div-by-zero and keep it pruned.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    rt.set_simulated_times({0.00665, nan, 0.00665, 0.00665});
    for (int it = 6; it <= 10; ++it) rt.execute(step);

    // Check 3 (it=20, W=10): peers 0, 2, 3 degrade heavily (200,000 elems/s each), while
    // device 1's cached per-iteration capacity (16,384 / 0.100 = 163,840 elems/s from W=5)
    // stays normalized across window lengths -> full gain 1.0 (delta_s_1 == 0).
    const auto parts_pruned = rt.partitions();
    std::vector<double> w3_times(4, 0.0);
    for (std::size_t d = 0; d < 4; ++d) {
        w3_times[d] = (parts_pruned[d].element_count == 0)
            ? 0.0
            : (10.0 * static_cast<double>(parts_pruned[d].element_count) / 200000.0);
    }
    rt.set_simulated_times(w3_times);
    for (int it = 11; it <= 20; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    if (report.balance.size() != 3) { std::cerr << "unoverlapped size=" << report.balance.size() << "\n"; for (const auto& r : report.balance) std::cerr << "  it=" << r.iteration << " app=" << r.applied << " reason=" << r.reason << "\n"; } assert(report.balance.size() == 3);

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
    assert(report.balance[1].iteration == 10);
    assert(!report.balance[1].applied);
    assert(report.balance[1].elements_after[1] == 0);
    assert(report.balance[1].reason.find("nan") == std::string::npos);
    assert(report.balance[1].reason.find("NaN") == std::string::npos);

    // Check 3: dev 1 re-admitted from window-normalized cached capacity after peer degradation.
    assert(report.balance[2].iteration == 20);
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

    // Check 2 (it=10, W=5): uniform +25% global stiffening hits BOTH devices.
    // Raw step times jump from 0.022 s/it to ~0.0247 s/it (and recipient dev 1 jumps
    // from 0.018 to ~0.0248 s/it). Reference-normalized gamma ~= 1.25 absorbs the
    // global slowdown without triggering a false rollback.
    const double stiff = 1.25;
    const double base_rate = 0.022 / 32768.0; // old dev 0 seconds/element
    const double fast_rate = 0.018 / 32768.0; // old dev 1 seconds/element
    const double t0_w2 = 5.0 * static_cast<double>(after_1[0].element_count) * base_rate * stiff;
    const double t1_w2 = 5.0 * static_cast<double>(after_1[1].element_count) * fast_rate * stiff;
    rt.set_simulated_times({t0_w2, t1_w2});
    for (int it = 6; it <= 10; ++it) rt.execute(step);

    // Check 3 (it=20, W=10): uniform +35% global stiffening AND dev 0 drifts slower
    // by 15% relative to dev 1 -> must track drift without false rollback or elasticity freeze.
    const auto after_2 = rt.partitions();
    const double t0_w3 = 10.0 * static_cast<double>(after_2[0].element_count) * base_rate * 1.35 * 1.15;
    const double t1_w3 = 10.0 * static_cast<double>(after_2[1].element_count) * fast_rate * 1.35;
    rt.set_simulated_times({t0_w3, t1_w3});
    for (int it = 11; it <= 20; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    if (report.balance.size() != 3) { std::cerr << "unoverlapped size=" << report.balance.size() << "\n"; for (const auto& r : report.balance) std::cerr << "  it=" << r.iteration << " app=" << r.applied << " reason=" << r.reason << "\n"; } assert(report.balance.size() == 3);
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
    // Check 2 (it=10, W=5): both devices uniformly stiffen to 0.028 s/it (+27% over T_max_before).
    // gamma = 0.028 / 0.022 = 1.273, so limit >= 0.028 -> MUST NOT roll back!
    rt2.set_simulated_times({0.140, 0.140});
    for (int it = 6; it <= 10; ++it) rt2.execute(step2);
    rt2.stop_timing();

    const auto report2 = rt2.timing_report();
    assert(report2.balance.size() == 2);
    assert(report2.balance[0].applied);
    assert(report2.balance[1].reason.find("rollback") == std::string::npos);

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "  [global_stiffening] OK (it10=" << report2.balance[1].reason << ")\n";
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

        // Check 2 (it=10, W=5): steady at {0.08, 0.92} (cap0 = 800k, cap1 = 9.2M elems/s)
        // so next move starts with s_prev=0.08 on the same physical throughput scale.
        const auto after_1 = rt.partitions();
        rt.set_simulated_times({
            5.0 * static_cast<double>(after_1[0].element_count) / 800000.0,
            5.0 * static_cast<double>(after_1[1].element_count) / 9200000.0,
        });
        for (int it = 6; it <= 10; ++it) rt.execute(step);

        // Check 3 (it=20, W=10): exogenous drop on dev 0 (cap0: 800k -> 400k; healthy peer dev 1
        // remains steady at 9.2M elems/s), apparent share ~{0.0417, 0.9583} (delta_s == 0 -> gain 1.0).
        // Moves dev 0 cleanly from 0.08 -> ~0.04 (~2560-2816).
        const auto after_2 = rt.partitions();
        const double w3_t0 = 10.0 * static_cast<double>(after_2[0].element_count) / 400000.0;
        const double w3_t1 = 10.0 * static_cast<double>(after_2[1].element_count) / 9200000.0;
        rt.set_simulated_times({w3_t0, w3_t1});
        for (int it = 11; it <= 20; ++it) rt.execute(step);

        const auto after_3 = rt.partitions();
        assert(after_3[0].element_count > 2000 && after_3[0].element_count < 3200);

        // Check 4 (it=25, W_0=5): L3 cache cliff bounce! At 4% share, dev 0 fits in L3 cache and
        // its apparent capacity share jumps back from 0.04 -> 0.08!
        // delta_s_0 = 0.04 - 0.08 = -0.04, delta_s_hat_0 = 0.08 - 0.04 = +0.04.
        // Secant Damping: beta_0 = 0.04 / (0.04 + 0.04) = 0.50 -> dev 0 moves to ~0.06 (~3932),
        // NOT bouncing back to 0.08 (~5120). Payback clamps to W_0=5 (replacing legacy W_verify=8).
        const double w4_t0 = 5.0 * static_cast<double>(after_3[0].element_count) / 800000.0;
        const double w4_t1 = 5.0 * static_cast<double>(after_3[1].element_count) / 9200000.0;
        rt.set_simulated_times({w4_t0, w4_t1});
        for (int it = 21; it <= 25; ++it) rt.execute(step);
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

    // Check 2 (it=10, W=5): recipient dev 1 spikes to 0.080 s/it while non-recipient dev 0
    // drops to 0.040 s/it -> gamma = 0.040/0.060 = 0.667, limit ~= 0.040 + T_mig/5 < 0.080.
    // Must roll back and set directional cooldown for 2 * W = 10 steps (until it=20, NO 64 floor!).
    rt.set_simulated_times({0.200, 0.400, 0.100});
    for (int it = 6; it <= 10; ++it) rt.execute(step);

    // Check 3 (it=20, W=10 == 20): inclusive 2 * W cooldown blocks the repeated move.
    rt.set_simulated_times({0.600, 0.200, 0.300});
    for (int it = 11; it <= 20; ++it) rt.execute(step);

    // Check 4 (it=40, W=20 > 20): 2 * W cooldown has expired (old 64-step floor would block until it=74).
    rt.set_simulated_times({1.200, 0.400, 0.600});
    for (int it = 21; it <= 40; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    if (report.balance.size() != 4) { std::cerr << "unoverlapped size=" << report.balance.size() << "\n"; for (const auto& r : report.balance) std::cerr << "  it=" << r.iteration << " app=" << r.applied << " reason=" << r.reason << "\n"; } assert(report.balance.size() == 4);
    const auto initial_layout = report.balance[0].elements_before;
    assert(initial_layout[0] == kPart && initial_layout[1] == kPart && initial_layout[2] == kPart);

    assert(report.balance[1].iteration == 10);
    assert(report.balance[1].applied);
    assert(report.balance[1].elements_after == initial_layout);
    assert(report.balance[1].reason.find("rollback") != std::string::npos);
    assert(report.balance[1].reason.find("until it 20") != std::string::npos);

    assert(report.balance[2].iteration == 20);
    assert(!report.balance[2].applied);
    assert(report.balance[2].reason.find("boundary cooldown active") != std::string::npos);

    assert(report.balance[3].iteration == 40);
    assert(report.balance[3].applied);
    assert(report.balance[3].elements_after[0] < kPart);
    assert_vector_equal_across_ranks(report.balance[3].elements_after, rt.communicator());

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "  [rollback_2w_bitmask] OK (it10=" << report.balance[1].reason << ")\n";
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

void test_harmonic_coherence_horizon_continuous_and_unbounded(int argc, char** argv) {
    // Part A: Stationary and gentle-drift runs immediately achieve H_eff == R (no 20->40->80 crawl
    // and no 0.03 threshold cliff).
    {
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

        auto step = rt.step("harmonic_horizon_stationary")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        const std::size_t n = rt.partitions().size();
        rt.set_simulated_times(std::vector<double>(n, 0.010));
        rt.start_timing();
        for (int it = 1; it <= 35; ++it) rt.execute(step);
        rt.stop_timing();

        const auto report = rt.timing_report();
        if (report.balance.size() != 3) { std::cerr << "unoverlapped size=" << report.balance.size() << "\n"; for (const auto& r : report.balance) std::cerr << "  it=" << r.iteration << " app=" << r.applied << " reason=" << r.reason << "\n"; } assert(report.balance.size() == 3);
        // Check 1 (it=5): R = 195, D/delta_k = 0 -> H_eff = 195 immediately (not 2*5=10).
        assert(parse_named_count(report.balance[0].reason, "H_eff=") == 195);
        // Check 2 (it=15): R = 185, D = 0 -> H_eff = 185 (not 20).
        assert(parse_named_count(report.balance[1].reason, "H_eff=") == 185);
        // Check 3 (it=35): R = 165, D = 0 -> H_eff = 165 (not 40).
        assert(parse_named_count(report.balance[2].reason, "H_eff=") == 165);
    }

    // Part B: Initial exit from equal split skips drift on both probe and polish transition so
    // early cache residency shifts do not collapse H_eff.
    {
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
        policy.total_iterations = 1000;

        auto step = rt.step("harmonic_horizon_polish_exit")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        const std::size_t n = rt.partitions().size();
        std::vector<double> t_probe(n, 0.010);
        t_probe[0] = 0.040; // strong initial exit from equal split
        rt.start_timing();
        rt.set_simulated_times(t_probe);
        for (int it = 1; it <= 5; ++it) rt.execute(step);

        // Prompt follow-up window (it=10, W=5) sees a big apparent share shift after exiting equal split.
        const auto after_probe = rt.partitions();
        std::vector<double> t_polish(n, 0.005);
        for (std::size_t i = 0; i < n; ++i) {
            t_polish[i] = 5.0 * static_cast<double>(after_probe[i].element_count) * (i == 0 ? 1.5e-7 : 1.0e-7);
        }
        rt.set_simulated_times(t_polish);
        for (int it = 6; it <= 10; ++it) rt.execute(step);
        rt.stop_timing();

        const auto report = rt.timing_report();
        assert(report.balance.size() == 2);
        assert(report.balance[0].applied);
        assert(parse_named_count(report.balance[0].reason, "H_eff=") == 995);
        // Transition immediately after exiting equal split has D/delta_k = 0 -> H_eff = R = 990.
        assert(parse_named_count(report.balance[1].reason, "H_eff=") == 990);
    }

    // Part C: Volatile high-drift regime contracts H_eff continuously via 1 / (1/R + D/delta_k).
    {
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
        policy.total_iterations = 1000;

        auto step = rt.step("harmonic_horizon_volatile")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        const std::size_t n = rt.partitions().size();
        rt.start_timing();
        // Check 1 (it=5): equal split, uniform times -> no migration, baseline s_hat = 1/n.
        rt.set_simulated_times(std::vector<double>(n, 0.010));
        for (int it = 1; it <= 5; ++it) rt.execute(step);

        // Check 2 (it=15, delta_k=10): device 0 becomes 9x slower -> capacity drops sharply.
        // For n=2: s_hat goes {0.5,0.5} -> {0.1,0.9}, D = 0.4, D/delta_k = 0.04,
        //          H_eff = 1/(1/985 + 0.04) = 24.38 -> 24.
        std::vector<double> t_jump(n, 0.010);
        t_jump[0] = 0.090;
        rt.set_simulated_times(t_jump);
        for (int it = 6; it <= 15; ++it) rt.execute(step);
        rt.stop_timing();

        const auto report = rt.timing_report();
        assert(report.balance.size() == 2);
        const std::size_t h_eff = parse_named_count(report.balance[1].reason, "H_eff=");
        // Compute expected TV shift independently for this rank count (n=2 or n=4).
        const double inv_n = 1.0 / static_cast<double>(n);
        const double cap_sum = (1.0 / 9.0) + static_cast<double>(n - 1);
        double tv = 0.5 * std::abs((1.0 / 9.0) / cap_sum - inv_n);
        for (std::size_t i = 1; i < n; ++i) {
            tv += 0.5 * std::abs(1.0 / cap_sum - inv_n);
        }
        const double expected_raw = 1.0 / (1.0 / 985.0 + tv / 10.0);
        const std::size_t expected_h = static_cast<std::size_t>(std::floor(expected_raw + 1e-12));
        assert(h_eff == expected_h);
        assert(h_eff < 100);
    }

    // Part D: Unbounded total_iterations <= 0 amortizes via delta_k / D (1/R = 0).
    {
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
        policy.total_iterations = 0;

        auto step = rt.step("harmonic_horizon_unbounded")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        const std::size_t n = rt.partitions().size();
        rt.start_timing();
        rt.set_simulated_times(std::vector<double>(n, 0.010));
        for (int it = 1; it <= 5; ++it) rt.execute(step);

        // Shift device 0 to 4x slower over delta_k=10 steps.
        std::vector<double> t_jump(n, 0.010);
        t_jump[0] = 0.040;
        rt.set_simulated_times(t_jump);
        for (int it = 6; it <= 15; ++it) rt.execute(step);
        rt.stop_timing();

        const auto report = rt.timing_report();
        assert(report.balance.size() == 2);
        const std::size_t h_eff = parse_named_count(report.balance[1].reason, "H_eff=");
        const double inv_n = 1.0 / static_cast<double>(n);
        const double cap_sum = 0.25 + static_cast<double>(n - 1);
        double tv = 0.5 * std::abs(0.25 / cap_sum - inv_n);
        for (std::size_t i = 1; i < n; ++i) {
            tv += 0.5 * std::abs(1.0 / cap_sum - inv_n);
        }
        const std::size_t expected_h = static_cast<std::size_t>(std::floor((10.0 / tv) + 1e-12));
        assert(h_eff == expected_h);
        assert(report.balance[1].reason.find("R=unbounded") != std::string::npos);
    }

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "  [harmonic_horizon] OK\n";
    }
}

void test_structural_auto_warmup_discards_step_one(int argc, char** argv) {
    // Part A: policy.warmup == 0 discards cold-start step 1 and probes at step 3 (2 warmed steps).
    {
        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        rt.set_simulated_devices_count(2);

        constexpr std::size_t kElems = 65536;
        rt.set_partition({kElems, 1, sizeof(float), 1});
        auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                      nullptr, harmony::RedistributionDependency::proportional});

        harmony::AutoBalancePolicy policy;
        policy.mode = harmony::BalanceMode::adaptive;
        policy.warmup = 0;  // structural auto-warmup
        policy.total_iterations = 100;

        auto step = rt.step("structural_auto_warmup")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        const std::size_t n = rt.partitions().size();
        rt.start_timing();
        // Step 1: extreme cold-start timing spike -> MUST be discarded without migrating.
        std::vector<double> cold_spike(n, 0.001);
        cold_spike[0] = 10.0;
        rt.set_simulated_times(cold_spike);
        rt.execute(step);

        // Steps 2-3: balanced steady timings -> probe at step 3 observes only 2 warmed steps.
        const std::vector<double> steady(n, 0.020);
        rt.set_simulated_times(steady);
        rt.execute(step);
        rt.execute(step);
        rt.stop_timing();

        const auto report = rt.timing_report();
        assert(report.balance.size() == 1);
        assert(report.balance[0].iteration == 3);
        assert(report.balance[0].warmup_probe);
        assert(report.balance[0].window_iterations == 2);
        assert(!report.balance[0].applied);
        assert(std::abs(report.balance[0].window_seconds[0] - 0.020) < 1e-9);
    }

    // Part B: explicit policy.warmup > 0 is strictly honored.
    {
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
        policy.total_iterations = 100;

        auto step = rt.step("explicit_warmup")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        const std::size_t n = rt.partitions().size();
        rt.set_simulated_times(std::vector<double>(n, 0.020));
        rt.start_timing();
        for (int it = 1; it <= 5; ++it) rt.execute(step);
        rt.stop_timing();

        const auto report = rt.timing_report();
        assert(report.balance.size() == 1);
        assert(report.balance[0].iteration == 5);
        assert(report.balance[0].warmup_probe);
        assert(report.balance[0].window_iterations == 5);
    }

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "  [structural_auto_warmup] OK\n";
    }
}

void test_ceiling_free_aimd_and_payback_window(int argc, char** argv) {
    // Part A: Stationary converged AIMD window doubles past the retired 1024 ceiling
    // (5 -> 15 (+10) -> 35 (+20) -> 75 (+40) -> 155 (+80) -> 315 (+160) -> 635 (+320)
    //  -> 1275 (+640) -> 2555 (+1280) -> 5115 (+2560)).
    {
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
        policy.total_iterations = 10000;

        auto step = rt.step("ceiling_free_aimd")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        const std::size_t n = rt.partitions().size();
        rt.set_simulated_times(std::vector<double>(n, 0.010));
        rt.start_timing();
        for (int it = 1; it <= 5200; ++it) rt.execute(step);
        rt.stop_timing();

        const auto report = rt.timing_report();
        std::vector<std::size_t> iters;
        for (const auto& rec : report.balance) {
            iters.push_back(rec.iteration);
            assert(!rec.applied);
        }
        const std::vector<std::size_t> expected = {5, 15, 35, 75, 155, 315, 635, 1275, 2555, 5115};
        assert(iters == expected);
        // Delta between 2555 and 5115 is 2560 (> 1024).
        assert(report.balance.back().window_iterations == 2560);
    }

    // Part B: Beneficial non-rollback drift migration schedules next check by payback steps
    // clamp(ceil(T_mig / max(eps, delta_T_gain)), W_0, W), NOT an unconditional 8-step reset.
    {
        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        rt.set_simulated_devices_count(2);

        // 40 MiB total (20 MiB/dev). Default intra slope ~1 GB/s + 100 us sync.
        constexpr std::size_t kElems = 10ull * 1024ull * 1024ull;
        rt.set_partition({kElems, 1, sizeof(float), 1});
        auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                      nullptr, harmony::RedistributionDependency::proportional});

        harmony::AutoBalancePolicy policy;
        policy.mode = harmony::BalanceMode::adaptive;
        policy.warmup = 5;
        policy.total_iterations = 5000;

        auto step = rt.step("payback_window")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        const std::size_t n = rt.partitions().size();
        rt.start_timing();
        // Stationary at 0.10 ms/it through it=315 (W=160; next check at it=635, W=320).
        const std::pair<int, int> stationary_windows[] = {
            {1, 5}, {6, 15}, {16, 35}, {36, 75}, {76, 155}, {156, 315}
        };
        for (const auto& win : stationary_windows) {
            const double w = static_cast<double>(win.second - win.first + 1);
            rt.set_simulated_times(std::vector<double>(n, 0.000100 * w));
            for (int it = win.first; it <= win.second; ++it) rt.execute(step);
        }

        // Gentle drift over W=320 (it=635): ~0.10 ms/it step -> gain ~3 us/it,
        // moving ~0.6 MiB costs ~0.7 ms -> payback ~= ~230 steps (strictly > 8 and <= 320).
        std::vector<double> t_drift(n, 0.000100 * 320.0);
        t_drift[0] = 0.000106 * 320.0;
        rt.set_simulated_times(t_drift);
        for (int it = 316; it <= 635; ++it) rt.execute(step);

        // Keep running to trigger the post-migration payback check.
        const auto after_mig = rt.partitions();
        std::vector<double> t_post(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            t_post[i] = static_cast<double>(after_mig[i].element_count) * (i == 0 ? 1.06 : 1.00);
        }
        rt.set_simulated_times(t_post);
        for (int it = 636; it <= 960; ++it) rt.execute(step);
        rt.stop_timing();

        const auto report = rt.timing_report();
        // Find the applied migration at it=635 and the immediately following check.
        std::size_t mig_idx = report.balance.size();
        for (std::size_t i = 0; i < report.balance.size(); ++i) {
            if (report.balance[i].iteration == 635) {
                mig_idx = i;
                break;
            }
        }
        assert(mig_idx + 1 < report.balance.size());
        const auto& mig = report.balance[mig_idx];
        const auto& next = report.balance[mig_idx + 1];
        assert(mig.applied);
        assert(mig.reason.find("rollback") == std::string::npos);

        const std::size_t next_delta = next.iteration - mig.iteration;
        assert(next_delta > 8);   // NOT unconditional 8-step reset!
        assert(next_delta <= 320); // clamped to [W_0, W]
    }

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "  [ceiling_free_and_payback] OK\n";
    }
}

void test_adaptive_single_allreduce_consolidation_and_lockstep(int argc, char** argv) {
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

    auto step = rt.step("single_allreduce_adaptive")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    const std::size_t n = rt.partitions().size();
    rt.set_simulated_times(std::vector<double>(n, 0.010));
    rt.start_timing();
    // Run iterations 1..4 (non-check steps).
    for (int it = 1; it <= 4; ++it) rt.execute(step);

    // Measure MPI collectives strictly on the scheduled no-op adaptive check (it=5).
    reset_mpi_counters(true);
    rt.execute(step);
    const int noop_allreduce = g_allreduce_count;
    const int noop_bcast = g_bcast_count;
    reset_mpi_counters(false);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 1);
    assert(!report.balance[0].applied);
    assert(noop_allreduce == 1);
    assert(noop_bcast == 0);
    assert_vector_equal_across_ranks(report.balance[0].elements_after, rt.communicator());

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "  [single_allreduce] OK (allreduce=" << noop_allreduce
                  << " bcast=" << noop_bcast << ")\n";
    }
}

bool approx_eq_val(double a, double b, double tol = 1e-12) {
    return std::fabs(a - b) <= tol;
}

void test_window1_adaptive_vs_window0_legacy_and_halo_seam(int argc, char** argv) {
    static_assert(noexcept(std::declval<harmony::Runtime&>().set_simulated_halo_times(
                      std::declval<const std::vector<double>&>())),
                  "set_simulated_halo_times must be noexcept");
    static_assert(noexcept(std::declval<harmony::Runtime&>().clear_simulated_halo_times()),
                  "clear_simulated_halo_times must be noexcept");

    constexpr std::size_t kElems = 65536;
    constexpr std::size_t kHaloWidth = 256;
    const std::vector<double> kernel_times = {0.200, 0.500};
    const std::vector<double> exposed_halo_times = {0.100, 0.100};

    // Adaptive mode derives capacities, window_seconds, and step durations from window[1] (kernel + halo).
    // window[0] = {0.200, 0.500}, window[1] = {0.300, 0.600} -> 2:1 capacity ratio (43691:21845)
    // and iteration_seconds_before = 0.600 / 5 = 0.120 s/it.
    harmony::TimingReport adaptive_report;
    {
        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        rt.set_simulated_devices_count(2);
        rt.set_partition({kElems, 1, sizeof(float), 1});
        auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                      nullptr, harmony::RedistributionDependency::proportional});

        harmony::AutoBalancePolicy policy;
        policy.mode = harmony::BalanceMode::adaptive;
        policy.warmup = 5;
        policy.total_iterations = 200;

        auto step = rt.step("adaptive_window1_timing")
                        .with_balance(policy)
                        .with_halo_sync(harmony::HaloSync::overlap)
                        .with_halo_exchange({kHaloWidth, {field}})
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        rt.start_timing();
        rt.set_simulated_times(kernel_times);
        rt.set_simulated_halo_times(exposed_halo_times);
        for (int it = 1; it <= 5; ++it) rt.execute(step);
        rt.stop_timing();
        adaptive_report = rt.timing_report();
        assert(adaptive_report.balance.size() == 1);
        assert(adaptive_report.balance[0].applied);
        assert(approx_eq_val(adaptive_report.balance[0].window_seconds[0], 0.300));
        assert(approx_eq_val(adaptive_report.balance[0].window_seconds[1], 0.600));
        assert(approx_eq_val(adaptive_report.balance[0].iteration_seconds_before, 0.120));
        const double expected_share0 = (1.0 / 0.300) / (1.0 / 0.300 + 1.0 / 0.600);
        const std::size_t expected_e0 =
            static_cast<std::size_t>(std::llround(expected_share0 * static_cast<double>(kElems)));
        assert(adaptive_report.balance[0].elements_after[0] +
                   adaptive_report.balance[0].elements_after[1] == kElems);
        assert((adaptive_report.balance[0].elements_after[0] > expected_e0
                    ? adaptive_report.balance[0].elements_after[0] - expected_e0
                    : expected_e0 - adaptive_report.balance[0].elements_after[0]) <= 256);
        assert_vector_equal_across_ranks(adaptive_report.balance[0].elements_after, rt.communicator());
    }

    // Legacy mode preserves window[0] (pure kernel) behavior even when simulated halo times are set.
    {
        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        rt.set_simulated_devices_count(2);
        rt.set_partition({kElems, 1, sizeof(float), 1});
        auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                      nullptr, harmony::RedistributionDependency::proportional});

        harmony::AutoBalancePolicy policy;
        policy.mode = harmony::BalanceMode::dynamic_profiled;
        policy.interval = 5;
        policy.warmup = 0;
        policy.total_iterations = 200;

        auto step = rt.step("legacy_window0_timing")
                        .with_balance(policy)
                        .with_halo_sync(harmony::HaloSync::overlap)
                        .with_halo_exchange({kHaloWidth, {field}})
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        rt.start_timing();
        rt.set_simulated_times(kernel_times);
        rt.set_simulated_halo_times(exposed_halo_times);
        for (int it = 1; it <= 5; ++it) rt.execute(step);
        rt.stop_timing();
        const auto legacy_report = rt.timing_report();
        assert(legacy_report.balance.size() == 1);
        assert(legacy_report.balance[0].applied);
        assert(approx_eq_val(legacy_report.balance[0].window_seconds[0], 0.200));
        assert(approx_eq_val(legacy_report.balance[0].window_seconds[1], 0.500));
        assert(approx_eq_val(legacy_report.balance[0].iteration_seconds_before, 0.100));
        assert(legacy_report.balance[0].elements_after[0] !=
               adaptive_report.balance[0].elements_after[0]);
        assert_vector_equal_across_ranks(legacy_report.balance[0].elements_after, rt.communicator());
    }

    // clear_simulated_halo_times() restores kernel-only timing when halo times are cleared.
    {
        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        rt.set_simulated_devices_count(2);
        rt.set_partition({kElems, 1, sizeof(float), 1});
        auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                      nullptr, harmony::RedistributionDependency::proportional});

        harmony::AutoBalancePolicy policy;
        policy.mode = harmony::BalanceMode::adaptive;
        policy.warmup = 5;
        policy.total_iterations = 200;

        auto step = rt.step("adaptive_clear_halo_seam")
                        .with_balance(policy)
                        .with_halo_sync(harmony::HaloSync::overlap)
                        .with_halo_exchange({kHaloWidth, {field}})
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        rt.start_timing();
        rt.set_simulated_times(kernel_times);
        rt.set_simulated_halo_times(exposed_halo_times);
        rt.clear_simulated_halo_times();
        for (int it = 1; it <= 5; ++it) rt.execute(step);
        rt.stop_timing();
        const auto cleared_report = rt.timing_report();
        assert(cleared_report.balance.size() == 1);
        assert(approx_eq_val(cleared_report.balance[0].window_seconds[0], 0.200));
        assert(approx_eq_val(cleared_report.balance[0].window_seconds[1], 0.500));
        assert(approx_eq_val(cleared_report.balance[0].iteration_seconds_before, 0.100));
    }

    std::cout << "  [window1_vs_window0_halo_seam] OK\n";
}

void test_overlap_zero_exposed_halo_retains_profitable_slow_cpu(int argc, char** argv) {
    // Slow CPU holds exact 1.8% share (2304/128000 = 9*256 / 500*256, below former 2% floor)
    // with large halo bytes (256 KiB/boundary).
    // Under naive transfer-cost pricing (2 * 256 KiB -> 624 us/it PCIe, 1.15 ms/it MPI), it would
    // be falsely pruned because 624 us > 450 us compute gain.
    // Under HaloSync::overlap with zero measured Exposed Halo Overhead, boundary tax falls to the
    // 100 us split overhead << 450 us compute gain, so the CPU partition MUST be retained.
    constexpr std::size_t kElems = 128000;
    constexpr std::size_t kHaloWidth = 512;
    constexpr std::size_t kElemBytes = 512;
    constexpr double kSlowShare = 0.018;
    constexpr double kStepSec = 0.025;
    const double cap0 = (1.0 - kSlowShare) * static_cast<double>(kElems) / kStepSec;
    const double cap1 = kSlowShare * static_cast<double>(kElems) / kStepSec;

    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(2);
    rt.set_partition({kElems, 1, kElemBytes, 1});
    auto field = rt.create_field({"u", kElems, 1, kElemBytes, harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.total_iterations = 200;

    auto step = rt.step("adaptive_overlap_zero_exposed_keep")
                    .with_balance(policy)
                    .with_halo_sync(harmony::HaloSync::overlap)
                    .with_halo_exchange({kHaloWidth, {field}})
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    rt.set_simulated_times({
        5.0 * (static_cast<double>(kElems) / 2.0) / cap0,
        5.0 * (static_cast<double>(kElems) / 2.0) / cap1,
    });
    rt.set_simulated_halo_times({0.0, 0.0});
    for (int it = 1; it <= 5; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 1);
    assert(report.balance[0].applied);
    assert(report.balance[0].elements_after[1] == 2304);
    assert(report.balance[0].elements_after[0] + report.balance[0].elements_after[1] == kElems);
    assert(report.balance[0].reason.find("pruned") == std::string::npos);
    assert_vector_equal_across_ranks(report.balance[0].elements_after, rt.communicator());

    std::cout << "  [overlap_zero_exposed_retains_1p8pct] OK (parts: "
              << report.balance[0].elements_after[0] << ", "
              << report.balance[0].elements_after[1] << ")\n";
}

void test_exposed_halo_prunes_above_2pct_and_readmits(int argc, char** argv) {
    // Slow CPU holds ~6.3% window[1] share (well above retired 2% cap).
    // Under HaloSync::overlap with high Exposed Halo Overhead on neighbor dev 0
    // (3.0 ms/it > ~1.71 ms/it compute gain), dev 1 is reversibly pruned to 0.
    // When dev 0 subsequently slows down 10x, dev 1 is cleanly re-admitted.
    constexpr std::size_t kElems = 51200; // 200 * 256
    constexpr std::size_t kHaloWidth = 256;
    constexpr double kSlowShare = 0.05;
    constexpr double kStepSec = 0.020;
    const double cap0 = (1.0 - kSlowShare) * static_cast<double>(kElems) / kStepSec;
    const double cap1 = kSlowShare * static_cast<double>(kElems) / kStepSec;

    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(2);
    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.total_iterations = 200;

    auto step = rt.step("adaptive_exposed_halo_prune_above_2pct")
                    .with_balance(policy)
                    .with_halo_sync(harmony::HaloSync::overlap)
                    .with_halo_exchange({kHaloWidth, {field}})
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // Check 1 (it=5, W=5): exposed halo on dev 0 = 0.015 / 5 = 3.0 ms/it.
    const double t0_w5 = 5.0 * (static_cast<double>(kElems) / 2.0) / cap0;
    const double t1_w5 = 5.0 * (static_cast<double>(kElems) / 2.0) / cap1;
    rt.set_simulated_times({t0_w5, t1_w5});
    rt.set_simulated_halo_times({0.015, 0.0});
    for (int it = 1; it <= 5; ++it) rt.execute(step);

    // Check 2 (it=10, W=5): verification window stays steady; dev 1 stays pruned (NaN safe).
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double t0_w5_verify = 5.0 * static_cast<double>(kElems) / cap0;
    rt.set_simulated_times({t0_w5_verify, nan});
    rt.set_simulated_halo_times({0.015, 0.0});
    for (int it = 6; it <= 10; ++it) rt.execute(step);

    // Check 3 (it=20, W=10): dev 0 slows down ~10x -> dev 1 is cleanly re-admitted.
    rt.set_simulated_times({2.705, nan});
    rt.set_simulated_halo_times({0.030, 0.0});
    for (int it = 11; it <= 20; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    if (report.balance.size() != 3) { std::cerr << "unoverlapped size=" << report.balance.size() << "\n"; for (const auto& r : report.balance) std::cerr << "  it=" << r.iteration << " app=" << r.applied << " reason=" << r.reason << "\n"; } assert(report.balance.size() == 3);
    assert(report.balance[0].applied);
    assert(report.balance[0].elements_after[0] == kElems);
    assert(report.balance[0].elements_after[1] == 0);
    assert(report.balance[0].reason.find("pruned dev 1") != std::string::npos);

    assert(!report.balance[1].applied);
    assert(report.balance[1].elements_after[1] == 0);

    assert(report.balance[2].applied);
    assert(report.balance[2].elements_after[1] >= kHaloWidth);
    assert(report.balance[2].elements_after[0] + report.balance[2].elements_after[1] == kElems);
    assert(report.balance[2].reason.find("re-admitted dev 1") != std::string::npos);
    assert_vector_equal_across_ranks(report.balance[2].elements_after, rt.communicator());

    std::cout << "  [exposed_halo_prune_6pct_and_readmit] OK (dev1: 25600 -> 0 -> 0 -> "
              << report.balance[2].elements_after[1] << ")\n";
}

void test_unoverlapped_halo_two_tier_prunes_above_2pct_and_readmits(int argc, char** argv) {
    int comm_size = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);

    // Part A: Under HaloSync::global (unoverlapped), even zero simulated exposed halo falls back
    // to the two-tier (PCIe, MPI) transfer model. At 5% share (2560/51200) and 10 ms/it,
    // compute_gain = 500 us/it < 624 us/it (PCIe) < 1.15 ms/it (MPI) -> pruned & re-admitted.
    constexpr std::size_t kElems = 51200; // 200 * 256
    constexpr std::size_t kHaloWidth = 256;
    constexpr std::size_t kElemBytes = 1024;
    constexpr double kSlowShare = 0.05;
    {
        constexpr double kStepSec = 0.010;
        const double cap0 = (1.0 - kSlowShare) * static_cast<double>(kElems) / kStepSec;
        const double cap1 = kSlowShare * static_cast<double>(kElems) / kStepSec;

        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        rt.set_simulated_devices_count(2);
        rt.set_partition({kElems, 1, kElemBytes, 1});
        auto field = rt.create_field({"u", kElems, 1, kElemBytes, harmony::BufferUsage::read_write,
                                      nullptr, harmony::RedistributionDependency::proportional});

        harmony::AutoBalancePolicy policy;
        policy.mode = harmony::BalanceMode::adaptive;
        policy.warmup = 5;
        policy.total_iterations = 200;

        auto step = rt.step("adaptive_unoverlapped_prune_5pct")
                        .with_balance(policy)
                        .with_halo_sync(harmony::HaloSync::global)
                        .with_halo_exchange({kHaloWidth, {field}})
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        rt.start_timing();
        // Inject realistic simulated migration duration matching the 25 MiB move at it=5
        // (1 GB/s intra-rank PCIe on -np 1, 0.5 GB/s inter-rank MPI on -np 2, + 100 us sync)
        // so the calibrated two-tier cost model reflects realistic link bandwidth rather than ~us RAM noop.
        const double migrated_bytes = static_cast<double>(kElems / 2) * static_cast<double>(kElemBytes);
        const double sim_slope = (comm_size == 1) ? 1.0e-9 : 2.0e-9;
        rt.set_simulated_migration_seconds(migrated_bytes * sim_slope + 1.0e-4);
        rt.set_simulated_times({
            5.0 * (static_cast<double>(kElems) / 2.0) / cap0,
            5.0 * (static_cast<double>(kElems) / 2.0) / cap1,
        });
        rt.set_simulated_halo_times({0.0, 0.0});
        for (int it = 1; it <= 5; ++it) rt.execute(step);

        // Check 2 (it=10, W=5): verification window stays steady; dev 1 stays pruned.
        rt.set_simulated_times({5.0 * static_cast<double>(kElems) / cap0, 0.0});
        for (int it = 6; it <= 10; ++it) rt.execute(step);

        // Check 3 (it=20, W=10): slow dev 0 down 10x so dev 1's cached capacity is re-admitted.
        rt.set_simulated_times({10.0 * 10.0 * kStepSec, 0.0});
        for (int it = 11; it <= 20; ++it) rt.execute(step);
        rt.stop_timing();

        const auto report = rt.timing_report();
        assert(report.balance.size() == 3);
        assert(report.balance[0].applied);
        assert(report.balance[0].elements_after[1] == 0);
        assert(report.balance[0].reason.find("pruned dev 1") != std::string::npos);

        assert(!report.balance[1].applied);
        assert(report.balance[1].elements_after[1] == 0);

        assert(report.balance[2].applied);
        assert(report.balance[2].elements_after[1] >= kHaloWidth);
        assert(report.balance[2].reason.find("re-admitted dev 1") != std::string::npos);
        assert_vector_equal_across_ranks(report.balance[2].elements_after, rt.communicator());
    }

    // Part B: Two-tier (PCIe vs MPI) boundary tax distinction for a 5%-share CPU at 18 ms/it
    // (compute_gain = 900 us/it): PCIe tax (~624 us/it) < 900 us/it < MPI tax (~1.15 ms/it).
    // On -np 1 (intra-rank PCIe), dev 1 is retained; on -np 2 (inter-rank MPI), dev 1 is pruned.
    {
        constexpr double kStepSec = 0.018;
        const double cap0 = (1.0 - kSlowShare) * static_cast<double>(kElems) / kStepSec;
        const double cap1 = kSlowShare * static_cast<double>(kElems) / kStepSec;

        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        rt.set_simulated_devices_count(2);
        rt.set_partition({kElems, 1, kElemBytes, 1});
        auto field = rt.create_field({"u", kElems, 1, kElemBytes, harmony::BufferUsage::read_write,
                                      nullptr, harmony::RedistributionDependency::proportional});

        harmony::AutoBalancePolicy policy;
        policy.mode = harmony::BalanceMode::adaptive;
        policy.warmup = 5;
        policy.total_iterations = 200;

        auto step = rt.step("adaptive_two_tier_boundary_tax")
                        .with_balance(policy)
                        .with_halo_sync(harmony::HaloSync::local)
                        .with_halo_exchange({kHaloWidth, {field}})
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        rt.start_timing();
        rt.set_simulated_times({
            5.0 * (static_cast<double>(kElems) / 2.0) / cap0,
            5.0 * (static_cast<double>(kElems) / 2.0) / cap1,
        });
        for (int it = 1; it <= 5; ++it) rt.execute(step);
        rt.stop_timing();

        const auto report = rt.timing_report();
        assert(report.balance.size() == 1);
        assert(report.balance[0].applied);
        if (comm_size == 1) {
            assert(report.balance[0].elements_after[1] == 2560);
            assert(report.balance[0].reason.find("pruned") == std::string::npos);
        } else {
            assert(report.balance[0].elements_after[1] == 0);
            assert(report.balance[0].reason.find("pruned dev 1") != std::string::npos);
        }
        assert_vector_equal_across_ranks(report.balance[0].elements_after, rt.communicator());
    }

    std::cout << "  [unoverlapped_two_tier_prune_5pct] OK (ranks=" << comm_size << ")\n";
}

void test_sensitivity_secant_precedes_elasticity_and_protects_clamped_renorm(int argc, char** argv) {
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    // Part A: Partially clamped same-direction move (s_hat_now < s_cur after shrink, even if
    // dsh > 0 slightly) MUST NOT trigger spurious Secant Damping, whereas a genuine sign-reversing
    // overshoot across s_cur (ds < 0, dsh > 0, s_hat_now > s_cur) MUST trigger Secant Damping.
    {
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

        auto step = rt.step("adaptive_secant_overshoot_only")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        rt.start_timing();
        // Check 1 (it=5, W=5): s_cur={0.50,0.50} -> s_hat={0.30,0.70} -> moves to ~0.30.
        // Baseline per-iter times: t0 = 0.140 s/it at 0.50, t1 = 0.060 s/it at 0.50 (rate1 = 0.120).
        rt.set_simulated_times({0.700, 0.300});
        for (int it = 1; it <= 5; ++it) rt.execute(step);

        // Check 2 (it=10, W=5): dev 1 keeps constant linear rate1=0.120 (alpha=1.0).
        // Dev 0 shrank -40% (0.50 -> 0.30), but t0 only drops -20% (0.140 -> 0.112 s/it) -> E~ = 0.50!
        // Elasticity clamps dev 0 partway between 0.30 and s_hat_0 (~0.243), leaving s_cur_0 ~= 0.272.
        const auto after_1 = rt.partitions();
        const double w2_t0 = 5.0 * 0.112;
        const double w2_t1 = 5.0 * 0.120 * (static_cast<double>(after_1[1].element_count) / static_cast<double>(kElems));
        rt.set_simulated_times({w2_t0, w2_t1});
        for (int it = 6; it <= 10; ++it) rt.execute(step);

        // Check 3 (it=15, W=5): s_hat_0 nudges slightly up (0.243 -> 0.250) while STILL < s_cur_0 (~0.272),
        // with linear response from Check 2 (t0 scales linearly with share drop -> E~ ~= 1.0).
        // Because proposed_move (0.250 - 0.272 < 0) is SAME direction as ds (< 0), NO overshoot occurred:
        // Secant Damping MUST NOT misfire!
        const auto after_2 = rt.partitions();
        const double s2_0 = static_cast<double>(after_2[0].element_count) / static_cast<double>(kElems);
        const double s2_1 = static_cast<double>(after_2[1].element_count) / static_cast<double>(kElems);
        const double w3_t0 = 5.0 * (0.120 * 0.75 / 0.25) * s2_0; // exact s_hat_0 = 0.25 (< s_cur_0)
        const double w3_t1 = 5.0 * 0.120 * s2_1;
        rt.set_simulated_times({w3_t0, w3_t1});
        for (int it = 11; it <= 15; ++it) rt.execute(step);

        // Check 4: now dev 0 hits a genuine cache-cliff overshoot (s_hat_0 jumps to 0.35 > s_cur_0 = 0.25,
        // reversing the prior shrink ds < 0) -> Secant Damping MUST fire!
        const auto after_3 = rt.partitions();
        const double s3_0 = static_cast<double>(after_3[0].element_count) / static_cast<double>(kElems);
        const double s3_1 = static_cast<double>(after_3[1].element_count) / static_cast<double>(kElems);
        std::size_t cur_it = 15;
        while (rt.timing_report().balance.size() < 4 && cur_it < 35) {
            rt.set_simulated_times({
                (0.120 * 0.65 / 0.35) * s3_0,
                0.120 * s3_1,
            });
            rt.execute(step);
            ++cur_it;
        }
        rt.stop_timing();

        const auto report = rt.timing_report();
        assert(report.balance.size() == 4);
        assert(report.balance[1].reason.find("elasticity") != std::string::npos);
        assert(report.balance[2].reason.find("secant") == std::string::npos);
        assert(report.balance[3].reason.find("secant") != std::string::npos);
        assert_vector_equal_across_ranks(report.balance[3].elements_after, rt.communicator());
    }

    // Part B: Clamping renormalization protects clamped shares when withheld > total_grow_room
    // (dev 0 hits overshoot Secant Damping reducing grow room while dev 1 hits Elasticity freeze).
    {
        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        rt.set_simulated_devices_count(3);

        constexpr std::size_t kElems = 65536;
        rt.set_partition({kElems, 1, sizeof(float), 1});
        auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                      nullptr, harmony::RedistributionDependency::proportional});

        harmony::AutoBalancePolicy policy;
        policy.mode = harmony::BalanceMode::adaptive;
        policy.warmup = 5;
        policy.total_iterations = 200;

        auto step = rt.step("adaptive_clamped_renorm")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        rt.start_timing();
        // Check 1 (it=5, W=5): {1/3,1/3,1/3} -> s_hat={0.50, 0.25, 0.25}.
        // Constant reference rate on dev 2: t2 = 0.040 * (s2 / 0.25).
        rt.set_simulated_times({5.0 * 0.0266667, 5.0 * 0.0533333, 5.0 * 0.0533333});
        for (int it = 1; it <= 5; ++it) rt.execute(step);
        const auto p1 = rt.partitions();

        // Check 2 (it=10, W=5): dev 0 grows further (0.50 -> ~0.56), dev 1 shrinks with partial
        // elasticity clamp under alpha=1.0 (0.0533 -> 0.043, E~ ~= 0.78), dev 2 sets the Check 2
        // bottleneck at 0.045 so Check 3 can keep dev 0 as the bottleneck (0.0445) while dev 1
        // freezes genuinely inelastic (0.0435 > 0.043) with no rollback.
        const double s1_0 = static_cast<double>(p1[0].element_count) / static_cast<double>(kElems);
        const double s1_2 = static_cast<double>(p1[2].element_count) / static_cast<double>(kElems);
        rt.set_simulated_times({
            5.0 * (0.160 / 0.60) * 0.25 * s1_0,
            5.0 * 0.043, // partial drop under alpha=1.0 -> partial elasticity clamp
            5.0 * 0.180 * s1_2,
        });
        for (int it = 6; it <= 10; ++it) rt.execute(step);
        const auto p2 = rt.partitions();

        // Check 3 (it=15, W=5): Check 2 applied and updated history (|step_move| > 2*quantum);
        // dev 0 overshoots downward (ds>0, s_hat_0 < s_cur_0 -> Secant, bottleneck 0.0445 <= 0.045
        // so no rollback), dev 1 hits full Elasticity freeze (lambda=0 at p2[1], genuine inelastic
        // 0.0435 > 0.043 under alpha = 1.0 without triggering rollback), dev 2 hits Secant while
        // growing so withheld (~0.093) >> total_grow_room (~0.035).
        // Check 3 is applied, exercising protected clamped renormalization; clamped dev 1 MUST
        // retain at least its clamped share (within 1 cut unit = 256).
        rt.set_simulated_times({
            5.0 * 0.0445, // slower than Check 2 -> Secant overshoot, bottleneck <= 0.045 (no rollback)
            5.0 * 0.0435, // genuine inelastic freeze (0.0435 > 0.043, E~<0) under alpha=1.0, <= 0.045
            5.0 * 0.010,  // faster -> grows under Secant damping
        });
        for (int it = 11; it <= 15; ++it) rt.execute(step);
        rt.stop_timing();

        const auto report = rt.timing_report();
        assert(report.balance.size() == 3);
        assert(report.balance[1].applied);
        assert(report.balance[1].reason.find("elasticity") != std::string::npos);
        assert(p2[1].element_count < p1[1].element_count);
        assert(report.balance[2].applied);
        assert(report.balance[2].reason.find("elasticity froze dev 1") != std::string::npos);
        assert(report.balance[2].elements_after[0] + report.balance[2].elements_after[1] +
                   report.balance[2].elements_after[2] ==
               kElems);
        assert(report.balance[2].elements_after[1] + 256 >= p2[1].element_count);
        assert_vector_equal_across_ranks(report.balance[2].elements_after, rt.communicator());
    }

    if (rank == 0) {
        std::cout << "  [secant_precedes_elasticity] OK\n";
    }
}

void test_overlap_zero_exposed_halo_retains_below_100us_gain(int argc, char** argv) {
    // Under HaloSync::overlap with 0.0 measured exposed halo, a slow CPU whose compute gain
    // is ~51 us/it (< retired 100 us kernel-split floor, > 5 us launch overhead) MUST be retained.
    constexpr std::size_t kElems = 65536;
    constexpr std::size_t kHaloWidth = 256;
    constexpr std::size_t kElemBytes = 256;
    constexpr double kSlowShare = 0.02;
    constexpr double kStepSec = 0.0025; // gain ~= 51 us/it
    const double cap0 = (1.0 - kSlowShare) * static_cast<double>(kElems) / kStepSec;
    const double cap1 = kSlowShare * static_cast<double>(kElems) / kStepSec;

    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(2);
    rt.set_partition({kElems, 1, kElemBytes, 1});
    auto field = rt.create_field({"u", kElems, 1, kElemBytes, harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.total_iterations = 2000;

    auto step = rt.step("adaptive_overlap_sub100us_keep")
                    .with_balance(policy)
                    .with_halo_sync(harmony::HaloSync::overlap)
                    .with_halo_exchange({kHaloWidth, {field}})
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    rt.set_simulated_times({
        5.0 * (static_cast<double>(kElems) / 2.0) / cap0,
        5.0 * (static_cast<double>(kElems) / 2.0) / cap1,
    });
    rt.set_simulated_halo_times({0.0, 0.0});
    for (int it = 1; it <= 5; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 1);
    assert(report.balance[0].applied);
    if (report.balance[0].elements_after[1] == 0) {
        std::cerr << "EXPECTED retention for ~51 us/it gain under overlap=0, got: "
                  << report.balance[0].reason << "\n";
    }
    assert(report.balance[0].elements_after[1] > 0);
    assert(report.balance[0].reason.find("pruned") == std::string::npos);
    assert_vector_equal_across_ranks(report.balance[0].elements_after, rt.communicator());

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "  [overlap_zero_exposed_sub100us_keep] OK (dev1="
                  << report.balance[0].elements_after[1] << ")\n";
    }
}

void test_rollback_gamma_stiffening_and_donor_speedup_guard(int argc, char** argv) {
    // Part A (global stiffening, gamma > 1.0): non-recipients slow down 2x (gamma = 2.00).
    // Recipient dev 1 increases from 0.060 -> 0.100 s/it, which stays below 2.00 * 0.060 = 0.120 s/it,
    // so rollback MUST NOT fire.
    {
        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        rt.set_simulated_devices_count(3);

        constexpr std::size_t kElems = 49152;
        rt.set_partition({kElems, 1, sizeof(float), 1});
        auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                      nullptr, harmony::RedistributionDependency::proportional});

        harmony::AutoBalancePolicy policy;
        policy.mode = harmony::BalanceMode::adaptive;
        policy.warmup = 5;
        policy.total_iterations = 400;

        auto step = rt.step("adaptive_rollback_gamma_stiffen")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        rt.start_timing();
        rt.set_simulated_times({0.300, 0.100, 0.150}); // {0.060, 0.020, 0.030}/it
        for (int it = 1; it <= 5; ++it) rt.execute(step);
        rt.set_simulated_times({0.300, 0.500, 0.300}); // non-recipients 2x slower => gamma=2.00
        for (int it = 6; it <= 10; ++it) rt.execute(step);
        rt.stop_timing();

        const auto report = rt.timing_report();
        assert(report.balance.size() == 2);
        assert(report.balance[1].reason.find("rollback") == std::string::npos);
        assert_vector_equal_across_ranks(report.balance[1].elements_after, rt.communicator());
    }

    // Part B (donor speedup, raw_gamma < 1.0 clamped to >= 1.0): non-recipients speed up 2x
    // per element (raw_gamma = 0.50), while overall step improves 0.060 -> 0.050 s/it.
    // The >= 1.0 floor prevents a false rollback of the faster step (matching
    // harmonic_horizon_polish_exit).
    {
        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        rt.set_simulated_devices_count(3);

        constexpr std::size_t kElems = 49152;
        rt.set_partition({kElems, 1, sizeof(float), 1});
        auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                      nullptr, harmony::RedistributionDependency::proportional});

        harmony::AutoBalancePolicy policy;
        policy.mode = harmony::BalanceMode::adaptive;
        policy.warmup = 5;
        policy.total_iterations = 400;

        auto step = rt.step("adaptive_rollback_gamma_speedup_guard")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        rt.start_timing();
        rt.set_simulated_times({0.300, 0.100, 0.150}); // {0.060, 0.020, 0.030}/it
        for (int it = 1; it <= 5; ++it) rt.execute(step);
        rt.set_simulated_times({0.075, 0.250, 0.075}); // raw_gamma=0.50, overall 0.060 -> 0.050/it
        for (int it = 6; it <= 10; ++it) rt.execute(step);
        rt.stop_timing();

        const auto report = rt.timing_report();
        assert(report.balance.size() == 2);
        assert(report.balance[1].reason.find("rollback") == std::string::npos);
        assert_vector_equal_across_ranks(report.balance[1].elements_after, rt.communicator());
    }

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "  [rollback_gamma_stiffening_and_speedup_guard] OK\n";
    }
}

void test_adaptive_collective_divergence_throws_cleanly(int argc, char** argv) {
    int rank = 0;
    int comm_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);
    if (comm_size < 2) return;

    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(comm_size);
    rt.set_partition({65536, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", 65536, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 2;
    policy.total_iterations = 20;

    auto step = rt.step("adaptive_div_throw")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    // Force use_sim divergence across ranks (rank 0 uses simulated_times, rank 1 does not).
    if (rank == 0) {
        rt.set_simulated_times(std::vector<double>(static_cast<std::size_t>(comm_size), 0.01));
    }

    bool threw_inconsistent = false;
    try {
        rt.execute(step);
        rt.execute(step);
    } catch (const harmony::Error& e) {
        threw_inconsistent = (std::string(e.what()).find("inconsistent balance inputs") != std::string::npos);
    }
    assert(threw_inconsistent);
    if (rank == 0) {
        std::cout << "  [adaptive_collective_divergence_throws_cleanly] OK (ranks=" << comm_size << ")\n";
    }
}

void test_clear_runtime_state_resets_adaptive_fields(int argc, char** argv) {
    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);

    // Run 1: leave adaptive state dirty (warmup=0 discard/probe, applied migration, elasticity).
    rt.set_simulated_devices_count(2);
    rt.set_partition({65536, 1, sizeof(float), 1});
    auto f1 = rt.create_field({"u", 65536, 1, sizeof(float), harmony::BufferUsage::read_write,
                               nullptr, harmony::RedistributionDependency::proportional});
    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 0;
    policy.total_iterations = 200;
    auto s1 = rt.step("reset_run1")
                  .with_balance(policy)
                  .tag_field(f1, harmony::StepFieldRole::rebalance_source)
                  .build();
    rt.set_simulated_times({0.700, 0.300});
    for (int it = 1; it <= 5; ++it) rt.execute(s1);
    assert(rt.timing_report().balance.size() == 2); // probe at it=3, prompt W_0=2 check at it=5

    // Reset via set_simulated_devices_count() (calls clear_runtime_state()).
    rt.set_simulated_devices_count(2);
    rt.set_partition({65536, 1, sizeof(float), 1});
    auto f2 = rt.create_field({"u", 65536, 1, sizeof(float), harmony::BufferUsage::read_write,
                               nullptr, harmony::RedistributionDependency::proportional});
    auto s2 = rt.step("reset_run2")
                  .with_balance(policy)
                  .tag_field(f2, harmony::StepFieldRole::rebalance_source)
                  .build();
    rt.set_simulated_times({0.050, 0.050});
    rt.execute(s2); // it=1: cold-start discard
    rt.execute(s2); // it=2: warmed step 1
    assert(rt.timing_report().balance.empty());
    rt.execute(s2); // it=3: fresh auto-warmup probe!
    const auto report = rt.timing_report();
    assert(report.balance.size() == 1);
    assert(report.balance[0].iteration == 3);
    assert(report.balance[0].warmup_probe);

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "  [clear_runtime_state_resets_adaptive_fields] OK\n";
    }
}

void test_linear_heterogeneous_post_warmup_full_gain_and_non_sticky_freeze(int argc, char** argv) {
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    // Part A: Linear 20x GPU+CPU exiting 50/50 warm-up (modeling real T4 + CPU ocean/his/lu/map).
    // Warm-up moves CPU from 50% -> ~5%. On the follow-up window, CPU slows down 30%
    // (1.0e6 -> 0.70e6, equilibrium ~3.55%). Under reference-stiffness Marginal Elasticity with
    // alpha=1.0, exact analytical elasticity is ((-0.857143)/(-0.90)) = 0.9524 (NO false
    // E~ ~= 0.43..0.53 damping from normalized tau).
    {
        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        rt.set_simulated_devices_count(2);

        constexpr std::size_t kElems = 131072;
        rt.set_partition({kElems, 1, sizeof(float), 256});
        auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                      nullptr, harmony::RedistributionDependency::proportional});

        harmony::AutoBalancePolicy policy;
        policy.mode = harmony::BalanceMode::adaptive;
        policy.warmup = 5;
        policy.total_iterations = 500;

        auto step = rt.step("linear_hetero_no_false_damp")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        const double cap_gpu = 19.0e6; // 19x CPU initially -> 95% / 5%
        const double cap_cpu_w1 = 1.0e6;
        const double cap_cpu_w2 = 0.70e6; // mild CPU slowdown -> ~96.45% / 3.55%

        rt.start_timing();
        // Warm-up (it=5, W=5) at 50/50 (65536 each).
        rt.set_simulated_times({5.0 * 65536.0 / cap_gpu, 5.0 * 65536.0 / cap_cpu_w1});
        for (int it = 1; it <= 5; ++it) rt.execute(step);
        const auto p1 = rt.partitions();
        assert(p1[1].element_count > 5500 && p1[1].element_count < 7500);

        // Follow-up check (run until next decision): purely linear devices with mild CPU slowdown.
        const std::size_t next_w = 10;
        rt.set_simulated_times({
            static_cast<double>(next_w) * static_cast<double>(p1[0].element_count) / cap_gpu,
            static_cast<double>(next_w) * static_cast<double>(p1[1].element_count) / cap_cpu_w2,
        });
        for (int it = 6; it <= 25; ++it) {
            rt.execute(step);
            if (rt.timing_report().balance.size() >= 2) break;
        }
        rt.stop_timing();

        const auto rep = rt.timing_report();
        assert(rep.balance.size() == 2);
        if (rank == 0) {
            std::cout << "  [linear_hetero_post_warmup] reason='" << rep.balance[1].reason
                      << "' cpu_elems=" << rep.balance[1].elements_after[1] << "\n";
        }
        // Must observe exact analytical elasticity (~0.9524 -> lambda >= 0.90), NOT false ~0.42 damping.
        assert(rep.balance[1].applied);
        double observed_lambda = 1.0;
        const std::size_t lam_pos = rep.balance[1].reason.find("lambda=");
        if (lam_pos != std::string::npos) {
            observed_lambda = std::stod(rep.balance[1].reason.substr(lam_pos + 7));
        } else {
            assert(rep.balance[1].reason.find("elasticity") == std::string::npos);
        }
        assert(observed_lambda >= 0.90);
        if (rep.balance[1].reason.find("elasticity") != std::string::npos) {
            const std::size_t e_pos = rep.balance[1].reason.find("E~=");
            assert(e_pos != std::string::npos);
            const double observed_e = std::stod(rep.balance[1].reason.substr(e_pos + 3));
            assert(observed_e >= 0.93 && observed_e <= 0.97);
        }
        const std::size_t expected_cpu =
            static_cast<std::size_t>(std::llround((cap_cpu_w2 / (cap_gpu + cap_cpu_w2)) * kElems));
        const std::size_t got_cpu = rep.balance[1].elements_after[1];
        assert((got_cpu > expected_cpu ? got_cpu - expected_cpu : expected_cpu - got_cpu) <= 512);
        assert_vector_equal_across_ranks(rep.balance[1].elements_after, rt.communicator());
    }

    // Part B: Transient negative-elasticity noisy window after a moderate shrink MUST NOT
    // permanently lock the partition across subsequent Balance Window checks.
    {
        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        rt.set_simulated_devices_count(2);

        constexpr std::size_t kElems = 131072;
        rt.set_partition({kElems, 1, sizeof(float), 256});
        auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                      nullptr, harmony::RedistributionDependency::proportional});

        harmony::AutoBalancePolicy policy;
        policy.mode = harmony::BalanceMode::adaptive;
        policy.warmup = 5;
        policy.total_iterations = 1000;

        auto step = rt.step("non_sticky_elasticity_release")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        rt.start_timing();
        // 1. Warm-up: 50/50 -> ~70/30 (moderate shrink on dev 1: 50% -> 30%).
        rt.set_simulated_times({5.0 * 0.015, 5.0 * 0.035});
        for (int it = 1; it <= 5; ++it) rt.execute(step);
        const auto p1 = rt.partitions();

        // 2. Next check (it=10, W=5): dev 1 experiences persistent thermal throttling (rate slows down
        //    so total step time on dev 1 is slightly HIGHER than before despite 50% -> 30% shrink, E~ < 0).
        //    First check after shrink freezes once to verify against wavefront cliff.
        std::size_t cur_it = 5;
        while (rt.timing_report().balance.size() < 2 && cur_it < 40) {
            rt.set_simulated_times({5.0 * 0.015, 5.0 * 0.040});
            rt.execute(step);
            ++cur_it;
        }
        assert(rt.timing_report().balance.size() == 2);
        assert(!rt.timing_report().balance[1].applied);

        // 3. Subsequent checks under the new throttled CPU rate: must release stale freeze and
        //    converge dev 1 below its frozen 30% share instead of locking for 1000 iterations!
        std::size_t prev_decisions = 2;
        std::size_t win_start_it = cur_it;
        while (cur_it < 200) {
            const auto p_cur = rt.partitions();
            const double w = static_cast<double>(std::max<std::size_t>(1, cur_it + 1 - win_start_it));
            // Linear under new throttled rate: GPU 3x faster per element than throttled CPU -> 75/25 or 80/20
            const double t0 = w * 0.020 * (static_cast<double>(p_cur[0].element_count) / (0.80 * kElems));
            const double t1 = w * 0.020 * (static_cast<double>(p_cur[1].element_count) / (0.20 * kElems));
            rt.set_simulated_times({t0, t1});
            rt.execute(step);
            ++cur_it;
            if (rt.timing_report().balance.size() > prev_decisions) {
                prev_decisions = rt.timing_report().balance.size();
                win_start_it = cur_it;
                if (rt.timing_report().balance.back().applied) break;
            }
        }
        rt.stop_timing();

        const auto final_parts = rt.partitions();
        if (rank == 0) {
            std::cout << "  [non_sticky_release] frozen_dev1=" << p1[1].element_count
                      << " final_dev1=" << final_parts[1].element_count << "\n";
        }
        assert(final_parts[1].element_count + 2048 < p1[1].element_count);
        assert_vector_equal_across_ranks(
            {final_parts[0].element_count, final_parts[1].element_count}, rt.communicator());
    }
}

void test_pruning_uses_undamped_equilibrium_shares(int argc, char** argv) {
    // A 12%-equilibrium slow CPU temporarily held at ~14.3% by overshoot Secant Damping
    // (modeling cardiac @50): at the damped intermediate share t_damped_kept > t_pruned,
    // so evaluating pruning on damped shares falsely yields compute_gain = 0 and prunes
    // the CPU. Evaluating pruning against undamped equilibrium shares (0.88, 0.12) sees
    // compute_gain = 2.73 ms/it >> 5 us/it boundary tax, so the CPU MUST be retained.
    constexpr std::size_t kElems = 65536;
    constexpr std::size_t kHaloWidth = 256;
    constexpr double kStepSec = 0.020;

    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(2);
    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.total_iterations = 400;

    auto step = rt.step("adaptive_eq_pruning_baseline")
                    .with_balance(policy)
                    .with_halo_sync(harmony::HaloSync::overlap)
                    .with_halo_exchange({kHaloWidth, {field}})
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    auto set_target_share = [&](int win_iters, double s1, double step_sec) {
        const auto p = rt.partitions();
        const double cap0 = (1.0 - s1) * static_cast<double>(kElems) / step_sec;
        const double cap1 = s1 * static_cast<double>(kElems) / step_sec;
        rt.set_simulated_times({
            static_cast<double>(win_iters) * static_cast<double>(p[0].element_count) / cap0,
            static_cast<double>(win_iters) * static_cast<double>(p[1].element_count) / cap1,
        });
        rt.set_simulated_halo_times({0.0, 0.0});
    };

    rt.start_timing();
    // Check 1 (it=5, W=5): move from {0.50, 0.50} to {0.86, 0.14}.
    set_target_share(5, 0.14, kStepSec);
    for (int it = 1; it <= 5; ++it) rt.execute(step);

    // Check 2 (it=10, W=5): steady at {0.86, 0.14} (no-op) so s_prev[1] = 0.14.
    set_target_share(5, 0.14, kStepSec);
    for (int it = 6; it <= 10; ++it) rt.execute(step);

    // Check 3 (it=20, W=10): exogenous rise to {0.84, 0.16} (ds=0 -> full gain 1.0).
    // Note: 0.02 * 65536 = 1311 elems >> 2 * 256 quantum, so s_prev[1]=0.14, s_cur[1]=0.16.
    set_target_share(10, 0.16, kStepSec);
    for (int it = 11; it <= 20; ++it) rt.execute(step);

    // Check 4 (it=25, W=5): equilibrium drops back to {0.88, 0.12} at 15 ms/it
    // (staying under the rollback limit of 20.46 ms/it so propose_adaptive_division runs).
    // Secant Damping: ds=+0.02, dsh=-0.04 -> beta=1/3 -> damped share ~0.1467 (14.7%).
    // At damped share: t_damped_kept = (0.1467/0.12)*0.015 = 18.33 ms > t_pruned = 17.05 ms.
    // At equilibrium:  t_eq_kept     = 15.00 ms < t_pruned = 17.05 ms (gain 2.05 ms >> 5 us).
    set_target_share(5, 0.12, 0.015);
    for (int it = 21; it <= 25; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 4);
    assert(report.balance[3].applied);
    if (report.balance[3].elements_after[1] == 0 ||
        report.balance[3].reason.find("secant") == std::string::npos) {
        std::cerr << "Check 4 unexpected: dev1=" << report.balance[3].elements_after[1]
                  << " reason='" << report.balance[3].reason << "'\n";
        for (std::size_t k = 0; k < report.balance.size(); ++k) {
            std::cerr << "  [" << k << "] it=" << report.balance[k].iteration
                      << " app=" << report.balance[k].applied
                      << " dev1=" << report.balance[k].elements_after[1]
                      << " reason='" << report.balance[k].reason << "'\n";
        }
    }
    assert(report.balance[3].elements_after[1] > 0);
    assert(report.balance[3].reason.find("pruned") == std::string::npos);
    assert(report.balance[3].reason.find("secant") != std::string::npos);
    assert_vector_equal_across_ranks(report.balance[3].elements_after, rt.communicator());

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "  [eq_pruning_baseline] OK (dev1="
                  << report.balance[3].elements_after[1]
                  << " reason=" << report.balance[3].reason << ")\n";
    }
}

void test_interior_partition_pruning_ignores_surviving_neighbor_halos(int argc, char** argv) {
    // 3-partition topology (GPU0 | CPU0 | GPU1) under HaloSync::overlap.
    // GPU0 and GPU1 carry 4.0 ms/it exposed halo each (border exchanges that survive as
    // GPU0 <-> GPU1 even if CPU0 is pruned), while CPU0 has 0.0 exposed halo and yields
    // 2.22 ms/it equilibrium compute gain (0.45 / 0.10 / 0.45 at 20 ms/it).
    // Pruning CPU0 must NOT credit GPU0/GPU1's surviving border halos as saved overhead.
    constexpr std::size_t kElems = 49152;
    constexpr std::size_t kHaloWidth = 256;
    constexpr double kStepSec = 0.020;

    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(3);
    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.total_iterations = 200;

    auto step = rt.step("adaptive_interior_halo_delta")
                    .with_balance(policy)
                    .with_halo_sync(harmony::HaloSync::overlap)
                    .with_halo_exchange({kHaloWidth, {field}})
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    const double cap0 = 0.45 * static_cast<double>(kElems) / kStepSec;
    const double cap1 = 0.10 * static_cast<double>(kElems) / kStepSec;
    const double cap2 = 0.45 * static_cast<double>(kElems) / kStepSec;
    const auto p0 = rt.partitions();

    rt.start_timing();
    rt.set_simulated_times({
        5.0 * static_cast<double>(p0[0].element_count) / cap0,
        5.0 * static_cast<double>(p0[1].element_count) / cap1,
        5.0 * static_cast<double>(p0[2].element_count) / cap2,
    });
    rt.set_simulated_halo_times({0.020, 0.0, 0.020});
    for (int it = 1; it <= 5; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 1);
    assert(report.balance[0].applied);
    if (report.balance[0].elements_after[1] == 0) {
        std::cerr << "EXPECTED interior CPU0 retained, got: "
                  << report.balance[0].reason << "\n";
    }
    assert(report.balance[0].elements_after[1] > 0);
    assert(report.balance[0].reason.find("pruned") == std::string::npos);
    assert(report.balance[0].elements_after[0] + report.balance[0].elements_after[1] +
               report.balance[0].elements_after[2] ==
           kElems);
    assert_vector_equal_across_ranks(report.balance[0].elements_after, rt.communicator());

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "  [interior_halo_delta] OK (parts: "
                  << report.balance[0].elements_after[0] << ", "
                  << report.balance[0].elements_after[1] << ", "
                  << report.balance[0].elements_after[2] << ")\n";
    }
}

void test_prompt_post_warmup_payback_check(int argc, char** argv) {
    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(2);

    constexpr std::size_t kElems = 8192;
    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 10;
    policy.total_iterations = 200;

    auto step = rt.step("prompt_post_warmup_payback")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    const std::size_t n = rt.partitions().size();
    std::vector<double> t_probe(n, 0.100);
    t_probe[0] = 0.500;

    rt.start_timing();
    // Warm-up probe at it=10: profitable migration with payback <= 10.
    // Follow-up check must run promptly at it=20 (W_0=10), NOT it=30 (2*W_0).
    rt.set_simulated_times(t_probe);
    for (int it = 1; it <= 10; ++it) rt.execute(step);

    const auto after_probe = rt.partitions();
    std::vector<double> t_post(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        t_post[i] = static_cast<double>(after_probe[i].element_count) * (i == 0 ? 5.0e-5 : 1.0e-5);
    }
    rt.set_simulated_times(t_post);
    for (int it = 11; it <= 35; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() >= 2);
    assert(report.balance[0].iteration == 10);
    assert(report.balance[0].applied);
    assert(report.balance[1].iteration == 20);
    assert(report.balance[1].window_iterations == 10);
    assert_vector_equal_across_ranks(report.balance[1].elements_after, rt.communicator());

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "  [prompt_post_warmup_payback] OK (checks: "
                  << report.balance[0].iteration << ", " << report.balance[1].iteration << ")\n";
    }
}

void test_stationary_micro_migration_jitter_suppression(int argc, char** argv) {
    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(2);

    constexpr std::size_t kElems = 1048576; // 1M floats so 0.4% jitter spans multiple 256-elem cut units
    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 10;
    policy.total_iterations = 2000;

    auto step = rt.step("jitter_suppression")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    const std::size_t n = rt.partitions().size();
    rt.start_timing();

    // Check 1 (it=10, W=10): balanced baseline at 200.0 ms/it -> no-op, next it=30 (W=20).
    rt.set_simulated_times(std::vector<double>(n, 0.200 * 10.0));
    for (int it = 1; it <= 10; ++it) rt.execute(step);

    // Check 2 (it=30, W=20): uniform +0.4% jitter (200.8 ms/it) seeds sigma_T = 0.8 ms/it.
    // No-op, next it=70 (W=40).
    rt.set_simulated_times(std::vector<double>(n, 0.2008 * 20.0));
    for (int it = 11; it <= 30; ++it) rt.execute(step);

    // Check 3 (it=70, W=40): alternating ~0.4% asymmetry (dev 0: 200.8 ms/it, others: 200.0 ms/it).
    // Predicted gain/it (~0.4 ms/it) <= sigma_T (0.8 ms/it), so micro-migration must be suppressed
    // and AIMD doubles W cleanly (40 -> 80, next it=150).
    std::vector<double> t_jitter(n, 0.200 * 40.0);
    t_jitter[0] = 0.2008 * 40.0;
    rt.set_simulated_times(t_jitter);
    for (int it = 31; it <= 70; ++it) rt.execute(step);

    // Check 4 (it=150, W=80): genuine persistent 15% drift (dev 0: 230.0 ms/it, others: 200.0 ms/it).
    // Must migrate promptly.
    std::vector<double> t_drift(n, 0.200 * 80.0);
    t_drift[0] = 0.230 * 80.0;
    rt.set_simulated_times(t_drift);
    for (int it = 71; it <= 150; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 4);
    assert(report.balance[0].iteration == 10 && !report.balance[0].applied);
    assert(report.balance[1].iteration == 30 && !report.balance[1].applied);
    assert(report.balance[2].iteration == 70 && !report.balance[2].applied);
    assert(report.balance[2].reason.find("jitter") != std::string::npos);
    assert(report.balance[3].iteration == 150 && report.balance[3].applied);
    assert(report.balance[3].window_iterations == 80);
    assert_vector_equal_across_ranks(report.balance[3].elements_after, rt.communicator());

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "  [jitter_suppression] OK (it70=" << report.balance[2].reason << ")\n";
    }
}

void test_noise_tolerant_superlinear_rollback(int argc, char** argv) {
    // Part A: Minor +0.4% step-time jitter (<= sigma_T) after a small polish migration
    // must NOT falsely trigger circuit-breaker rollback.
    {
        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        rt.set_simulated_devices_count(2);

        constexpr std::size_t kElems = 1048576;
        rt.set_partition({kElems, 1, sizeof(float), 1});
        auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                      nullptr, harmony::RedistributionDependency::proportional});

        harmony::AutoBalancePolicy policy;
        policy.mode = harmony::BalanceMode::adaptive;
        policy.warmup = 5;
        policy.total_iterations = 400;

        auto step = rt.step("noise_tolerant_no_false_rollback")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        const std::size_t n = rt.partitions().size();
        rt.start_timing();
        // Check 1 (it=5, W=5): baseline 200.0 ms/it -> no-op, next it=15 (W=10).
        rt.set_simulated_times(std::vector<double>(n, 0.200 * 5.0));
        for (int it = 1; it <= 5; ++it) rt.execute(step);

        // Check 2 (it=15, W=10): uniform +0.4% jitter seeds sigma_T = 0.8 ms/it.
        rt.set_simulated_times(std::vector<double>(n, 0.2008 * 10.0));
        for (int it = 6; it <= 15; ++it) rt.execute(step);

        // Check 3 (it=35, W=20): small ~2% imbalance triggers a small polish migration
        // (T_mig / W < 100 us/it) with next check at it=40 (W_0=5).
        std::vector<double> t_polish(n, 0.200 * 20.0);
        t_polish[0] = 0.204 * 20.0;
        rt.set_simulated_times(t_polish);
        for (int it = 16; it <= 35; ++it) rt.execute(step);

        const auto after_mig = rt.partitions();
        // Check 4 (it=40, W=5): recipient dev 1 ticks +0.3% above T_max_before (0.2046 s/it,
        // > 0.204 + T_mig/5 but <= 0.204 + sigma_T). Must NOT trigger a false rollback.
        std::vector<double> t_verify(n, 0.200 * 5.0);
        for (std::size_t i = 0; i < n; ++i) {
            if (i == 0) {
                t_verify[i] = 0.204 * 5.0 *
                              (static_cast<double>(after_mig[i].element_count) /
                               static_cast<double>(kElems / n));
            } else if (i == 1) {
                t_verify[i] = 0.2046 * 5.0;
            }
        }
        rt.set_simulated_times(t_verify);
        for (int it = 36; it <= 40; ++it) rt.execute(step);
        rt.stop_timing();

        const auto report = rt.timing_report();
        assert(report.balance.size() == 4);
        assert(report.balance[2].iteration == 35 && report.balance[2].applied);
        assert(report.balance[3].iteration == 40);
        assert(report.balance[3].reason.find("rollback") == std::string::npos);
        assert_vector_equal_across_ranks(report.balance[3].elements_after, rt.communicator());
    }

    // Part B: Genuine destructive recipient slowdown exceeding gamma * T_max_before + max(T_mig/W, sigma_T)
    // with super-linear per-element degradation DOES roll back and enforce 2*W directional cooldown.
    {
        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        rt.set_simulated_devices_count(2);

        constexpr std::size_t kElems = 1048576;
        rt.set_partition({kElems, 1, sizeof(float), 1});
        auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                      nullptr, harmony::RedistributionDependency::proportional});

        harmony::AutoBalancePolicy policy;
        policy.mode = harmony::BalanceMode::adaptive;
        policy.warmup = 5;
        policy.total_iterations = 400;

        auto step = rt.step("noise_tolerant_real_rollback")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        const std::size_t n = rt.partitions().size();
        rt.start_timing();
        // Check 1 (it=5, W=5): baseline 200.0 ms/it.
        rt.set_simulated_times(std::vector<double>(n, 0.200 * 5.0));
        for (int it = 1; it <= 5; ++it) rt.execute(step);

        // Check 2 (it=15, W=10): uniform +0.4% jitter seeds sigma_T = 0.8 ms/it.
        rt.set_simulated_times(std::vector<double>(n, 0.2008 * 10.0));
        for (int it = 6; it <= 15; ++it) rt.execute(step);

        // Check 3 (it=35, W=20): genuine imbalance triggers migration (next check at it=40, W=5).
        std::vector<double> t_mig(n, 0.200 * 20.0);
        t_mig[0] = 0.220 * 20.0;
        rt.set_simulated_times(t_mig);
        for (int it = 16; it <= 35; ++it) rt.execute(step);

        const auto before_layout = rt.timing_report().balance.back().elements_before;
        const auto after_mig = rt.partitions();
        // Check 4 (it=40, W=5): genuine destructive recipient slowdown (dev 1 spikes to 0.250 s/it,
        // super-linear relative to its prior rate and well above 0.220 + max(T_mig/5, 0.0008)).
        std::vector<double> t_cliff(n, 0.200 * 5.0);
        t_cliff[0] = 0.220 * 5.0 *
                     (static_cast<double>(after_mig[0].element_count) /
                      static_cast<double>(kElems / n));
        t_cliff[1] = 0.250 * 5.0;
        rt.set_simulated_times(t_cliff);
        for (int it = 36; it <= 40; ++it) rt.execute(step);
        rt.stop_timing();

        const auto report = rt.timing_report();
        assert(report.balance.size() == 4);
        assert(report.balance[2].iteration == 35 && report.balance[2].applied);
        assert(report.balance[3].iteration == 40 && report.balance[3].applied);
        assert(report.balance[3].reason.find("rollback") != std::string::npos);
        assert(report.balance[3].reason.find("until it 50") != std::string::npos);
        assert(report.balance[3].elements_after == before_layout);
        assert_vector_equal_across_ranks(report.balance[3].elements_after, rt.communicator());
    }

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "  [noise_tolerant_rollback] OK\n";
    }
}

void test_peer_speedup_does_not_freeze_linear_cpu_elasticity(int argc, char** argv) {
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    // Part A: Peer GPU speedup (1.5x) while CPU shrinks -15% linearly (modeling T4 ocean/cardiac
    // @20 -> @30). Clamping reference stiffness alpha >= 1.0 prevents raw_alpha < 1.0 from
    // fabricating negative E~ and freezing the linearly scaling CPU.
    {
        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        rt.set_simulated_devices_count(2);

        constexpr std::size_t kElems = 131072;
        rt.set_partition({kElems, 1, sizeof(float), 256});
        auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                      nullptr, harmony::RedistributionDependency::proportional});

        harmony::AutoBalancePolicy policy;
        policy.mode = harmony::BalanceMode::adaptive;
        policy.warmup = 5;
        policy.total_iterations = 500;

        auto step = rt.step("peer_speedup_linear_cpu")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        const double cap_gpu_w1 = 0.575e6;
        const double cap_gpu_w2 = 1.5 * cap_gpu_w1; // 1.5x peer GPU speedup -> raw_alpha = 0.67
        const double cap_cpu = 0.425e6;             // constant linear CPU capacity

        rt.start_timing();
        // Check 1 (it=5, W=5): 50/50 -> ~57.5/42.5 (dev 1 shrinks ~-15%).
        rt.set_simulated_times({5.0 * 65536.0 / cap_gpu_w1, 5.0 * 65536.0 / cap_cpu});
        for (int it = 1; it <= 5; ++it) rt.execute(step);
        const auto p1 = rt.partitions();
        assert(p1[1].element_count > 54000 && p1[1].element_count < 57000);

        // Check 2: peer GPU speeds up 1.5x while CPU remains 100% linear (E~ = 1.00).
        std::size_t cur_it = 5;
        while (rt.timing_report().balance.size() < 2 && cur_it < 40) {
            const double w = static_cast<double>(cur_it + 1 - 5);
            rt.set_simulated_times({
                w * static_cast<double>(p1[0].element_count) / cap_gpu_w2,
                w * static_cast<double>(p1[1].element_count) / cap_cpu,
            });
            rt.execute(step);
            ++cur_it;
        }
        rt.stop_timing();

        const auto rep = rt.timing_report();
        assert(rep.balance.size() == 2);
        if (rank == 0) {
            std::cout << "  [peer_speedup_part_a] applied=" << rep.balance[1].applied
                      << " reason='" << rep.balance[1].reason
                      << "' cpu_elems=" << rep.balance[1].elements_after[1] << "\n";
        }
        assert(rep.balance[1].reason.find("elasticity froze") == std::string::npos);
        assert(rep.balance[1].reason.find("elasticity") == std::string::npos);
        assert(rep.balance[1].applied);
        const std::size_t expected_cpu =
            static_cast<std::size_t>(std::llround((cap_cpu / (cap_gpu_w2 + cap_cpu)) * kElems));
        const std::size_t got_cpu = rep.balance[1].elements_after[1];
        assert((got_cpu > expected_cpu ? got_cpu - expected_cpu : expected_cpu - got_cpu) <= 512);
        assert_vector_equal_across_ranks(rep.balance[1].elements_after, rt.communicator());
    }

    // Part B: Non-pinned freeze after a moderate shrink (50% -> 30%) freezes once on Check 2
    // (hold_streak: 0 -> 1) and MUST release and apply immediately on Check 3 (never freezing
    // twice consecutively against the stale held baseline).
    {
        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        rt.set_simulated_devices_count(2);

        constexpr std::size_t kElems = 131072;
        rt.set_partition({kElems, 1, sizeof(float), 256});
        auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                      nullptr, harmony::RedistributionDependency::proportional});

        harmony::AutoBalancePolicy policy;
        policy.mode = harmony::BalanceMode::adaptive;
        policy.warmup = 5;
        policy.total_iterations = 1000;

        auto step = rt.step("non_pinned_single_freeze_release")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        rt.start_timing();
        // Check 1 (it=5, W=5): 50/50 -> ~70/30 (moderate non-pinned shrink on dev 1).
        rt.set_simulated_times({5.0 * 0.015, 5.0 * 0.035});
        for (int it = 1; it <= 5; ++it) rt.execute(step);
        const auto p1 = rt.partitions();

        // Check 2: transient/throttled dev 1 slows slightly (0.035 -> 0.040) despite shrink ->
        // freezes once to verify against wavefront cliff.
        std::size_t cur_it = 5;
        std::size_t win_start_it = 5;
        while (rt.timing_report().balance.size() < 2 && cur_it < 40) {
            const double w = static_cast<double>(cur_it + 1 - win_start_it);
            rt.set_simulated_times({w * 0.015, w * 0.040});
            rt.execute(step);
            ++cur_it;
        }
        assert(rt.timing_report().balance.size() == 2);
        assert(!rt.timing_report().balance[1].applied);
        assert(rt.timing_report().balance[1].reason.find("elasticity froze dev 1") !=
               std::string::npos);

        // Check 3 (the very next check!): must release stale non-pinned freeze and apply
        // immediately rather than freezing a second time.
        win_start_it = cur_it;
        while (rt.timing_report().balance.size() < 3 && cur_it < 100) {
            const double w = static_cast<double>(cur_it + 1 - win_start_it);
            rt.set_simulated_times({w * 0.015, w * 0.040});
            rt.execute(step);
            ++cur_it;
        }
        rt.stop_timing();

        const auto rep = rt.timing_report();
        assert(rep.balance.size() == 3);
        if (rank == 0) {
            std::cout << "  [peer_speedup_part_b] check3_applied=" << rep.balance[2].applied
                      << " reason='" << rep.balance[2].reason
                      << "' cpu_elems=" << rep.balance[2].elements_after[1]
                      << " (prev=" << p1[1].element_count << ")\n";
        }
        assert(rep.balance[2].reason.find("elasticity froze") == std::string::npos);
        assert(rep.balance[2].applied);
        assert(rep.balance[2].elements_after[1] < p1[1].element_count);
        assert_vector_equal_across_ranks(rep.balance[2].elements_after, rt.communicator());
    }

    if (rank == 0) {
        std::cout << "  [peer_speedup_elasticity] OK\n";
    }
}

void test_adaptive_auto_execution_report_aligns_with_decisions(int argc, char** argv) {
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    auto make_temp_path = [&](const char* tag) {
        std::string path;
        if (rank == 0) {
            path = "/tmp/harmony_test_exec_report_" + std::string(tag) + "_" +
                   std::to_string(static_cast<long>(getpid())) + ".json";
        }
        int len = static_cast<int>(path.size());
        MPI_Bcast(&len, 1, MPI_INT, 0, MPI_COMM_WORLD);
        path.resize(static_cast<std::size_t>(len));
        if (len > 0) {
            MPI_Bcast(path.data(), len, MPI_CHAR, 0, MPI_COMM_WORLD);
        }
        return path;
    };

    auto read_and_remove = [](const std::string& path) {
        std::ifstream ifs(path);
        assert(ifs.is_open());
        std::ostringstream oss;
        oss << ifs.rdbuf();
        ifs.close();
        std::remove(path.c_str());
        return oss.str();
    };

    constexpr std::size_t kElems = 4096;

    // Case 1: adaptive + auto report sampling (sample_iterations = 0, statistics_interval = 0)
    // must align progress records strictly with balancing decisions (no "interval" triggers).
    {
        const std::string tmp_json = make_temp_path("case1");
        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        rt.set_statistics_interval(0);
        rt.set_execution_report(tmp_json, 0);
        rt.set_simulated_devices_count(2);
        rt.set_partition({kElems, 1, sizeof(float), 1});
        auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                      nullptr, harmony::RedistributionDependency::proportional});

        harmony::AutoBalancePolicy policy;
        policy.mode = harmony::BalanceMode::adaptive;
        policy.warmup = 2;
        policy.total_iterations = 40;

        auto step = rt.step("adaptive_auto_report")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        const std::size_t total_devs = rt.partitions().size();
        rt.set_simulated_times(std::vector<double>(total_devs, 0.010));
        rt.start_timing();
        for (int it = 0; it < 40; ++it) {
            rt.execute(step);
        }
        rt.stop_timing();

        const auto report = rt.timing_report();
        rt.write_execution_report(tmp_json);

        assert(report.balance.size() >= 3);
        assert(report.progress.size() == report.balance.size());
        for (std::size_t k = 0; k < report.balance.size(); ++k) {
            assert(report.progress[k].trigger != "interval");
            assert(report.progress[k].trigger == "warm-up probe" ||
                   report.progress[k].trigger == "balancing");
            assert(report.progress[k].last_iteration == report.balance[k].iteration);
        }
        for (const auto& r : report.ranks) {
            assert(std::isfinite(r.device_wait_seconds) && r.device_wait_seconds >= 0.0);
            assert(std::isfinite(r.statistics_seconds) && r.statistics_seconds >= 0.0);
        }
        if (rank == 0) {
            const std::string json = read_and_remove(tmp_json);
            assert(json.find("\"trigger\": \"interval\"") == std::string::npos);
            if (report.balance.back().iteration < 40) {
                assert(json.find("\"trigger\": \"end\"") != std::string::npos);
            }
        }
    }

    // Case 2: adaptive + explicit sample_iterations = 5 keeps interval sampling active.
    {
        const std::string tmp_json = make_temp_path("case2");
        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        rt.set_statistics_interval(0);
        rt.set_execution_report(tmp_json, 5);
        rt.set_simulated_devices_count(2);
        rt.set_partition({kElems, 1, sizeof(float), 1});
        auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                      nullptr, harmony::RedistributionDependency::proportional});

        harmony::AutoBalancePolicy policy;
        policy.mode = harmony::BalanceMode::adaptive;
        policy.warmup = 2;
        policy.total_iterations = 20;

        auto step = rt.step("adaptive_explicit_report")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        const std::size_t total_devs = rt.partitions().size();
        rt.set_simulated_times(std::vector<double>(total_devs, 0.010));
        rt.start_timing();
        for (int it = 0; it < 20; ++it) {
            rt.execute(step);
        }
        rt.stop_timing();

        const auto report = rt.timing_report();
        rt.write_execution_report(tmp_json);

        bool found_non_decision_interval = false;
        for (const auto& p : report.progress) {
            if (p.trigger == "interval" && p.last_iteration % 5 == 0) {
                bool on_decision = false;
                for (const auto& b : report.balance) {
                    if (b.iteration == p.last_iteration) on_decision = true;
                }
                if (!on_decision) found_non_decision_interval = true;
            }
        }
        assert(found_non_decision_interval);
        if (rank == 0) {
            std::remove(tmp_json.c_str());
        }
    }

    // Case 3: dynamic + auto report sampling (sample_iterations = 0) retains interval triggers.
    {
        const std::string tmp_json = make_temp_path("case3");
        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        rt.set_statistics_interval(0);
        rt.set_execution_report(tmp_json, 0);
        rt.set_simulated_devices_count(2);
        rt.set_partition({kElems, 1, sizeof(float), 1});
        auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                      nullptr, harmony::RedistributionDependency::proportional});

        harmony::AutoBalancePolicy policy;
        policy.mode = harmony::BalanceMode::dynamic_threshold;
        policy.warmup = 2;
        policy.interval = 10;
        policy.total_iterations = 40;

        auto step = rt.step("dynamic_auto_report")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        const std::size_t total_devs = rt.partitions().size();
        rt.set_simulated_times(std::vector<double>(total_devs, 0.010));
        rt.start_timing();
        for (int it = 0; it < 40; ++it) {
            rt.execute(step);
        }
        rt.stop_timing();

        const auto report = rt.timing_report();
        rt.write_execution_report(tmp_json);

        bool found_interval = false;
        for (const auto& p : report.progress) {
            if (p.trigger == "interval") {
                assert(p.last_iteration % 2 == 0);
                found_interval = true;
            }
        }
        assert(found_interval);
        if (rank == 0) {
            std::remove(tmp_json.c_str());
        }
    }

    // Case 4: adaptive + auto report sampling with zero decisions before end emits only "end".
    {
        const std::string tmp_json = make_temp_path("case4");
        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        rt.set_statistics_interval(0);
        rt.set_execution_report(tmp_json, 0);
        rt.set_simulated_devices_count(2);
        rt.set_partition({kElems, 1, sizeof(float), 1});
        auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                      nullptr, harmony::RedistributionDependency::proportional});

        harmony::AutoBalancePolicy policy;
        policy.mode = harmony::BalanceMode::adaptive;
        policy.warmup = 10;
        policy.total_iterations = 5;

        auto step = rt.step("adaptive_zero_decisions_report")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        const std::size_t total_devs = rt.partitions().size();
        rt.set_simulated_times(std::vector<double>(total_devs, 0.010));
        rt.start_timing();
        for (int it = 0; it < 5; ++it) {
            rt.execute(step);
        }
        rt.stop_timing();

        const auto report = rt.timing_report();
        rt.write_execution_report(tmp_json);

        assert(report.balance.empty());
        assert(report.progress.empty());
        if (rank == 0) {
            const std::string json = read_and_remove(tmp_json);
            assert(json.find("\"trigger\": \"end\"") != std::string::npos);
            assert(json.find("\"last_iteration\": 5") != std::string::npos);
        }
    }

    if (rank == 0) {
        std::cout << "  [adaptive_auto_execution_report] OK\n";
    }
}

void test_rollback_2w_cooldown_blocks_doubled_check_and_expires(int argc, char** argv) {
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

    auto step = rt.step("adaptive_rollback_2w_enforce")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // Check 1 (it=5, W=5): boundary 0 moves left (-1); boundary 1 stays at 2 * kPart.
    rt.set_simulated_times({0.300, 0.100, 0.150});
    for (int it = 1; it <= 5; ++it) rt.execute(step);

    // Check 2 (it=10, W=5): recipient dev 1 spikes -> rollback sets cooldown on cut 0
    // for 2 * W = 10 steps (inclusive through it=20) and doubles W to 10.
    rt.set_simulated_times({0.200, 0.400, 0.100});
    for (int it = 6; it <= 10; ++it) rt.execute(step);

    // Check 3 (it=20, W=10): tries to repeat the rolled-back left shift on cut 0.
    // Inclusive 2 * W cooldown through it=20 MUST block it (and double W to 20).
    rt.set_simulated_times({0.600, 0.200, 0.300});
    for (int it = 11; it <= 20; ++it) rt.execute(step);

    // Check 4 (it=40, W=20): cooldown expired (40 > 20) -> move succeeds.
    rt.set_simulated_times({1.200, 0.400, 0.600});
    for (int it = 21; it <= 40; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() >= 3);
    assert(report.balance[1].iteration == 10 && report.balance[1].applied);
    assert(report.balance[1].reason.find("until it 20") != std::string::npos);

    // Check 3 MUST be blocked by cooldown on cut 0.
    assert(report.balance[2].iteration == 20);
    if (report.balance[2].applied) {
        std::cerr << "RED[1]: it=20 applied instead of blocked: " << report.balance[2].reason << "\n";
    }
    assert(!report.balance[2].applied);
    assert(report.balance[2].elements_after[0] == kPart);
    assert(report.balance[2].reason.find("boundary cooldown active") != std::string::npos);
    assert(report.balance.size() == 4);

    // Check 4 MUST apply once cooldown has expired.
    assert(report.balance[3].iteration == 40);
    assert(report.balance[3].applied);
    assert(report.balance[3].elements_after[0] < kPart);
    assert_vector_equal_across_ranks(report.balance[3].elements_after, rt.communicator());

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "  [rollback_2w_enforced] OK (it20=" << report.balance[2].reason << ")\n";
    }
}

void test_rollback_gamma_capacity_weighted_heterogeneous(int argc, char** argv) {
    // 3-device heterogeneous node: GPU0 (fast, 47.5%), GPU1 (fast, 47.5%), CPU2 (slow, 5%).
    // Check 1 converges to 47.5/47.5/5. Check 2 shifts 5% from GPU0 -> GPU1 (GPU1 is recipient;
    // GPU0 and CPU2 are non-recipients). Check 3 drifts slow CPU2 1.6x slower while GPU1 degrades
    // super-linearly to 0.033 s/it (strictly bottleneck over CPU2's 0.032 s/it).
    // Unweighted sum(t/n) lets CPU2 inflate gamma to ~1.54 (limit 0.0343 > 0.033, misses rollback);
    // capacity-weighted gamma ~= 1.04 (limit 0.0233 < 0.033) correctly rolls back GPU1.
    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(3);

    constexpr std::size_t kElems = 102400; // 400 * 256
    rt.set_partition({kElems, 1, sizeof(float), 256});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.total_iterations = 400;

    auto step = rt.step("adaptive_rollback_gamma_hetero")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    const double kStep = 0.020;
    const double cap0_w1 = 0.475 * static_cast<double>(kElems) / kStep;
    const double cap1_w1 = 0.475 * static_cast<double>(kElems) / kStep;
    const double cap2_w1 = 0.050 * static_cast<double>(kElems) / kStep;
    const auto p0 = rt.partitions();

    rt.start_timing();
    // Check 1 (it=5, W=5): converge to ~47.5 / 47.5 / 5.0.
    rt.set_simulated_times({
        5.0 * static_cast<double>(p0[0].element_count) / cap0_w1,
        5.0 * static_cast<double>(p0[1].element_count) / cap1_w1,
        5.0 * static_cast<double>(p0[2].element_count) / cap2_w1,
    });
    for (int it = 1; it <= 5; ++it) rt.execute(step);
    const auto p1 = rt.partitions();

    // Check 2 (it=10, W=5): GPU0 drops slightly to 42.5%, GPU1 rises to 52.5% (recipient), CPU2 holds 5%.
    const double cap0_w2 = 0.425 * static_cast<double>(kElems) / kStep;
    const double cap1_w2 = 0.525 * static_cast<double>(kElems) / kStep;
    std::size_t cur_it = 5;
    std::size_t win_start = 5;
    while (rt.timing_report().balance.size() < 2 && cur_it < 30) {
        const double w = static_cast<double>(cur_it + 1 - win_start);
        rt.set_simulated_times({
            w * static_cast<double>(p1[0].element_count) / cap0_w2,
            w * static_cast<double>(p1[1].element_count) / cap1_w2,
            w * static_cast<double>(p1[2].element_count) / cap2_w1,
        });
        rt.execute(step);
        ++cur_it;
    }
    assert(rt.timing_report().balance.size() == 2);
    assert(rt.timing_report().balance[1].applied);
    const auto p2 = rt.partitions();
    win_start = cur_it;

    // Check 3: CPU2 (5%) drifts 1.6x slower (0.032 s/it); GPU0 (42.5%) stays linear (0.020 s/it);
    // GPU1 (recipient, 52.5%) spikes super-linearly to 0.033 s/it (strict bottleneck).
    while (rt.timing_report().balance.size() < 3 && cur_it < 60) {
        const double w = static_cast<double>(cur_it + 1 - win_start);
        rt.set_simulated_times({
            w * static_cast<double>(p2[0].element_count) / cap0_w2,
            w * 0.033,
            w * static_cast<double>(p2[2].element_count) / (cap2_w1 / 1.6),
        });
        rt.execute(step);
        ++cur_it;
    }
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 3);
    assert(report.balance[2].applied);
    assert(report.balance[2].reason.find("rollback") != std::string::npos);
    assert(report.balance[2].elements_after == rt.timing_report().balance[1].elements_before);
    assert_vector_equal_across_ranks(report.balance[2].elements_after, rt.communicator());

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "  [rollback_gamma_hetero] OK (reason=" << report.balance[2].reason << ")\n";
    }
}

void test_hold_release_preserves_sibling_secant_damping(int argc, char** argv) {
    // 3-partition check:
    //   Check 1: dev 0 shrinks (0.333 -> 0.20), dev 1 grows (0.333 -> 0.45), dev 2 grows (0.333 -> 0.35).
    //   Check 2: dev 0 slows slightly despite shrink -> elasticity freezes once (hold_streak: 0 -> 1).
    //   Check 3: dev 0 releases its non-pinned hold on the same check that dev 1 overshoots
    //            across s_cur (ds_1 > 0, s_hat_now < s_cur). Hold release MUST preserve dev 1's
    //            Secant Damping instead of overwriting adaptive_adj_shares_ with unperturbed_s_hat.
    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(3);

    constexpr std::size_t kElems = 131072;
    rt.set_partition({kElems, 1, sizeof(float), 256});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.total_iterations = 500;

    auto step = rt.step("adaptive_hold_release_secant")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // Check 1 (it=5, W=5): throughputs proportional to 0.20 : 0.45 : 0.35.
    rt.set_simulated_times({5.0 / 0.20, 5.0 / 0.45, 5.0 / 0.35});
    for (int it = 1; it <= 5; ++it) rt.execute(step);
    const auto p1 = rt.partitions();
    const double s1_dev1 = static_cast<double>(p1[1].element_count) / static_cast<double>(kElems);

    // Check 2: dev 0 slows slightly (25.0 -> 28.0 per-iter, non-pinned) -> elasticity freezes once.
    std::size_t cur_it = 5;
    std::size_t win_start = 5;
    while (rt.timing_report().balance.size() < 2 && cur_it < 40) {
        const double w = static_cast<double>(cur_it + 1 - win_start);
        rt.set_simulated_times({w * 28.0, w * (1.0 / 0.45), w * (1.0 / 0.35)});
        rt.execute(step);
        ++cur_it;
    }
    assert(rt.timing_report().balance.size() == 2);
    assert(!rt.timing_report().balance[1].applied);
    assert(rt.timing_report().balance[1].reason.find("elasticity froze dev 0") != std::string::npos);

    // Check 3: dev 0 still slows (non-pinned hold releases), while dev 1 collapses to target ~0.25
    // (overshooting below s_cur ~0.45 after growing from 0.333 -> 0.45 => Secant Damping!).
    // Throughputs: dev 0 = 0.15, dev 1 = 0.25, dev 2 = 0.60 (unperturbed s_hat_1 = 0.25).
    win_start = cur_it;
    while (rt.timing_report().balance.size() < 3 && cur_it < 100) {
        const double w = static_cast<double>(cur_it + 1 - win_start);
        rt.set_simulated_times({
            w * 28.0,
            w * (static_cast<double>(p1[1].element_count) / (0.25 * kElems)),
            w * (static_cast<double>(p1[2].element_count) / (0.60 * kElems)),
        });
        rt.execute(step);
        ++cur_it;
    }
    rt.stop_timing();

    const auto rep = rt.timing_report();
    assert(rep.balance.size() == 3);
    assert(rep.balance[2].reason.find("secant beta=") != std::string::npos);
    const double s2_dev1 =
        static_cast<double>(rep.balance[2].elements_after[1]) / static_cast<double>(kElems);
    // Undamped s_hat_1 would drop near 0.25; secant-damped must stay strictly above 0.30.
    assert(s2_dev1 > 0.30 && s2_dev1 < s1_dev1);
    assert_vector_equal_across_ranks(rep.balance[2].elements_after, rt.communicator());

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "  [hold_release_preserves_secant] OK (reason=" << rep.balance[2].reason
                  << " dev1_share=" << s2_dev1 << ")\n";
    }
}

void test_interior_partition_pruning_credits_own_exposed_halo(int argc, char** argv) {
    // 3-partition topology (GPU0 | CPU0 | GPU1) under HaloSync::overlap.
    // GPU0 and GPU1 have 0.0 exposed halo; interior CPU0 carries 4.0 ms/it of its own
    // exposed halo while offering only 2.22 ms/it equilibrium compute gain (0.45 / 0.10 / 0.45).
    // Pruning CPU0 eliminates CPU0's own exposed halo (4.0 ms/it > 2.22 ms/it), so CPU0 MUST be pruned.
    constexpr std::size_t kElems = 49152;
    constexpr std::size_t kHaloWidth = 256;
    constexpr double kStepSec = 0.020;

    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(3);
    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.total_iterations = 200;

    auto step = rt.step("adaptive_interior_own_halo")
                    .with_balance(policy)
                    .with_halo_sync(harmony::HaloSync::overlap)
                    .with_halo_exchange({kHaloWidth, {field}})
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    const double cap0 = 0.45 * static_cast<double>(kElems) / kStepSec;
    const double cap1 = 0.10 * static_cast<double>(kElems) / kStepSec;
    const double cap2 = 0.45 * static_cast<double>(kElems) / kStepSec;
    const auto p0 = rt.partitions();

    rt.start_timing();
    rt.set_simulated_times({
        5.0 * static_cast<double>(p0[0].element_count) / cap0,
        5.0 * static_cast<double>(p0[1].element_count) / cap1,
        5.0 * static_cast<double>(p0[2].element_count) / cap2,
    });
    rt.set_simulated_halo_times({0.0, 0.020, 0.0});
    for (int it = 1; it <= 5; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    assert(report.balance.size() == 1);
    assert(report.balance[0].applied);
    assert(report.balance[0].elements_after[1] == 0);
    assert(report.balance[0].reason.find("pruned dev 1") != std::string::npos);
    assert(report.balance[0].elements_after[0] + report.balance[0].elements_after[2] == kElems);
    assert_vector_equal_across_ranks(report.balance[0].elements_after, rt.communicator());

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "  [interior_own_exposed_halo] OK (reason=" << report.balance[0].reason << ")\n";
    }
}

void test_pinned_wavefront_under_50pct_shrink_stays_frozen(int argc, char** argv) {
    // A pinned wavefront shrinks by ~33% (50% -> 33.3%, strictly < 50% shrink) with its
    // execution duration completely unchanged at 0.040 s/it (E~ == 0.0).
    // Even without the legacy 0.5 / 0.9 magic thresholds, it MUST stay frozen on Check 3.
    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(2);

    constexpr std::size_t kElems = 131072;
    rt.set_partition({kElems, 1, sizeof(float), 256});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.total_iterations = 200;

    auto step = rt.step("adaptive_pinned_wavefront_33pct")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // Check 1 (it=5, W=5): 50/50 -> 33.3/66.7 (~33% shrink on dev 0).
    rt.set_simulated_times({5.0 * 0.040, 5.0 * 0.020});
    for (int it = 1; it <= 5; ++it) rt.execute(step);
    const auto p1 = rt.partitions();
    assert(p1[0].element_count > 40000 && p1[0].element_count < 47000); // ~33% shrink from 65536

    // Check 2: dev 0 pinned at exact 0.040 s/it -> freezes (hold_streak: 0 -> 1).
    std::size_t cur_it = 5;
    std::size_t win_start = 5;
    while (rt.timing_report().balance.size() < 2 && cur_it < 40) {
        const double w = static_cast<double>(cur_it + 1 - win_start);
        rt.set_simulated_times({w * 0.040, w * 0.020});
        rt.execute(step);
        ++cur_it;
    }
    assert(rt.timing_report().balance.size() == 2);
    assert(!rt.timing_report().balance[1].applied);
    assert(rt.timing_report().balance[1].reason.find("elasticity froze dev 0") != std::string::npos);

    // Check 3: dev 0 STILL pinned at exact 0.040 s/it -> MUST remain frozen!
    win_start = cur_it;
    while (rt.timing_report().balance.size() < 3 && cur_it < 100) {
        const double w = static_cast<double>(cur_it + 1 - win_start);
        rt.set_simulated_times({w * 0.040, w * 0.020});
        rt.execute(step);
        ++cur_it;
    }
    rt.stop_timing();

    const auto rep = rt.timing_report();
    assert(rep.balance.size() == 3);
    assert(!rep.balance[2].applied);
    assert(rep.balance[2].elements_after[0] == p1[0].element_count);
    assert(rep.balance[2].reason.find("elasticity froze dev 0") != std::string::npos);
    assert_vector_equal_across_ranks(rep.balance[2].elements_after, rt.communicator());

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "  [pinned_wavefront_33pct] OK (dev0=" << p1[0].element_count
                  << " reason=" << rep.balance[2].reason << ")\n";
    }
}

void test_six_device_lower_median_jitter_blocks_micro_migration_churn(int argc, char** argv) {
    // Reproduces the 6-device n3 cluster pathology where one device happens to have a
    // near-zero linear residual (~1 us/it) while peers exhibit realistic 45-180 us/it noise.
    // The lower-median estimator (index (6-1)/2 = 2 -> 60 us/it) must gate out a 25 us/it
    // sub-noise fluctuation instead of collapsing to the 1 us/it minimum and churning.
    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(6); // 6 total devices across 2 ranks (n3 parity)

    constexpr std::size_t kElems = 196608;
    rt.set_partition({kElems, 1, sizeof(double), 256});
    auto field = rt.create_field({"u", kElems, 1, sizeof(double), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 10;
    policy.total_iterations = 10000;

    auto step = rt.step("adaptive_6dev_median_jitter")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // Check 1 (it=10): initial heterogeneous split (3 fast GPUs, 3 slow CPUs -> applied).
    rt.set_simulated_times({10.0 * 0.005, 10.0 * 0.060, 10.0 * 0.005,
                            10.0 * 0.060, 10.0 * 0.005, 10.0 * 0.060});
    for (int it = 1; it <= 10; ++it) rt.execute(step);
    assert(rt.timing_report().balance.size() == 1);
    assert(rt.timing_report().balance[0].applied);

    // Check 2 (post-warmup polish): uniform 4.600 ms/it establishes the prior checked baseline
    // (skip_jitter_update is true on the polish check, so step_jitter is still 0).
    std::size_t cur_it = 10;
    std::size_t win_start = 10;
    while (rt.timing_report().balance.size() < 2 && cur_it < 100) {
        const double w = static_cast<double>(cur_it + 1 - win_start);
        rt.set_simulated_times({w * 0.004600, w * 0.004600, w * 0.004600,
                                w * 0.004600, w * 0.004600, w * 0.004600});
        rt.execute(step);
        ++cur_it;
    }
    assert(rt.timing_report().balance.size() == 2);
    assert(!rt.timing_report().balance[1].applied);
    const std::size_t w_after_check2 = cur_it - win_start;

    // Check 3: stationary noise across 6 devices where dev 0 has a 1 us/it residual while
    // peers vary symmetrically by 45..180 us/it around 4.600 ms/it.
    // Sorted residuals: [1, 45, 60, 95, 130, 180] us/it -> min = 1 us, lower median = 60 us.
    // Keep dev times close enough that Check 3 itself does not apply (all <= 4.600 ms/it
    // except tiny shifts, or symmetric negative shifts so max time is 4.601 ms/it).
    win_start = cur_it;
    while (rt.timing_report().balance.size() < 3 && cur_it < 200) {
        const double w = static_cast<double>(cur_it + 1 - win_start);
        rt.set_simulated_times({w * 0.004601, w * 0.004555, w * 0.004540,
                                w * 0.004505, w * 0.004470, w * 0.004420});
        rt.execute(step);
        ++cur_it;
    }
    assert(rt.timing_report().balance.size() == 3);
    const std::size_t it_check3 = cur_it;

    // Check 4: small 30 us/it perturbation on dev 0 (~25 us/it estimated gain).
    // With H_eff ~ 9,900, gain ~ 250 ms easily exceeds migration cost for a tiny shift,
    // and 25 us/it > 1 us/it (old min_res) would falsely apply. Under lower-median jitter
    // (~60 us/it), this micro-migration MUST be suppressed and the window must back off.
    win_start = cur_it;
    while (rt.timing_report().balance.size() < 4 && cur_it < 500) {
        const double w = static_cast<double>(cur_it + 1 - win_start);
        rt.set_simulated_times({w * 0.004631, w * 0.004600, w * 0.004600,
                                w * 0.004600, w * 0.004600, w * 0.004600});
        rt.execute(step);
        ++cur_it;
    }
    const std::size_t it_check4 = cur_it;

    // Run until Check 5 to confirm geometric backoff after the gated no-op at Check 4.
    win_start = cur_it;
    while (rt.timing_report().balance.size() < 5 && cur_it < 1000) {
        const double w = static_cast<double>(cur_it + 1 - win_start);
        rt.set_simulated_times({w * 0.004600, w * 0.004600, w * 0.004600,
                                w * 0.004600, w * 0.004600, w * 0.004600});
        rt.execute(step);
        ++cur_it;
    }
    rt.stop_timing();

    const auto rep = rt.timing_report();
    assert(rep.balance.size() == 5);
    assert(!rep.balance[3].applied);
    assert(rep.balance[3].reason.find("<= jitter") != std::string::npos);
    assert(cur_it - it_check4 > it_check4 - it_check3);
    assert(it_check4 - it_check3 >= w_after_check2);
    assert_vector_equal_across_ranks(rep.balance[3].elements_after, rt.communicator());

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "  [6dev_lower_median_jitter_blocks_churn] OK (reason="
                  << rep.balance[3].reason << ")\n";
    }
}

void test_six_device_lower_median_jitter_resists_outlier_and_allows_drift(int argc, char** argv) {
    // One extreme outlier device (+20 ms/it spike) among 6 devices must NOT corrupt the
    // lower-median jitter estimate into blocking a genuine 1.5 ms/it multi-device drift.
    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(6); // 6 total devices

    constexpr std::size_t kElems = 196608;
    rt.set_partition({kElems, 1, sizeof(double), 256});
    auto field = rt.create_field({"u", kElems, 1, sizeof(double), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 10;
    policy.total_iterations = 10000;

    auto step = rt.step("adaptive_6dev_median_outlier")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // Check 1 (it=10): initial split.
    rt.set_simulated_times({10.0 * 0.005, 10.0 * 0.050, 10.0 * 0.005,
                            10.0 * 0.050, 10.0 * 0.005, 10.0 * 0.050});
    for (int it = 1; it <= 10; ++it) rt.execute(step);
    assert(rt.timing_report().balance.size() == 1);
    assert(rt.timing_report().balance[0].applied);

    // Check 2 (polish): balanced at 5.000 ms/it.
    std::size_t cur_it = 10;
    std::size_t win_start = 10;
    while (rt.timing_report().balance.size() < 2 && cur_it < 100) {
        const double w = static_cast<double>(cur_it + 1 - win_start);
        rt.set_simulated_times({w * 0.005000, w * 0.005000, w * 0.005000,
                                w * 0.005000, w * 0.005000, w * 0.005000});
        rt.execute(step);
        ++cur_it;
    }
    assert(rt.timing_report().balance.size() == 2);

    // Check 3: dev 5 spikes by +20 ms/it (single outlier), while the other 5 devices stay
    // within 10 us/it of 5.000 ms/it -> lower median residual is ~10 us/it, NOT 20 ms/it.
    win_start = cur_it;
    while (rt.timing_report().balance.size() < 3 && cur_it < 200) {
        const double w = static_cast<double>(cur_it + 1 - win_start);
        rt.set_simulated_times({w * 0.005005, w * 0.005008, w * 0.005010,
                                w * 0.005012, w * 0.005015, w * 0.025000});
        rt.execute(step);
        ++cur_it;
    }
    assert(rt.timing_report().balance.size() == 3);

    // Check 4: genuine 1.5 ms/it imbalance across devices (6.5 ms vs 5.0 ms) must apply!
    win_start = cur_it;
    while (rt.timing_report().balance.size() < 4 && cur_it < 500) {
        const double w = static_cast<double>(cur_it + 1 - win_start);
        rt.set_simulated_times({w * 0.006500, w * 0.005000, w * 0.006500,
                                w * 0.005000, w * 0.005000, w * 0.005000});
        rt.execute(step);
        ++cur_it;
    }
    rt.stop_timing();

    const auto rep = rt.timing_report();
    assert(rep.balance.size() == 4);
    assert(rep.balance[3].applied);
    assert_vector_equal_across_ranks(rep.balance[3].elements_after, rt.communicator());

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "  [6dev_lower_median_jitter_outlier] OK (reason="
                  << rep.balance[3].reason << ")\n";
    }
}

void test_interior_pruned_device_stays_pruned_via_cached_exposed_halo_and_readmits(
    int argc, char** argv) {
    // Reproduces the ocean/n3 prune/re-admit flip-flop defect (#78):
    // 3-device topology (GPU0 | CPU0 | GPU1) under HaloSync::overlap.
    // Check 1: CPU0 has 4.0 ms/it Exposed Halo Overhead > 2.22 ms/it compute gain -> pruned.
    // Check 2 & 3: CPU0 is now pruned (live exposed halo = 0.0) while GPU0/GPU1 stay steady.
    //   With cached Exposed Halo Overhead, CPU0 MUST stay stably pruned (zero flip-flop).
    // Check 4: GPU0 and GPU1 slow down 4x so CPU0's cached compute gain (~10+ ms/it) genuinely
    //   outweighs its cached 4.0 ms/it Exposed Halo Overhead -> CPU0 is reversibly re-admitted.
    constexpr std::size_t kElems = 49152;
    constexpr std::size_t kHaloWidth = 256;
    constexpr double kStepSec = 0.020;

    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(6); // 6 total devices (n3 topology)
    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.total_iterations = 400;

    auto step = rt.step("adaptive_cached_exposed_halo_stability")
                    .with_balance(policy)
                    .with_halo_sync(harmony::HaloSync::overlap)
                    .with_halo_exchange({kHaloWidth, {field}})
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    const std::size_t n = rt.partitions().size();
    assert(n == 6);
    // Topology across 6 devices: GPU0 (0), CPU0 (1), GPU1 (2), CPU1 (3), GPU2 (4), CPU2 (5).
    // Give CPU0 (dev 1) 5% equilibrium share (~1.05 ms/it compute gain at 20 ms/it) and
    // 4.0 ms/it own Exposed Halo Overhead -> pruned at Check 1.
    const std::vector<double> shares = {0.30, 0.05, 0.30, 0.05, 0.25, 0.05};
    std::vector<double> caps(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        caps[i] = shares[i] * static_cast<double>(kElems) / kStepSec;
    }

    auto set_steady = [&](double w, double gpu_slowdown, double cpu0_halo_per_iter) {
        const auto p = rt.partitions();
        std::vector<double> t(n, 0.0);
        std::vector<double> h(n, 0.0);
        const double nan = std::numeric_limits<double>::quiet_NaN();
        for (std::size_t i = 0; i < n; ++i) {
            if (p[i].element_count == 0) {
                t[i] = nan;
                h[i] = 0.0;
            } else {
                const bool is_gpu = (i == 0 || i == 2 || i == 4);
                const double eff_cap = is_gpu ? (caps[i] / gpu_slowdown) : caps[i];
                t[i] = w * static_cast<double>(p[i].element_count) / eff_cap;
                h[i] = (i == 1) ? (w * cpu0_halo_per_iter) : 0.0;
            }
        }
        rt.set_simulated_times(t);
        rt.set_simulated_halo_times(h);
    };

    rt.start_timing();
    // Check 1 (it=5): CPU0 (dev 1) has 4.0 ms/it exposed halo > ~1.05 ms/it compute gain -> pruned.
    set_steady(5.0, 1.0, 0.004);
    for (int it = 1; it <= 5; ++it) rt.execute(step);
    assert(rt.timing_report().balance.size() == 1);
    assert(rt.timing_report().balance[0].applied);
    assert(rt.timing_report().balance[0].elements_after[1] == 0);
    assert(rt.timing_report().balance[0].reason.find("pruned dev 1") != std::string::npos);

    // Check 2 & Check 3: peers remain steady; CPU0 is pruned so its live halo is 0.0.
    // CPU0 MUST remain stably pruned (no flip-flop re-admission).
    std::size_t cur_it = 5;
    for (std::size_t target = 2; target <= 3; ++target) {
        const std::size_t win_start = cur_it;
        while (rt.timing_report().balance.size() < target && cur_it < 120) {
            set_steady(static_cast<double>(cur_it + 1 - win_start), 1.0, 0.0);
            rt.execute(step);
            ++cur_it;
        }
        assert(rt.timing_report().balance.size() == target);
        assert(rt.timing_report().balance[target - 1].elements_after[1] == 0);
    }

    // Check 4: active GPUs slow down 8x (compute gain of cached CPU0 jumps >> 4.0 ms/it).
    // CPU0 MUST be reversibly re-admitted!
    const std::size_t win_start4 = cur_it;
    while (rt.timing_report().balance.size() < 4 && cur_it < 250) {
        set_steady(static_cast<double>(cur_it + 1 - win_start4), 8.0, 0.0);
        rt.execute(step);
        ++cur_it;
    }
    rt.stop_timing();

    const auto rep = rt.timing_report();
    assert(rep.balance.size() == 4);
    assert(rep.balance[3].applied);
    assert(rep.balance[3].elements_after[1] >= kHaloWidth);
    assert(rep.balance[3].reason.find("re-admitted dev 1") != std::string::npos);
    assert_vector_equal_across_ranks(rep.balance[3].elements_after, rt.communicator());

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "  [cached_exposed_halo_stability] OK (dev1: 0 -> 0 -> 0 -> "
                  << rep.balance[3].elements_after[1] << ")\n";
    }
}

void test_cardiac_hold_release_payback_verify_and_pre_verify_cooldown(
    int argc, char** argv) {
    // Reproduces the exact n3 cardiac adaptive trajectory (#81):
    //   it=10 (warmup=10): dev 0 shrinks from 64 -> ~15 planes.
    //   it=20: dev 0 slows (2.12 -> 2.38 s/it, E~=-0.16) -> held (W doubles 10 -> 20).
    //   it=40: hold releases cleanly (without pruning dev 0 to 0 via prune_blocked),
    //          and because payback = ceil(cost / gain) <= 2, verification runs in 2 steps (it=42)
    //          with pre_verify_window = 20 preserved.
    //   it=42: dev 1 spills over (5.58 s/it) -> rollback immediately restores the 15-plane layout,
    //          sets cooldown for 2 * pre_verify_window = 40 steps (until it 82), and resumes
    //          AIMD backoff from pre_verify_window (next check at it=82).
    //   it=82: inclusive directional cooldown blocks cut 0, preserving the 15-plane layout.
    constexpr std::size_t kPlanes = 384;
    constexpr std::size_t kPlaneElems = 256;
    constexpr std::size_t kElems = kPlanes * kPlaneElems;

    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(6);
    rt.set_partition({kElems, 1, sizeof(double), kPlaneElems});
    auto field = rt.create_field({"u", kElems, 1, sizeof(double), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 10;
    policy.total_iterations = 100;

    auto step = rt.step("adaptive_cardiac_payback_verify")
                    .with_balance(policy)
                    .with_halo_sync(harmony::HaloSync::overlap)
                    .with_halo_exchange({kPlaneElems, {field}})
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // Check 1 (it=10): matches observed n3 cardiac/adaptive/run1 window kernel times.
    rt.set_simulated_times({10.0 * 2.1218, 10.0 * 0.5700, 10.0 * 0.2978,
                            10.0 * 0.5650, 10.0 * 0.2444, 10.0 * 1.6014});
    rt.set_simulated_halo_times({0.0, 10.0 * 0.025, 0.0, 0.0, 0.0, 0.0});
    for (int it = 1; it <= 10; ++it) rt.execute(step);
    assert(rt.timing_report().balance.size() == 1);
    assert(rt.timing_report().balance[0].applied);
    const std::size_t dev0_after_10 = rt.partitions()[0].element_count;
    assert(dev0_after_10 >= 10 * kPlaneElems && dev0_after_10 <= 20 * kPlaneElems);

    // Check 2 (it=20): dev 0 intensifies to 2.3756 s/it -> E~ < 0, elasticity holds dev 0.
    std::size_t cur_it = 10;
    std::size_t win_start = 10;
    while (rt.timing_report().balance.size() < 2 && cur_it < 40) {
        const double w = static_cast<double>(cur_it + 1 - win_start);
        rt.set_simulated_times({w * 2.3756, w * 0.5010, w * 0.4658,
                                w * 0.4969, w * 0.4862, w * 0.5114});
        rt.set_simulated_halo_times({0.0, w * 0.025, 0.0, 0.0, 0.0, 0.0});
        rt.execute(step);
        ++cur_it;
    }
    assert(rt.timing_report().balance.size() == 2);
    assert(cur_it == 20);
    assert(!rt.timing_report().balance[1].applied);
    assert(rt.timing_report().balance[1].reason.find("elasticity") != std::string::npos);

    // Check 3 (it=40): hold releases without pruning dev 0 to 0; payback <= 2 schedules
    // verification at it=42 (2 steps) rather than waiting 10 steps (it=50).
    win_start = cur_it;
    while (rt.timing_report().balance.size() < 3 && cur_it < 60) {
        const double w = static_cast<double>(cur_it + 1 - win_start);
        rt.set_simulated_times({w * 1.4823, w * 0.5002, w * 0.4128,
                                w * 0.4960, w * 0.4688, w * 0.5109});
        rt.set_simulated_halo_times({0.0, w * 0.025, 0.0, 0.0, 0.0, 0.0});
        rt.execute(step);
        ++cur_it;
    }
    assert(rt.timing_report().balance.size() == 3);
    assert(cur_it == 40);
    assert(rt.timing_report().balance[2].applied);
    assert(rt.timing_report().balance[2].elements_after[0] > 0);
    assert(rt.timing_report().balance[2].reason.find("pruned dev 0") == std::string::npos);

    // Check 4 (it=42, W=2): dev 1 spikes to 5.579 s/it -> immediate rollback restores dev0_after_10,
    // with cooldown spanning 2 * pre_verify_window = 40 steps (until it 82).
    win_start = cur_it;
    while (rt.timing_report().balance.size() < 4 && cur_it < 60) {
        const double w = static_cast<double>(cur_it + 1 - win_start);
        rt.set_simulated_times({w * 0.1500, w * 5.5790, w * 0.5500,
                                w * 0.4800, w * 0.4900, w * 0.4840});
        rt.set_simulated_halo_times({0.0, w * 0.025, 0.0, 0.0, 0.0, 0.0});
        rt.execute(step);
        ++cur_it;
    }
    assert(rt.timing_report().balance.size() == 4);
    assert(cur_it == 42);
    assert(rt.timing_report().balance[3].applied);
    assert(rt.timing_report().balance[3].elements_after[0] == dev0_after_10);
    assert(rt.timing_report().balance[3].reason.find("rollback") != std::string::npos);
    assert(rt.timing_report().balance[3].reason.find("until it 82") != std::string::npos);

    // Check 5 (it=82, W=40 resumed from pre_verify_window=20): cooldown blocks cut 0!
    win_start = cur_it;
    while (rt.timing_report().balance.size() < 5 && cur_it < 95) {
        const double w = static_cast<double>(cur_it + 1 - win_start);
        rt.set_simulated_times({w * 1.7580, w * 0.5010, w * 0.4130,
                                w * 0.5030, w * 0.4680, w * 0.5120});
        rt.set_simulated_halo_times({0.0, w * 0.025, 0.0, 0.0, 0.0, 0.0});
        rt.execute(step);
        ++cur_it;
    }
    rt.stop_timing();

    const auto rep = rt.timing_report();
    assert(rep.balance.size() == 5);
    assert(cur_it == 82);
    assert(!rep.balance[4].applied);
    assert(rep.balance[4].elements_after[0] == dev0_after_10);
    assert(rep.balance[4].reason.find("boundary cooldown active on cut 0") != std::string::npos);
    assert_vector_equal_across_ranks(rep.balance[4].elements_after, rt.communicator());

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "  [cardiac_payback_verify_and_cooldown] OK (it40->it42->it82 dev0_planes="
                  << (dev0_after_10 / kPlaneElems) << ")\n";
    }
}

void test_hold_release_payback_keeps_warmup_on_high_payback_and_resumes_backoff(
    int argc, char** argv) {
    // Part A: High-payback hold release (cheap ocean-like steps where ceil(cost / gain) > warmup)
    //   MUST keep W = warmup_steps (10), never shrinking verification to 2 noisy steps.
    // Part B: Low-payback hold release (expensive steps where payback == 2) that verifies CLEANLY
    //   (no rollback, e.g., real thermal throttling) MUST resume AIMD backoff from
    //   pre_verify_window (20 -> 40, next check at it=82 rather than it=46).
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    // --- Part A: High-payback hold release keeps warmup_steps = 10 ---
    {
        constexpr std::size_t kElems = 262144;
        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        rt.set_simulated_devices_count(2);
        rt.set_partition({kElems, 1, sizeof(double), 256});
        auto field = rt.create_field({"u", kElems, 1, sizeof(double), harmony::BufferUsage::read_write,
                                      nullptr, harmony::RedistributionDependency::proportional});

        harmony::AutoBalancePolicy policy;
        policy.mode = harmony::BalanceMode::adaptive;
        policy.warmup = 10;
        policy.total_iterations = 10000;

        auto step = rt.step("adaptive_high_payback_hold_rel")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        rt.set_simulated_migration_seconds(0.100);
        rt.start_timing();
        // Check 1 (it=10): initial split (50/50 -> 40/60) with ocean-like ~5 ms/it steps and
        // deterministic 100 ms migration duration so payback >> warmup_steps (10).
        rt.set_simulated_times({10.0 * 0.0060, 10.0 * 0.0040});
        for (int it = 1; it <= 10; ++it) rt.execute(step);
        assert(rt.timing_report().balance.size() == 1);
        assert(rt.timing_report().balance[0].applied);

        // Check 2 (it=20): dev 0 slows slightly -> E~ < 0, held (W doubles 10 -> 20).
        std::size_t cur_it = 10;
        std::size_t win_start = 10;
        while (rt.timing_report().balance.size() < 2 && cur_it < 40) {
            const double w = static_cast<double>(cur_it + 1 - win_start);
            rt.set_simulated_times({w * 0.0065, w * 0.0048});
            rt.execute(step);
            ++cur_it;
        }
        assert(rt.timing_report().balance.size() == 2);
        assert(!rt.timing_report().balance[1].applied);

        // Check 3 (it=40): hold releases on a modest gain (~0.57 ms/it) with calibrated cost
        // ~35 ms -> payback_steps = ceil(cost / gain) ~ 62 > 10 -> clamped to W = 10!
        win_start = cur_it;
        while (rt.timing_report().balance.size() < 3 && cur_it < 60) {
            const double w = static_cast<double>(cur_it + 1 - win_start);
            rt.set_simulated_times({w * 0.0065, w * 0.0056});
            rt.execute(step);
            ++cur_it;
        }
        assert(rt.timing_report().balance.size() == 3);
        assert(rt.timing_report().balance[2].applied);
        const std::size_t it_release = cur_it;

        // Wait for Check 4 (verification window): MUST be == warmup_steps (10), NOT 2!
        win_start = cur_it;
        while (rt.timing_report().balance.size() < 4 && cur_it < it_release + 30) {
            const double w = static_cast<double>(cur_it + 1 - win_start);
            rt.set_simulated_times({w * 0.0059, w * 0.0059});
            rt.execute(step);
            ++cur_it;
        }
        rt.stop_timing();
        assert(rt.timing_report().balance.size() == 4);
        assert(cur_it - it_release == 10);
    }

    // --- Part B: Low-payback hold release (W=2) that verifies cleanly resumes from pre_verify_window ---
    {
        constexpr std::size_t kElems = 65536;
        auto rt = harmony::Runtime::create(argc, argv);
        rt.set_verbose(false);
        rt.set_simulated_devices_count(2);
        rt.set_partition({kElems, 1, sizeof(double), 256});
        auto field = rt.create_field({"u", kElems, 1, sizeof(double), harmony::BufferUsage::read_write,
                                      nullptr, harmony::RedistributionDependency::proportional});

        harmony::AutoBalancePolicy policy;
        policy.mode = harmony::BalanceMode::adaptive;
        policy.warmup = 10;
        policy.total_iterations = 500;

        auto step = rt.step("adaptive_low_payback_clean_resume")
                        .with_balance(policy)
                        .tag_field(field, harmony::StepFieldRole::rebalance_source)
                        .build();

        rt.start_timing();
        // Check 1 (it=10): 50/50 -> 30/70 (expensive ~1.5 s/it steps).
        rt.set_simulated_times({10.0 * 1.400, 10.0 * 0.600});
        for (int it = 1; it <= 10; ++it) rt.execute(step);
        assert(rt.timing_report().balance.size() == 1);
        assert(rt.timing_report().balance[0].applied);

        // Check 2 (it=20): dev 0 throttles -> 1.600 s/it despite shrink (E~ < 0 -> held, W=20).
        std::size_t cur_it = 10;
        std::size_t win_start = 10;
        while (rt.timing_report().balance.size() < 2 && cur_it < 40) {
            const double w = static_cast<double>(cur_it + 1 - win_start);
            rt.set_simulated_times({w * 1.600, w * 0.840});
            rt.execute(step);
            ++cur_it;
        }
        assert(rt.timing_report().balance.size() == 2);
        assert(cur_it == 20);
        assert(!rt.timing_report().balance[1].applied);

        // Check 3 (it=40): hold releases on expensive throttled device -> payback <= 2 -> W=2 (it=42).
        win_start = cur_it;
        while (rt.timing_report().balance.size() < 3 && cur_it < 60) {
            const double w = static_cast<double>(cur_it + 1 - win_start);
            rt.set_simulated_times({w * 1.600, w * 0.840});
            rt.execute(step);
            ++cur_it;
        }
        assert(rt.timing_report().balance.size() == 3);
        assert(cur_it == 40);
        assert(rt.timing_report().balance[2].applied);

        // Check 4 (it=42, W=2): throttled device scales linearly (balanced at 1.000 s/it, NO rollback!).
        win_start = cur_it;
        while (rt.timing_report().balance.size() < 4 && cur_it < 60) {
            const double w = static_cast<double>(cur_it + 1 - win_start);
            rt.set_simulated_times({w * 1.000, w * 1.000});
            rt.execute(step);
            ++cur_it;
        }
        assert(rt.timing_report().balance.size() == 4);
        assert(cur_it == 42);
        assert(!rt.timing_report().balance[3].applied);

        // Check 5: AIMD backoff MUST resume from pre_verify_window=20 -> W=40 (it=82), NOT W=4 (it=46)!
        win_start = cur_it;
        while (rt.timing_report().balance.size() < 5 && cur_it < 100) {
            const double w = static_cast<double>(cur_it + 1 - win_start);
            rt.set_simulated_times({w * 1.000, w * 1.000});
            rt.execute(step);
            ++cur_it;
        }
        rt.stop_timing();
        assert(rt.timing_report().balance.size() == 5);
        assert(cur_it == 82);
    }

    if (rank == 0) {
        std::cout << "  [hold_release_payback_window_and_resume] OK (high_pb->W=10, low_pb->W=2->W=40)\n";
    }
}

void test_frozen_hold_release_throttled_device_shrinks_without_immediate_pruning(
    int argc, char** argv) {
    // A genuinely throttled device (E~ < 0, lambda == 0 on consecutive checks) with high
    // neighbor Exposed Halo Overhead MUST still release its frozen hold after one held window
    // to shed load via a non-zero shrink, yet MUST NOT be pruned to 0 elements on the release check.
    constexpr std::size_t kElems = 65536;
    constexpr std::size_t kHaloWidth = 256;

    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(3);
    rt.set_partition({kElems, 1, sizeof(float), kHaloWidth});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.total_iterations = 400;

    auto step = rt.step("adaptive_throttled_release_no_prune")
                    .with_balance(policy)
                    .with_halo_sync(harmony::HaloSync::overlap)
                    .with_halo_exchange({kHaloWidth, {field}})
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // Check 1 (it=5): dev 0 starts slower so it shrinks from 33.3% -> ~15%.
    rt.set_simulated_times({5.0 * 0.250, 5.0 * 0.088, 5.0 * 0.088});
    rt.set_simulated_halo_times({0.0, 0.0, 0.0});
    for (int it = 1; it <= 5; ++it) rt.execute(step);
    assert(rt.timing_report().balance.size() == 1);
    assert(rt.timing_report().balance[0].applied);
    const std::size_t dev0_after_1 = rt.partitions()[0].element_count;
    assert(dev0_after_1 >= 6 * kHaloWidth);

    // Check 2: dev 0 genuinely throttles (0.250 -> 0.450 s/it, E~ < 0, lambda == 0) -> held once.
    std::size_t cur_it = 5;
    std::size_t win_start = 5;
    while (rt.timing_report().balance.size() < 2 && cur_it < 40) {
        const double w = static_cast<double>(cur_it + 1 - win_start);
        rt.set_simulated_times({w * 0.450, w * 0.100, w * 0.100});
        rt.set_simulated_halo_times({0.0, w * 0.030, 0.0});
        rt.execute(step);
        ++cur_it;
    }
    assert(rt.timing_report().balance.size() == 2);
    assert(!rt.timing_report().balance[1].applied);
    assert(rt.timing_report().balance[1].reason.find("elasticity froze dev 0") != std::string::npos);

    // Check 3: dev 0 stays throttled (0.450 s/it, apparent share ~3% -> well above 1 halo plane)
    // while dev 1 has 30 ms/it exposed halo (> dev 0's ~3 ms/it compute gain).
    // Hold MUST release and shrink dev 0, yet MUST NOT prune dev 0 to 0 on the release check.
    win_start = cur_it;
    while (rt.timing_report().balance.size() < 3 && cur_it < 100) {
        const double w = static_cast<double>(cur_it + 1 - win_start);
        rt.set_simulated_times({w * 0.450, w * 0.100, w * 0.100});
        rt.set_simulated_halo_times({0.0, w * 0.030, 0.0});
        rt.execute(step);
        ++cur_it;
    }
    rt.stop_timing();

    const auto rep = rt.timing_report();
    assert(rep.balance.size() == 3);
    assert(rep.balance[2].applied);
    assert(rep.balance[2].elements_after[0] < dev0_after_1);
    assert(rep.balance[2].elements_after[0] >= kHaloWidth);
    assert(rep.balance[2].reason.find("pruned dev 0") == std::string::npos);
    assert_vector_equal_across_ranks(rep.balance[2].elements_after, rt.communicator());

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "  [throttled_release_no_prune] OK (dev0: " << dev0_after_1 << " -> "
                  << rep.balance[2].elements_after[0] << " reason=" << rep.balance[2].reason << ")\n";
    }
}

void test_pinned_wavefront_stays_frozen_within_online_timing_jitter(int argc, char** argv) {
    // Establish realistic online step_jitter (~60 us/it) across 6 devices, then shrink dev 0
    // onto a pinned wavefront whose measured duration rises by +25 us/it (strictly above the
    // retired 64 * eps tolerance, yet strictly within online step_jitter).
    // Dev 0 MUST be classified as pinned_wavefront and remain frozen on Check 5.
    constexpr std::size_t kElems = 196608;
    constexpr std::size_t kGran = 256;

    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    rt.set_simulated_devices_count(6);
    rt.set_partition({kElems, 1, sizeof(double), kGran});
    auto field = rt.create_field({"u", kElems, 1, sizeof(double), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.warmup = 5;
    policy.total_iterations = 2000;

    auto step = rt.step("adaptive_pinned_wavefront_jitter")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    rt.start_timing();
    // Check 1 (it=5): equal fast baseline -> no-op, establishes baseline 10.000 ms/it.
    rt.set_simulated_times({5.0 * 0.010, 5.0 * 0.010, 5.0 * 0.010,
                            5.0 * 0.010, 5.0 * 0.010, 5.0 * 0.010});
    for (int it = 1; it <= 5; ++it) rt.execute(step);
    assert(rt.timing_report().balance.size() == 1);

    // Check 2 (it=15): steady noise across 6 devices -> lower median residual = 60 us/it,
    // establishing online step_jitter = 60 us/it, while all devs stay close enough to keep.
    std::size_t cur_it = 5;
    std::size_t win_start = 5;
    while (rt.timing_report().balance.size() < 2 && cur_it < 40) {
        const double w = static_cast<double>(cur_it + 1 - win_start);
        rt.set_simulated_times({w * 0.010001, w * 0.009955, w * 0.009940,
                                w * 0.009905, w * 0.009870, w * 0.009820});
        rt.execute(step);
        ++cur_it;
    }
    assert(rt.timing_report().balance.size() == 2);

    // Check 3: wavefront hits dev 0 (40.000 ms/it vs 10.000 ms/it on peers) -> shrinks dev 0.
    win_start = cur_it;
    while (rt.timing_report().balance.size() < 3 && cur_it < 120) {
        const double w = static_cast<double>(cur_it + 1 - win_start);
        rt.set_simulated_times({w * 0.040000, w * 0.010000, w * 0.010000,
                                w * 0.010000, w * 0.010000, w * 0.010000});
        rt.execute(step);
        ++cur_it;
    }
    assert(rt.timing_report().balance.size() == 3);
    assert(rt.timing_report().balance[2].applied);
    const std::size_t dev0_after_3 = rt.partitions()[0].element_count;

    // Check 4: pinned wavefront on dev 0 with +25 us/it positive measurement noise
    // (40.025 ms/it > 40.000 ms/it + 64 * eps, yet <= 40.000 ms/it + step_jitter) -> frozen.
    win_start = cur_it;
    while (rt.timing_report().balance.size() < 4 && cur_it < 200) {
        const double w = static_cast<double>(cur_it + 1 - win_start);
        rt.set_simulated_times({w * 0.040025, w * 0.010000, w * 0.010000,
                                w * 0.010000, w * 0.010000, w * 0.010000});
        rt.execute(step);
        ++cur_it;
    }
    assert(rt.timing_report().balance.size() == 4);
    assert(!rt.timing_report().balance[3].applied);
    assert(rt.timing_report().balance[3].reason.find("elasticity froze dev 0") != std::string::npos);

    // Check 5: still pinned at 40.025 ms/it (+25 us/it within step_jitter) -> MUST stay frozen!
    win_start = cur_it;
    while (rt.timing_report().balance.size() < 5 && cur_it < 300) {
        const double w = static_cast<double>(cur_it + 1 - win_start);
        rt.set_simulated_times({w * 0.040025, w * 0.010000, w * 0.010000,
                                w * 0.010000, w * 0.010000, w * 0.010000});
        rt.execute(step);
        ++cur_it;
    }
    rt.stop_timing();

    const auto rep = rt.timing_report();
    assert(rep.balance.size() == 5);
    assert(!rep.balance[4].applied);
    assert(rep.balance[4].elements_after[0] == dev0_after_3);
    assert(rep.balance[4].reason.find("elasticity froze dev 0") != std::string::npos);
    assert_vector_equal_across_ranks(rep.balance[4].elements_after, rt.communicator());

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "  [pinned_wavefront_within_jitter] OK (dev0=" << dev0_after_3
                  << " reason=" << rep.balance[4].reason << ")\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    test_harmonic_coherence_horizon_continuous_and_unbounded(argc, argv);
    test_structural_auto_warmup_discards_step_one(argc, argv);
    test_ceiling_free_aimd_and_payback_window(argc, argv);
    test_adaptive_single_allreduce_consolidation_and_lockstep(argc, argv);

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
    test_window1_adaptive_vs_window0_legacy_and_halo_seam(argc, argv);
    test_overlap_zero_exposed_halo_retains_profitable_slow_cpu(argc, argv);
    test_exposed_halo_prunes_above_2pct_and_readmits(argc, argv);
    test_unoverlapped_halo_two_tier_prunes_above_2pct_and_readmits(argc, argv);
    test_sensitivity_secant_precedes_elasticity_and_protects_clamped_renorm(argc, argv);
    test_overlap_zero_exposed_halo_retains_below_100us_gain(argc, argv);
    test_rollback_gamma_stiffening_and_donor_speedup_guard(argc, argv);
    test_adaptive_collective_divergence_throws_cleanly(argc, argv);
    test_clear_runtime_state_resets_adaptive_fields(argc, argv);
    test_linear_heterogeneous_post_warmup_full_gain_and_non_sticky_freeze(argc, argv);
    test_pruning_uses_undamped_equilibrium_shares(argc, argv);
    test_interior_partition_pruning_ignores_surviving_neighbor_halos(argc, argv);
    test_prompt_post_warmup_payback_check(argc, argv);
    test_stationary_micro_migration_jitter_suppression(argc, argv);
    test_noise_tolerant_superlinear_rollback(argc, argv);
    test_peer_speedup_does_not_freeze_linear_cpu_elasticity(argc, argv);
    test_adaptive_auto_execution_report_aligns_with_decisions(argc, argv);
    test_rollback_2w_cooldown_blocks_doubled_check_and_expires(argc, argv);
    test_rollback_gamma_capacity_weighted_heterogeneous(argc, argv);
    test_hold_release_preserves_sibling_secant_damping(argc, argv);
    test_interior_partition_pruning_credits_own_exposed_halo(argc, argv);
    test_pinned_wavefront_under_50pct_shrink_stays_frozen(argc, argv);
    test_six_device_lower_median_jitter_blocks_micro_migration_churn(argc, argv);
    test_six_device_lower_median_jitter_resists_outlier_and_allows_drift(argc, argv);
    test_interior_pruned_device_stays_pruned_via_cached_exposed_halo_and_readmits(argc, argv);
    test_cardiac_hold_release_payback_verify_and_pre_verify_cooldown(argc, argv);
    test_hold_release_payback_keeps_warmup_on_high_payback_and_resumes_backoff(argc, argv);
    test_frozen_hold_release_throttled_device_shrinks_without_immediate_pruning(argc, argv);
    test_pinned_wavefront_stays_frozen_within_online_timing_jitter(argc, argv);

    if (rank == 0) {
        std::cout << "[PASS] test_adaptive_balance\n";
    }

    MPI_Finalize();
    return 0;
}
