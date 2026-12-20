// Behavioral tests for BalanceMode::adaptive: lockstep AIMD geometric
// scheduling, coherence-bounded amortization horizon, open-ended loops
// (total_iterations == 0), and optional non-blocking skew watchdog on the
// public harmony::Runtime facade.

#include "harmony/runtime.hpp"

#include <mpi.h>

#include <cassert>
#include <cmath>
#include <iostream>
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

    // Polish at it=15: flipped strong imbalance -> applied; resets W to W_verify=8 (next at it=23).
    rt.set_simulated_times({0.100, 0.500});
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

void test_optional_skew_watchdog_debounce_and_mpi_bor(int argc, char** argv) {
    int comm_size = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);

    auto rt = harmony::Runtime::create(argc, argv);
    rt.set_verbose(false);
    // Ensure every MPI rank owns 2 local devices so rank 0 can exhibit local skew
    // while rank 1 remains balanced (exercising MPI_BOR wakeup across ranks on -np 2).
    const int total_devs = comm_size * 2;
    rt.set_simulated_devices_count(total_devs);

    constexpr std::size_t kElems = 4096;
    rt.set_partition({kElems, 1, sizeof(float), 1});
    auto field = rt.create_field({"u", kElems, 1, sizeof(float), harmony::BufferUsage::read_write,
                                  nullptr, harmony::RedistributionDependency::proportional});

    harmony::AutoBalancePolicy policy;
    policy.mode = harmony::BalanceMode::adaptive;
    policy.enable_skew_watchdog = true;
    policy.warmup = 5;
    policy.total_iterations = 500;

    auto step = rt.step("adaptive_watchdog")
                    .with_balance(policy)
                    .tag_field(field, harmony::StepFieldRole::rebalance_source)
                    .build();

    const std::vector<double> balanced(static_cast<std::size_t>(total_devs), 0.010);
    std::vector<double> rank0_skewed = balanced;
    rank0_skewed[0] = 0.010;
    rank0_skewed[1] = 0.050;  // local skew on rank 0 = 0.80 > 0.25

    rt.start_timing();
    // Balanced through checks at 5 (W=5), 15 (W=10), 35 (W=20), 75 (W=40 -> next scheduled 155, W=80).
    rt.set_simulated_times(balanced);
    for (int it = 1; it <= 75; ++it) rt.execute(step);

    // Part A: Transient 2-checkpoint skew during W=80 (sub-checkpoints at +16=91, +32=107),
    // cleared before +48=123. Must NOT trigger early wakeup; check still happens at 155.
    rt.set_simulated_times(rank0_skewed);
    for (int it = 76; it <= 107; ++it) rt.execute(step);
    rt.set_simulated_times(balanced);
    for (int it = 108; it <= 155; ++it) rt.execute(step);

    // Now at it=155, W doubled to 160 (next scheduled check is 155 + 160 = 315).
    // Part B: Sustained 3-checkpoint skew on rank 0 at +16=171, +32=187, +48=203.
    // Must trigger early collective wakeup via MPI_BOR at it=203 on ALL ranks.
    rt.set_simulated_times(rank0_skewed);
    for (int it = 156; it <= 203; ++it) rt.execute(step);
    rt.stop_timing();

    const auto report = rt.timing_report();
    std::vector<std::size_t> iters;
    for (const auto& rec : report.balance) iters.push_back(rec.iteration);
    assert_vector_equal_across_ranks(iters, rt.communicator());

    const std::vector<std::size_t> expected = {5, 15, 35, 75, 155, 203};
    assert(iters == expected);

    std::cout << "  [skew_watchdog_mpi_bor] OK (checks:";
    for (std::size_t it : iters) std::cout << " " << it;
    std::cout << ")\n";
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
    test_optional_skew_watchdog_debounce_and_mpi_bor(argc, argv);

    if (rank == 0) {
        std::cout << "[PASS] test_adaptive_balance\n";
    }

    MPI_Finalize();
    return 0;
}
