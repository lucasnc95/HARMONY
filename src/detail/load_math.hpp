// Pure helpers for load vectors and partition layouts (no OpenCL, no MPI).
//
// Loads are always *cumulative*: for 4 devices with equal shares the vector
// is {0.25, 0.50, 0.75, 1.00}.

#ifndef HARMONY_DETAIL_LOAD_MATH_HPP
#define HARMONY_DETAIL_LOAD_MATH_HPP

#include "harmony/types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace harmony::detail {

// {0.25, 0.5, 1.0} -> {0.25, 0.25, 0.5}
std::vector<float> cumulative_to_individual(const std::vector<float>& cumulative);

// {1/n, 2/n, ..., 1.0}
std::vector<float> equal_cumulative_loads(std::size_t parts);

// New cumulative loads proportional to each partition's throughput
// (elements / measured seconds). Returns an empty vector if sizes differ.
std::vector<float> compute_loads_from_partition_throughput(
    const std::vector<double>& times,
    const std::vector<DevicePartition>& partitions);

// L2 distance between two cumulative load vectors; +inf if `current` is
// empty or the sizes differ.
double l2_norm_diff(const std::vector<float>& current,
                                 const std::vector<float>& proposed);

// True if both layouts assign the same ranges to the same devices.
bool same_partition_layout(const std::vector<DevicePartition>& a,
                           const std::vector<DevicePartition>& b);

// Intersection of [off1, off1+len1) and [off2, off2+len2).
bool intersect_1d(std::size_t off1, std::size_t len1,
                  std::size_t off2, std::size_t len2,
                  std::size_t& out_off, std::size_t& out_len);

// Per-partition throughput capacities (elements / seconds), optionally
// scaled by memory_contention_factor. Returns total capacity across partitions.
double compute_partition_capacities(
    const std::vector<double>& times,
    const std::vector<DevicePartition>& partitions,
    const TopoMetrics* metrics,
    bool use_contention_adjustment,
    std::vector<double>& out_capacity);

// Applies bounded uniform perturbation in [-perturbation_factor, +perturbation_factor]
// to normalized shares and renormalizes to sum to 1.0.
void perturb_shares(std::vector<double>& shares, float perturbation_factor, unsigned int seed);

// Alignment helpers that use single-cycle bitwise masks for power-of-two units
// and fall back to integer division/modulo for non-power-of-two units.
inline std::size_t align_down(std::size_t x, std::size_t unit) noexcept {
    if (unit == 0) return x;
    return ((unit & (unit - 1)) == 0) ? (x & ~(unit - 1)) : (x / unit) * unit;
}

inline std::size_t align_rem(std::size_t x, std::size_t unit) noexcept {
    if (unit == 0) return 0;
    return ((unit & (unit - 1)) == 0) ? (x & (unit - 1)) : (x % unit);
}

inline std::size_t align_up(std::size_t x, std::size_t unit) noexcept {
    if (unit == 0) return x;
    const std::size_t rem = align_rem(x, unit);
    return (rem == 0) ? x : (x + (unit - rem));
}

// Deterministic 32-bit SplitMix bitwise mixer for per-attempt HWTopoLB seeds.
// Always returns a non-zero seed so downstream perturb_shares() never invokes
// std::random_device.
inline unsigned int splitmix32_seed(unsigned int policy_seed, std::size_t iteration) noexcept {
    std::uint32_t x = static_cast<std::uint32_t>(policy_seed) ^
                      static_cast<std::uint32_t>(iteration * 0x9e3779b9u);
    x += 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x85ebca6bu;
    x = (x ^ (x >> 13)) * 0xc2b2ae35u;
    x = x ^ (x >> 16);
    return (x == 0u) ? 1u : static_cast<unsigned int>(x);
}

} // namespace harmony::detail

#endif // HARMONY_DETAIL_LOAD_MATH_HPP
