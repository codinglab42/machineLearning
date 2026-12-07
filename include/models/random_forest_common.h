#ifndef RANDOM_FOREST_COMMON_H
#define RANDOM_FOREST_COMMON_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace models::detail {

inline std::uint64_t random_forest_tree_seed(std::uint64_t seed,
                                             std::size_t tree_index) {
    std::uint64_t value = seed + 0x9e3779b97f4a7c15ULL *
                                    (static_cast<std::uint64_t>(tree_index) + 1);
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

inline std::vector<std::size_t> random_forest_bootstrap_indices(
    std::size_t population, std::size_t sample_count, std::mt19937_64& rng) {
    std::uniform_int_distribution<std::size_t> distribution(0, population - 1);
    std::vector<std::size_t> indices(sample_count);
    for (std::size_t& index : indices) {
        index = distribution(rng);
    }
    return indices;
}

inline std::size_t random_forest_max_features(std::size_t requested,
                                              std::size_t feature_count,
                                              bool classifier) {
    if (requested != 0) {
        return requested;
    }
    if (classifier) {
        return std::max<std::size_t>(
            1, static_cast<std::size_t>(std::sqrt(static_cast<double>(feature_count))));
    }
    return std::max<std::size_t>(1, feature_count / 3);
}

}  // namespace models::detail

#endif
