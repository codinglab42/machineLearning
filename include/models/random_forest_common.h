#ifndef RANDOM_FOREST_COMMON_H
#define RANDOM_FOREST_COMMON_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <future>
#include <random>
#include <thread>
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

inline std::vector<std::size_t> random_forest_conditional_bootstrap_indices(
    const std::vector<bool>& positive_rows, std::size_t positive_count,
    std::size_t sample_count, const std::vector<std::size_t>& minority_rows,
    bool minority_is_positive, std::mt19937_64& rng) {
    const std::size_t population = positive_rows.size();
    const long double positive_probability =
        static_cast<long double>(positive_count) /
        static_cast<long double>(population);
    const long double log_failure = std::log1p(-positive_probability);
    const long double success_probability =
        -std::expm1(static_cast<long double>(sample_count) * log_failure);
    std::uniform_real_distribution<long double> unit_distribution(0.0L, 1.0L);
    const long double first_positive_position =
        std::log1p(-unit_distribution(rng) * success_probability) / log_failure;

    std::size_t first_positive = 0;
    if (first_positive_position >= static_cast<long double>(sample_count)) {
        first_positive = sample_count - 1;
    } else if (first_positive_position > 1.0L) {
        first_positive = static_cast<std::size_t>(
            std::ceil(first_positive_position) - 1.0L);
    }

    std::uniform_int_distribution<std::size_t> population_distribution(
        0, population - 1);
    std::uniform_int_distribution<std::size_t> minority_distribution(
        0, minority_rows.size() - 1);
    auto draw_row = [&](bool positive) {
        if (positive == minority_is_positive) {
            return minority_rows[minority_distribution(rng)];
        }
        std::size_t row = 0;
        do {
            row = population_distribution(rng);
        } while (positive_rows[row] != positive);
        return row;
    };

    std::vector<std::size_t> indices(sample_count);
    for (std::size_t index = 0; index < first_positive; ++index) {
        indices[index] = draw_row(false);
    }
    indices[first_positive] = draw_row(true);

    std::bernoulli_distribution positive_distribution(
        static_cast<double>(positive_probability));
    for (std::size_t index = first_positive + 1; index < sample_count; ++index) {
        indices[index] = draw_row(positive_distribution(rng));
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

template <typename Function>
void random_forest_parallel_for(std::size_t task_count, int n_jobs,
                                Function&& function) {
    std::size_t worker_count = n_jobs == -1
                                   ? static_cast<std::size_t>(
                                         std::thread::hardware_concurrency())
                                   : static_cast<std::size_t>(n_jobs);
    if (worker_count == 0) {
        worker_count = 1;
    }
    worker_count = std::min(worker_count, task_count);
    if (worker_count <= 1) {
        for (std::size_t index = 0; index < task_count; ++index) {
            function(index);
        }
        return;
    }

    std::vector<std::future<void>> workers;
    workers.reserve(worker_count);
    for (std::size_t worker = 0; worker < worker_count; ++worker) {
        workers.emplace_back(std::async(std::launch::async, [&, worker] {
            for (std::size_t index = worker; index < task_count;
                 index += worker_count) {
                function(index);
            }
        }));
    }
    std::exception_ptr failure;
    for (auto& worker : workers) {
        try {
            worker.get();
        } catch (...) {
            if (!failure) {
                failure = std::current_exception();
            }
        }
    }
    if (failure) {
        std::rethrow_exception(failure);
    }
}

}  // namespace models::detail

#endif
