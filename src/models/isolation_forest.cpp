#include "models/isolation_forest.h"

#include "exceptions/exception_macros.h"
#include "models/random_forest_common.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>

namespace models {
namespace {

constexpr std::uint32_t marker = 0x31464c49;
constexpr std::uint32_t version = 1;
constexpr const char* model_type = "IsolationForest";

template <typename T>
void read_checked(std::istream& in, T& value) {
    in.read(reinterpret_cast<char*>(&value), sizeof(value));
    if (!in) {
        ML_THROW_DESERIALIZATION_ERROR("Truncated isolation forest payload", model_type);
    }
}

std::size_t depth_limit(std::size_t samples) {
    std::size_t depth = 0;
    for (std::size_t remaining = samples - 1; remaining; remaining >>= 1) {
        ++depth;
    }
    return depth;
}

double correction(std::uint64_t samples) {
    if (samples <= 1) {
        return 0.0;
    }
    const std::uint64_t terms = samples - 1;
    long double harmonic = 0.0L;
    if (terms <= 256) {
        for (std::uint64_t i = 1; i <= terms; ++i) {
            harmonic += 1.0L / static_cast<long double>(i);
        }
    } else {
        const long double n = static_cast<long double>(terms);
        const long double inv = 1.0L / n;
        const long double inv2 = inv * inv;
        harmonic = std::log(n) + 0.577215664901532860606512090082402431L +
                   inv / 2.0L - inv2 / 12.0L + inv2 * inv2 / 120.0L -
                   inv2 * inv2 * inv2 / 252.0L;
    }
    return static_cast<double>(2.0L * harmonic -
        2.0L * static_cast<long double>(terms) / static_cast<long double>(samples));
}

}  // namespace

IsolationForest::IsolationForest(std::size_t n_estimators, std::size_t max_samples,
                                 std::uint64_t random_state, int n_jobs)
    : n_estimators_(n_estimators), max_samples_(max_samples),
      random_state_(random_state), n_jobs_(n_jobs) {
    ML_CHECK_PARAM(n_estimators_ > 0, "n_estimators", "must be >= 1", model_type);
    ML_CHECK_PARAM(max_samples_ == 0 || max_samples_ >= 2, "max_samples",
                   "must be >= 2 or auto", model_type);
    ML_CHECK_PARAM(n_jobs_ == -1 || n_jobs_ >= 1, "n_jobs",
                   "must be -1 or >= 1", model_type);
}

void IsolationForest::fit(const Eigen::MatrixXd& X) {
    ML_CHECK_NOT_EMPTY(X, "X", model_type);
    ML_CHECK_PARAM(X.rows() >= 2, "X", "requires at least two rows", model_type);
    ML_CHECK_PARAM(X.allFinite(), "X", "must contain only finite values", model_type);
    const std::size_t population = static_cast<std::size_t>(X.rows());
    const std::size_t sample_count = std::min(
        population, max_samples_ == 0 ? std::size_t{256} : max_samples_);
    const std::size_t max_depth = depth_limit(sample_count);
    const double fitted_normalization = correction(sample_count);
    std::vector<Tree> fitted_trees(n_estimators_);

    detail::random_forest_parallel_for(n_estimators_, n_jobs_, [&](std::size_t tree_index) {
        std::mt19937_64 rng(detail::random_forest_tree_seed(random_state_, tree_index));
        std::vector<Eigen::Index> indices(population);
        std::iota(indices.begin(), indices.end(), Eigen::Index{0});
        std::shuffle(indices.begin(), indices.end(), rng);
        indices.resize(sample_count);
        Tree& tree = fitted_trees[tree_index];

        std::function<std::size_t(std::size_t, std::size_t, std::size_t)> build =
            [&](std::size_t begin, std::size_t end, std::size_t depth) -> std::size_t {
            const std::size_t node_index = tree.size();
            tree.emplace_back();
            tree[node_index].count = end - begin;
            tree[node_index].correction = correction(end - begin);
            if (end - begin <= 1 || depth >= max_depth) {
                return node_index;
            }
            std::vector<Eigen::Index> features(static_cast<std::size_t>(X.cols()));
            std::iota(features.begin(), features.end(), Eigen::Index{0});
            std::shuffle(features.begin(), features.end(), rng);
            for (const Eigen::Index feature : features) {
                double minimum = X(indices[begin], feature);
                double maximum = minimum;
                for (std::size_t i = begin + 1; i < end; ++i) {
                    minimum = std::min(minimum, X(indices[i], feature));
                    maximum = std::max(maximum, X(indices[i], feature));
                }
                if (minimum == maximum) {
                    continue;
                }
                const long double u = std::generate_canonical<double, 53>(rng);
                double threshold = static_cast<double>(
                    (1.0L - u) * static_cast<long double>(minimum) +
                    u * static_cast<long double>(maximum));
                if (threshold >= maximum) {
                    threshold = std::nextafter(maximum, minimum);
                }
                auto middle = std::partition(indices.begin() + begin, indices.begin() + end,
                    [&](Eigen::Index row) { return X(row, feature) <= threshold; });
                const std::size_t split = static_cast<std::size_t>(middle - indices.begin());
                const std::size_t left = build(begin, split, depth + 1);
                const std::size_t right = build(split, end, depth + 1);
                tree[node_index].feature = feature;
                tree[node_index].threshold = threshold;
                tree[node_index].left = left;
                tree[node_index].right = right;
                return node_index;
            }
            return node_index;
        };
        build(0, sample_count, 0);
    });

    n_features_ = X.cols();
    sample_count_ = sample_count;
    normalization_ = fitted_normalization;
    trees_ = std::move(fitted_trees);
    fitted_ = true;
}

Eigen::VectorXd IsolationForest::anomaly_score(const Eigen::MatrixXd& X) const {
    ML_CHECK_FITTED(fitted_, model_type);
    ML_CHECK_NOT_EMPTY(X, "X", model_type);
    ML_CHECK_FEATURES(X.cols(), n_features_, model_type);
    ML_CHECK_PARAM(X.allFinite(), "X", "must contain only finite values", model_type);
    Eigen::VectorXd scores(X.rows());
    for (Eigen::Index row = 0; row < X.rows(); ++row) {
        double total = 0.0;
        for (const auto& tree : trees_) {
            std::size_t index = 0;
            std::size_t depth = 0;
            while (tree[index].feature >= 0) {
                const Node& node = tree[index];
                index = X(row, node.feature) <= node.threshold ? node.left : node.right;
                ++depth;
            }
            total += static_cast<double>(depth) + tree[index].correction;
        }
        scores(row) = std::exp2(-total / static_cast<double>(trees_.size()) /
                                normalization_);
    }
    return scores;
}

std::string IsolationForest::to_string() const {
    std::ostringstream out;
    out << "IsolationForest(n_estimators=" << n_estimators_
        << ", max_samples=" << (max_samples_ ? std::to_string(max_samples_) : "auto")
        << ", random_state=" << random_state_ << ", n_jobs=" << n_jobs_ << ")";
    return out.str();
}

void IsolationForest::serialize_binary(std::ostream& out) const {
    ML_CHECK_FITTED(fitted_, model_type);
    utils::write_scalar(out, marker);
    utils::write_scalar(out, version);
    utils::write_scalar(out, static_cast<std::uint64_t>(n_estimators_));
    utils::write_scalar(out, static_cast<std::uint64_t>(max_samples_));
    utils::write_scalar(out, random_state_);
    utils::write_scalar(out, static_cast<std::int32_t>(n_jobs_));
    utils::write_scalar(out, static_cast<std::uint64_t>(n_features_));
    utils::write_scalar(out, static_cast<std::uint64_t>(sample_count_));
    for (const auto& tree : trees_) {
        utils::write_scalar(out, static_cast<std::uint64_t>(tree.size()));
        for (const Node& node : tree) {
            utils::write_scalar(out, node.feature);
            utils::write_scalar(out, node.threshold);
            utils::write_scalar(out, node.count);
            utils::write_scalar(out, node.left);
            utils::write_scalar(out, node.right);
        }
    }
}

void IsolationForest::deserialize_binary(std::istream& in) {
    std::uint32_t stored_marker = 0, stored_version = 0;
    std::uint64_t estimators = 0, samples = 0, seed = 0, features = 0, actual_samples = 0;
    std::int32_t jobs = 0;
    read_checked(in, stored_marker);
    read_checked(in, stored_version);
    read_checked(in, estimators);
    read_checked(in, samples);
    read_checked(in, seed);
    read_checked(in, jobs);
    read_checked(in, features);
    read_checked(in, actual_samples);
    auto require = [](bool condition) {
        if (!condition) {
            ML_THROW_DESERIALIZATION_ERROR("Invalid isolation forest payload", model_type);
        }
    };
    const auto max_index = static_cast<std::uint64_t>(std::numeric_limits<Eigen::Index>::max());
    require(stored_marker == marker && stored_version == version && estimators > 0 &&
            estimators <= std::numeric_limits<std::size_t>::max() &&
            samples <= max_index && (samples == 0 || samples >= 2) &&
            (jobs == -1 || jobs >= 1) && features > 0 && features <= max_index &&
            actual_samples >= 2 && actual_samples <= max_index &&
            (samples == 0 ? actual_samples <= 256 : actual_samples <= samples));

    std::vector<Tree> loaded_trees;
    for (std::uint64_t t = 0; t < estimators; ++t) {
        std::uint64_t node_count = 0;
        read_checked(in, node_count);
        require(node_count > 0 && node_count % 2 == 1 &&
                (node_count - 1) / 2 < actual_samples &&
                node_count <= std::numeric_limits<std::size_t>::max());
        Tree tree;
        for (std::uint64_t i = 0; i < node_count; ++i) {
            Node node;
            read_checked(in, node.feature);
            read_checked(in, node.threshold);
            read_checked(in, node.count);
            read_checked(in, node.left);
            read_checked(in, node.right);
            require(node.count > 0 && node.count <= actual_samples &&
                    std::isfinite(node.threshold) && node.feature >= -1 &&
                    (node.feature == -1
                         ? node.left == 0 && node.right == 0
                         : static_cast<std::uint64_t>(node.feature) < features &&
                               node.left > i && node.right > i &&
                               node.left < node_count && node.right < node_count &&
                               node.left != node.right));
            node.correction = correction(node.count);
            tree.push_back(node);
        }
        require(tree[0].count == actual_samples);
        std::vector<unsigned char> parents(tree.size(), 0);
        std::vector<std::size_t> depths(tree.size(), 0);
        for (std::size_t i = 0; i < tree.size(); ++i) {
            const Node& node = tree[i];
            require(i == 0 || parents[i] == 1);
            require(depths[i] <= depth_limit(static_cast<std::size_t>(actual_samples)));
            if (node.feature >= 0) {
                require(node.count > 1 && tree[node.left].count < node.count &&
                        tree[node.right].count == node.count - tree[node.left].count);
                require(++parents[node.left] == 1 && ++parents[node.right] == 1);
                depths[node.left] = depths[i] + 1;
                depths[node.right] = depths[i] + 1;
            }
        }
        loaded_trees.push_back(std::move(tree));
    }
    const double loaded_normalization = correction(actual_samples);
    n_estimators_ = static_cast<std::size_t>(estimators);
    max_samples_ = static_cast<std::size_t>(samples);
    random_state_ = seed;
    n_jobs_ = jobs;
    n_features_ = static_cast<Eigen::Index>(features);
    sample_count_ = static_cast<std::size_t>(actual_samples);
    trees_ = std::move(loaded_trees);
    normalization_ = loaded_normalization;
    fitted_ = true;
}

}  // namespace models
