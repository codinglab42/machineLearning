#include "models/decision_tree_regressor.h"

#include "decision_tree_utils.h"
#include "exceptions/exception_macros.h"
#include "utils/serializable.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <utility>

namespace models {
namespace {

struct Statistics {
    std::size_t size = 0;
    long double weight = 0.0L;
    long double mean = 0.0L;
    long double cost = 0.0L;

    void merge(const Statistics& other) {
        size += other.size;
        if (other.weight == 0.0L) return;
        if (weight == 0.0L) {
            weight = other.weight;
            mean = other.mean;
            cost = other.cost;
            return;
        }
        const long double total = weight + other.weight;
        const long double delta = other.mean - mean;
        cost += other.cost + delta * delta * (weight / total) * other.weight;
        mean += delta * (other.weight / total);
        weight = total;
    }

    void add(double value, double sample_weight) {
        merge({1, static_cast<long double>(sample_weight),
               static_cast<long double>(value), 0.0L});
    }
};

template <typename T>
void read_checked(std::istream& in, T& value) {
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!in) {
        ML_THROW_DESERIALIZATION_ERROR("Truncated decision-tree regressor payload",
                                       "DecisionTreeRegressor");
    }
}

}  // namespace

DecisionTreeRegressor::DecisionTreeRegressor(
    int max_depth, int min_samples_split, int min_samples_leaf,
    std::vector<Eigen::Index> categorical_features, double ccp_alpha,
    double min_impurity_decrease, std::size_t max_features,
    std::uint64_t random_state, std::size_t max_leaf_nodes, bool group_categories)
    : max_depth_(max_depth), min_samples_split_(min_samples_split),
      min_samples_leaf_(min_samples_leaf),
      categorical_features_(std::move(categorical_features)), ccp_alpha_(ccp_alpha),
      min_impurity_decrease_(min_impurity_decrease), max_features_(max_features),
      random_state_(random_state), max_leaf_nodes_(max_leaf_nodes),
      group_categories_(group_categories) {
    ML_CHECK_PARAM(max_depth_ >= -1, "max_depth", "must be >= -1", get_model_type());
    ML_CHECK_PARAM(min_samples_split_ >= 2, "min_samples_split", "must be >= 2",
                   get_model_type());
    ML_CHECK_PARAM(min_samples_leaf_ >= 1, "min_samples_leaf", "must be >= 1",
                   get_model_type());
    ML_CHECK_PARAM(std::isfinite(ccp_alpha_) && ccp_alpha_ >= 0.0, "ccp_alpha",
                   "must be finite and >= 0", get_model_type());
    ML_CHECK_PARAM(std::isfinite(min_impurity_decrease_) &&
                       min_impurity_decrease_ >= 0.0,
                   "min_impurity_decrease", "must be finite and >= 0", get_model_type());
    ML_CHECK_PARAM(max_leaf_nodes_ != 1, "max_leaf_nodes",
                   "must be 0 (unlimited) or >= 2", get_model_type());
    std::sort(categorical_features_.begin(), categorical_features_.end());
    ML_CHECK_PARAM(categorical_features_.empty() || categorical_features_.front() >= 0,
                   "categorical_features", "indices must be >= 0", get_model_type());
    ML_CHECK_PARAM(std::adjacent_find(categorical_features_.begin(),
                                     categorical_features_.end()) ==
                       categorical_features_.end(),
                   "categorical_features", "indices must be unique", get_model_type());
}

void DecisionTreeRegressor::fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y) {
    ML_CHECK_NOT_EMPTY(y, "y", get_model_type());
    fit(X, y, Eigen::VectorXd::Ones(y.size()));
}

void DecisionTreeRegressor::fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
                                const Eigen::VectorXd& sample_weight) {
    ML_CHECK_NOT_EMPTY(X, "X", get_model_type());
    ML_CHECK_NOT_EMPTY(y, "y", get_model_type());
    ML_CHECK_XY_SIZE(X.rows(), y.size(), get_model_type());
    ML_CHECK_PARAM(y.allFinite(), "y", "targets must be finite", get_model_type());
    ML_CHECK_PARAM(!X.array().isInf().any(), "X",
                   "must not contain infinite values (NaN is treated as missing)",
                   get_model_type());
    ML_CHECK_PARAM(sample_weight.size() == y.size(), "sample_weight",
                   "must contain one weight per sample", get_model_type());
    ML_CHECK_PARAM(sample_weight.allFinite() && (sample_weight.array() >= 0).all(),
                   "sample_weight", "must be finite and non-negative", get_model_type());
    for (Eigen::Index feature : categorical_features_) {
        ML_CHECK_PARAM(feature < X.cols(), "categorical_features",
                       "index exceeds the number of features", get_model_type());
        for (Eigen::Index row = 0; row < X.rows(); ++row) {
            const double value = X(row, feature);
            ML_CHECK_PARAM(std::isnan(value) || value == std::floor(value), "X",
                           "categorical features must hold integer codes", get_model_type());
        }
    }
    Statistics root;
    for (Eigen::Index row = 0; row < y.size(); ++row) {
        root.add(y(row), sample_weight(row));
    }
    ML_CHECK_PARAM(root.weight > 0.0L && std::isfinite(root.weight) &&
                       std::isfinite(root.cost),
                   "sample_weight", "total weight must be positive and statistics finite",
                   get_model_type());

    std::vector<std::size_t> samples(static_cast<std::size_t>(X.rows()));
    std::iota(samples.begin(), samples.end(), 0);
    std::vector<Node> nodes;
    std::vector<Candidate> candidates;
    std::mt19937_64 rng(random_state_);
    build_node(X, y, sample_weight, samples, 0, root.weight, rng, nodes,
               max_leaf_nodes_ == 0 ? nullptr : &candidates);
    std::size_t leaves = 1;
    while (leaves < max_leaf_nodes_ && !candidates.empty()) {
        std::pop_heap(candidates.begin(), candidates.end());
        Candidate split = std::move(candidates.back());
        candidates.pop_back();
        Node& node = nodes[static_cast<std::size_t>(split.node)];
        node.is_leaf = false;
        node.feature = split.feature;
        node.threshold = split.threshold;
        node.categorical = split.categorical;
        node.missing_go_left = split.missing_go_left;
        node.categories = std::move(split.categories);
        const auto left = build_node(X, y, sample_weight, split.left, split.depth + 1,
                                     root.weight, rng, nodes, &candidates);
        const auto right = build_node(X, y, sample_weight, split.right, split.depth + 1,
                                      root.weight, rng, nodes, &candidates);
        nodes[static_cast<std::size_t>(split.node)].left = left;
        nodes[static_cast<std::size_t>(split.node)].right = right;
        ++leaves;
    }
    if (ccp_alpha_ > 0.0) prune_nodes(nodes);

    std::vector<long double> gains(static_cast<std::size_t>(X.cols()), 0.0L);
    long double total_gain = 0.0L;
    for (const Node& node : nodes) {
        if (node.is_leaf) continue;
        const long double gain = std::max(
            0.0L, node.cost - nodes[static_cast<std::size_t>(node.left)].cost -
                      nodes[static_cast<std::size_t>(node.right)].cost);
        gains[static_cast<std::size_t>(node.feature)] += gain;
        total_gain += gain;
    }
    Eigen::VectorXd importances = Eigen::VectorXd::Zero(X.cols());
    if (total_gain > 0.0L) {
        for (Eigen::Index i = 0; i < X.cols(); ++i) {
            importances(i) = static_cast<double>(gains[static_cast<std::size_t>(i)] / total_gain);
        }
    }
    nodes_.swap(nodes);
    feature_importances_.swap(importances);
    n_features_ = X.cols();
    fitted_ = true;
}

std::uint64_t DecisionTreeRegressor::build_node(
    const Eigen::MatrixXd& X, const Eigen::VectorXd& y, const Eigen::VectorXd& weights,
    const std::vector<std::size_t>& samples, int depth, long double root_weight,
    std::mt19937_64& rng, std::vector<Node>& nodes,
    std::vector<Candidate>* candidates) const {
    Statistics parent;
    for (auto sample : samples) {
        parent.add(y(static_cast<Eigen::Index>(sample)),
                   weights(static_cast<Eigen::Index>(sample)));
    }
    const auto index = static_cast<std::uint64_t>(nodes.size());
    nodes.emplace_back();
    nodes.back().value = static_cast<double>(parent.mean);
    nodes.back().weight = parent.weight;
    nodes.back().cost = parent.cost;
    if (parent.cost <= 0.0L || (max_depth_ >= 0 && depth >= max_depth_) ||
        samples.size() < static_cast<std::size_t>(min_samples_split_) ||
        samples.size() / 2 < static_cast<std::size_t>(min_samples_leaf_)) {
        return index;
    }

    long double best_gain = parent.cost * 1e-12L;
    Eigen::Index best_feature = -1;
    double best_threshold = 0.0;
    bool best_missing_left = false;
    std::vector<double> best_categories;
    std::vector<Eigen::Index> features(static_cast<std::size_t>(X.cols()));
    std::iota(features.begin(), features.end(), Eigen::Index{0});
    if (max_features_ > 0 && max_features_ < features.size()) {
        std::shuffle(features.begin(), features.end(), rng);
        features.resize(max_features_);
        std::sort(features.begin(), features.end());
    }
    for (const Eigen::Index feature : features) {
        std::vector<std::size_t> ordered;
        Statistics missing;
        for (const auto sample : samples) {
            const auto row = static_cast<Eigen::Index>(sample);
            if (std::isnan(X(row, feature))) missing.add(y(row), weights(row));
            else ordered.push_back(sample);
        }
        if (ordered.size() < 2) continue;
        std::sort(ordered.begin(), ordered.end(), [&](std::size_t a, std::size_t b) {
            const double left = X(static_cast<Eigen::Index>(a), feature);
            const double right = X(static_cast<Eigen::Index>(b), feature);
            return left == right ? a < b : left < right;
        });
        std::vector<double> selected;
        const auto evaluate = [&](Statistics left, Statistics right, bool missing_left,
                                  double threshold) {
            if (missing_left) left.merge(missing);
            else right.merge(missing);
            if (left.size < static_cast<std::size_t>(min_samples_leaf_) ||
                right.size < static_cast<std::size_t>(min_samples_leaf_) ||
                left.weight <= 0.0L || right.weight <= 0.0L) return;
            const long double gain = parent.cost - left.cost - right.cost;
            if (gain > best_gain) {
                best_gain = gain;
                best_feature = feature;
                best_threshold = threshold;
                best_missing_left = missing_left;
                best_categories = selected;
            }
        };
        const auto evaluate_missing = [&](const Statistics& left, const Statistics& right,
                                          double threshold) {
            if (missing.size == 0) {
                evaluate(left, right, left.size >= right.size, threshold);
            } else {
                evaluate(left, right, true, threshold);
                evaluate(left, right, false, threshold);
            }
        };
        const bool categorical = std::binary_search(categorical_features_.begin(),
                                                    categorical_features_.end(), feature);
        if (categorical) {
            struct Category { double value; Statistics stats; };
            std::vector<Category> categories;
            for (std::size_t begin = 0; begin < ordered.size();) {
                const double value = X(static_cast<Eigen::Index>(ordered[begin]), feature);
                Category category{value, {}};
                std::size_t end = begin;
                while (end < ordered.size() &&
                       X(static_cast<Eigen::Index>(ordered[end]), feature) == value) {
                    const auto row = static_cast<Eigen::Index>(ordered[end++]);
                    category.stats.add(y(row), weights(row));
                }
                categories.push_back(std::move(category));
                ML_CHECK_PARAM(!group_categories_ || categories.size() <= MAX_GROUP_CATEGORIES,
                               "X", "grouped categorical splits allow at most 10 categories per node",
                               get_model_type());
                begin = end;
            }
            if (group_categories_) {
                const std::size_t all = (std::size_t{1} << categories.size()) - 1;
                for (std::size_t mask = 1; mask <= all; mask += 2) {
                    if (mask == all && missing.size == 0) continue;
                    Statistics left, right;
                    selected.clear();
                    for (std::size_t i = 0; i < categories.size(); ++i) {
                        if ((mask & (std::size_t{1} << i)) != 0) {
                            selected.push_back(categories[i].value);
                            left.merge(categories[i].stats);
                        } else {
                            right.merge(categories[i].stats);
                        }
                    }
                    evaluate_missing(left, right, selected.front());
                }
            } else {
                std::vector<Statistics> suffix(categories.size() + 1);
                for (std::size_t i = categories.size(); i > 0; --i) {
                    suffix[i - 1] = suffix[i];
                    suffix[i - 1].merge(categories[i - 1].stats);
                }
                Statistics prefix;
                for (std::size_t i = 0; i < categories.size(); ++i) {
                    Statistics right = prefix;
                    right.merge(suffix[i + 1]);
                    evaluate_missing(categories[i].stats, right, categories[i].value);
                    prefix.merge(categories[i].stats);
                }
            }
            continue;
        }
        std::vector<Statistics> suffix(ordered.size() + 1);
        for (std::size_t pos = ordered.size(); pos > 0; --pos) {
            suffix[pos - 1] = suffix[pos];
            const auto row = static_cast<Eigen::Index>(ordered[pos - 1]);
            suffix[pos - 1].add(y(row), weights(row));
        }
        Statistics left;
        for (std::size_t pos = 0; pos + 1 < ordered.size(); ++pos) {
            const auto row = static_cast<Eigen::Index>(ordered[pos]);
            left.add(y(row), weights(row));
            const double lower = X(row, feature);
            const double upper = X(static_cast<Eigen::Index>(ordered[pos + 1]), feature);
            if (lower < upper) {
                evaluate_missing(left, suffix[pos + 1], detail::split_midpoint(lower, upper));
            }
        }
    }
    if (best_feature < 0 ||
        best_gain < static_cast<long double>(min_impurity_decrease_) * root_weight) {
        return index;
    }
    const bool categorical = std::binary_search(categorical_features_.begin(),
                                                categorical_features_.end(), best_feature);
    std::vector<std::size_t> left, right;
    for (auto sample : samples) {
        const double value = X(static_cast<Eigen::Index>(sample), best_feature);
        const bool goes_left = std::isnan(value) ? best_missing_left :
            (categorical ? (best_categories.empty() ? value == best_threshold :
                std::binary_search(best_categories.begin(), best_categories.end(), value)) :
                value <= best_threshold);
        (goes_left ? left : right).push_back(sample);
    }
    if (candidates != nullptr) {
        candidates->push_back({index, best_gain, best_feature, best_threshold,
                               best_missing_left, categorical, std::move(best_categories),
                               depth, std::move(left), std::move(right)});
        std::push_heap(candidates->begin(), candidates->end());
        return index;
    }
    Node& node = nodes[static_cast<std::size_t>(index)];
    node.is_leaf = false;
    node.feature = best_feature;
    node.threshold = best_threshold;
    node.missing_go_left = best_missing_left;
    node.categorical = categorical;
    node.categories = std::move(best_categories);
    const auto left_index = build_node(X, y, weights, left, depth + 1, root_weight,
                                       rng, nodes, nullptr);
    const auto right_index = build_node(X, y, weights, right, depth + 1, root_weight,
                                        rng, nodes, nullptr);
    nodes[static_cast<std::size_t>(index)].left = left_index;
    nodes[static_cast<std::size_t>(index)].right = right_index;
    return index;
}

void DecisionTreeRegressor::prune_nodes(std::vector<Node>& nodes) const {
    struct Subtree { long double cost; std::size_t leaves; };
    const long double root_weight = nodes.front().weight;
    const auto visit = [&](const auto& self, std::uint64_t index) -> Subtree {
        Node& node = nodes[static_cast<std::size_t>(index)];
        if (node.is_leaf) return {node.cost, 1};
        const auto left = self(self, node.left);
        const auto right = self(self, node.right);
        const Subtree subtree{left.cost + right.cost, left.leaves + right.leaves};
        const auto alpha = static_cast<double>(detail::effective_alpha(
            node.cost, subtree.cost, root_weight, subtree.leaves));
        if (alpha <= ccp_alpha_) {
            node.is_leaf = true;
            node.feature = -1;
            node.left = node.right = NO_CHILD;
            node.categories.clear();
            return {node.cost, 1};
        }
        return subtree;
    };
    visit(visit, 0);
    std::vector<Node> compacted;
    compacted.reserve(nodes.size());
    const auto copy = [&](const auto& self, std::uint64_t index) -> std::uint64_t {
        const auto next = static_cast<std::uint64_t>(compacted.size());
        compacted.push_back(nodes[static_cast<std::size_t>(index)]);
        if (!compacted.back().is_leaf) {
            const auto left = self(self, nodes[static_cast<std::size_t>(index)].left);
            const auto right = self(self, nodes[static_cast<std::size_t>(index)].right);
            compacted[static_cast<std::size_t>(next)].left = left;
            compacted[static_cast<std::size_t>(next)].right = right;
        }
        return next;
    };
    copy(copy, 0);
    nodes.swap(compacted);
}

void DecisionTreeRegressor::validate_prediction_input(const Eigen::MatrixXd& X) const {
    ML_CHECK_FITTED(fitted_, get_model_type());
    ML_CHECK_NOT_EMPTY(X, "X", get_model_type());
    ML_CHECK_FEATURE_DIMENSIONS(X.cols(), n_features_, get_model_type());
    ML_CHECK_PARAM(!X.array().isInf().any(), "X", "must not contain infinite values",
                   get_model_type());
}

std::uint64_t DecisionTreeRegressor::next_node(const Node& node, double value) const {
    const bool left = std::isnan(value) ? node.missing_go_left :
        (node.categorical ? (node.categories.empty() ? value == node.threshold :
            std::binary_search(node.categories.begin(), node.categories.end(), value)) :
            value <= node.threshold);
    return left ? node.left : node.right;
}

Eigen::VectorXd DecisionTreeRegressor::predict(const Eigen::MatrixXd& X) const {
    validate_prediction_input(X);
    Eigen::VectorXd result(X.rows());
    for (Eigen::Index row = 0; row < X.rows(); ++row) {
        std::uint64_t index = 0;
        while (!nodes_[static_cast<std::size_t>(index)].is_leaf) {
            const Node& node = nodes_[static_cast<std::size_t>(index)];
            index = next_node(node, X(row, node.feature));
        }
        result(row) = nodes_[static_cast<std::size_t>(index)].value;
    }
    return result;
}

double DecisionTreeRegressor::score(const Eigen::MatrixXd& X, const Eigen::VectorXd& y) const {
    ML_CHECK_NOT_EMPTY(y, "y", get_model_type());
    ML_CHECK_XY_SIZE(X.rows(), y.size(), get_model_type());
    ML_CHECK_PARAM(y.allFinite(), "y", "targets must be finite", get_model_type());
    const Eigen::VectorXd predictions = predict(X);
    if (y.size() < 2) return std::numeric_limits<double>::quiet_NaN();
    Statistics total;
    long double residual = 0.0L;
    for (Eigen::Index i = 0; i < y.size(); ++i) {
        total.add(y(i), 1.0);
        const long double difference = static_cast<long double>(y(i)) - predictions(i);
        residual += difference * difference;
    }
    if (total.cost == 0.0L) return residual == 0.0L ? 1.0 : 0.0;
    const double result = static_cast<double>(1.0L - residual / total.cost);
    ML_CHECK_PARAM(std::isfinite(result), "y", "R2 score exceeds representable range",
                   get_model_type());
    return result;
}

Eigen::MatrixXi DecisionTreeRegressor::decision_path(const Eigen::MatrixXd& X) const {
    validate_prediction_input(X);
    Eigen::MatrixXi path = Eigen::MatrixXi::Zero(
        X.rows(), static_cast<Eigen::Index>(nodes_.size()));
    for (Eigen::Index row = 0; row < X.rows(); ++row) {
        std::uint64_t index = 0;
        while (true) {
            path(row, static_cast<Eigen::Index>(index)) = 1;
            const Node& node = nodes_[static_cast<std::size_t>(index)];
            if (node.is_leaf) break;
            index = next_node(node, X(row, node.feature));
        }
    }
    return path;
}

Eigen::VectorXd DecisionTreeRegressor::feature_importances() const {
    ML_CHECK_FITTED(fitted_, get_model_type());
    return feature_importances_;
}

CostComplexityPruningPath DecisionTreeRegressor::cost_complexity_pruning_path(
    const Eigen::MatrixXd& X, const Eigen::VectorXd& y) const {
    ML_CHECK_NOT_EMPTY(y, "y", get_model_type());
    return cost_complexity_pruning_path(X, y, Eigen::VectorXd::Ones(y.size()));
}

CostComplexityPruningPath DecisionTreeRegressor::cost_complexity_pruning_path(
    const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
    const Eigen::VectorXd& sample_weight) const {
    DecisionTreeRegressor tree(max_depth_, min_samples_split_, min_samples_leaf_,
                               categorical_features_, 0.0, min_impurity_decrease_,
                               max_features_, random_state_, max_leaf_nodes_,
                               group_categories_);
    tree.fit(X, y, sample_weight);
    auto path = detail::pruning_path(tree.nodes_,
                                     [](const Node& node) { return node.left; },
                                     [](const Node& node) { return node.right; });
    ML_CHECK_PARAM(path.ccp_alphas.allFinite() && path.impurities.allFinite(), "y",
                   "pruning path exceeds representable range", get_model_type());
    return path;
}

std::string DecisionTreeRegressor::export_text() const {
    ML_CHECK_FITTED(fitted_, get_model_type());
    std::ostringstream stream;
    stream << std::setprecision(std::numeric_limits<double>::max_digits10);
    std::vector<std::pair<std::uint64_t, std::size_t>> pending{{0, 0}};
    while (!pending.empty()) {
        const auto [index, depth] = pending.back();
        pending.pop_back();
        const Node& node = nodes_[static_cast<std::size_t>(index)];
        stream << std::string(depth * 2, ' ') << "node " << index << ": ";
        if (node.is_leaf) {
            stream << "value=" << node.value << '\n';
        } else {
            stream << "feature[" << node.feature << "] ";
            if (!node.categories.empty()) {
                stream << "in {";
                for (std::size_t i = 0; i < node.categories.size(); ++i) {
                    if (i != 0) stream << ", ";
                    stream << node.categories[i];
                }
                stream << '}';
            } else {
                stream << (node.categorical ? "== " : "<= ") << node.threshold;
            }
            stream << " -> left=" << node.left << ", right=" << node.right
                   << ", NaN=" << (node.missing_go_left ? "left" : "right") << '\n';
            pending.emplace_back(node.right, depth + 1);
            pending.emplace_back(node.left, depth + 1);
        }
    }
    return stream.str();
}

std::string DecisionTreeRegressor::to_string() const {
    std::ostringstream stream;
    stream << "DecisionTreeRegressor [Fitted: " << (fitted_ ? "true" : "false")
           << ", Features: " << n_features_ << ", Nodes: " << nodes_.size()
           << ", Max depth: " << max_depth_ << ", Min samples split: "
           << min_samples_split_ << ", Min samples leaf: " << min_samples_leaf_
           << ", CCP alpha: " << ccp_alpha_ << ", Min impurity decrease: "
           << min_impurity_decrease_ << ", Max features: " << max_features_
           << ", Random state: " << random_state_ << ", Max leaf nodes: "
           << max_leaf_nodes_ << ", Group categories: "
           << (group_categories_ ? "true" : "false") << ']';
    return stream.str();
}

void DecisionTreeRegressor::serialize_binary(std::ostream& out) const {
    utils::write_scalar(out, std::uint32_t{0x31525444});
    utils::write_scalar(out, std::uint32_t{1});
    utils::write_scalar(out, static_cast<std::int32_t>(max_depth_));
    utils::write_scalar(out, static_cast<std::int32_t>(min_samples_split_));
    utils::write_scalar(out, static_cast<std::int32_t>(min_samples_leaf_));
    utils::write_scalar(out, ccp_alpha_);
    utils::write_scalar(out, min_impurity_decrease_);
    utils::write_scalar(out, static_cast<std::uint64_t>(max_features_));
    utils::write_scalar(out, random_state_);
    utils::write_scalar(out, static_cast<std::uint64_t>(max_leaf_nodes_));
    utils::write_scalar(out, static_cast<std::uint8_t>(group_categories_));
    utils::write_scalar(out, static_cast<std::uint8_t>(fitted_));
    utils::write_scalar(out, static_cast<std::uint64_t>(categorical_features_.size()));
    for (const auto feature : categorical_features_) {
        utils::write_scalar(out, static_cast<std::int64_t>(feature));
    }
    if (fitted_) {
        utils::write_scalar(out, static_cast<std::uint64_t>(n_features_));
        utils::write_scalar(out, static_cast<std::uint64_t>(nodes_.size()));
        for (const Node& node : nodes_) {
            utils::write_scalar(out, static_cast<std::uint8_t>(node.is_leaf));
            utils::write_scalar(out, static_cast<std::uint8_t>(node.missing_go_left));
            utils::write_scalar(out, static_cast<std::int64_t>(node.feature));
            utils::write_scalar(out, node.threshold);
            utils::write_scalar(out, node.value);
            utils::write_scalar(out, node.left);
            utils::write_scalar(out, node.right);
            const auto count = node.is_leaf ? 0 : node.categories.size();
            utils::write_scalar(out, static_cast<std::uint64_t>(count));
            if (!node.is_leaf) {
                for (double category : node.categories) utils::write_scalar(out, category);
            }
        }
        for (Eigen::Index i = 0; i < feature_importances_.size(); ++i) {
            utils::write_scalar(out, feature_importances_(i));
        }
    }
    if (!out) {
        ML_THROW_SERIALIZATION_ERROR("Failed to write decision-tree regressor payload",
                                     get_model_type());
    }
}

void DecisionTreeRegressor::deserialize_binary(std::istream& in) {
    std::uint32_t marker = 0, version = 0;
    std::int32_t max_depth = 0, min_split = 0, min_leaf = 0;
    double ccp_alpha = 0, min_decrease = 0;
    std::uint64_t max_features = 0, random_state = 0, max_leaves = 0;
    std::uint8_t grouped = 0, fitted = 0;
    read_checked(in, marker);
    read_checked(in, version);
    read_checked(in, max_depth);
    read_checked(in, min_split);
    read_checked(in, min_leaf);
    read_checked(in, ccp_alpha);
    read_checked(in, min_decrease);
    read_checked(in, max_features);
    read_checked(in, random_state);
    read_checked(in, max_leaves);
    read_checked(in, grouped);
    read_checked(in, fitted);
    if (marker != 0x31525444 || version != 1 || max_depth < -1 ||
        min_split < 2 || min_leaf < 1 || !std::isfinite(ccp_alpha) ||
        ccp_alpha < 0 || !std::isfinite(min_decrease) || min_decrease < 0 ||
        max_features > std::numeric_limits<std::size_t>::max() ||
        max_leaves > std::numeric_limits<std::size_t>::max() || max_leaves == 1 ||
        grouped > 1 || fitted > 1) {
        ML_THROW_DESERIALIZATION_ERROR("Invalid decision-tree regressor metadata",
                                       get_model_type());
    }
    std::uint64_t category_count = 0;
    read_checked(in, category_count);
    std::vector<Eigen::Index> categories;
    for (std::uint64_t i = 0; i < category_count; ++i) {
        std::int64_t feature = 0;
        read_checked(in, feature);
        if (feature < 0 ||
            static_cast<std::uint64_t>(feature) >
                static_cast<std::uint64_t>(std::numeric_limits<Eigen::Index>::max()) ||
            (!categories.empty() && feature <= categories.back())) {
            ML_THROW_DESERIALIZATION_ERROR("Invalid categorical features", get_model_type());
        }
        categories.push_back(static_cast<Eigen::Index>(feature));
    }

    Eigen::Index n_features = 0;
    std::vector<Node> nodes;
    Eigen::VectorXd importances;
    if (fitted) {
        std::uint64_t feature_count = 0, node_count = 0;
        read_checked(in, feature_count);
        read_checked(in, node_count);
        if (feature_count == 0 || node_count == 0 ||
            feature_count > static_cast<std::uint64_t>(std::numeric_limits<Eigen::Index>::max()) ||
            node_count > static_cast<std::uint64_t>(std::numeric_limits<Eigen::Index>::max()) ||
            node_count > nodes.max_size() ||
            (!categories.empty() &&
             static_cast<std::uint64_t>(categories.back()) >= feature_count)) {
            ML_THROW_DESERIALIZATION_ERROR("Invalid decision-tree regressor dimensions",
                                           get_model_type());
        }
        n_features = static_cast<Eigen::Index>(feature_count);
        for (std::uint64_t i = 0; i < node_count; ++i) {
            Node node;
            std::uint8_t leaf = 0, missing_left = 0;
            std::int64_t feature = 0;
            std::uint64_t count = 0;
            read_checked(in, leaf);
            read_checked(in, missing_left);
            read_checked(in, feature);
            read_checked(in, node.threshold);
            read_checked(in, node.value);
            read_checked(in, node.left);
            read_checked(in, node.right);
            read_checked(in, count);
            if (leaf > 1 || missing_left > 1 || !std::isfinite(node.value) ||
                !std::isfinite(node.threshold) || count > MAX_GROUP_CATEGORIES) {
                ML_THROW_DESERIALIZATION_ERROR("Invalid decision-tree regressor node",
                                               get_model_type());
            }
            node.is_leaf = leaf == 1;
            node.missing_go_left = missing_left == 1;
            if (node.is_leaf) {
                if (feature != -1 || node.left != NO_CHILD || node.right != NO_CHILD ||
                    count != 0) {
                    ML_THROW_DESERIALIZATION_ERROR("Invalid decision-tree regressor leaf",
                                                   get_model_type());
                }
            } else {
                if (feature < 0 || static_cast<std::uint64_t>(feature) >= feature_count ||
                    node.left >= node_count || node.right >= node_count ||
                    node.left == node.right || node.left == i || node.right == i) {
                    ML_THROW_DESERIALIZATION_ERROR("Invalid decision-tree regressor split",
                                                   get_model_type());
                }
                node.feature = static_cast<Eigen::Index>(feature);
                node.categorical = std::binary_search(categories.begin(), categories.end(),
                                                      node.feature);
                if ((!node.categorical && count != 0) ||
                    (node.categorical && ((grouped == 1) != (count != 0))) ||
                    (node.categorical && node.threshold != std::floor(node.threshold))) {
                    ML_THROW_DESERIALIZATION_ERROR("Invalid decision-tree categorical split",
                                                   get_model_type());
                }
            }
            for (std::uint64_t j = 0; j < count; ++j) {
                double value = 0;
                read_checked(in, value);
                if (!std::isfinite(value) || value != std::floor(value) ||
                    (!node.categories.empty() && !(node.categories.back() < value))) {
                    ML_THROW_DESERIALIZATION_ERROR("Invalid decision-tree category group",
                                                   get_model_type());
                }
                node.categories.push_back(value);
            }
            if (!node.categories.empty() && node.categories.front() != node.threshold) {
                ML_THROW_DESERIALIZATION_ERROR("Invalid decision-tree category group",
                                               get_model_type());
            }
            nodes.push_back(std::move(node));
        }
        std::vector<std::uint8_t> visited(nodes.size(), 0);
        std::vector<std::uint64_t> pending{0};
        while (!pending.empty()) {
            const auto index = pending.back();
            pending.pop_back();
            if (visited[static_cast<std::size_t>(index)] != 0) {
                ML_THROW_DESERIALIZATION_ERROR("Cycle or shared child in decision tree",
                                               get_model_type());
            }
            visited[static_cast<std::size_t>(index)] = 1;
            const Node& node = nodes[static_cast<std::size_t>(index)];
            if (!node.is_leaf) {
                pending.push_back(node.left);
                pending.push_back(node.right);
            }
        }
        if (std::find(visited.begin(), visited.end(), 0) != visited.end()) {
            ML_THROW_DESERIALIZATION_ERROR("Unreachable decision-tree nodes",
                                           get_model_type());
        }
        std::vector<double> values;
        long double total = 0.0L;
        for (Eigen::Index i = 0; i < n_features; ++i) {
            double value = 0.0;
            read_checked(in, value);
            if (!std::isfinite(value) || value < 0.0) {
                ML_THROW_DESERIALIZATION_ERROR("Invalid feature importances", get_model_type());
            }
            values.push_back(value);
            total += value;
        }
        if (total != 0.0L && std::abs(total - 1.0L) > 1e-9L) {
            ML_THROW_DESERIALIZATION_ERROR("Invalid feature importance sum", get_model_type());
        }
        importances = Eigen::Map<const Eigen::VectorXd>(values.data(), n_features);
    }
    max_depth_ = max_depth;
    min_samples_split_ = min_split;
    min_samples_leaf_ = min_leaf;
    categorical_features_.swap(categories);
    ccp_alpha_ = ccp_alpha;
    min_impurity_decrease_ = min_decrease;
    max_features_ = static_cast<std::size_t>(max_features);
    random_state_ = random_state;
    max_leaf_nodes_ = static_cast<std::size_t>(max_leaves);
    group_categories_ = grouped == 1;
    fitted_ = fitted == 1;
    n_features_ = n_features;
    nodes_.swap(nodes);
    feature_importances_.swap(importances);
}

}  // namespace models
