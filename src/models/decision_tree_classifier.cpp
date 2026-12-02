#include "models/decision_tree_classifier.h"

#include "exceptions/exception_macros.h"
#include "utils/serializable.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <sstream>
#include <utility>

namespace models {
namespace {

template <typename T>
void read_checked(std::istream& in, T& value) {
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!in) {
        ML_THROW_DESERIALIZATION_ERROR("Truncated decision-tree payload",
                                       "DecisionTreeClassifier");
    }
}

double split_midpoint(double lower, double upper) {
    double midpoint;
    if (std::signbit(lower) != std::signbit(upper)) {
        midpoint = lower / 2.0 + upper / 2.0;
    } else {
        midpoint = lower + (upper - lower) / 2.0;
    }

    if (!std::isfinite(midpoint) || midpoint < lower || midpoint >= upper) {
        return lower;
    }
    return midpoint;
}

long double gini_from_counts(const std::vector<std::size_t>& counts,
                             std::size_t sample_count) {
    if (sample_count == 0) {
        return 0.0L;
    }
    long double sum_squared = 0.0L;
    for (const std::size_t count : counts) {
        const long double probability =
            static_cast<long double>(count) / static_cast<long double>(sample_count);
        sum_squared += probability * probability;
    }
    return 1.0L - sum_squared;
}

Eigen::VectorXd probabilities_from_counts(const std::vector<std::size_t>& counts,
                                          std::size_t sample_count) {
    Eigen::VectorXd probabilities(static_cast<Eigen::Index>(counts.size()));
    for (std::size_t index = 0; index < counts.size(); ++index) {
        probabilities(static_cast<Eigen::Index>(index)) =
            static_cast<double>(counts[index]) / static_cast<double>(sample_count);
    }
    return probabilities;
}

}  // namespace

DecisionTreeClassifier::DecisionTreeClassifier()
    : DecisionTreeClassifier(-1, 2, 1) {}

DecisionTreeClassifier::DecisionTreeClassifier(int max_depth,
                                               int min_samples_split,
                                               int min_samples_leaf)
    : max_depth_(max_depth),
      min_samples_split_(min_samples_split),
      min_samples_leaf_(min_samples_leaf),
      n_features_(0),
      fitted_(false) {
    ML_CHECK_PARAM(max_depth_ >= -1, "max_depth", "must be >= -1",
                   get_model_type());
    ML_CHECK_PARAM(min_samples_split_ >= 2, "min_samples_split",
                   "must be >= 2", get_model_type());
    ML_CHECK_PARAM(min_samples_leaf_ >= 1, "min_samples_leaf",
                   "must be >= 1", get_model_type());
}

void DecisionTreeClassifier::fit(const Eigen::MatrixXd& X,
                                 const Eigen::VectorXd& y) {
    ML_CHECK_NOT_EMPTY(X, "X", get_model_type());
    ML_CHECK_NOT_EMPTY(y, "y", get_model_type());
    ML_CHECK_XY_SIZE(X.rows(), y.size(), get_model_type());
    ML_CHECK_PARAM(X.allFinite(), "X", "must contain only finite values",
                   get_model_type());
    ML_CHECK_PARAM(y.allFinite(), "y", "class labels must be finite",
                   get_model_type());

    std::vector<double> sorted_classes(y.data(), y.data() + y.size());
    std::sort(sorted_classes.begin(), sorted_classes.end());
    sorted_classes.erase(std::unique(sorted_classes.begin(), sorted_classes.end()),
                         sorted_classes.end());

    Eigen::VectorXd fitted_classes(
        static_cast<Eigen::Index>(sorted_classes.size()));
    for (std::size_t index = 0; index < sorted_classes.size(); ++index) {
        fitted_classes(static_cast<Eigen::Index>(index)) = sorted_classes[index];
    }

    std::vector<std::size_t> encoded_labels(static_cast<std::size_t>(y.size()));
    for (Eigen::Index row = 0; row < y.size(); ++row) {
        const auto found = std::lower_bound(sorted_classes.begin(),
                                            sorted_classes.end(), y(row));
        encoded_labels[static_cast<std::size_t>(row)] =
            static_cast<std::size_t>(found - sorted_classes.begin());
    }

    std::vector<std::size_t> samples(static_cast<std::size_t>(X.rows()));
    std::iota(samples.begin(), samples.end(), 0);
    std::vector<Node> fitted_nodes;
    build_node(X, samples, encoded_labels, sorted_classes.size(), 0, fitted_nodes);

    classes_.swap(fitted_classes);
    nodes_.swap(fitted_nodes);
    n_features_ = X.cols();
    fitted_ = true;
}

std::uint64_t DecisionTreeClassifier::build_node(
    const Eigen::MatrixXd& X,
    const std::vector<std::size_t>& samples,
    const std::vector<std::size_t>& encoded_labels,
    std::size_t n_classes,
    int depth,
    std::vector<Node>& nodes) const {
    std::vector<std::size_t> total_counts(n_classes, 0);
    for (const std::size_t sample : samples) {
        ++total_counts[encoded_labels[sample]];
    }

    const std::uint64_t node_index = static_cast<std::uint64_t>(nodes.size());
    nodes.emplace_back();
    const auto make_leaf = [&]() {
        nodes[static_cast<std::size_t>(node_index)].probabilities =
            probabilities_from_counts(total_counts, samples.size());
        return node_index;
    };

    const bool pure = std::any_of(total_counts.begin(), total_counts.end(),
                                  [sample_count = samples.size()](std::size_t count) {
                                      return count == sample_count;
                                  });
    if (pure || (max_depth_ >= 0 && depth >= max_depth_) ||
        samples.size() < static_cast<std::size_t>(min_samples_split_) ||
        samples.size() / 2 < static_cast<std::size_t>(min_samples_leaf_)) {
        return make_leaf();
    }

    const long double parent_gini = gini_from_counts(total_counts, samples.size());
    long double best_gain = 0.0L;
    Eigen::Index best_feature = -1;
    double best_threshold = 0.0;

    for (Eigen::Index feature = 0; feature < X.cols(); ++feature) {
        std::vector<std::size_t> ordered_samples = samples;
        std::sort(ordered_samples.begin(), ordered_samples.end(),
                  [&X, feature](std::size_t lhs, std::size_t rhs) {
                      const double left_value =
                          X(static_cast<Eigen::Index>(lhs), feature);
                      const double right_value =
                          X(static_cast<Eigen::Index>(rhs), feature);
                      if (left_value != right_value) {
                          return left_value < right_value;
                      }
                      return lhs < rhs;
                  });

        std::vector<std::size_t> left_counts(n_classes, 0);
        std::vector<std::size_t> right_counts = total_counts;
        long double left_squares = 0.0L;
        long double right_squares = 0.0L;
        for (const std::size_t count : total_counts) {
            const long double value = static_cast<long double>(count);
            right_squares += value * value;
        }

        for (std::size_t position = 0; position + 1 < ordered_samples.size();
             ++position) {
            const std::size_t moved_sample = ordered_samples[position];
            const std::size_t class_index = encoded_labels[moved_sample];
            const std::size_t old_left = left_counts[class_index];
            const std::size_t old_right = right_counts[class_index];
            left_squares += 2.0L * static_cast<long double>(old_left) + 1.0L;
            right_squares -= 2.0L * static_cast<long double>(old_right) - 1.0L;
            ++left_counts[class_index];
            --right_counts[class_index];

            const std::size_t left_size = position + 1;
            const std::size_t right_size = ordered_samples.size() - left_size;
            if (left_size < static_cast<std::size_t>(min_samples_leaf_) ||
                right_size < static_cast<std::size_t>(min_samples_leaf_)) {
                continue;
            }

            const double lower =
                X(static_cast<Eigen::Index>(moved_sample), feature);
            const double upper =
                X(static_cast<Eigen::Index>(ordered_samples[position + 1]), feature);
            if (!(lower < upper)) {
                continue;
            }

            const long double weighted_children_gini =
                1.0L -
                (left_squares / static_cast<long double>(left_size) +
                 right_squares / static_cast<long double>(right_size)) /
                    static_cast<long double>(samples.size());
            const long double gain = parent_gini - weighted_children_gini;
            if (gain > best_gain) {
                best_gain = gain;
                best_feature = feature;
                best_threshold = split_midpoint(lower, upper);
            }
        }
    }

    if (best_feature < 0) {
        return make_leaf();
    }

    std::vector<std::size_t> left_samples;
    std::vector<std::size_t> right_samples;
    left_samples.reserve(samples.size());
    right_samples.reserve(samples.size());
    for (const std::size_t sample : samples) {
        if (X(static_cast<Eigen::Index>(sample), best_feature) <= best_threshold) {
            left_samples.push_back(sample);
        } else {
            right_samples.push_back(sample);
        }
    }
    if (left_samples.empty() || right_samples.empty()) {
        return make_leaf();
    }

    Node& node = nodes[static_cast<std::size_t>(node_index)];
    node.is_leaf = false;
    node.feature_index = best_feature;
    node.threshold = best_threshold;

    const std::uint64_t left_child =
        build_node(X, left_samples, encoded_labels, n_classes, depth + 1, nodes);
    const std::uint64_t right_child =
        build_node(X, right_samples, encoded_labels, n_classes, depth + 1, nodes);
    nodes[static_cast<std::size_t>(node_index)].left_child = left_child;
    nodes[static_cast<std::size_t>(node_index)].right_child = right_child;
    return node_index;
}

void DecisionTreeClassifier::validate_prediction_input(
    const Eigen::MatrixXd& X) const {
    ML_CHECK_FITTED(fitted_, get_model_type());
    ML_CHECK_NOT_EMPTY(X, "X", get_model_type());
    ML_CHECK_FEATURE_DIMENSIONS(X.cols(), n_features_, get_model_type());
    ML_CHECK_PARAM(X.allFinite(), "X", "must contain only finite values",
                   get_model_type());
}

Eigen::VectorXd DecisionTreeClassifier::predict(const Eigen::MatrixXd& X) const {
    validate_prediction_input(X);
    Eigen::VectorXd predictions(X.rows());

    for (Eigen::Index row = 0; row < X.rows(); ++row) {
        std::uint64_t node_index = 0;
        while (!nodes_[static_cast<std::size_t>(node_index)].is_leaf) {
            const Node& node = nodes_[static_cast<std::size_t>(node_index)];
            node_index =
                X(row, node.feature_index) <= node.threshold ? node.left_child
                                                             : node.right_child;
        }

        const Eigen::VectorXd& probabilities =
            nodes_[static_cast<std::size_t>(node_index)].probabilities;
        Eigen::Index best_class = 0;
        for (Eigen::Index class_index = 1;
             class_index < probabilities.size(); ++class_index) {
            if (probabilities(class_index) > probabilities(best_class)) {
                best_class = class_index;
            }
        }
        predictions(row) = classes_(best_class);
    }
    return predictions;
}

Eigen::MatrixXd DecisionTreeClassifier::predict_proba(
    const Eigen::MatrixXd& X) const {
    validate_prediction_input(X);
    Eigen::MatrixXd probabilities(X.rows(), classes_.size());

    for (Eigen::Index row = 0; row < X.rows(); ++row) {
        std::uint64_t node_index = 0;
        while (!nodes_[static_cast<std::size_t>(node_index)].is_leaf) {
            const Node& node = nodes_[static_cast<std::size_t>(node_index)];
            node_index =
                X(row, node.feature_index) <= node.threshold ? node.left_child
                                                             : node.right_child;
        }
        probabilities.row(row) =
            nodes_[static_cast<std::size_t>(node_index)].probabilities.transpose();
    }
    return probabilities;
}

double DecisionTreeClassifier::score(const Eigen::MatrixXd& X,
                                     const Eigen::VectorXd& y) const {
    ML_CHECK_NOT_EMPTY(y, "y", get_model_type());
    ML_CHECK_XY_SIZE(X.rows(), y.size(), get_model_type());
    ML_CHECK_PARAM(y.allFinite(), "y", "class labels must be finite",
                   get_model_type());

    const Eigen::VectorXd predictions = predict(X);
    Eigen::Index correct = 0;
    for (Eigen::Index index = 0; index < y.size(); ++index) {
        if (predictions(index) == y(index)) {
            ++correct;
        }
    }
    return static_cast<double>(correct) / static_cast<double>(y.size());
}

std::string DecisionTreeClassifier::to_string() const {
    std::ostringstream stream;
    stream << "DecisionTreeClassifier ["
           << "Fitted: " << (fitted_ ? "true" : "false")
           << ", Features: " << n_features_
           << ", Classes: " << classes_.size()
           << ", Nodes: " << nodes_.size()
           << ", Max depth: " << max_depth_
           << ", Min samples split: " << min_samples_split_
           << ", Min samples leaf: " << min_samples_leaf_ << "]";
    return stream.str();
}

void DecisionTreeClassifier::serialize_binary(std::ostream& out) const {
    utils::write_scalar(out, SERIALIZATION_MARKER);
    utils::write_scalar(out, SERIALIZATION_VERSION);
    utils::write_scalar(out, static_cast<std::int32_t>(max_depth_));
    utils::write_scalar(out, static_cast<std::int32_t>(min_samples_split_));
    utils::write_scalar(out, static_cast<std::int32_t>(min_samples_leaf_));
    utils::write_scalar(out, static_cast<std::uint8_t>(fitted_ ? 1 : 0));

    if (!fitted_) {
        return;
    }

    utils::write_scalar(out, static_cast<std::uint64_t>(n_features_));
    utils::write_scalar(out, static_cast<std::uint64_t>(classes_.size()));
    utils::write_scalar(out, static_cast<std::uint64_t>(nodes_.size()));
    for (Eigen::Index index = 0; index < classes_.size(); ++index) {
        utils::write_scalar(out, classes_(index));
    }

    for (const Node& node : nodes_) {
        utils::write_scalar(out, static_cast<std::uint8_t>(node.is_leaf ? 1 : 0));
        utils::write_scalar(
            out, static_cast<std::int64_t>(node.is_leaf ? -1 : node.feature_index));
        utils::write_scalar(out, node.threshold);
        utils::write_scalar(out, node.left_child);
        utils::write_scalar(out, node.right_child);
        if (node.is_leaf) {
            for (Eigen::Index index = 0; index < node.probabilities.size(); ++index) {
                utils::write_scalar(out, node.probabilities(index));
            }
        }
    }
    if (!out) {
        ML_THROW_SERIALIZATION_ERROR("Failed to write decision-tree payload",
                                     get_model_type());
    }
}

void DecisionTreeClassifier::deserialize_binary(std::istream& in) {
    std::uint32_t marker = 0;
    std::uint32_t version = 0;
    std::int32_t max_depth = 0;
    std::int32_t min_samples_split = 0;
    std::int32_t min_samples_leaf = 0;
    std::uint8_t fitted = 0;
    read_checked(in, marker);
    read_checked(in, version);
    read_checked(in, max_depth);
    read_checked(in, min_samples_split);
    read_checked(in, min_samples_leaf);
    read_checked(in, fitted);

    if (marker != SERIALIZATION_MARKER) {
        ML_THROW_DESERIALIZATION_ERROR("Invalid decision-tree model marker",
                                       get_model_type());
    }
    if (version != SERIALIZATION_VERSION) {
        ML_THROW_DESERIALIZATION_ERROR("Unsupported decision-tree payload version",
                                       get_model_type());
    }
    if (max_depth < -1 || min_samples_split < 2 || min_samples_leaf < 1 ||
        fitted > 1) {
        ML_THROW_DESERIALIZATION_ERROR("Invalid decision-tree metadata",
                                       get_model_type());
    }

    if (fitted == 0) {
        max_depth_ = max_depth;
        min_samples_split_ = min_samples_split;
        min_samples_leaf_ = min_samples_leaf;
        n_features_ = 0;
        classes_.resize(0);
        nodes_.clear();
        fitted_ = false;
        return;
    }

    std::uint64_t n_features = 0;
    std::uint64_t n_classes = 0;
    std::uint64_t n_nodes = 0;
    read_checked(in, n_features);
    read_checked(in, n_classes);
    read_checked(in, n_nodes);

    if (n_features == 0 || n_classes == 0 || n_nodes == 0 ||
        n_features > static_cast<std::uint64_t>(
                         std::numeric_limits<Eigen::Index>::max()) ||
        n_classes > static_cast<std::uint64_t>(
                        std::numeric_limits<Eigen::Index>::max()) ||
        n_nodes > static_cast<std::uint64_t>(
                      std::numeric_limits<std::size_t>::max()) ||
        n_nodes > static_cast<std::uint64_t>(
                      std::numeric_limits<std::int64_t>::max())) {
        ML_THROW_DESERIALIZATION_ERROR("Invalid decision-tree dimensions",
                                       get_model_type());
    }

    std::vector<double> class_values;
    std::vector<Node> nodes;
    if (n_classes > class_values.max_size() || n_nodes > nodes.max_size()) {
        ML_THROW_DESERIALIZATION_ERROR(
            "Decision-tree dimensions exceed container limits",
            get_model_type());
    }

    for (std::uint64_t index = 0; index < n_classes; ++index) {
        double class_value = 0.0;
        read_checked(in, class_value);
        if (!std::isfinite(class_value) ||
            (!class_values.empty() && !(class_values.back() < class_value))) {
            ML_THROW_DESERIALIZATION_ERROR("Invalid decision-tree classes",
                                           get_model_type());
        }
        class_values.push_back(class_value);
    }

    Eigen::VectorXd classes(static_cast<Eigen::Index>(n_classes));
    for (Eigen::Index index = 0; index < classes.size(); ++index) {
        classes(index) = class_values[static_cast<std::size_t>(index)];
    }

    for (std::uint64_t index = 0; index < n_nodes; ++index) {
        std::uint8_t is_leaf = 0;
        std::int64_t feature_index = 0;
        Node node;
        read_checked(in, is_leaf);
        read_checked(in, feature_index);
        read_checked(in, node.threshold);
        read_checked(in, node.left_child);
        read_checked(in, node.right_child);
        if (is_leaf > 1) {
            ML_THROW_DESERIALIZATION_ERROR("Invalid decision-tree node type",
                                           get_model_type());
        }
        node.is_leaf = is_leaf == 1;

        if (node.is_leaf) {
            if (feature_index != -1 || node.left_child != NO_CHILD ||
                node.right_child != NO_CHILD) {
                ML_THROW_DESERIALIZATION_ERROR("Invalid decision-tree leaf",
                                               get_model_type());
            }
            node.probabilities.resize(static_cast<Eigen::Index>(n_classes));
            long double probability_sum = 0.0L;
            for (Eigen::Index class_index = 0;
                 class_index < node.probabilities.size(); ++class_index) {
                read_checked(in, node.probabilities(class_index));
                const double probability = node.probabilities(class_index);
                if (!std::isfinite(probability) || probability < 0.0 ||
                    probability > 1.0) {
                    ML_THROW_DESERIALIZATION_ERROR(
                        "Invalid decision-tree leaf probabilities",
                        get_model_type());
                }
                probability_sum += static_cast<long double>(probability);
            }
            if (std::abs(probability_sum - 1.0L) > 1e-12L) {
                ML_THROW_DESERIALIZATION_ERROR(
                    "Decision-tree leaf probabilities do not sum to one",
                    get_model_type());
            }
        } else {
            if (feature_index < 0 ||
                static_cast<std::uint64_t>(feature_index) >= n_features ||
                !std::isfinite(node.threshold) ||
                node.left_child >= n_nodes || node.right_child >= n_nodes ||
                node.left_child == node.right_child ||
                node.left_child == index || node.right_child == index) {
                ML_THROW_DESERIALIZATION_ERROR("Invalid decision-tree split node",
                                               get_model_type());
            }
            node.feature_index = static_cast<Eigen::Index>(feature_index);
        }
        nodes.push_back(std::move(node));
    }

    std::vector<std::uint8_t> visited(nodes.size(), 0);
    std::vector<std::pair<std::uint64_t, int>> pending{{0, 0}};
    while (!pending.empty()) {
        const auto current = pending.back();
        pending.pop_back();
        if (visited[static_cast<std::size_t>(current.first)] != 0) {
            ML_THROW_DESERIALIZATION_ERROR(
                "Decision-tree payload contains a cycle or shared child",
                get_model_type());
        }
        visited[static_cast<std::size_t>(current.first)] = 1;
        const Node& node = nodes[static_cast<std::size_t>(current.first)];
        if (!node.is_leaf) {
            if (max_depth >= 0 && current.second >= max_depth) {
                ML_THROW_DESERIALIZATION_ERROR(
                    "Decision-tree depth exceeds max_depth", get_model_type());
            }
            pending.emplace_back(node.right_child, current.second + 1);
            pending.emplace_back(node.left_child, current.second + 1);
        }
    }
    if (std::any_of(visited.begin(), visited.end(),
                    [](std::uint8_t value) { return value == 0; })) {
        ML_THROW_DESERIALIZATION_ERROR(
            "Decision-tree payload contains unreachable nodes", get_model_type());
    }

    max_depth_ = max_depth;
    min_samples_split_ = min_samples_split;
    min_samples_leaf_ = min_samples_leaf;
    n_features_ = static_cast<Eigen::Index>(n_features);
    classes_.swap(classes);
    nodes_.swap(nodes);
    fitted_ = true;
}

}  // namespace models
