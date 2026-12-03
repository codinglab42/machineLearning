#include "models/decision_tree_classifier.h"

#include "decision_tree_utils.h"
#include "exceptions/exception_macros.h"
#include "utils/serializable.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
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

// f(x) = x^2 per Gini, x*ln(x) per entropia: l'impurità pesata di un nodo di
// peso w con conteggi n_c vale w - sum f(n_c)/w (Gini) oppure
// w*ln(w) - sum f(n_c) (entropia).
long double impurity_term(SplitCriterion criterion, long double value) {
    if (!(value > 0.0L)) {
        return 0.0L;
    }
    return criterion == SplitCriterion::Gini ? value * value
                                             : value * std::log(value);
}

long double impurity_stat(SplitCriterion criterion,
                          const std::vector<long double>& counts,
                          const std::vector<long double>* extra = nullptr) {
    long double sum = 0.0L;
    for (std::size_t index = 0; index < counts.size(); ++index) {
        sum += impurity_term(criterion,
                             counts[index] + (extra ? (*extra)[index] : 0.0L));
    }
    return sum;
}

long double node_cost(SplitCriterion criterion, long double weight,
                      long double stat) {
    if (!(weight > 0.0L)) {
        return 0.0L;
    }
    return criterion == SplitCriterion::Gini ? weight - stat / weight
                                             : weight * std::log(weight) - stat;
}

Eigen::VectorXd probabilities_from_counts(const std::vector<long double>& counts,
                                          long double total_weight) {
    Eigen::VectorXd probabilities(static_cast<Eigen::Index>(counts.size()));
    for (std::size_t index = 0; index < counts.size(); ++index) {
        probabilities(static_cast<Eigen::Index>(index)) =
            static_cast<double>(counts[index] / total_weight);
    }
    return probabilities;
}

}  // namespace

DecisionTreeClassifier::DecisionTreeClassifier()
    : DecisionTreeClassifier(-1, 2, 1) {}

DecisionTreeClassifier::DecisionTreeClassifier(int max_depth,
                                               int min_samples_split,
                                               int min_samples_leaf,
                                               std::vector<Eigen::Index> categorical_features,
                                               SplitCriterion criterion,
                                               double ccp_alpha,
                                               double min_impurity_decrease,
                                               std::size_t max_features,
                                               std::uint64_t random_state,
                                               std::map<double, double> class_weight,
                                               bool balanced_class_weight,
                                               std::size_t max_leaf_nodes,
                                               bool group_categories)
    : max_depth_(max_depth),
      min_samples_split_(min_samples_split),
      min_samples_leaf_(min_samples_leaf),
      categorical_features_(std::move(categorical_features)),
      criterion_(criterion),
      ccp_alpha_(ccp_alpha),
      min_impurity_decrease_(min_impurity_decrease),
      max_features_(max_features),
      random_state_(random_state),
      class_weight_(std::move(class_weight)),
      balanced_class_weight_(balanced_class_weight),
      max_leaf_nodes_(max_leaf_nodes),
      group_categories_(group_categories),
      n_features_(0),
      fitted_(false) {
    ML_CHECK_PARAM(max_depth_ >= -1, "max_depth", "must be >= -1",
                   get_model_type());
    ML_CHECK_PARAM(min_samples_split_ >= 2, "min_samples_split",
                   "must be >= 2", get_model_type());
    ML_CHECK_PARAM(min_samples_leaf_ >= 1, "min_samples_leaf",
                   "must be >= 1", get_model_type());
    ML_CHECK_PARAM(std::isfinite(ccp_alpha_) && ccp_alpha_ >= 0.0, "ccp_alpha",
                   "must be finite and >= 0", get_model_type());
    ML_CHECK_PARAM(std::isfinite(min_impurity_decrease_) &&
                       min_impurity_decrease_ >= 0.0,
                   "min_impurity_decrease", "must be finite and >= 0",
                   get_model_type());
    ML_CHECK_PARAM(!balanced_class_weight_ || class_weight_.empty(),
                   "class_weight", "cannot combine balanced and explicit weights",
                   get_model_type());
    ML_CHECK_PARAM(max_leaf_nodes_ != 1, "max_leaf_nodes",
                   "must be 0 (unlimited) or >= 2", get_model_type());
    for (const auto& entry : class_weight_) {
        ML_CHECK_PARAM(std::isfinite(entry.first) && std::isfinite(entry.second) &&
                           entry.second >= 0.0,
                       "class_weight", "labels must be finite and weights finite and non-negative",
                       get_model_type());
    }
    std::sort(categorical_features_.begin(), categorical_features_.end());
    ML_CHECK_PARAM(categorical_features_.empty() || categorical_features_.front() >= 0,
                   "categorical_features", "indices must be >= 0",
                   get_model_type());
    ML_CHECK_PARAM(std::adjacent_find(categorical_features_.begin(),
                                      categorical_features_.end()) ==
                       categorical_features_.end(),
                   "categorical_features", "indices must be unique",
                   get_model_type());
}

bool DecisionTreeClassifier::is_categorical(Eigen::Index feature) const {
    return std::binary_search(categorical_features_.begin(),
                              categorical_features_.end(), feature);
}

void DecisionTreeClassifier::fit(const Eigen::MatrixXd& X,
                                 const Eigen::VectorXd& y) {
    ML_CHECK_NOT_EMPTY(y, "y", get_model_type());
    fit(X, y, Eigen::VectorXd::Ones(y.size()));
}

void DecisionTreeClassifier::fit(const Eigen::MatrixXd& X,
                                 const Eigen::VectorXd& y,
                                 const Eigen::VectorXd& sample_weight) {
    ML_CHECK_NOT_EMPTY(X, "X", get_model_type());
    ML_CHECK_NOT_EMPTY(y, "y", get_model_type());
    ML_CHECK_XY_SIZE(X.rows(), y.size(), get_model_type());
    ML_CHECK_PARAM(sample_weight.size() == y.size(), "sample_weight",
                   "must contain one weight per sample", get_model_type());
    ML_CHECK_PARAM(sample_weight.allFinite() && (sample_weight.array() >= 0.0).all(),
                   "sample_weight", "must be finite and non-negative",
                   get_model_type());
    ML_CHECK_PARAM(sample_weight.sum() > 0.0, "sample_weight",
                   "must have a positive sum", get_model_type());
    ML_CHECK_PARAM(!X.array().isInf().any(), "X",
                   "must not contain infinite values (NaN is treated as missing)",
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

    for (const Eigen::Index feature : categorical_features_) {
        ML_CHECK_PARAM(feature < X.cols(), "categorical_features",
                       "index exceeds the number of features", get_model_type());
        for (Eigen::Index row = 0; row < X.rows(); ++row) {
            const double value = X(row, feature);
            ML_CHECK_PARAM(std::isnan(value) || value == std::floor(value),
                           "X", "categorical features must hold integer codes",
                           get_model_type());
        }
    }

    std::vector<std::size_t> encoded_labels(static_cast<std::size_t>(y.size()));
    std::vector<std::size_t> class_counts(sorted_classes.size(), 0);
    for (Eigen::Index row = 0; row < y.size(); ++row) {
        const auto found = std::lower_bound(sorted_classes.begin(),
                                            sorted_classes.end(), y(row));
        encoded_labels[static_cast<std::size_t>(row)] =
            static_cast<std::size_t>(found - sorted_classes.begin());
        ++class_counts[encoded_labels[static_cast<std::size_t>(row)]];
    }

    std::vector<std::size_t> samples(static_cast<std::size_t>(X.rows()));
    std::iota(samples.begin(), samples.end(), 0);
    std::vector<Node> fitted_nodes;
    std::vector<long double> class_multipliers(sorted_classes.size(), 1.0L);
    for (std::size_t index = 0; index < sorted_classes.size(); ++index) {
        if (balanced_class_weight_) {
            class_multipliers[index] = static_cast<long double>(y.size()) /
                (static_cast<long double>(sorted_classes.size()) * class_counts[index]);
        } else if (!class_weight_.empty()) {
            const auto entry = class_weight_.find(sorted_classes[index]);
            ML_CHECK_PARAM(entry != class_weight_.end(), "class_weight",
                           "must contain every class observed in y", get_model_type());
            class_multipliers[index] = entry->second;
        }
    }
    std::vector<long double> weights(static_cast<std::size_t>(y.size()));
    long double root_weight = 0.0L;
    for (Eigen::Index row = 0; row < y.size(); ++row) {
        const auto index = static_cast<std::size_t>(row);
        weights[index] = static_cast<long double>(sample_weight(row)) *
                         class_multipliers[encoded_labels[index]];
        root_weight += weights[index];
    }
    ML_CHECK_PARAM(std::isfinite(root_weight) && root_weight > 0.0L &&
                       root_weight <= std::numeric_limits<double>::max(),
                   "class_weight", "effective sample weights must have a finite positive sum",
                   get_model_type());
    std::mt19937_64 rng(random_state_);
    std::vector<SplitCandidate> candidates;
    build_node(X, samples, encoded_labels, weights, sorted_classes.size(), 0,
               root_weight, rng, fitted_nodes,
               max_leaf_nodes_ == 0 ? nullptr : &candidates);
    std::size_t leaf_count = 1;
    while (leaf_count < max_leaf_nodes_ && !candidates.empty()) {
        std::pop_heap(candidates.begin(), candidates.end());
        SplitCandidate split = std::move(candidates.back());
        candidates.pop_back();
        Node& node = fitted_nodes[static_cast<std::size_t>(split.node_index)];
        node.is_leaf = false;
        node.feature_index = split.feature;
        node.threshold = split.threshold;
        node.missing_go_left = split.missing_go_left;
        node.categorical = split.categorical;
        node.categories = std::move(split.categories);
        const std::uint64_t left = build_node(
            X, split.left_samples, encoded_labels, weights, sorted_classes.size(),
            split.depth + 1, root_weight, rng, fitted_nodes, &candidates);
        const std::uint64_t right = build_node(
            X, split.right_samples, encoded_labels, weights, sorted_classes.size(),
            split.depth + 1, root_weight, rng, fitted_nodes, &candidates);
        fitted_nodes[static_cast<std::size_t>(split.node_index)].left_child = left;
        fitted_nodes[static_cast<std::size_t>(split.node_index)].right_child = right;
        ++leaf_count;
    }
    if (ccp_alpha_ > 0.0) {
        prune_nodes(fitted_nodes);
    }

    // Importanza = riduzione di impurità pesata attribuita a ogni split
    Eigen::VectorXd fitted_importances = Eigen::VectorXd::Zero(X.cols());
    double importance_total = 0.0;
    for (Node& node : fitted_nodes) {
        if (node.is_leaf) {
            continue;
        }
        const Node& left = fitted_nodes[static_cast<std::size_t>(node.left_child)];
        const Node& right = fitted_nodes[static_cast<std::size_t>(node.right_child)];
        const double decrease = std::max(0.0, node.cost - left.cost - right.cost);
        fitted_importances(node.feature_index) += decrease;
        importance_total += decrease;
        node.probabilities.resize(0);
    }
    if (importance_total > 0.0) {
        fitted_importances /= importance_total;
    }

    feature_importances_.swap(fitted_importances);
    classes_.swap(fitted_classes);
    nodes_.swap(fitted_nodes);
    n_features_ = X.cols();
    fitted_ = true;
}

std::uint64_t DecisionTreeClassifier::build_node(
    const Eigen::MatrixXd& X,
    const std::vector<std::size_t>& samples,
    const std::vector<std::size_t>& encoded_labels,
    const std::vector<long double>& weights,
    std::size_t n_classes,
    int depth,
    long double root_weight,
    std::mt19937_64& rng,
    std::vector<Node>& nodes,
    std::vector<SplitCandidate>* candidates) const {
    std::vector<std::size_t> sample_counts(n_classes, 0);
    std::vector<long double> total_counts(n_classes, 0.0L);
    long double total_weight = 0.0L;
    for (const std::size_t sample : samples) {
        ++sample_counts[encoded_labels[sample]];
        total_counts[encoded_labels[sample]] += weights[sample];
        total_weight += weights[sample];
    }

    const long double parent_cost = node_cost(
        criterion_, total_weight, impurity_stat(criterion_, total_counts));
    const std::uint64_t node_index = static_cast<std::uint64_t>(nodes.size());
    nodes.emplace_back();
    {
        // Se il nodo ha peso totale nullo le probabilità usano i conteggi
        Node& created = nodes[static_cast<std::size_t>(node_index)];
        created.weight = static_cast<double>(total_weight);
        created.cost = static_cast<double>(parent_cost);
        created.probabilities =
            total_weight > 0.0L
                ? probabilities_from_counts(total_counts, total_weight)
                : probabilities_from_counts(
                      std::vector<long double>(sample_counts.begin(),
                                               sample_counts.end()),
                      static_cast<long double>(samples.size()));
    }
    const auto make_leaf = [&]() { return node_index; };

    const bool pure = std::any_of(sample_counts.begin(), sample_counts.end(),
                                  [sample_count = samples.size()](std::size_t count) {
                                      return count == sample_count;
                                  });
    if (pure || total_weight <= 0.0L || (max_depth_ >= 0 && depth >= max_depth_) ||
        samples.size() < static_cast<std::size_t>(min_samples_split_) ||
        samples.size() / 2 < static_cast<std::size_t>(min_samples_leaf_)) {
        return make_leaf();
    }

    // Soglia relativa minima per non dividere su rumore di arrotondamento
    long double best_gain = parent_cost * 1e-12L;
    Eigen::Index best_feature = -1;
    double best_threshold = 0.0;
    bool best_missing_left = false;
    std::vector<double> best_categories;

    // Con max_features si estrae un sottoinsieme casuale di feature per nodo
    std::vector<Eigen::Index> candidate_features(static_cast<std::size_t>(X.cols()));
    std::iota(candidate_features.begin(), candidate_features.end(), Eigen::Index{0});
    if (max_features_ > 0 && max_features_ < candidate_features.size()) {
        std::shuffle(candidate_features.begin(), candidate_features.end(), rng);
        candidate_features.resize(max_features_);
        std::sort(candidate_features.begin(), candidate_features.end());
    }

    for (const Eigen::Index feature : candidate_features) {
        std::vector<double> candidate_categories;
        // I NaN non partecipano alla ricerca della soglia: si valuta a quale
        // lato assegnarli per ogni candidato.
        std::vector<std::size_t> ordered_samples;
        ordered_samples.reserve(samples.size());
        std::vector<long double> missing_counts(n_classes, 0.0L);
        std::size_t missing_total = 0;
        long double missing_weight = 0.0L;
        for (const std::size_t sample : samples) {
            if (std::isnan(X(static_cast<Eigen::Index>(sample), feature))) {
                missing_counts[encoded_labels[sample]] += weights[sample];
                missing_weight += weights[sample];
                ++missing_total;
            } else {
                ordered_samples.push_back(sample);
            }
        }
        if (ordered_samples.size() < 2) {
            continue;
        }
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

        const long double non_missing_weight = total_weight - missing_weight;
        std::vector<long double> left_counts(n_classes, 0.0L);
        std::vector<long double> right_counts = total_counts;
        for (std::size_t class_index = 0; class_index < n_classes; ++class_index) {
            right_counts[class_index] -= missing_counts[class_index];
        }
        long double left_weight = 0.0L;
        long double left_stat = 0.0L;
        long double right_stat = impurity_stat(criterion_, right_counts);

        const auto evaluate = [&](std::size_t left_size, std::size_t right_size,
                                  long double left_w, long double right_w,
                                  long double left_value, long double right_value,
                                  bool missing_left, double threshold) {
            if (left_size < static_cast<std::size_t>(min_samples_leaf_) ||
                right_size < static_cast<std::size_t>(min_samples_leaf_) ||
                !(left_w > 0.0L) || !(right_w > 0.0L)) {
                return;
            }
            const long double children_cost =
                node_cost(criterion_, left_w, left_value) +
                node_cost(criterion_, right_w, right_value);
            const long double gain = parent_cost - children_cost;
            if (gain > best_gain) {
                best_gain = gain;
                best_feature = feature;
                best_threshold = threshold;
                best_missing_left = missing_left;
                best_categories = candidate_categories;
            }
        };

        // Valuta una partizione sinistra/destra assegnando i NaN a entrambi
        // i lati (o a quello più numeroso se in addestramento non ce ne sono)
        const auto evaluate_with_missing =
            [&](std::size_t left_size, std::size_t right_size,
                long double left_w, long double right_w,
                const std::vector<long double>& left_side,
                const std::vector<long double>& right_side, long double left_value,
                long double right_value, double threshold) {
                if (missing_total == 0) {
                    evaluate(left_size, right_size, left_w, right_w, left_value,
                             right_value, left_size >= right_size, threshold);
                    return;
                }
                evaluate(left_size + missing_total, right_size,
                         left_w + missing_weight, right_w,
                         impurity_stat(criterion_, left_side, &missing_counts),
                         right_value, true, threshold);
                evaluate(left_size, right_size + missing_total, left_w,
                         right_w + missing_weight, left_value,
                         impurity_stat(criterion_, right_side, &missing_counts),
                         false, threshold);
            };

        if (is_categorical(feature)) {
            if (group_categories_) {
                struct Category {
                    double value;
                    std::size_t size;
                    long double weight;
                    std::vector<long double> counts;
                };
                std::vector<Category> categories;
                for (std::size_t begin = 0; begin < ordered_samples.size();) {
                    const double value =
                        X(static_cast<Eigen::Index>(ordered_samples[begin]), feature);
                    Category category{value, 0, 0.0L,
                                      std::vector<long double>(n_classes, 0.0L)};
                    std::size_t end = begin;
                    while (end < ordered_samples.size() &&
                           X(static_cast<Eigen::Index>(ordered_samples[end]), feature) == value) {
                        const std::size_t sample = ordered_samples[end++];
                        ++category.size;
                        category.weight += weights[sample];
                        category.counts[encoded_labels[sample]] += weights[sample];
                    }
                    categories.push_back(std::move(category));
                    ML_CHECK_PARAM(categories.size() <= MAX_GROUP_CATEGORIES,
                                   "X", "grouped categorical splits allow at most 10 categories per node",
                                   get_model_type());
                    begin = end;
                }

                const std::size_t all = (std::size_t{1} << categories.size()) - 1;
                for (std::size_t mask = 1; mask <= all; mask += 2) {
                    if (mask == all && missing_total == 0) {
                        continue;
                    }
                    std::vector<long double> group_counts(n_classes, 0.0L);
                    std::vector<long double> other_counts(n_classes, 0.0L);
                    std::size_t group_size = 0;
                    long double group_weight = 0.0L;
                    candidate_categories.clear();
                    for (std::size_t i = 0; i < categories.size(); ++i) {
                        const Category& category = categories[i];
                        const bool selected = (mask & (std::size_t{1} << i)) != 0;
                        if (selected) {
                            candidate_categories.push_back(category.value);
                            group_size += category.size;
                            group_weight += category.weight;
                        }
                        for (std::size_t c = 0; c < n_classes; ++c) {
                            (selected ? group_counts[c] : other_counts[c]) +=
                                category.counts[c];
                        }
                    }
                    evaluate_with_missing(
                        group_size, ordered_samples.size() - group_size,
                        group_weight, non_missing_weight - group_weight,
                        group_counts, other_counts,
                        impurity_stat(criterion_, group_counts),
                        impurity_stat(criterion_, other_counts),
                        candidate_categories.front());
                }
                continue;
            }
            // Split "categoria == c" contro tutte le altre
            const std::size_t non_missing = ordered_samples.size();
            std::vector<long double> category_counts(n_classes);
            std::vector<long double> other_counts(n_classes);
            for (std::size_t begin = 0; begin < non_missing;) {
                const double category =
                    X(static_cast<Eigen::Index>(ordered_samples[begin]), feature);
                std::size_t end = begin;
                long double category_weight = 0.0L;
                std::fill(category_counts.begin(), category_counts.end(), 0.0L);
                while (end < non_missing &&
                       X(static_cast<Eigen::Index>(ordered_samples[end]), feature) ==
                           category) {
                    category_counts[encoded_labels[ordered_samples[end]]] +=
                        weights[ordered_samples[end]];
                    category_weight += weights[ordered_samples[end]];
                    ++end;
                }
                for (std::size_t index = 0; index < n_classes; ++index) {
                    other_counts[index] = total_counts[index] -
                                          missing_counts[index] -
                                          category_counts[index];
                }
                const std::size_t left_size = end - begin;
                evaluate_with_missing(
                    left_size, non_missing - left_size, category_weight,
                    non_missing_weight - category_weight, category_counts,
                    other_counts, impurity_stat(criterion_, category_counts),
                    impurity_stat(criterion_, other_counts), category);
                begin = end;
            }
            continue;
        }

        for (std::size_t position = 0; position + 1 < ordered_samples.size();
             ++position) {
            const std::size_t moved_sample = ordered_samples[position];
            const std::size_t class_index = encoded_labels[moved_sample];
            const long double moved_weight = weights[moved_sample];
            const long double old_left = left_counts[class_index];
            const long double old_right = right_counts[class_index];
            left_counts[class_index] += moved_weight;
            right_counts[class_index] -= moved_weight;
            left_stat += impurity_term(criterion_, left_counts[class_index]) -
                         impurity_term(criterion_, old_left);
            right_stat += impurity_term(criterion_, right_counts[class_index]) -
                          impurity_term(criterion_, old_right);
            left_weight += moved_weight;

            const double lower =
                X(static_cast<Eigen::Index>(moved_sample), feature);
            const double upper =
                X(static_cast<Eigen::Index>(ordered_samples[position + 1]), feature);
            if (!(lower < upper)) {
                continue;
            }

            const std::size_t left_size = position + 1;
            evaluate_with_missing(
                left_size, ordered_samples.size() - left_size, left_weight,
                non_missing_weight - left_weight, left_counts, right_counts,
                left_stat, right_stat, detail::split_midpoint(lower, upper));
        }
    }

    if (best_feature < 0 ||
        best_gain < static_cast<long double>(min_impurity_decrease_) * root_weight) {
        return make_leaf();
    }

    const bool best_categorical = is_categorical(best_feature);
    std::vector<std::size_t> left_samples;
    std::vector<std::size_t> right_samples;
    left_samples.reserve(samples.size());
    right_samples.reserve(samples.size());
    for (const std::size_t sample : samples) {
        const double value = X(static_cast<Eigen::Index>(sample), best_feature);
        const bool goes_left =
            std::isnan(value) ? best_missing_left
                              : (best_categorical ?
                                     (best_categories.empty() ? value == best_threshold :
                                      std::binary_search(best_categories.begin(),
                                                         best_categories.end(), value))
                                                  : value <= best_threshold);
        if (goes_left) {
            left_samples.push_back(sample);
        } else {
            right_samples.push_back(sample);
        }
    }
    if (left_samples.empty() || right_samples.empty()) {
        return make_leaf();
    }

    if (candidates != nullptr) {
        candidates->push_back({node_index, best_gain, best_feature, best_threshold,
                               best_missing_left, best_categorical,
                               std::move(best_categories), depth,
                               std::move(left_samples), std::move(right_samples)});
        std::push_heap(candidates->begin(), candidates->end());
        return node_index;
    }

    Node& node = nodes[static_cast<std::size_t>(node_index)];
    node.is_leaf = false;
    node.feature_index = best_feature;
    node.threshold = best_threshold;
    node.missing_go_left = best_missing_left;
    node.categorical = is_categorical(best_feature);
    node.categories = std::move(best_categories);

    const std::uint64_t left_child =
        build_node(X, left_samples, encoded_labels, weights, n_classes,
                   depth + 1, root_weight, rng, nodes);
    const std::uint64_t right_child =
        build_node(X, right_samples, encoded_labels, weights, n_classes,
                   depth + 1, root_weight, rng, nodes);
    nodes[static_cast<std::size_t>(node_index)].left_child = left_child;
    nodes[static_cast<std::size_t>(node_index)].right_child = right_child;
    return node_index;
}

// Cost-complexity pruning: dal basso, un sottoalbero diventa foglia se la
// riduzione di costo per foglia eliminata non supera ccp_alpha.
void DecisionTreeClassifier::prune_nodes(std::vector<Node>& nodes) const {
    const long double total_weight = static_cast<long double>(nodes[0].weight);
    struct Subtree {
        long double cost;
        std::size_t leaves;
    };
    const auto visit = [&](const auto& self, std::uint64_t index) -> Subtree {
        const std::size_t position = static_cast<std::size_t>(index);
        if (nodes[position].is_leaf) {
            return {static_cast<long double>(nodes[position].cost), 1};
        }
        const Subtree left = self(self, nodes[position].left_child);
        const Subtree right = self(self, nodes[position].right_child);
        const Subtree subtree{left.cost + right.cost, left.leaves + right.leaves};
        const auto alpha = static_cast<double>(detail::effective_alpha(
            nodes[position].cost, subtree.cost, total_weight, subtree.leaves));
        if (alpha <= ccp_alpha_) {
            nodes[position].is_leaf = true;
            nodes[position].feature_index = -1;
            nodes[position].left_child = NO_CHILD;
            nodes[position].right_child = NO_CHILD;
            return {static_cast<long double>(nodes[position].cost), 1};
        }
        return subtree;
    };
    visit(visit, 0);

    std::vector<Node> compacted;
    compacted.reserve(nodes.size());
    const auto copy = [&](const auto& self, std::uint64_t index) -> std::uint64_t {
        const std::uint64_t new_index = static_cast<std::uint64_t>(compacted.size());
        compacted.push_back(nodes[static_cast<std::size_t>(index)]);
        if (!compacted.back().is_leaf) {
            const std::uint64_t left =
                self(self, nodes[static_cast<std::size_t>(index)].left_child);
            const std::uint64_t right =
                self(self, nodes[static_cast<std::size_t>(index)].right_child);
            compacted[static_cast<std::size_t>(new_index)].left_child = left;
            compacted[static_cast<std::size_t>(new_index)].right_child = right;
        }
        return new_index;
    };
    copy(copy, 0);
    nodes.swap(compacted);
}

void DecisionTreeClassifier::validate_prediction_input(
    const Eigen::MatrixXd& X) const {
    ML_CHECK_FITTED(fitted_, get_model_type());
    ML_CHECK_NOT_EMPTY(X, "X", get_model_type());
    ML_CHECK_FEATURE_DIMENSIONS(X.cols(), n_features_, get_model_type());
    ML_CHECK_PARAM(!X.array().isInf().any(), "X",
                   "must not contain infinite values (NaN is treated as missing)",
                   get_model_type());
}

std::uint64_t DecisionTreeClassifier::next_node(const Node& node,
                                                double value) const {
    const bool goes_left =
        std::isnan(value)
            ? node.missing_go_left
            : (node.categorical ?
                   (node.categories.empty() ? value == node.threshold :
                    std::binary_search(node.categories.begin(), node.categories.end(), value))
                                : value <= node.threshold);
    return goes_left ? node.left_child : node.right_child;
}

const DecisionTreeClassifier::Node& DecisionTreeClassifier::find_leaf(
    const Eigen::MatrixXd& X, Eigen::Index row) const {
    std::uint64_t node_index = 0;
    while (!nodes_[static_cast<std::size_t>(node_index)].is_leaf) {
        const Node& node = nodes_[static_cast<std::size_t>(node_index)];
        node_index = next_node(node, X(row, node.feature_index));
    }
    return nodes_[static_cast<std::size_t>(node_index)];
}

Eigen::VectorXd DecisionTreeClassifier::predict(const Eigen::MatrixXd& X) const {
    validate_prediction_input(X);
    Eigen::VectorXd predictions(X.rows());

    for (Eigen::Index row = 0; row < X.rows(); ++row) {
        const Eigen::VectorXd& probabilities = find_leaf(X, row).probabilities;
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
        probabilities.row(row) = find_leaf(X, row).probabilities.transpose();
    }
    return probabilities;
}

Eigen::MatrixXi DecisionTreeClassifier::decision_path(
    const Eigen::MatrixXd& X) const {
    validate_prediction_input(X);
    Eigen::MatrixXi path = Eigen::MatrixXi::Zero(
        X.rows(), static_cast<Eigen::Index>(nodes_.size()));
    for (Eigen::Index row = 0; row < X.rows(); ++row) {
        std::uint64_t index = 0;
        while (true) {
            path(row, static_cast<Eigen::Index>(index)) = 1;
            const Node& node = nodes_[static_cast<std::size_t>(index)];
            if (node.is_leaf) {
                break;
            }
            index = next_node(node, X(row, node.feature_index));
        }
    }
    return path;
}

CostComplexityPruningPath DecisionTreeClassifier::cost_complexity_pruning_path(
    const Eigen::MatrixXd& X, const Eigen::VectorXd& y) const {
    ML_CHECK_NOT_EMPTY(y, "y", get_model_type());
    return cost_complexity_pruning_path(X, y, Eigen::VectorXd::Ones(y.size()));
}

CostComplexityPruningPath DecisionTreeClassifier::cost_complexity_pruning_path(
    const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
    const Eigen::VectorXd& sample_weight) const {
    DecisionTreeClassifier tree(max_depth_, min_samples_split_, min_samples_leaf_,
                                categorical_features_, criterion_, 0.0,
                                min_impurity_decrease_, max_features_, random_state_,
                                class_weight_, balanced_class_weight_, max_leaf_nodes_,
                                group_categories_);
    tree.fit(X, y, sample_weight);
    return detail::pruning_path(tree.nodes_,
                                [](const Node& node) { return node.left_child; },
                                [](const Node& node) { return node.right_child; });
}

std::string DecisionTreeClassifier::export_text() const {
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
            Eigen::Index best_class = 0;
            node.probabilities.maxCoeff(&best_class);
            stream << "class=" << classes_(best_class) << ", probabilities=[";
            for (Eigen::Index i = 0; i < classes_.size(); ++i) {
                if (i != 0) {
                    stream << ", ";
                }
                stream << classes_(i) << ": " << node.probabilities(i);
            }
            stream << "]\n";
        } else {
            stream << "feature[" << node.feature_index << "] ";
            if (!node.categories.empty()) {
                stream << "in {";
                for (std::size_t i = 0; i < node.categories.size(); ++i) {
                    if (i != 0) stream << ", ";
                    stream << node.categories[i];
                }
                stream << "}";
            } else {
                stream << (node.categorical ? "== " : "<= ") << node.threshold;
            }
            stream << " -> left=" << node.left_child
                   << ", right=" << node.right_child
                   << ", NaN=" << (node.missing_go_left ? "left" : "right")
                   << '\n';
            pending.emplace_back(node.right_child, depth + 1);
            pending.emplace_back(node.left_child, depth + 1);
        }
    }
    return stream.str();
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

Eigen::VectorXd DecisionTreeClassifier::feature_importances() const {
    ML_CHECK_FITTED(fitted_, get_model_type());
    if (feature_importances_.size() != n_features_) {
        ML_THROW_UNSUPPORTED_ERROR(
            "feature_importances",
            "not stored in models saved by an older library version",
            get_model_type());
    }
    return feature_importances_;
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
           << ", Min samples leaf: " << min_samples_leaf_
           << ", Categorical features: " << categorical_features_.size()
           << ", Criterion: "
           << (criterion_ == SplitCriterion::Gini ? "gini" : "entropy")
           << ", CCP alpha: " << ccp_alpha_
           << ", Min impurity decrease: " << min_impurity_decrease_
           << ", Max features: " << max_features_
           << ", Random state: " << random_state_
           << ", Class weight: "
           << (balanced_class_weight_ ? "balanced" :
               (class_weight_.empty() ? "none" : "custom"))
           << ", Max leaf nodes: " << max_leaf_nodes_
           << ", Group categories: " << (group_categories_ ? "true" : "false")
           << "]";
    return stream.str();
}

void DecisionTreeClassifier::serialize_binary(std::ostream& out) const {
    utils::write_scalar(out, SERIALIZATION_MARKER);
    utils::write_scalar(out, SERIALIZATION_VERSION);
    utils::write_scalar(out, static_cast<std::int32_t>(max_depth_));
    utils::write_scalar(out, static_cast<std::int32_t>(min_samples_split_));
    utils::write_scalar(out, static_cast<std::int32_t>(min_samples_leaf_));
    utils::write_scalar(out, static_cast<std::uint8_t>(fitted_ ? 1 : 0));

    const auto write_categorical_features = [&]() {
        utils::write_scalar(
            out, static_cast<std::uint64_t>(categorical_features_.size()));
        for (const Eigen::Index feature : categorical_features_) {
            utils::write_scalar(out, static_cast<std::int64_t>(feature));
        }
    };

    const auto write_options = [&]() {
        utils::write_scalar(out, static_cast<std::uint8_t>(
                                     criterion_ == SplitCriterion::Gini ? 0 : 1));
        utils::write_scalar(out, ccp_alpha_);
        utils::write_scalar(out, min_impurity_decrease_);
        utils::write_scalar(out, static_cast<std::uint64_t>(max_features_));
        utils::write_scalar(out, random_state_);
        utils::write_scalar(out, static_cast<std::uint8_t>(balanced_class_weight_));
        utils::write_scalar(out, static_cast<std::uint64_t>(class_weight_.size()));
        for (const auto& entry : class_weight_) {
            utils::write_scalar(out, entry.first);
            utils::write_scalar(out, entry.second);
        }
        utils::write_scalar(out, static_cast<std::uint64_t>(max_leaf_nodes_));
        utils::write_scalar(out, static_cast<std::uint8_t>(group_categories_));
    };

    if (!fitted_) {
        write_categorical_features();
        write_options();
        if (!out) {
            ML_THROW_SERIALIZATION_ERROR("Failed to write decision-tree payload",
                                         get_model_type());
        }
        return;
    }

    utils::write_scalar(out, static_cast<std::uint64_t>(n_features_));
    utils::write_scalar(out, static_cast<std::uint64_t>(classes_.size()));
    utils::write_scalar(out, static_cast<std::uint64_t>(nodes_.size()));
    for (Eigen::Index index = 0; index < classes_.size(); ++index) {
        utils::write_scalar(out, classes_(index));
    }

    for (const Node& node : nodes_) {
        // Tipo nodo: 0 = split (NaN a destra), 1 = foglia, 2 = split (NaN a sinistra)
        utils::write_scalar(
            out, static_cast<std::uint8_t>(node.is_leaf ? 1
                                                        : (node.missing_go_left ? 2 : 0)));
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
    write_categorical_features();
    write_options();
    for (Eigen::Index feature = 0; feature < feature_importances_.size(); ++feature) {
        utils::write_scalar(out, feature_importances_(feature));
    }
    if (group_categories_) {
        for (const Node& node : nodes_) {
            if (!node.is_leaf && node.categorical) {
                utils::write_scalar(out, static_cast<std::uint64_t>(node.categories.size()));
                for (double category : node.categories) {
                    utils::write_scalar(out, category);
                }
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
    if (version < 1 || version > SERIALIZATION_VERSION) {
        ML_THROW_DESERIALIZATION_ERROR("Unsupported decision-tree payload version",
                                       get_model_type());
    }
    if (max_depth < -1 || min_samples_split < 2 || min_samples_leaf < 1 ||
        fitted > 1) {
        ML_THROW_DESERIALIZATION_ERROR("Invalid decision-tree metadata",
                                       get_model_type());
    }

    // La versione 1 non contiene l'elenco delle feature categoriche
    // (aggiunto nella 2); la 3 aggiunge le importanze delle feature e la 4
    // criterio e ccp_alpha
    const auto read_categorical_features = [&](std::uint64_t feature_limit) {
        std::vector<Eigen::Index> features;
        if (version < 2) {
            return features;
        }
        std::uint64_t count = 0;
        read_checked(in, count);
        for (std::uint64_t index = 0; index < count; ++index) {
            std::int64_t feature = 0;
            read_checked(in, feature);
            if (feature < 0 ||
                (feature_limit != 0 &&
                 static_cast<std::uint64_t>(feature) >= feature_limit) ||
                (!features.empty() && !(features.back() < feature))) {
                ML_THROW_DESERIALIZATION_ERROR(
                    "Invalid decision-tree categorical features",
                    get_model_type());
            }
            features.push_back(static_cast<Eigen::Index>(feature));
        }
        return features;
    };

    struct Options {
        SplitCriterion criterion = SplitCriterion::Gini;
        double ccp_alpha = 0.0;
        double min_impurity_decrease = 0.0;
        std::size_t max_features = 0;
        std::uint64_t random_state = 0;
        std::map<double, double> class_weight;
        bool balanced_class_weight = false;
        std::size_t max_leaf_nodes = 0;
        bool group_categories = false;
    };
    const auto read_options = [&]() {
        Options options;
        if (version < 4) {
            return options;
        }
        std::uint8_t criterion = 0;
        read_checked(in, criterion);
        read_checked(in, options.ccp_alpha);
        bool valid = criterion <= 1 && std::isfinite(options.ccp_alpha) &&
                     options.ccp_alpha >= 0.0;
        if (version >= 5) {
            std::uint64_t max_features = 0;
            read_checked(in, options.min_impurity_decrease);
            read_checked(in, max_features);
            read_checked(in, options.random_state);
            valid = valid && std::isfinite(options.min_impurity_decrease) &&
                    options.min_impurity_decrease >= 0.0 &&
                    max_features <= static_cast<std::uint64_t>(
                                        std::numeric_limits<std::int32_t>::max());
            options.max_features = static_cast<std::size_t>(max_features);
        }
        if (version >= 6) {
            std::uint8_t balanced = 0;
            std::uint64_t count = 0;
            read_checked(in, balanced);
            read_checked(in, count);
            valid = valid && balanced <= 1 && (balanced == 0 || count == 0);
            options.balanced_class_weight = balanced == 1;
            for (std::uint64_t i = 0; i < count; ++i) {
                double label = 0.0;
                double weight = 0.0;
                read_checked(in, label);
                read_checked(in, weight);
                if (!std::isfinite(label) || !std::isfinite(weight) ||
                    weight < 0.0 ||
                    (!options.class_weight.empty() &&
                     !(options.class_weight.rbegin()->first < label))) {
                    ML_THROW_DESERIALIZATION_ERROR("Invalid decision-tree class weights",
                                                   get_model_type());
                }
                options.class_weight.emplace(label, weight);
            }
        }
        if (version >= 7) {
            std::uint64_t max_leaf_nodes = 0;
            read_checked(in, max_leaf_nodes);
            valid = valid && max_leaf_nodes != 1 &&
                    max_leaf_nodes <= std::numeric_limits<std::size_t>::max();
            options.max_leaf_nodes = static_cast<std::size_t>(max_leaf_nodes);
        }
        if (version >= 8) {
            std::uint8_t grouped = 0;
            read_checked(in, grouped);
            valid = valid && grouped <= 1;
            options.group_categories = grouped == 1;
        }
        if (!valid) {
            ML_THROW_DESERIALIZATION_ERROR("Invalid decision-tree options",
                                           get_model_type());
        }
        options.criterion =
            criterion == 0 ? SplitCriterion::Gini : SplitCriterion::Entropy;
        return options;
    };

    if (fitted == 0) {
        std::vector<Eigen::Index> categorical_features =
            read_categorical_features(0);
        const auto options = read_options();
        criterion_ = options.criterion;
        ccp_alpha_ = options.ccp_alpha;
        min_impurity_decrease_ = options.min_impurity_decrease;
        max_features_ = options.max_features;
        random_state_ = options.random_state;
        class_weight_ = options.class_weight;
        balanced_class_weight_ = options.balanced_class_weight;
        max_leaf_nodes_ = options.max_leaf_nodes;
        group_categories_ = options.group_categories;
        categorical_features_.swap(categorical_features);
        feature_importances_.resize(0);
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
        if (is_leaf > 2) {
            ML_THROW_DESERIALIZATION_ERROR("Invalid decision-tree node type",
                                           get_model_type());
        }
        node.is_leaf = is_leaf == 1;
        node.missing_go_left = is_leaf == 2;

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

    std::vector<Eigen::Index> categorical_features =
        read_categorical_features(n_features);
    for (Node& node : nodes) {
        if (node.is_leaf) {
            continue;
        }
        node.categorical = std::binary_search(categorical_features.begin(),
                                              categorical_features.end(),
                                              node.feature_index);
        if (node.categorical && node.threshold != std::floor(node.threshold)) {
            ML_THROW_DESERIALIZATION_ERROR(
                "Invalid decision-tree categorical split", get_model_type());
        }
    }

    const auto options = read_options();
    Eigen::VectorXd importances;
    if (version >= 3) {
        importances.resize(static_cast<Eigen::Index>(n_features));
        long double importance_sum = 0.0L;
        for (Eigen::Index feature = 0; feature < importances.size(); ++feature) {
            read_checked(in, importances(feature));
            if (!std::isfinite(importances(feature)) || importances(feature) < 0.0) {
                ML_THROW_DESERIALIZATION_ERROR(
                    "Invalid decision-tree feature importances", get_model_type());
            }
            importance_sum += static_cast<long double>(importances(feature));
        }
        if (importance_sum != 0.0L && std::abs(importance_sum - 1.0L) > 1e-9L) {
            ML_THROW_DESERIALIZATION_ERROR(
                "Decision-tree feature importances do not sum to one",
                get_model_type());
        }
    }
    if (options.group_categories) {
        for (Node& node : nodes) {
            if (node.is_leaf || !node.categorical) {
                continue;
            }
            std::uint64_t count = 0;
            read_checked(in, count);
            if (count == 0 || count > MAX_GROUP_CATEGORIES) {
                ML_THROW_DESERIALIZATION_ERROR("Invalid decision-tree category group",
                                               get_model_type());
            }
            for (std::uint64_t i = 0; i < count; ++i) {
                double category = 0.0;
                read_checked(in, category);
                if (!std::isfinite(category) || category != std::floor(category) ||
                    (!node.categories.empty() && !(node.categories.back() < category))) {
                    ML_THROW_DESERIALIZATION_ERROR("Invalid decision-tree category group",
                                                   get_model_type());
                }
                node.categories.push_back(category);
            }
            if (node.categories.front() != node.threshold) {
                ML_THROW_DESERIALIZATION_ERROR("Invalid decision-tree category group",
                                               get_model_type());
            }
        }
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
    categorical_features_.swap(categorical_features);
    criterion_ = options.criterion;
    ccp_alpha_ = options.ccp_alpha;
    min_impurity_decrease_ = options.min_impurity_decrease;
    max_features_ = options.max_features;
    random_state_ = options.random_state;
    class_weight_ = options.class_weight;
    balanced_class_weight_ = options.balanced_class_weight;
    max_leaf_nodes_ = options.max_leaf_nodes;
    group_categories_ = options.group_categories;
    feature_importances_.swap(importances);
    classes_.swap(classes);
    nodes_.swap(nodes);
    fitted_ = true;
}

}  // namespace models
