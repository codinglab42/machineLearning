#include "models/random_forest_classifier.h"

#include "exceptions/exception_macros.h"
#include "models/random_forest_common.h"
#include "utils/serializable.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <sstream>
#include <numeric>

namespace models {
namespace {

constexpr std::uint32_t SERIALIZATION_MARKER = 0x31464352;
constexpr std::uint32_t SERIALIZATION_VERSION = 1;

template <typename T>
void read_checked(std::istream& in, T& value) {
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!in) {
        ML_THROW_DESERIALIZATION_ERROR("Truncated random-forest classifier payload",
                                       "RandomForestClassifier");
    }
}

std::size_t bootstrap_sample_count(Eigen::Index rows, double ratio,
                                   const std::string& model_type) {
    const long double requested =
        std::ceil(static_cast<long double>(rows) * ratio);
    ML_CHECK_PARAM(requested >= 1.0L &&
                       requested <= static_cast<long double>(
                                        std::numeric_limits<Eigen::Index>::max()),
                   "sample_ratio", "results in an invalid bootstrap sample size",
                   model_type);
    return static_cast<std::size_t>(requested);
}

void validate_training_data(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
                            const Eigen::VectorXd& sample_weight,
                            const std::vector<Eigen::Index>& categorical_features,
                            const std::string& model_type) {
    ML_CHECK_NOT_EMPTY(X, "X", model_type);
    ML_CHECK_NOT_EMPTY(y, "y", model_type);
    ML_CHECK_XY_SIZE(X.rows(), y.size(), model_type);
    ML_CHECK_PARAM(y.allFinite(), "y", "class labels must be finite", model_type);
    ML_CHECK_PARAM(!X.array().isInf().any(), "X",
                   "must not contain infinite values (NaN is treated as missing)",
                   model_type);
    ML_CHECK_PARAM(sample_weight.size() == y.size(), "sample_weight",
                   "must contain one weight per sample", model_type);
    ML_CHECK_PARAM(sample_weight.allFinite() &&
                       (sample_weight.array() >= 0.0).all() &&
                       sample_weight.sum() > 0.0,
                   "sample_weight", "must be finite, non-negative, and have a positive sum",
                   model_type);
    for (const Eigen::Index feature : categorical_features) {
        ML_CHECK_PARAM(feature < X.cols(), "categorical_features",
                       "index exceeds the number of features", model_type);
        for (Eigen::Index row = 0; row < X.rows(); ++row) {
            const double value = X(row, feature);
            ML_CHECK_PARAM(std::isnan(value) || value == std::floor(value), "X",
                           "categorical features must hold integer codes", model_type);
        }
    }
}

}  // namespace

RandomForestClassifier::RandomForestClassifier(
    std::size_t n_estimators, int max_depth, int min_samples_split,
    int min_samples_leaf, std::vector<Eigen::Index> categorical_features,
    SplitCriterion criterion, double ccp_alpha, double min_impurity_decrease,
    std::size_t max_features, std::uint64_t random_state,
    std::map<double, double> class_weight, bool balanced_class_weight,
    std::size_t max_leaf_nodes, bool group_categories, bool bootstrap,
    double sample_ratio)
    : n_estimators_(n_estimators),
      max_depth_(max_depth),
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
      bootstrap_(bootstrap),
      sample_ratio_(sample_ratio) {
    ML_CHECK_PARAM(n_estimators_ > 0, "n_estimators", "must be >= 1",
                   get_model_type());
    ML_CHECK_PARAM(std::isfinite(sample_ratio_) && sample_ratio_ > 0.0,
                   "sample_ratio", "must be finite and > 0", get_model_type());
    DecisionTreeClassifier validation_tree(
        max_depth_, min_samples_split_, min_samples_leaf_, categorical_features_,
        criterion_, ccp_alpha_, min_impurity_decrease_, max_features_, random_state_,
        class_weight_, balanced_class_weight_, max_leaf_nodes_, group_categories_);
    (void)validation_tree;
    std::sort(categorical_features_.begin(), categorical_features_.end());
}

void RandomForestClassifier::fit(const Eigen::MatrixXd& X,
                                 const Eigen::VectorXd& y) {
    ML_CHECK_NOT_EMPTY(y, "y", get_model_type());
    fit(X, y, Eigen::VectorXd::Ones(y.size()));
}

void RandomForestClassifier::fit(const Eigen::MatrixXd& X,
                                 const Eigen::VectorXd& y,
                                 const Eigen::VectorXd& sample_weight) {
    validate_training_data(X, y, sample_weight, categorical_features_,
                           get_model_type());
    const std::size_t draw_count =
        bootstrap_ ? bootstrap_sample_count(X.rows(), sample_ratio_, get_model_type())
                   : static_cast<std::size_t>(X.rows());
    const std::size_t feature_count =
        detail::random_forest_max_features(max_features_,
                                           static_cast<std::size_t>(X.cols()), true);

    std::vector<double> sorted_classes(y.data(), y.data() + y.size());
    std::sort(sorted_classes.begin(), sorted_classes.end());
    sorted_classes.erase(std::unique(sorted_classes.begin(), sorted_classes.end()),
                         sorted_classes.end());
    std::vector<bool> positive_effective_weight(static_cast<std::size_t>(y.size()));
    bool has_positive_effective_weight = false;
    for (Eigen::Index row = 0; row < y.size(); ++row) {
        double class_multiplier = 1.0;
        if (!class_weight_.empty()) {
            const auto entry = class_weight_.find(y(row));
            ML_CHECK_PARAM(entry != class_weight_.end(), "class_weight",
                           "must contain every class observed in y", get_model_type());
            class_multiplier = entry->second;
        }
        positive_effective_weight[static_cast<std::size_t>(row)] =
            sample_weight(row) > 0.0 && class_multiplier > 0.0;
        has_positive_effective_weight =
            has_positive_effective_weight ||
            positive_effective_weight[static_cast<std::size_t>(row)];
    }
    ML_CHECK_PARAM(has_positive_effective_weight, "sample_weight",
                   "effective sample weights must have a positive sum",
                   get_model_type());
    Eigen::VectorXd fitted_classes(static_cast<Eigen::Index>(sorted_classes.size()));
    for (std::size_t index = 0; index < sorted_classes.size(); ++index) {
        fitted_classes(static_cast<Eigen::Index>(index)) = sorted_classes[index];
    }

    std::vector<std::unique_ptr<DecisionTreeClassifier>> fitted_trees;
    fitted_trees.reserve(n_estimators_);
    Eigen::VectorXd importances = Eigen::VectorXd::Zero(X.cols());
    for (std::size_t tree_index = 0; tree_index < n_estimators_; ++tree_index) {
        const std::uint64_t tree_seed =
            detail::random_forest_tree_seed(random_state_, tree_index);
        std::mt19937_64 bootstrap_rng(
            detail::random_forest_tree_seed(random_state_, tree_index + n_estimators_));
        auto draw_indices = [&]() {
            if (bootstrap_) {
                return detail::random_forest_bootstrap_indices(
                    static_cast<std::size_t>(X.rows()), draw_count, bootstrap_rng);
            }
            std::vector<std::size_t> all_rows(draw_count);
            std::iota(all_rows.begin(), all_rows.end(), std::size_t{0});
            return all_rows;
        };
        std::vector<std::size_t> indices = draw_indices();
        while (bootstrap_) {
            const bool has_positive_weight = std::any_of(
                indices.begin(), indices.end(), [&](std::size_t row) {
                    return positive_effective_weight[row];
                });
            if (has_positive_weight) {
                break;
            }
            indices = draw_indices();
        }

        Eigen::MatrixXd sampled_X(static_cast<Eigen::Index>(draw_count), X.cols());
        Eigen::VectorXd sampled_y(static_cast<Eigen::Index>(draw_count));
        Eigen::VectorXd sampled_weight(static_cast<Eigen::Index>(draw_count));
        for (std::size_t row = 0; row < draw_count; ++row) {
            const Eigen::Index source = static_cast<Eigen::Index>(indices[row]);
            sampled_X.row(static_cast<Eigen::Index>(row)) = X.row(source);
            sampled_y(static_cast<Eigen::Index>(row)) = y(source);
            sampled_weight(static_cast<Eigen::Index>(row)) = sample_weight(source);
        }

        auto tree = std::make_unique<DecisionTreeClassifier>(
            max_depth_, min_samples_split_, min_samples_leaf_, categorical_features_,
            criterion_, ccp_alpha_, min_impurity_decrease_, feature_count, tree_seed,
            class_weight_, balanced_class_weight_, max_leaf_nodes_, group_categories_);
        tree->fit(sampled_X, sampled_y, sampled_weight);
        importances += tree->feature_importances();
        fitted_trees.push_back(std::move(tree));
    }

    importances /= static_cast<double>(n_estimators_);
    const double importance_sum = importances.sum();
    if (importance_sum > 0.0) {
        importances /= importance_sum;
    }
    trees_.swap(fitted_trees);
    classes_.swap(fitted_classes);
    feature_importances_.swap(importances);
    n_features_ = X.cols();
    fitted_ = true;
}

Eigen::MatrixXd RandomForestClassifier::predict_proba(
    const Eigen::MatrixXd& X) const {
    ML_CHECK_FITTED(fitted_, get_model_type());
    Eigen::MatrixXd probabilities =
        Eigen::MatrixXd::Zero(X.rows(), classes_.size());
    for (const auto& tree : trees_) {
        const Eigen::MatrixXd tree_probabilities = tree->predict_proba(X);
        const Eigen::VectorXd tree_classes = tree->classes();
        for (Eigen::Index tree_class = 0; tree_class < tree_classes.size();
             ++tree_class) {
            const auto forest_class = std::lower_bound(
                classes_.data(), classes_.data() + classes_.size(),
                tree_classes(tree_class));
            const Eigen::Index forest_index =
                static_cast<Eigen::Index>(forest_class - classes_.data());
            probabilities.col(forest_index) +=
                tree_probabilities.col(tree_class);
        }
    }
    probabilities /= static_cast<double>(trees_.size());
    return probabilities;
}

Eigen::VectorXd RandomForestClassifier::predict(const Eigen::MatrixXd& X) const {
    const Eigen::MatrixXd probabilities = predict_proba(X);
    Eigen::VectorXd predictions(X.rows());
    for (Eigen::Index row = 0; row < X.rows(); ++row) {
        Eigen::Index best_class = 0;
        probabilities.row(row).maxCoeff(&best_class);
        predictions(row) = classes_(best_class);
    }
    return predictions;
}

double RandomForestClassifier::score(const Eigen::MatrixXd& X,
                                    const Eigen::VectorXd& y) const {
    ML_CHECK_NOT_EMPTY(y, "y", get_model_type());
    ML_CHECK_XY_SIZE(X.rows(), y.size(), get_model_type());
    ML_CHECK_PARAM(y.allFinite(), "y", "class labels must be finite", get_model_type());
    const Eigen::VectorXd predictions = predict(X);
    Eigen::Index correct = 0;
    for (Eigen::Index row = 0; row < y.size(); ++row) {
        if (predictions(row) == y(row)) {
            ++correct;
        }
    }
    return static_cast<double>(correct) / static_cast<double>(y.size());
}

Eigen::VectorXd RandomForestClassifier::feature_importances() const {
    ML_CHECK_FITTED(fitted_, get_model_type());
    return feature_importances_;
}

std::string RandomForestClassifier::to_string() const {
    std::ostringstream stream;
    stream << "RandomForestClassifier [Fitted: " << (fitted_ ? "true" : "false")
           << ", Trees: " << trees_.size() << '/' << n_estimators_
           << ", Features: " << n_features_ << ", Bootstrap: "
           << (bootstrap_ ? "true" : "false") << ", Sample ratio: "
           << sample_ratio_ << ", Max features: " << max_features_
           << ", Random state: " << random_state_ << ']';
    return stream.str();
}

void RandomForestClassifier::serialize_binary(std::ostream& out) const {
    utils::write_scalar(out, SERIALIZATION_MARKER);
    utils::write_scalar(out, SERIALIZATION_VERSION);
    utils::write_scalar(out, static_cast<std::uint64_t>(n_estimators_));
    utils::write_scalar(out, static_cast<std::int32_t>(max_depth_));
    utils::write_scalar(out, static_cast<std::int32_t>(min_samples_split_));
    utils::write_scalar(out, static_cast<std::int32_t>(min_samples_leaf_));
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
    utils::write_scalar(out, static_cast<std::uint8_t>(bootstrap_));
    utils::write_scalar(out, sample_ratio_);
    utils::write_scalar(out, static_cast<std::uint64_t>(categorical_features_.size()));
    for (const Eigen::Index feature : categorical_features_) {
        utils::write_scalar(out, static_cast<std::int64_t>(feature));
    }
    utils::write_scalar(out, static_cast<std::uint8_t>(fitted_));
    if (fitted_) {
        utils::write_scalar(out, static_cast<std::uint64_t>(n_features_));
        utils::write_scalar(out, static_cast<std::uint64_t>(classes_.size()));
        for (Eigen::Index index = 0; index < classes_.size(); ++index) {
            utils::write_scalar(out, classes_(index));
        }
        for (Eigen::Index index = 0; index < feature_importances_.size(); ++index) {
            utils::write_scalar(out, feature_importances_(index));
        }
        utils::write_scalar(out, static_cast<std::uint64_t>(trees_.size()));
        for (const auto& tree : trees_) {
            tree->serialize_binary(out);
        }
    }
    if (!out) {
        ML_THROW_SERIALIZATION_ERROR("Failed to write random-forest classifier payload",
                                     get_model_type());
    }
}

void RandomForestClassifier::deserialize_binary(std::istream& in) {
    std::uint32_t marker = 0, version = 0;
    std::uint64_t n_estimators = 0, max_features = 0, random_state = 0;
    std::uint64_t class_weight_count = 0, max_leaf_nodes = 0, category_count = 0;
    std::int32_t max_depth = 0, min_samples_split = 0, min_samples_leaf = 0;
    std::uint8_t criterion = 0, balanced = 0, grouped = 0, bootstrap = 0, fitted = 0;
    double ccp_alpha = 0.0, min_impurity_decrease = 0.0, sample_ratio = 0.0;
    read_checked(in, marker);
    read_checked(in, version);
    read_checked(in, n_estimators);
    read_checked(in, max_depth);
    read_checked(in, min_samples_split);
    read_checked(in, min_samples_leaf);
    read_checked(in, criterion);
    read_checked(in, ccp_alpha);
    read_checked(in, min_impurity_decrease);
    read_checked(in, max_features);
    read_checked(in, random_state);
    read_checked(in, balanced);
    read_checked(in, class_weight_count);
    std::map<double, double> class_weight;
    for (std::uint64_t index = 0; index < class_weight_count; ++index) {
        double label = 0.0, weight = 0.0;
        read_checked(in, label);
        read_checked(in, weight);
        if (!std::isfinite(label) || !std::isfinite(weight) || weight < 0.0 ||
            !class_weight.emplace(label, weight).second) {
            ML_THROW_DESERIALIZATION_ERROR("Invalid class weights", get_model_type());
        }
    }
    read_checked(in, max_leaf_nodes);
    read_checked(in, grouped);
    read_checked(in, bootstrap);
    read_checked(in, sample_ratio);
    read_checked(in, category_count);
    std::vector<Eigen::Index> categorical_features;
    if (category_count > categorical_features.max_size() ||
        category_count > static_cast<std::uint64_t>(
                             std::numeric_limits<Eigen::Index>::max())) {
        ML_THROW_DESERIALIZATION_ERROR("Invalid categorical feature count",
                                       get_model_type());
    }
    categorical_features.reserve(static_cast<std::size_t>(category_count));
    for (std::uint64_t index = 0; index < category_count; ++index) {
        std::int64_t feature = 0;
        read_checked(in, feature);
        if (feature < 0 ||
            feature > std::numeric_limits<Eigen::Index>::max() ||
            (!categorical_features.empty() &&
             feature <= categorical_features.back())) {
            ML_THROW_DESERIALIZATION_ERROR("Invalid categorical feature indices",
                                           get_model_type());
        }
        categorical_features.push_back(static_cast<Eigen::Index>(feature));
    }
    read_checked(in, fitted);
    if (marker != SERIALIZATION_MARKER || version != SERIALIZATION_VERSION ||
        n_estimators == 0 ||
        n_estimators > std::numeric_limits<std::size_t>::max() ||
        max_features > std::numeric_limits<std::size_t>::max() ||
        max_leaf_nodes > std::numeric_limits<std::size_t>::max() ||
        criterion > 1 || balanced > 1 || grouped > 1 || bootstrap > 1 ||
        fitted > 1 || !std::isfinite(sample_ratio) || sample_ratio <= 0.0) {
        ML_THROW_DESERIALIZATION_ERROR("Invalid random-forest classifier metadata",
                                       get_model_type());
    }
    DecisionTreeClassifier validation_tree(
        max_depth, min_samples_split, min_samples_leaf, categorical_features,
        criterion == 0 ? SplitCriterion::Gini : SplitCriterion::Entropy, ccp_alpha,
        min_impurity_decrease, static_cast<std::size_t>(max_features), random_state,
        class_weight, balanced == 1, static_cast<std::size_t>(max_leaf_nodes),
        grouped == 1);
    (void)validation_tree;

    Eigen::Index n_features = 0;
    Eigen::VectorXd classes;
    Eigen::VectorXd importances;
    std::vector<std::unique_ptr<DecisionTreeClassifier>> trees;
    if (fitted == 1) {
        std::uint64_t feature_count = 0, class_count = 0, tree_count = 0;
        read_checked(in, feature_count);
        read_checked(in, class_count);
        if (feature_count == 0 || class_count == 0 ||
            feature_count > static_cast<std::uint64_t>(
                                std::numeric_limits<Eigen::Index>::max()) ||
            class_count > static_cast<std::uint64_t>(
                              std::numeric_limits<Eigen::Index>::max()) ||
            (!categorical_features.empty() &&
             static_cast<std::uint64_t>(categorical_features.back()) >= feature_count)) {
            ML_THROW_DESERIALIZATION_ERROR("Invalid random-forest dimensions",
                                           get_model_type());
        }
        n_features = static_cast<Eigen::Index>(feature_count);
        classes.resize(static_cast<Eigen::Index>(class_count));
        for (Eigen::Index index = 0; index < classes.size(); ++index) {
            read_checked(in, classes(index));
            if (!std::isfinite(classes(index)) ||
                (index > 0 && classes(index) <= classes(index - 1))) {
                ML_THROW_DESERIALIZATION_ERROR("Invalid forest classes", get_model_type());
            }
        }
        importances.resize(n_features);
        long double importance_sum = 0.0L;
        for (Eigen::Index index = 0; index < n_features; ++index) {
            read_checked(in, importances(index));
            if (!std::isfinite(importances(index)) || importances(index) < 0.0) {
                ML_THROW_DESERIALIZATION_ERROR("Invalid feature importances",
                                               get_model_type());
            }
            importance_sum += importances(index);
        }
        if (importance_sum != 0.0L &&
            std::abs(importance_sum - 1.0L) > 1e-9L) {
            ML_THROW_DESERIALIZATION_ERROR("Invalid feature importance sum",
                                           get_model_type());
        }
        read_checked(in, tree_count);
        if (tree_count != n_estimators ||
            tree_count > static_cast<std::uint64_t>(trees.max_size())) {
            ML_THROW_DESERIALIZATION_ERROR("Invalid forest tree count", get_model_type());
        }
        trees.reserve(static_cast<std::size_t>(tree_count));
        for (std::uint64_t index = 0; index < tree_count; ++index) {
            auto tree = std::make_unique<DecisionTreeClassifier>();
            tree->deserialize_binary(in);
            if (!tree->is_fitted() ||
                tree->feature_importances().size() != n_features) {
                ML_THROW_DESERIALIZATION_ERROR("Invalid serialized tree",
                                               get_model_type());
            }
            const Eigen::VectorXd tree_classes = tree->classes();
            for (Eigen::Index class_index = 0; class_index < tree_classes.size();
                 ++class_index) {
                if (!std::binary_search(classes.data(),
                                        classes.data() + classes.size(),
                                        tree_classes(class_index))) {
                    ML_THROW_DESERIALIZATION_ERROR("Tree class is absent from forest",
                                                   get_model_type());
                }
            }
            trees.push_back(std::move(tree));
        }
    } else if (n_features != 0) {
        ML_THROW_DESERIALIZATION_ERROR("Unfitted forest contains fitted state",
                                       get_model_type());
    }

    n_estimators_ = static_cast<std::size_t>(n_estimators);
    max_depth_ = max_depth;
    min_samples_split_ = min_samples_split;
    min_samples_leaf_ = min_samples_leaf;
    categorical_features_.swap(categorical_features);
    criterion_ = criterion == 0 ? SplitCriterion::Gini : SplitCriterion::Entropy;
    ccp_alpha_ = ccp_alpha;
    min_impurity_decrease_ = min_impurity_decrease;
    max_features_ = static_cast<std::size_t>(max_features);
    random_state_ = random_state;
    class_weight_.swap(class_weight);
    balanced_class_weight_ = balanced == 1;
    max_leaf_nodes_ = static_cast<std::size_t>(max_leaf_nodes);
    group_categories_ = grouped == 1;
    bootstrap_ = bootstrap == 1;
    sample_ratio_ = sample_ratio;
    n_features_ = n_features;
    fitted_ = fitted == 1;
    classes_.swap(classes);
    feature_importances_.swap(importances);
    trees_.swap(trees);
}

}  // namespace models
