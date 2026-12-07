#include "models/random_forest_regressor.h"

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

constexpr std::uint32_t SERIALIZATION_MARKER = 0x31465252;
constexpr std::uint32_t SERIALIZATION_VERSION = 2;

template <typename T>
void read_checked(std::istream& in, T& value) {
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!in) {
        ML_THROW_DESERIALIZATION_ERROR("Truncated random-forest regressor payload",
                                       "RandomForestRegressor");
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
    ML_CHECK_PARAM(y.allFinite(), "y", "targets must be finite", model_type);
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

RandomForestRegressor::RandomForestRegressor(
    std::size_t n_estimators, int max_depth, int min_samples_split,
    int min_samples_leaf, std::vector<Eigen::Index> categorical_features,
    double ccp_alpha, double min_impurity_decrease, std::size_t max_features,
    std::uint64_t random_state, std::size_t max_leaf_nodes,
    bool group_categories, bool bootstrap,     double sample_ratio, int n_jobs, bool oob_score)
    : n_estimators_(n_estimators),
      max_depth_(max_depth),
      min_samples_split_(min_samples_split),
      min_samples_leaf_(min_samples_leaf),
      categorical_features_(std::move(categorical_features)),
      ccp_alpha_(ccp_alpha),
      min_impurity_decrease_(min_impurity_decrease),
      max_features_(max_features),
      random_state_(random_state),
      max_leaf_nodes_(max_leaf_nodes),
      group_categories_(group_categories),
      bootstrap_(bootstrap),
      sample_ratio_(sample_ratio),
      n_jobs_(n_jobs),
      oob_score_enabled_(oob_score) {
    ML_CHECK_PARAM(n_estimators_ > 0, "n_estimators", "must be >= 1",
                   get_model_type());
    ML_CHECK_PARAM(std::isfinite(sample_ratio_) && sample_ratio_ > 0.0,
                   "sample_ratio", "must be finite and > 0", get_model_type());
    ML_CHECK_PARAM(n_jobs_ == -1 || n_jobs_ >= 1, "n_jobs",
                   "must be -1 or >= 1", get_model_type());
    ML_CHECK_PARAM(!oob_score_enabled_ || bootstrap_, "oob_score",
                   "requires bootstrap=True", get_model_type());
    DecisionTreeRegressor validation_tree(
        max_depth_, min_samples_split_, min_samples_leaf_, categorical_features_,
        ccp_alpha_, min_impurity_decrease_, max_features_, random_state_,
        max_leaf_nodes_, group_categories_);
    (void)validation_tree;
    std::sort(categorical_features_.begin(), categorical_features_.end());
}

void RandomForestRegressor::fit(const Eigen::MatrixXd& X,
                                const Eigen::VectorXd& y) {
    ML_CHECK_NOT_EMPTY(y, "y", get_model_type());
    fit(X, y, Eigen::VectorXd::Ones(y.size()));
}

void RandomForestRegressor::fit(const Eigen::MatrixXd& X,
                                const Eigen::VectorXd& y,
                                const Eigen::VectorXd& sample_weight) {
    validate_training_data(X, y, sample_weight, categorical_features_,
                           get_model_type());
    std::vector<bool> positive_weight_rows(static_cast<std::size_t>(y.size()));
    bool has_positive_weight = false;
    std::size_t positive_weight_count = 0;
    for (Eigen::Index row = 0; row < y.size(); ++row) {
        positive_weight_rows[static_cast<std::size_t>(row)] =
            sample_weight(row) > 0.0;
        positive_weight_count +=
            positive_weight_rows[static_cast<std::size_t>(row)] ? 1 : 0;
        has_positive_weight =
            has_positive_weight || positive_weight_rows[static_cast<std::size_t>(row)];
    }
    ML_CHECK_PARAM(has_positive_weight, "sample_weight",
                   "effective sample weights must have a positive sum",
                   get_model_type());
    const bool minority_is_positive =
        positive_weight_count <=
        static_cast<std::size_t>(y.size()) - positive_weight_count;
    std::vector<std::size_t> minority_rows;
    if (positive_weight_count < static_cast<std::size_t>(y.size())) {
        minority_rows.reserve(std::min(
            positive_weight_count,
            static_cast<std::size_t>(y.size()) - positive_weight_count));
        for (std::size_t row = 0; row < positive_weight_rows.size(); ++row) {
            if (positive_weight_rows[row] == minority_is_positive) {
                minority_rows.push_back(row);
            }
        }
    }
    const std::size_t draw_count =
        bootstrap_ ? bootstrap_sample_count(X.rows(), sample_ratio_, get_model_type())
                   : static_cast<std::size_t>(X.rows());
    const std::size_t feature_count =
        detail::random_forest_max_features(max_features_,
                                           static_cast<std::size_t>(X.cols()), false);

    std::vector<std::unique_ptr<DecisionTreeRegressor>> fitted_trees(n_estimators_);
    std::vector<std::vector<bool>> in_bag_masks;
    if (oob_score_enabled_) {
        in_bag_masks.resize(n_estimators_);
    }
    detail::random_forest_parallel_for(
        n_estimators_, n_jobs_, [&](std::size_t tree_index) {
        const std::uint64_t tree_seed =
            detail::random_forest_tree_seed(random_state_, tree_index);
        std::mt19937_64 bootstrap_rng(
            detail::random_forest_tree_seed(random_state_, tree_index + n_estimators_));
        auto draw_indices = [&]() {
            if (bootstrap_) {
                if (positive_weight_count < static_cast<std::size_t>(X.rows())) {
                    return detail::random_forest_conditional_bootstrap_indices(
                        positive_weight_rows, positive_weight_count, draw_count,
                        minority_rows, minority_is_positive, bootstrap_rng);
                }
                return detail::random_forest_bootstrap_indices(
                    static_cast<std::size_t>(X.rows()), draw_count, bootstrap_rng);
            }
            std::vector<std::size_t> all_rows(draw_count);
            std::iota(all_rows.begin(), all_rows.end(), std::size_t{0});
            return all_rows;
        };
        std::vector<std::size_t> indices = draw_indices();
        if (oob_score_enabled_) {
            auto& in_bag = in_bag_masks[tree_index];
            in_bag.assign(static_cast<std::size_t>(X.rows()), false);
            for (const std::size_t row : indices) {
                in_bag[row] = true;
            }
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

        auto tree = std::make_unique<DecisionTreeRegressor>(
            max_depth_, min_samples_split_, min_samples_leaf_, categorical_features_,
            ccp_alpha_, min_impurity_decrease_, feature_count, tree_seed,
            max_leaf_nodes_, group_categories_);
        tree->fit(sampled_X, sampled_y, sampled_weight);
        fitted_trees[tree_index] = std::move(tree);
    });

    Eigen::VectorXd importances = Eigen::VectorXd::Zero(X.cols());
    for (const auto& tree : fitted_trees) {
        importances += tree->feature_importances();
    }
    importances /= static_cast<double>(n_estimators_);
    const double importance_sum = importances.sum();
    if (importance_sum > 0.0) {
        importances /= importance_sum;
    }
    Eigen::VectorXd oob_predictions;
    std::vector<std::uint64_t> oob_counts;
    double oob_score = std::numeric_limits<double>::quiet_NaN();
    if (oob_score_enabled_) {
        oob_predictions = Eigen::VectorXd::Zero(X.rows());
        oob_counts.assign(static_cast<std::size_t>(X.rows()), 0);
        for (std::size_t tree_index = 0; tree_index < n_estimators_; ++tree_index) {
            const auto& in_bag = in_bag_masks[tree_index];
            std::vector<std::size_t> rows;
            rows.reserve(static_cast<std::size_t>(X.rows()));
            for (std::size_t row = 0; row < in_bag.size(); ++row) {
                if (!in_bag[row]) {
                    rows.push_back(row);
                }
            }
            if (rows.empty()) {
                continue;
            }
            Eigen::MatrixXd oob_X(static_cast<Eigen::Index>(rows.size()), X.cols());
            for (std::size_t index = 0; index < rows.size(); ++index) {
                oob_X.row(static_cast<Eigen::Index>(index)) =
                    X.row(static_cast<Eigen::Index>(rows[index]));
            }
            const Eigen::VectorXd tree_predictions =
                fitted_trees[tree_index]->predict(oob_X);
            for (std::size_t index = 0; index < rows.size(); ++index) {
                const std::size_t row = rows[index];
                oob_predictions(static_cast<Eigen::Index>(row)) +=
                    tree_predictions(static_cast<Eigen::Index>(index));
                ++oob_counts[row];
            }
        }
        std::vector<Eigen::Index> covered_rows;
        covered_rows.reserve(static_cast<std::size_t>(X.rows()));
        for (Eigen::Index row = 0; row < X.rows(); ++row) {
            const std::uint64_t count = oob_counts[static_cast<std::size_t>(row)];
            if (count == 0) {
                oob_predictions(row) = std::numeric_limits<double>::quiet_NaN();
            } else {
                oob_predictions(row) /= static_cast<double>(count);
                covered_rows.push_back(row);
            }
        }
        if (covered_rows.size() >= 2) {
            long double target_sum = 0.0L;
            for (const Eigen::Index row : covered_rows) {
                target_sum += static_cast<long double>(y(row));
            }
            const long double target_mean =
                target_sum / static_cast<long double>(covered_rows.size());
            long double total = 0.0L;
            long double residual = 0.0L;
            for (const Eigen::Index row : covered_rows) {
                const long double centered =
                    static_cast<long double>(y(row)) - target_mean;
                const long double error = static_cast<long double>(y(row)) -
                                          oob_predictions(row);
                total += centered * centered;
                residual += error * error;
            }
            oob_score = total == 0.0L
                            ? (residual == 0.0L ? 1.0 : 0.0)
                            : static_cast<double>(1.0L - residual / total);
        }
    }
    trees_.swap(fitted_trees);
    feature_importances_.swap(importances);
    oob_prediction_.swap(oob_predictions);
    oob_counts_.swap(oob_counts);
    oob_score_ = oob_score;
    n_features_ = X.cols();
    fitted_ = true;
}

Eigen::VectorXd RandomForestRegressor::predict(const Eigen::MatrixXd& X) const {
    ML_CHECK_FITTED(fitted_, get_model_type());
    ML_CHECK_NOT_EMPTY(X, "X", get_model_type());
    ML_CHECK_FEATURE_DIMENSIONS(X.cols(), n_features_, get_model_type());
    ML_CHECK_PARAM(!X.array().isInf().any(), "X",
                   "must not contain infinite values", get_model_type());
    Eigen::VectorXd predictions = Eigen::VectorXd::Zero(X.rows());
    for (const auto& tree : trees_) {
        predictions += tree->predict(X);
    }
    predictions /= static_cast<double>(trees_.size());
    return predictions;
}

double RandomForestRegressor::score(const Eigen::MatrixXd& X,
                                   const Eigen::VectorXd& y) const {
    ML_CHECK_NOT_EMPTY(y, "y", get_model_type());
    ML_CHECK_XY_SIZE(X.rows(), y.size(), get_model_type());
    ML_CHECK_PARAM(y.allFinite(), "y", "targets must be finite", get_model_type());
    const Eigen::VectorXd predictions = predict(X);
    if (y.size() < 2) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    long double sum = 0.0L;
    for (Eigen::Index row = 0; row < y.size(); ++row) {
        sum += static_cast<long double>(y(row));
    }
    const long double mean = sum / static_cast<long double>(y.size());
    long double total = 0.0L;
    long double residual = 0.0L;
    for (Eigen::Index row = 0; row < y.size(); ++row) {
        const long double centered = static_cast<long double>(y(row)) - mean;
        const long double error =
            static_cast<long double>(y(row)) - predictions(row);
        total += centered * centered;
        residual += error * error;
    }
    if (total == 0.0L) {
        return residual == 0.0L ? 1.0 : 0.0;
    }
    const double result = static_cast<double>(1.0L - residual / total);
    ML_CHECK_PARAM(std::isfinite(result), "y",
                   "R2 score exceeds representable range", get_model_type());
    return result;
}

Eigen::VectorXd RandomForestRegressor::oob_prediction() const {
    ML_CHECK_FITTED(fitted_, get_model_type());
    ML_CHECK_PARAM(oob_score_enabled_, "oob_score",
                   "must be enabled during construction", get_model_type());
    return oob_prediction_;
}

double RandomForestRegressor::oob_score() const {
    ML_CHECK_FITTED(fitted_, get_model_type());
    ML_CHECK_PARAM(oob_score_enabled_, "oob_score",
                   "must be enabled during construction", get_model_type());
    return oob_score_;
}

Eigen::VectorXd RandomForestRegressor::feature_importances() const {
    ML_CHECK_FITTED(fitted_, get_model_type());
    return feature_importances_;
}

std::string RandomForestRegressor::to_string() const {
    std::ostringstream stream;
    stream << "RandomForestRegressor [Fitted: " << (fitted_ ? "true" : "false")
           << ", Trees: " << trees_.size() << '/' << n_estimators_
           << ", Features: " << n_features_ << ", Bootstrap: "
           << (bootstrap_ ? "true" : "false") << ", Sample ratio: "
           << sample_ratio_ << ", Max features: " << max_features_
           << ", Jobs: " << n_jobs_ << ", OOB: "
           << (oob_score_enabled_ ? "true" : "false")
           << ", Random state: " << random_state_ << ']';
    return stream.str();
}

void RandomForestRegressor::serialize_binary(std::ostream& out) const {
    utils::write_scalar(out, SERIALIZATION_MARKER);
    utils::write_scalar(out, SERIALIZATION_VERSION);
    utils::write_scalar(out, static_cast<std::uint64_t>(n_estimators_));
    utils::write_scalar(out, static_cast<std::int32_t>(max_depth_));
    utils::write_scalar(out, static_cast<std::int32_t>(min_samples_split_));
    utils::write_scalar(out, static_cast<std::int32_t>(min_samples_leaf_));
    utils::write_scalar(out, ccp_alpha_);
    utils::write_scalar(out, min_impurity_decrease_);
    utils::write_scalar(out, static_cast<std::uint64_t>(max_features_));
    utils::write_scalar(out, random_state_);
    utils::write_scalar(out, static_cast<std::uint64_t>(max_leaf_nodes_));
    utils::write_scalar(out, static_cast<std::uint8_t>(group_categories_));
    utils::write_scalar(out, static_cast<std::uint8_t>(bootstrap_));
    utils::write_scalar(out, sample_ratio_);
    utils::write_scalar(out, static_cast<std::int32_t>(n_jobs_));
    utils::write_scalar(out, static_cast<std::uint8_t>(oob_score_enabled_));
    utils::write_scalar(out, static_cast<std::uint64_t>(categorical_features_.size()));
    for (const Eigen::Index feature : categorical_features_) {
        utils::write_scalar(out, static_cast<std::int64_t>(feature));
    }
    utils::write_scalar(out, static_cast<std::uint8_t>(fitted_));
    if (fitted_) {
        utils::write_scalar(out, static_cast<std::uint64_t>(n_features_));
        for (Eigen::Index index = 0; index < feature_importances_.size(); ++index) {
            utils::write_scalar(out, feature_importances_(index));
        }
        if (oob_score_enabled_) {
            utils::write_scalar(out, oob_score_);
            utils::write_scalar(out, static_cast<std::uint64_t>(oob_counts_.size()));
            for (const std::uint64_t count : oob_counts_) {
                utils::write_scalar(out, count);
            }
            for (Eigen::Index index = 0; index < oob_prediction_.size(); ++index) {
                utils::write_scalar(out, oob_prediction_(index));
            }
        }
        utils::write_scalar(out, static_cast<std::uint64_t>(trees_.size()));
        for (const auto& tree : trees_) {
            tree->serialize_binary(out);
        }
    }
    if (!out) {
        ML_THROW_SERIALIZATION_ERROR("Failed to write random-forest regressor payload",
                                     get_model_type());
    }
}

void RandomForestRegressor::deserialize_binary(std::istream& in) {
    std::uint32_t marker = 0, version = 0;
    std::uint64_t n_estimators = 0, max_features = 0, random_state = 0;
    std::uint64_t max_leaf_nodes = 0, category_count = 0;
    std::int32_t max_depth = 0, min_samples_split = 0, min_samples_leaf = 0;
    std::int32_t n_jobs = 1;
    std::uint8_t grouped = 0, bootstrap = 0, fitted = 0, oob_enabled = 0;
    double ccp_alpha = 0.0, min_impurity_decrease = 0.0, sample_ratio = 0.0;
    read_checked(in, marker);
    read_checked(in, version);
    read_checked(in, n_estimators);
    read_checked(in, max_depth);
    read_checked(in, min_samples_split);
    read_checked(in, min_samples_leaf);
    read_checked(in, ccp_alpha);
    read_checked(in, min_impurity_decrease);
    read_checked(in, max_features);
    read_checked(in, random_state);
    read_checked(in, max_leaf_nodes);
    read_checked(in, grouped);
    read_checked(in, bootstrap);
    read_checked(in, sample_ratio);
    if (version >= 2) {
        read_checked(in, n_jobs);
        read_checked(in, oob_enabled);
    }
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
    if (marker != SERIALIZATION_MARKER ||
        (version != 1 && version != SERIALIZATION_VERSION) ||
        n_estimators == 0 ||
        n_estimators > std::numeric_limits<std::size_t>::max() ||
        max_features > std::numeric_limits<std::size_t>::max() ||
        max_leaf_nodes > std::numeric_limits<std::size_t>::max() ||
        grouped > 1 || bootstrap > 1 || fitted > 1 || oob_enabled > 1 ||
        (n_jobs != -1 && n_jobs < 1) ||
        (oob_enabled == 1 && bootstrap == 0) ||
        !std::isfinite(sample_ratio) || sample_ratio <= 0.0) {
        ML_THROW_DESERIALIZATION_ERROR("Invalid random-forest regressor metadata",
                                       get_model_type());
    }
    DecisionTreeRegressor validation_tree(
        max_depth, min_samples_split, min_samples_leaf, categorical_features,
        ccp_alpha, min_impurity_decrease, static_cast<std::size_t>(max_features),
        random_state, static_cast<std::size_t>(max_leaf_nodes), grouped == 1);
    (void)validation_tree;

    Eigen::Index n_features = 0;
    Eigen::VectorXd importances;
    Eigen::VectorXd oob_predictions;
    std::vector<std::uint64_t> oob_counts;
    double oob_score = std::numeric_limits<double>::quiet_NaN();
    std::vector<std::unique_ptr<DecisionTreeRegressor>> trees;
    if (fitted == 1) {
        std::uint64_t feature_count = 0, tree_count = 0;
        read_checked(in, feature_count);
        if (feature_count == 0 ||
            feature_count > static_cast<std::uint64_t>(
                                std::numeric_limits<Eigen::Index>::max()) ||
            (!categorical_features.empty() &&
             static_cast<std::uint64_t>(categorical_features.back()) >= feature_count)) {
            ML_THROW_DESERIALIZATION_ERROR("Invalid random-forest dimensions",
                                           get_model_type());
        }
        n_features = static_cast<Eigen::Index>(feature_count);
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
        if (oob_enabled == 1) {
            std::uint64_t oob_rows = 0;
            read_checked(in, oob_score);
            read_checked(in, oob_rows);
            if ((!std::isfinite(oob_score) && !std::isnan(oob_score)) ||
                oob_rows == 0 ||
                oob_rows > static_cast<std::uint64_t>(
                               std::numeric_limits<Eigen::Index>::max())) {
                ML_THROW_DESERIALIZATION_ERROR("Invalid OOB metadata",
                                               get_model_type());
            }
            oob_counts.resize(static_cast<std::size_t>(oob_rows));
            oob_predictions.resize(static_cast<Eigen::Index>(oob_rows));
            bool has_covered_row = false;
            for (std::uint64_t& count : oob_counts) {
                read_checked(in, count);
                if (count > n_estimators) {
                    ML_THROW_DESERIALIZATION_ERROR("Invalid OOB vote count",
                                                   get_model_type());
                }
                has_covered_row = has_covered_row || count > 0;
            }
            for (Eigen::Index row = 0; row < oob_predictions.size(); ++row) {
                read_checked(in, oob_predictions(row));
                if (oob_counts[static_cast<std::size_t>(row)] == 0) {
                    if (!std::isnan(oob_predictions(row))) {
                        ML_THROW_DESERIALIZATION_ERROR(
                            "Invalid uncovered OOB prediction", get_model_type());
                    }
                } else if (!std::isfinite(oob_predictions(row))) {
                    ML_THROW_DESERIALIZATION_ERROR("Invalid OOB prediction",
                                                   get_model_type());
                }
            }
            if (!has_covered_row && !std::isnan(oob_score)) {
                ML_THROW_DESERIALIZATION_ERROR("Inconsistent OOB score",
                                               get_model_type());
            }
        }
        read_checked(in, tree_count);
        if (tree_count != n_estimators ||
            tree_count > static_cast<std::uint64_t>(trees.max_size())) {
            ML_THROW_DESERIALIZATION_ERROR("Invalid forest tree count", get_model_type());
        }
        trees.reserve(static_cast<std::size_t>(tree_count));
        for (std::uint64_t index = 0; index < tree_count; ++index) {
            auto tree = std::make_unique<DecisionTreeRegressor>();
            tree->deserialize_binary(in);
            if (!tree->is_fitted() ||
                tree->feature_importances().size() != n_features) {
                ML_THROW_DESERIALIZATION_ERROR("Invalid serialized tree",
                                               get_model_type());
            }
            trees.push_back(std::move(tree));
        }
    }

    n_estimators_ = static_cast<std::size_t>(n_estimators);
    max_depth_ = max_depth;
    min_samples_split_ = min_samples_split;
    min_samples_leaf_ = min_samples_leaf;
    categorical_features_.swap(categorical_features);
    ccp_alpha_ = ccp_alpha;
    min_impurity_decrease_ = min_impurity_decrease;
    max_features_ = static_cast<std::size_t>(max_features);
    random_state_ = random_state;
    max_leaf_nodes_ = static_cast<std::size_t>(max_leaf_nodes);
    group_categories_ = grouped == 1;
    bootstrap_ = bootstrap == 1;
    sample_ratio_ = sample_ratio;
    n_jobs_ = version >= 2 ? n_jobs : 1;
    oob_score_enabled_ = version >= 2 && oob_enabled == 1;
    n_features_ = n_features;
    fitted_ = fitted == 1;
    feature_importances_.swap(importances);
    oob_prediction_.swap(oob_predictions);
    oob_counts_.swap(oob_counts);
    oob_score_ = oob_score;
    trees_.swap(trees);
}

}  // namespace models
