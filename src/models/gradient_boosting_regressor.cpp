#include "models/gradient_boosting_regressor.h"

#include "gradient_boosting_utils.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>

namespace models {
namespace {

constexpr std::uint32_t marker = 0x31474252;
constexpr std::uint32_t version = 1;
constexpr const char* model_type = "GradientBoostingRegressor";

}  // namespace

GradientBoostingRegressor::GradientBoostingRegressor(
    std::size_t n_estimators, double learning_rate, int max_depth,
    int min_samples_split, int min_samples_leaf, std::vector<Eigen::Index> categorical_features,
    int n_iter_no_change, double tol)
    : n_estimators_(n_estimators), learning_rate_(learning_rate), max_depth_(max_depth),
      min_samples_split_(min_samples_split), min_samples_leaf_(min_samples_leaf),
      categorical_features_(std::move(categorical_features)),
      n_iter_no_change_(n_iter_no_change), tol_(tol) {
    ML_CHECK_PARAM(n_estimators_ > 0, "n_estimators", "must be >= 1", model_type);
    detail::boosting_validate_rate(learning_rate_, model_type);
    detail::boosting_validate_stopping(n_iter_no_change_, tol_, model_type);
    DecisionTreeRegressor validation(max_depth_, min_samples_split_, min_samples_leaf_,
                                     categorical_features_);
    categorical_features_ = validation.categorical_features();
}

void GradientBoostingRegressor::set_learning_rate(double rate) {
    ML_CHECK_PARAM(!fitted_, "learning_rate", "cannot change after fitting", model_type);
    detail::boosting_validate_rate(rate, model_type);
    learning_rate_ = rate;
}

void GradientBoostingRegressor::set_optimizer(OptimizerType, double) {
    ML_CHECK_PARAM(false, "optimizer", "is not used by gradient boosting", model_type);
}

void GradientBoostingRegressor::fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y) {
    ML_CHECK_NOT_EMPTY(y, "y", model_type);
    fit(X, y, Eigen::VectorXd::Ones(y.size()));
}

void GradientBoostingRegressor::fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
                                    const Eigen::VectorXd& weights) {
    fit_impl(X, y, weights, nullptr, nullptr, nullptr);
}

void GradientBoostingRegressor::fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
                                    const Eigen::MatrixXd& X_val, const Eigen::VectorXd& y_val) {
    fit(X, y, Eigen::VectorXd::Ones(y.size()), X_val, y_val, Eigen::VectorXd::Ones(y_val.size()));
}

void GradientBoostingRegressor::fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
                                    const Eigen::VectorXd& weights, const Eigen::MatrixXd& X_val,
                                    const Eigen::VectorXd& y_val) {
    fit(X, y, weights, X_val, y_val, Eigen::VectorXd::Ones(y_val.size()));
}

void GradientBoostingRegressor::fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
                                    const Eigen::VectorXd& weights, const Eigen::MatrixXd& X_val,
                                    const Eigen::VectorXd& y_val, const Eigen::VectorXd& weights_val) {
    fit_impl(X, y, weights, &X_val, &y_val, &weights_val);
}

void GradientBoostingRegressor::fit_impl(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
                                         const Eigen::VectorXd& weights, const Eigen::MatrixXd* X_val,
                                         const Eigen::VectorXd* y_val, const Eigen::VectorXd* weights_val) {
    detail::boosting_validate_xy(X, y, model_type);
    detail::boosting_validate_weights(weights, y.size(), model_type);
    detail::boosting_validate_categories(X, categorical_features_, model_type);
    detail::boosting_validate_validation(X, X_val, y_val, weights_val, n_iter_no_change_,
                                          categorical_features_, model_type);

    long double total = 0.0L;
    long double mean = 0.0L;
    for (Eigen::Index i = 0; i < y.size(); ++i) {
        if (weights(i) == 0.0) continue;
        const long double next = total + static_cast<long double>(weights(i));
        ML_CHECK_PARAM(std::isfinite(next), "sample_weight",
                       "total weight must be representable", model_type);
        const long double delta = static_cast<long double>(y(i)) - mean;
        mean += delta * (static_cast<long double>(weights(i)) / next);
        ML_CHECK_PARAM(std::isfinite(mean), "y", "weighted mean must be finite", model_type);
        total = next;
    }
    ML_CHECK_PARAM(total > 0.0L, "sample_weight", "sum must be positive", model_type);
    const double initial = detail::boosting_finite_double(mean, "y", model_type);
    Eigen::VectorXd predictions = Eigen::VectorXd::Constant(y.size(), initial);
    Eigen::VectorXd validation_predictions;
    double best_loss = 0.0;
    std::size_t best_stage = 0;
    int stale = 0;
    if (X_val) {
        validation_predictions = Eigen::VectorXd::Constant(y_val->size(), initial);
        best_loss = detail::boosting_validation_loss(validation_predictions, *y_val, *weights_val,
                                                      false, 0.0, model_type);
    }
    std::vector<std::unique_ptr<DecisionTreeRegressor>> trees;
    ML_CHECK_PARAM(n_estimators_ <= trees.max_size(), "n_estimators",
                   "exceeds available container size", model_type);
    for (std::size_t i = 0; i < n_estimators_; ++i) {
        Eigen::VectorXd residuals(y.size());
        for (Eigen::Index row = 0; row < y.size(); ++row) {
            residuals(row) = detail::boosting_finite_double(
                static_cast<long double>(y(row)) - predictions(row), "residual", model_type);
        }
        auto tree = std::make_unique<DecisionTreeRegressor>(
            max_depth_, min_samples_split_, min_samples_leaf_, categorical_features_);
        tree->fit(X, residuals, weights);
        detail::boosting_update_predictions(predictions, tree->predict(X), learning_rate_, model_type);
        if (X_val) {
            detail::boosting_update_predictions(validation_predictions, tree->predict(*X_val),
                                                 learning_rate_, model_type);
        }
        trees.push_back(std::move(tree));
        if (X_val) {
            const double loss = detail::boosting_validation_loss(validation_predictions, *y_val,
                                                                  *weights_val, false, 0.0, model_type);
            if (loss < best_loss - tol_) {
                best_loss = loss;
                best_stage = trees.size();
                stale = 0;
            } else if (++stale >= n_iter_no_change_) {
                break;
            }
        }
    }
    if (X_val) trees.resize(best_stage);
    trees_.swap(trees);
    initial_prediction_ = initial;
    n_features_ = X.cols();
    fitted_ = true;
}

Eigen::VectorXd GradientBoostingRegressor::predict(const Eigen::MatrixXd& X) const {
    if (fitted_ && X.cols() == n_features_) {
        detail::boosting_validate_categories(X, categorical_features_, model_type);
    }
    return detail::boosting_predict_raw(X, fitted_, n_features_, initial_prediction_,
                                        learning_rate_, trees_, model_type);
}

double GradientBoostingRegressor::score(const Eigen::MatrixXd& X,
                                        const Eigen::VectorXd& y) const {
    detail::boosting_validate_xy(X, y, model_type);
    const Eigen::VectorXd predictions = predict(X);
    if (y.size() < 2) return std::numeric_limits<double>::quiet_NaN();
    long double mean = 0.0L;
    for (Eigen::Index i = 0; i < y.size(); ++i) {
        mean += (static_cast<long double>(y(i)) - mean) / (i + 1);
        ML_CHECK_PARAM(std::isfinite(mean), "y", "mean must be finite", model_type);
    }
    long double total = 0.0L, residual = 0.0L;
    for (Eigen::Index i = 0; i < y.size(); ++i) {
        const long double centered = static_cast<long double>(y(i)) - mean;
        const long double error = static_cast<long double>(y(i)) - predictions(i);
        total += centered * centered;
        residual += error * error;
        ML_CHECK_PARAM(std::isfinite(total) && std::isfinite(residual),
                       "y", "score statistics must be finite", model_type);
    }
    if (total == 0.0L) return residual == 0.0L ? 1.0 : 0.0;
    return detail::boosting_finite_double(1.0L - residual / total, "score", model_type);
}

std::string GradientBoostingRegressor::to_string() const {
    std::ostringstream out;
    out << model_type << "(n_estimators=" << n_estimators_
        << ", learning_rate=" << learning_rate_ << ", max_depth=" << max_depth_
        << ", fitted=" << (fitted_ ? "true" : "false") << ")";
    return out.str();
}

void GradientBoostingRegressor::serialize_binary(std::ostream& out) const {
    utils::write_scalar(out, marker);
    const bool extended = !categorical_features_.empty() || n_iter_no_change_ != 0 || tol_ != 0.0;
    utils::write_scalar(out, extended ? version + 1 : version);
    utils::write_scalar(out, static_cast<std::uint64_t>(n_estimators_));
    utils::write_scalar(out, learning_rate_);
    utils::write_scalar(out, static_cast<std::int32_t>(max_depth_));
    utils::write_scalar(out, static_cast<std::int32_t>(min_samples_split_));
    utils::write_scalar(out, static_cast<std::int32_t>(min_samples_leaf_));
    utils::write_scalar(out, static_cast<std::uint8_t>(fitted_));
    utils::write_scalar(out, static_cast<std::uint64_t>(n_features_));
    utils::write_scalar(out, initial_prediction_);
    if (extended) {
        utils::write_scalar(out, static_cast<std::int32_t>(n_iter_no_change_));
        utils::write_scalar(out, tol_);
        detail::boosting_write_categories(out, categorical_features_);
    }
    utils::write_scalar(out, static_cast<std::uint64_t>(trees_.size()));
    for (const auto& tree : trees_) tree->serialize_binary(out);
    if (!out) ML_THROW_SERIALIZATION_ERROR("Failed to write gradient boosting payload", model_type);
}

void GradientBoostingRegressor::deserialize_binary(std::istream& in) {
    std::uint32_t input_marker = 0, input_version = 0;
    std::uint64_t count = 0, features = 0, tree_count = 0;
    std::int32_t depth = 0, split = 0, leaf = 0;
    std::uint8_t fitted = 0;
    double rate = 0.0, initial = 0.0;
    detail::boosting_read_checked(in, input_marker, model_type);
    detail::boosting_read_checked(in, input_version, model_type);
    detail::boosting_read_checked(in, count, model_type);
    detail::boosting_read_checked(in, rate, model_type);
    detail::boosting_read_checked(in, depth, model_type);
    detail::boosting_read_checked(in, split, model_type);
    detail::boosting_read_checked(in, leaf, model_type);
    detail::boosting_read_checked(in, fitted, model_type);
    detail::boosting_read_checked(in, features, model_type);
    detail::boosting_read_checked(in, initial, model_type);
    std::vector<Eigen::Index> categories;
    std::int32_t patience = 0;
    double tolerance = 0.0;
    if (input_version == version + 1) {
        detail::boosting_read_checked(in, patience, model_type);
        detail::boosting_read_checked(in, tolerance, model_type);
        categories = detail::boosting_read_categories(in, features, fitted == 1, model_type);
    }
    detail::boosting_read_checked(in, tree_count, model_type);
    if (input_marker != marker || (input_version != version && input_version != version + 1) || count == 0 ||
        count > std::numeric_limits<std::size_t>::max() || fitted > 1 ||
        features > static_cast<std::uint64_t>(std::numeric_limits<Eigen::Index>::max()) ||
        !std::isfinite(initial) || patience < 0 || !std::isfinite(tolerance) || tolerance < 0.0 ||
        (fitted == 0 && (features != 0 || initial != 0.0 || tree_count != 0)) ||
        (fitted == 1 && (features == 0 || tree_count > count ||
                         (patience == 0 && tree_count != count)))) {
        ML_THROW_DESERIALIZATION_ERROR("Invalid gradient boosting metadata", model_type);
    }
    GradientBoostingRegressor candidate(static_cast<std::size_t>(count), rate, depth, split, leaf,
                                        categories, patience, tolerance);
    if (tree_count > candidate.trees_.max_size()) {
        ML_THROW_DESERIALIZATION_ERROR("Invalid gradient boosting tree count", model_type);
    }
    for (std::uint64_t i = 0; i < tree_count; ++i) {
        auto tree = std::make_unique<DecisionTreeRegressor>();
        tree->deserialize_binary(in);
        detail::boosting_validate_tree(*tree, static_cast<Eigen::Index>(features),
                                      depth, split, leaf, model_type, categories);
        candidate.trees_.push_back(std::move(tree));
    }
    n_estimators_ = candidate.n_estimators_;
    learning_rate_ = rate;
    max_depth_ = depth;
    min_samples_split_ = split;
    min_samples_leaf_ = leaf;
    categorical_features_.swap(candidate.categorical_features_);
    n_iter_no_change_ = patience;
    tol_ = tolerance;
    fitted_ = fitted == 1;
    n_features_ = static_cast<Eigen::Index>(features);
    initial_prediction_ = initial;
    trees_.swap(candidate.trees_);
}

}  // namespace models
