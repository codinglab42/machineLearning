#ifndef GRADIENT_BOOSTING_UTILS_H
#define GRADIENT_BOOSTING_UTILS_H

#include "exceptions/exception_macros.h"
#include "models/decision_tree_regressor.h"
#include "utils/serializable.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace models {
namespace detail {

template <typename T>
void boosting_read_checked(std::istream& in, T& value, const char* model_type) {
    utils::read_scalar(in, value);
    if (!in) {
        ML_THROW_DESERIALIZATION_ERROR("Truncated gradient boosting payload", model_type);
    }
}

inline void boosting_validate_rate(double rate, const char* model_type) {
    ML_CHECK_PARAM(std::isfinite(rate) && rate > 0.0 && rate <= 1.0,
                   "learning_rate", "must be finite and in (0, 1]", model_type);
}

inline void boosting_validate_xy(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
                                 const char* model_type) {
    ML_CHECK_NOT_EMPTY(X, "X", model_type);
    ML_CHECK_NOT_EMPTY(y, "y", model_type);
    ML_CHECK_XY_SIZE(X.rows(), y.size(), model_type);
    ML_CHECK_PARAM(y.allFinite(), "y", "targets must be finite", model_type);
    ML_CHECK_PARAM(!X.array().isInf().any(), "X",
                   "must not contain infinite values", model_type);
}

inline void boosting_validate_weights(const Eigen::VectorXd& weights, Eigen::Index rows,
                                      const char* model_type) {
    ML_CHECK_PARAM(weights.size() == rows, "sample_weight",
                   "must contain one weight per sample", model_type);
    ML_CHECK_PARAM(weights.allFinite() && (weights.array() >= 0.0).all(),
                   "sample_weight", "must be finite and non-negative", model_type);
}

inline void boosting_validate_categories(const Eigen::MatrixXd& X,
                                         const std::vector<Eigen::Index>& categories,
                                         const char* model_type) {
    for (const auto feature : categories) {
        ML_CHECK_PARAM(feature >= 0 && feature < X.cols(), "categorical_features",
                       "index exceeds the number of features", model_type);
        for (Eigen::Index row = 0; row < X.rows(); ++row) {
            const double value = X(row, feature);
            ML_CHECK_PARAM(std::isnan(value) || (std::isfinite(value) && value == std::floor(value)),
                           "X", "categorical features must hold integer codes", model_type);
        }
    }
}

inline double boosting_finite_double(long double value, const char* context,
                                     const char* model_type);

inline void boosting_validate_stopping(int patience, double tolerance, const char* model_type) {
    ML_CHECK_PARAM(patience >= 0, "n_iter_no_change", "must be non-negative", model_type);
    ML_CHECK_PARAM(std::isfinite(tolerance) && tolerance >= 0.0, "tol",
                   "must be finite and non-negative", model_type);
}

inline void boosting_validate_validation(const Eigen::MatrixXd& X,
                                         const Eigen::MatrixXd* X_val,
                                         const Eigen::VectorXd* y_val,
                                         const Eigen::VectorXd* weights_val,
                                         int patience,
                                         const std::vector<Eigen::Index>& categories,
                                         const char* model_type) {
    ML_CHECK_PARAM((patience > 0) == (X_val != nullptr && y_val != nullptr && weights_val != nullptr),
                   "validation", "validation data are required exactly when early stopping is enabled",
                   model_type);
    if (!X_val) return;
    boosting_validate_xy(*X_val, *y_val, model_type);
    boosting_validate_weights(*weights_val, y_val->size(), model_type);
    ML_CHECK_PARAM(X_val->cols() == X.cols(), "X_val", "feature count must match training", model_type);
    ML_CHECK_PARAM(weights_val->cast<long double>().sum() > 0.0L &&
                       std::isfinite(weights_val->cast<long double>().sum()),
                   "sample_weight_val", "total weight must be positive and finite", model_type);
    boosting_validate_categories(*X_val, categories, model_type);
}

inline double boosting_validation_loss(const Eigen::VectorXd& prediction,
                                        const Eigen::VectorXd& y,
                                        const Eigen::VectorXd& weights,
                                        bool classification, double positive_class,
                                        const char* model_type) {
    long double loss = 0.0L;
    long double total = 0.0L;
    for (Eigen::Index i = 0; i < y.size(); ++i) {
        const long double raw = prediction(i);
        const long double weight = weights(i);
        if (weight == 0.0L) continue;
        if (classification) {
            const long double term = std::max(raw, 0.0L) -
                (y(i) == positive_class ? raw : 0.0L) + std::log1p(std::exp(-std::abs(raw)));
            loss += weight * term;
        } else {
            const long double error = static_cast<long double>(y(i)) - raw;
            loss += weight * error * error * 0.5L;
        }
        total += weight;
        ML_CHECK_PARAM(std::isfinite(loss) && std::isfinite(total), "validation",
                       "loss and total weight must be finite", model_type);
    }
    return boosting_finite_double(loss / total, "validation loss", model_type);
}

inline void boosting_write_categories(std::ostream& out,
                                      const std::vector<Eigen::Index>& categories) {
    utils::write_scalar(out, static_cast<std::uint64_t>(categories.size()));
    for (const auto feature : categories) {
        utils::write_scalar(out, static_cast<std::uint64_t>(feature));
    }
}

inline std::vector<Eigen::Index> boosting_read_categories(std::istream& in,
                                                          std::uint64_t features,
                                                          bool fitted,
                                                          const char* model_type) {
    std::uint64_t count = 0;
    boosting_read_checked(in, count, model_type);
    std::vector<Eigen::Index> categories;
    if (count > categories.max_size() || (fitted && count > features)) {
        ML_THROW_DESERIALIZATION_ERROR("Invalid categorical feature count", model_type);
    }
    for (std::uint64_t i = 0; i < count; ++i) {
        std::uint64_t value = 0;
        boosting_read_checked(in, value, model_type);
        if (value > static_cast<std::uint64_t>(std::numeric_limits<Eigen::Index>::max()) ||
            (fitted && value >= features) ||
            (!categories.empty() && value <= static_cast<std::uint64_t>(categories.back()))) {
            ML_THROW_DESERIALIZATION_ERROR("Invalid categorical feature index", model_type);
        }
        categories.push_back(static_cast<Eigen::Index>(value));
    }
    return categories;
}

inline double boosting_finite_double(long double value, const char* context,
                                     const char* model_type) {
    const double result = static_cast<double>(value);
    ML_CHECK_PARAM(std::isfinite(value) && std::isfinite(result),
                   context, "result must be finite and representable", model_type);
    return result;
}

inline void boosting_update_predictions(Eigen::VectorXd& predictions,
                                         const Eigen::VectorXd& values, double rate,
                                         const char* model_type) {
    ML_CHECK_PARAM(values.allFinite(), "tree", "predictions must be finite", model_type);
    for (Eigen::Index i = 0; i < predictions.size(); ++i) {
        predictions(i) = boosting_finite_double(
            static_cast<long double>(predictions(i)) +
                static_cast<long double>(rate) * values(i),
            "prediction", model_type);
    }
}

inline void boosting_validate_tree(const DecisionTreeRegressor& tree, Eigen::Index features,
                                   int depth, int split, int leaf, const char* model_type,
                                   const std::vector<Eigen::Index>& categories = {}) {
    if (!tree.is_fitted() || tree.n_features() != features ||
        tree.max_depth() != depth || tree.min_samples_split() != split ||
        tree.min_samples_leaf() != leaf || tree.categorical_features() != categories ||
        tree.ccp_alpha() != 0.0 || tree.min_impurity_decrease() != 0.0 ||
        tree.max_features() != 0 || tree.random_state() != 0 ||
        tree.max_leaf_nodes() != 0 || tree.group_categories()) {
        ML_THROW_DESERIALIZATION_ERROR("Inconsistent gradient boosting tree", model_type);
    }
}

inline Eigen::VectorXd boosting_predict_raw(
    const Eigen::MatrixXd& X, bool fitted, Eigen::Index features, double initial, double rate,
    const std::vector<std::unique_ptr<DecisionTreeRegressor>>& trees,
    const char* model_type) {
    ML_CHECK_FITTED(fitted, model_type);
    ML_CHECK_NOT_EMPTY(X, "X", model_type);
    ML_CHECK_FEATURE_DIMENSIONS(X.cols(), features, model_type);
    ML_CHECK_PARAM(!X.array().isInf().any(), "X", "must not contain infinite values", model_type);
    Eigen::VectorXd predictions = Eigen::VectorXd::Constant(X.rows(), initial);
    for (const auto& tree : trees) {
        boosting_update_predictions(predictions, tree->predict(X), rate, model_type);
    }
    return predictions;
}

}  // namespace detail
}  // namespace models

#endif
