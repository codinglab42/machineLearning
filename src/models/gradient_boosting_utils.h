#ifndef GRADIENT_BOOSTING_UTILS_H
#define GRADIENT_BOOSTING_UTILS_H

#include "exceptions/exception_macros.h"
#include "models/decision_tree_regressor.h"
#include "utils/serializable.h"

#include <cmath>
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
                                   int depth, int split, int leaf, const char* model_type) {
    if (!tree.is_fitted() || tree.n_features() != features ||
        tree.max_depth() != depth || tree.min_samples_split() != split ||
        tree.min_samples_leaf() != leaf || !tree.categorical_features().empty() ||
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
