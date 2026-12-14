#include "models/gradient_boosting_classifier.h"

#include "gradient_boosting_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>

namespace models {
namespace {

constexpr std::uint32_t marker = 0x31474243;
constexpr std::uint32_t version = 1;
constexpr const char* model_type = "GradientBoostingClassifier";

double sigmoid(double value) {
    if (value >= 0.0) return 1.0 / (1.0 + std::exp(-value));
    const double exponent = std::exp(value);
    return exponent / (1.0 + exponent);
}

}  // namespace

GradientBoostingClassifier::GradientBoostingClassifier(
    std::size_t n_estimators, double learning_rate, int max_depth,
    int min_samples_split, int min_samples_leaf)
    : n_estimators_(n_estimators), learning_rate_(learning_rate), max_depth_(max_depth),
      min_samples_split_(min_samples_split), min_samples_leaf_(min_samples_leaf) {
    ML_CHECK_PARAM(n_estimators_ > 0, "n_estimators", "must be >= 1", model_type);
    detail::boosting_validate_rate(learning_rate_, model_type);
    DecisionTreeRegressor validation(max_depth_, min_samples_split_, min_samples_leaf_);
    (void)validation;
}

void GradientBoostingClassifier::set_learning_rate(double rate) {
    ML_CHECK_PARAM(!fitted_, "learning_rate", "cannot change after fitting", model_type);
    detail::boosting_validate_rate(rate, model_type);
    learning_rate_ = rate;
}

void GradientBoostingClassifier::set_optimizer(OptimizerType, double) {
    ML_CHECK_PARAM(false, "optimizer", "is not used by gradient boosting", model_type);
}

void GradientBoostingClassifier::fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y) {
    ML_CHECK_NOT_EMPTY(y, "y", model_type);
    fit(X, y, Eigen::VectorXd::Ones(y.size()));
}

void GradientBoostingClassifier::fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
                                     const Eigen::VectorXd& weights) {
    detail::boosting_validate_xy(X, y, model_type);
    detail::boosting_validate_weights(weights, y.size(), model_type);
    const double low = y.minCoeff();
    const double high = y.maxCoeff();
    ML_CHECK_PARAM(low < high, "y", "must contain exactly two distinct classes", model_type);
    long double mass0 = 0.0L, mass1 = 0.0L;
    for (Eigen::Index i = 0; i < y.size(); ++i) {
        ML_CHECK_PARAM(y(i) == low || y(i) == high, "y",
                       "must contain exactly two distinct classes", model_type);
        if (y(i) == low) mass0 += static_cast<long double>(weights(i));
        else mass1 += static_cast<long double>(weights(i));
        ML_CHECK_PARAM(std::isfinite(mass0) && std::isfinite(mass1), "sample_weight",
                       "class weights must be representable", model_type);
    }
    ML_CHECK_PARAM(mass0 > 0.0L && mass1 > 0.0L && std::isfinite(mass0 + mass1),
                   "sample_weight", "both classes must have positive finite mass", model_type);
    const double initial = detail::boosting_finite_double(
        std::log(mass1) - std::log(mass0), "class prior", model_type);
    Eigen::VectorXd predictions = Eigen::VectorXd::Constant(y.size(), initial);
    std::vector<std::unique_ptr<DecisionTreeRegressor>> trees;
    ML_CHECK_PARAM(n_estimators_ <= trees.max_size(), "n_estimators",
                   "exceeds available container size", model_type);
    for (std::size_t i = 0; i < n_estimators_; ++i) {
        Eigen::VectorXd residuals(y.size());
        for (Eigen::Index row = 0; row < y.size(); ++row) {
            residuals(row) = (y(row) == high ? 1.0 : 0.0) - sigmoid(predictions(row));
        }
        auto tree = std::make_unique<DecisionTreeRegressor>(
            max_depth_, min_samples_split_, min_samples_leaf_);
        tree->fit(X, residuals, weights);
        detail::boosting_update_predictions(predictions, tree->predict(X),
                                             learning_rate_, model_type);
        trees.push_back(std::move(tree));
    }
    trees_.swap(trees);
    initial_prediction_ = initial;
    n_features_ = X.cols();
    class0_ = low;
    class1_ = high;
    fitted_ = true;
}

Eigen::MatrixXd GradientBoostingClassifier::predict_proba(const Eigen::MatrixXd& X) const {
    const Eigen::VectorXd raw = detail::boosting_predict_raw(
        X, fitted_, n_features_, initial_prediction_, learning_rate_, trees_, model_type);
    Eigen::MatrixXd probabilities(raw.size(), 2);
    for (Eigen::Index i = 0; i < raw.size(); ++i) {
        const double probability = sigmoid(raw(i));
        probabilities(i, 0) = 1.0 - probability;
        probabilities(i, 1) = probability;
    }
    return probabilities;
}

Eigen::VectorXd GradientBoostingClassifier::predict(const Eigen::MatrixXd& X) const {
    const Eigen::MatrixXd probabilities = predict_proba(X);
    Eigen::VectorXd result(X.rows());
    for (Eigen::Index i = 0; i < X.rows(); ++i) {
        result(i) = probabilities(i, 1) > probabilities(i, 0) ? class1_ : class0_;
    }
    return result;
}

double GradientBoostingClassifier::score(const Eigen::MatrixXd& X,
                                         const Eigen::VectorXd& y) const {
    detail::boosting_validate_xy(X, y, model_type);
    const Eigen::VectorXd predictions = predict(X);
    Eigen::Index correct = 0;
    for (Eigen::Index i = 0; i < y.size(); ++i) {
        if (predictions(i) == y(i)) ++correct;
    }
    return static_cast<double>(correct) / static_cast<double>(y.size());
}

Eigen::VectorXd GradientBoostingClassifier::classes() const {
    if (!fitted_) return Eigen::VectorXd{};
    Eigen::VectorXd result(2);
    result << class0_, class1_;
    return result;
}

std::string GradientBoostingClassifier::to_string() const {
    std::ostringstream out;
    out << model_type << "(n_estimators=" << n_estimators_
        << ", learning_rate=" << learning_rate_ << ", max_depth=" << max_depth_
        << ", fitted=" << (fitted_ ? "true" : "false") << ")";
    return out.str();
}

void GradientBoostingClassifier::serialize_binary(std::ostream& out) const {
    utils::write_scalar(out, marker);
    utils::write_scalar(out, version);
    utils::write_scalar(out, static_cast<std::uint64_t>(n_estimators_));
    utils::write_scalar(out, learning_rate_);
    utils::write_scalar(out, static_cast<std::int32_t>(max_depth_));
    utils::write_scalar(out, static_cast<std::int32_t>(min_samples_split_));
    utils::write_scalar(out, static_cast<std::int32_t>(min_samples_leaf_));
    utils::write_scalar(out, static_cast<std::uint8_t>(fitted_));
    utils::write_scalar(out, static_cast<std::uint64_t>(n_features_));
    utils::write_scalar(out, initial_prediction_);
    if (fitted_) {
        utils::write_scalar(out, class0_);
        utils::write_scalar(out, class1_);
    }
    utils::write_scalar(out, static_cast<std::uint64_t>(trees_.size()));
    for (const auto& tree : trees_) tree->serialize_binary(out);
    if (!out) ML_THROW_SERIALIZATION_ERROR("Failed to write gradient boosting payload", model_type);
}

void GradientBoostingClassifier::deserialize_binary(std::istream& in) {
    std::uint32_t input_marker = 0, input_version = 0;
    std::uint64_t count = 0, features = 0, tree_count = 0;
    std::int32_t depth = 0, split = 0, leaf = 0;
    std::uint8_t fitted = 0;
    double rate = 0.0, initial = 0.0, low = 0.0, high = 0.0;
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
    if (fitted == 1) {
        detail::boosting_read_checked(in, low, model_type);
        detail::boosting_read_checked(in, high, model_type);
    }
    detail::boosting_read_checked(in, tree_count, model_type);
    if (input_marker != marker || input_version != version || count == 0 ||
        count > std::numeric_limits<std::size_t>::max() || fitted > 1 ||
        features > static_cast<std::uint64_t>(std::numeric_limits<Eigen::Index>::max()) ||
        !std::isfinite(initial) ||
        (fitted == 0 && (features != 0 || initial != 0.0 || tree_count != 0)) ||
        (fitted == 1 && (features == 0 || tree_count != count ||
                         !std::isfinite(low) || !std::isfinite(high) || !(low < high)))) {
        ML_THROW_DESERIALIZATION_ERROR("Invalid gradient boosting metadata", model_type);
    }
    GradientBoostingClassifier candidate(static_cast<std::size_t>(count), rate, depth, split, leaf);
    if (tree_count > candidate.trees_.max_size()) {
        ML_THROW_DESERIALIZATION_ERROR("Invalid gradient boosting tree count", model_type);
    }
    for (std::uint64_t i = 0; i < tree_count; ++i) {
        auto tree = std::make_unique<DecisionTreeRegressor>();
        tree->deserialize_binary(in);
        detail::boosting_validate_tree(*tree, static_cast<Eigen::Index>(features),
                                      depth, split, leaf, model_type);
        candidate.trees_.push_back(std::move(tree));
    }
    n_estimators_ = candidate.n_estimators_;
    learning_rate_ = rate;
    max_depth_ = depth;
    min_samples_split_ = split;
    min_samples_leaf_ = leaf;
    fitted_ = fitted == 1;
    n_features_ = static_cast<Eigen::Index>(features);
    initial_prediction_ = initial;
    class0_ = low;
    class1_ = high;
    trees_.swap(candidate.trees_);
}

}  // namespace models
