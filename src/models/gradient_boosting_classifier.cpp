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

Eigen::MatrixXd softmax(const Eigen::MatrixXd& logits) {
    Eigen::MatrixXd result(logits.rows(), logits.cols());
    for (Eigen::Index row = 0; row < logits.rows(); ++row) {
        const double maximum = logits.row(row).maxCoeff();
        result.row(row) = (logits.row(row).array() - maximum).exp();
        result.row(row) /= result.row(row).sum();
    }
    return result;
}

double multiclass_loss(const Eigen::MatrixXd& logits, const Eigen::VectorXd& y,
                       const Eigen::VectorXd& weights, const std::vector<double>& classes) {
    long double loss = 0.0L, total = 0.0L;
    for (Eigen::Index row = 0; row < logits.rows(); ++row) {
        if (weights(row) == 0.0) continue;
        const auto it = std::lower_bound(classes.begin(), classes.end(), y(row));
        ML_CHECK_PARAM(it != classes.end() && *it == y(row), "y_val",
                       "validation labels must occur in training", model_type);
        const Eigen::Index label = static_cast<Eigen::Index>(it - classes.begin());
        const double maximum = logits.row(row).maxCoeff();
        const long double sum = (logits.row(row).array() - maximum).exp().sum();
        loss += static_cast<long double>(weights(row)) *
            (static_cast<long double>(maximum) - logits(row, label) + std::log(sum));
        total += static_cast<long double>(weights(row));
        ML_CHECK_PARAM(std::isfinite(loss) && std::isfinite(total), "validation",
                       "loss and total weight must be finite", model_type);
    }
    return detail::boosting_finite_double(loss / total, "validation loss", model_type);
}

}  // namespace

GradientBoostingClassifier::GradientBoostingClassifier(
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
    fit_impl(X, y, weights, nullptr, nullptr, nullptr);
}

void GradientBoostingClassifier::fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
                                     const Eigen::MatrixXd& X_val, const Eigen::VectorXd& y_val) {
    fit(X, y, Eigen::VectorXd::Ones(y.size()), X_val, y_val, Eigen::VectorXd::Ones(y_val.size()));
}

void GradientBoostingClassifier::fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
                                     const Eigen::VectorXd& weights, const Eigen::MatrixXd& X_val,
                                     const Eigen::VectorXd& y_val) {
    fit(X, y, weights, X_val, y_val, Eigen::VectorXd::Ones(y_val.size()));
}

void GradientBoostingClassifier::fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
                                     const Eigen::VectorXd& weights, const Eigen::MatrixXd& X_val,
                                     const Eigen::VectorXd& y_val, const Eigen::VectorXd& weights_val) {
    fit_impl(X, y, weights, &X_val, &y_val, &weights_val);
}

void GradientBoostingClassifier::fit_impl(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
                                          const Eigen::VectorXd& weights, const Eigen::MatrixXd* X_val,
                                          const Eigen::VectorXd* y_val, const Eigen::VectorXd* weights_val) {
    detail::boosting_validate_xy(X, y, model_type);
    detail::boosting_validate_weights(weights, y.size(), model_type);
    detail::boosting_validate_categories(X, categorical_features_, model_type);
    detail::boosting_validate_validation(X, X_val, y_val, weights_val, n_iter_no_change_,
                                          categorical_features_, model_type);
    std::vector<double> classes(y.data(), y.data() + y.size());
    std::sort(classes.begin(), classes.end());
    classes.erase(std::unique(classes.begin(), classes.end()), classes.end());
    if (classes.size() > 2) {
        fit_multiclass(X, y, weights, classes, X_val, y_val, weights_val);
        return;
    }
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
    if (y_val) {
        for (Eigen::Index i = 0; i < y_val->size(); ++i) {
            ML_CHECK_PARAM((*y_val)(i) == low || (*y_val)(i) == high, "y_val",
                           "validation labels must occur in training", model_type);
        }
    }
    const double initial = detail::boosting_finite_double(
        std::log(mass1) - std::log(mass0), "class prior", model_type);
    Eigen::VectorXd predictions = Eigen::VectorXd::Constant(y.size(), initial);
    Eigen::VectorXd validation_predictions;
    double best_loss = 0.0;
    std::size_t best_stage = 0;
    int stale = 0;
    if (X_val) {
        validation_predictions = Eigen::VectorXd::Constant(y_val->size(), initial);
        best_loss = detail::boosting_validation_loss(validation_predictions, *y_val, *weights_val,
                                                      true, high, model_type);
    }
    std::vector<std::unique_ptr<DecisionTreeRegressor>> trees;
    ML_CHECK_PARAM(n_estimators_ <= trees.max_size(), "n_estimators",
                   "exceeds available container size", model_type);
    for (std::size_t i = 0; i < n_estimators_; ++i) {
        Eigen::VectorXd residuals(y.size());
        for (Eigen::Index row = 0; row < y.size(); ++row) {
            residuals(row) = (y(row) == high ? 1.0 : 0.0) - sigmoid(predictions(row));
        }
        auto tree = std::make_unique<DecisionTreeRegressor>(
            max_depth_, min_samples_split_, min_samples_leaf_, categorical_features_);
        tree->fit(X, residuals, weights);
        detail::boosting_update_predictions(predictions, tree->predict(X),
                                             learning_rate_, model_type);
        if (X_val) {
            detail::boosting_update_predictions(validation_predictions, tree->predict(*X_val),
                                                 learning_rate_, model_type);
        }
        trees.push_back(std::move(tree));
        if (X_val) {
            const double loss = detail::boosting_validation_loss(validation_predictions, *y_val,
                                                                  *weights_val, true, high, model_type);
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
    class0_ = low;
    class1_ = high;
    classes_.clear();
    initial_logits_.clear();
    fitted_ = true;
}

void GradientBoostingClassifier::fit_multiclass(
    const Eigen::MatrixXd& X, const Eigen::VectorXd& y, const Eigen::VectorXd& weights,
    const std::vector<double>& classes, const Eigen::MatrixXd* X_val,
    const Eigen::VectorXd* y_val, const Eigen::VectorXd* weights_val) {
    const std::size_t k = classes.size();
    std::vector<double> new_classes = classes;
    std::vector<long double> mass(k, 0.0L);
    long double total = 0.0L;
    for (Eigen::Index i = 0; i < y.size(); ++i) {
        const auto index = static_cast<std::size_t>(
            std::lower_bound(classes.begin(), classes.end(), y(i)) - classes.begin());
        mass[index] += static_cast<long double>(weights(i));
        total += static_cast<long double>(weights(i));
        ML_CHECK_PARAM(std::isfinite(mass[index]) && std::isfinite(total), "sample_weight",
                       "class weights must be representable", model_type);
    }
    std::vector<double> initial(k);
    for (std::size_t i = 0; i < k; ++i) {
        ML_CHECK_PARAM(mass[i] > 0.0L, "sample_weight",
                       "all classes must have positive mass", model_type);
        initial[i] = detail::boosting_finite_double(std::log(mass[i]) - std::log(total),
                                                     "class prior", model_type);
    }
    if (y_val) {
        for (Eigen::Index i = 0; i < y_val->size(); ++i) {
            ML_CHECK_PARAM(std::binary_search(classes.begin(), classes.end(), (*y_val)(i)),
                           "y_val", "validation labels must occur in training", model_type);
        }
    }
    Eigen::MatrixXd logits(y.size(), static_cast<Eigen::Index>(k));
    Eigen::MatrixXd val_logits;
    if (X_val) val_logits.resize(y_val->size(), static_cast<Eigen::Index>(k));
    for (std::size_t c = 0; c < k; ++c) {
        logits.col(static_cast<Eigen::Index>(c)).setConstant(initial[c]);
        if (X_val) val_logits.col(static_cast<Eigen::Index>(c)).setConstant(initial[c]);
    }
    std::vector<std::unique_ptr<DecisionTreeRegressor>> trees;
    ML_CHECK_PARAM(k <= trees.max_size() / n_estimators_, "n_estimators",
                   "exceeds available container size", model_type);
    double best_loss = X_val ? multiclass_loss(val_logits, *y_val, *weights_val, classes) : 0.0;
    std::size_t best_stage = 0;
    int stale = 0;
    for (std::size_t stage = 0; stage < n_estimators_; ++stage) {
        const Eigen::MatrixXd probabilities = softmax(logits);
        for (std::size_t c = 0; c < k; ++c) {
            const Eigen::Index col = static_cast<Eigen::Index>(c);
            Eigen::VectorXd residuals(y.size());
            for (Eigen::Index row = 0; row < y.size(); ++row) {
                residuals(row) = (y(row) == classes[c] ? 1.0 : 0.0) - probabilities(row, col);
            }
            auto tree = std::make_unique<DecisionTreeRegressor>(
                max_depth_, min_samples_split_, min_samples_leaf_, categorical_features_);
            tree->fit(X, residuals, weights);
            Eigen::VectorXd column = logits.col(col);
            detail::boosting_update_predictions(column, tree->predict(X), learning_rate_, model_type);
            logits.col(col) = column;
            if (X_val) {
                column = val_logits.col(col);
                detail::boosting_update_predictions(column, tree->predict(*X_val), learning_rate_, model_type);
                val_logits.col(col) = column;
            }
            trees.push_back(std::move(tree));
        }
        if (X_val) {
            const double loss = multiclass_loss(val_logits, *y_val, *weights_val, classes);
            if (loss < best_loss - tol_) {
                best_loss = loss;
                best_stage = stage + 1;
                stale = 0;
            } else if (++stale >= n_iter_no_change_) {
                break;
            }
        }
    }
    if (X_val) trees.resize(best_stage * k);
    trees_.swap(trees);
    classes_.swap(new_classes);
    initial_logits_.swap(initial);
    initial_prediction_ = 0.0;
    class0_ = 0.0;
    class1_ = 0.0;
    n_features_ = X.cols();
    fitted_ = true;
}

Eigen::MatrixXd GradientBoostingClassifier::predict_proba(const Eigen::MatrixXd& X) const {
    if (fitted_ && X.cols() == n_features_) {
        detail::boosting_validate_categories(X, categorical_features_, model_type);
    }
    if (!classes_.empty()) {
        ML_CHECK_FITTED(fitted_, model_type);
        ML_CHECK_NOT_EMPTY(X, "X", model_type);
        ML_CHECK_FEATURE_DIMENSIONS(X.cols(), n_features_, model_type);
        ML_CHECK_PARAM(!X.array().isInf().any(), "X", "must not contain infinite values", model_type);
        Eigen::MatrixXd logits(X.rows(), static_cast<Eigen::Index>(classes_.size()));
        for (std::size_t c = 0; c < classes_.size(); ++c) {
            logits.col(static_cast<Eigen::Index>(c)).setConstant(initial_logits_[c]);
        }
        for (std::size_t i = 0; i < trees_.size(); ++i) {
            const Eigen::Index col = static_cast<Eigen::Index>(i % classes_.size());
            Eigen::VectorXd column = logits.col(col);
            detail::boosting_update_predictions(column, trees_[i]->predict(X), learning_rate_, model_type);
            logits.col(col) = column;
        }
        return softmax(logits);
    }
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
        if (classes_.empty()) {
            result(i) = probabilities(i, 1) > probabilities(i, 0) ? class1_ : class0_;
        } else {
            Eigen::Index index = 0;
            probabilities.row(i).maxCoeff(&index);
            result(i) = classes_[static_cast<std::size_t>(index)];
        }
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
    if (!classes_.empty()) {
        return Eigen::Map<const Eigen::VectorXd>(classes_.data(),
                                                 static_cast<Eigen::Index>(classes_.size()));
    }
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
    if (!classes_.empty()) {
        utils::write_scalar(out, std::uint32_t{3});
        utils::write_scalar(out, static_cast<std::uint64_t>(n_estimators_));
        utils::write_scalar(out, learning_rate_);
        utils::write_scalar(out, static_cast<std::int32_t>(max_depth_));
        utils::write_scalar(out, static_cast<std::int32_t>(min_samples_split_));
        utils::write_scalar(out, static_cast<std::int32_t>(min_samples_leaf_));
        utils::write_scalar(out, static_cast<std::uint64_t>(n_features_));
        utils::write_scalar(out, static_cast<std::int32_t>(n_iter_no_change_));
        utils::write_scalar(out, tol_);
        detail::boosting_write_categories(out, categorical_features_);
        utils::write_scalar(out, static_cast<std::uint64_t>(classes_.size()));
        for (std::size_t i = 0; i < classes_.size(); ++i) {
            utils::write_scalar(out, classes_[i]);
            utils::write_scalar(out, initial_logits_[i]);
        }
        utils::write_scalar(out, static_cast<std::uint64_t>(trees_.size()));
        for (const auto& tree : trees_) tree->serialize_binary(out);
        if (!out) ML_THROW_SERIALIZATION_ERROR("Failed to write gradient boosting payload", model_type);
        return;
    }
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
    if (fitted_) {
        utils::write_scalar(out, class0_);
        utils::write_scalar(out, class1_);
    }
    if (extended) {
        utils::write_scalar(out, static_cast<std::int32_t>(n_iter_no_change_));
        utils::write_scalar(out, tol_);
        detail::boosting_write_categories(out, categorical_features_);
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
    if (input_marker == marker && input_version == 3) {
        deserialize_multiclass(in);
        return;
    }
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
                         (patience == 0 && tree_count != count) ||
                         !std::isfinite(low) || !std::isfinite(high) || !(low < high)))) {
        ML_THROW_DESERIALIZATION_ERROR("Invalid gradient boosting metadata", model_type);
    }
    GradientBoostingClassifier candidate(static_cast<std::size_t>(count), rate, depth, split, leaf,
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
    class0_ = low;
    class1_ = high;
    classes_.clear();
    initial_logits_.clear();
    trees_.swap(candidate.trees_);
}

void GradientBoostingClassifier::deserialize_multiclass(std::istream& in) {
    std::uint64_t count = 0, features = 0, class_count = 0, tree_count = 0;
    std::int32_t depth = 0, split = 0, leaf = 0, patience = 0;
    double rate = 0.0, tolerance = 0.0;
    detail::boosting_read_checked(in, count, model_type);
    detail::boosting_read_checked(in, rate, model_type);
    detail::boosting_read_checked(in, depth, model_type);
    detail::boosting_read_checked(in, split, model_type);
    detail::boosting_read_checked(in, leaf, model_type);
    detail::boosting_read_checked(in, features, model_type);
    detail::boosting_read_checked(in, patience, model_type);
    detail::boosting_read_checked(in, tolerance, model_type);
    if (count == 0 || count > std::numeric_limits<std::size_t>::max() || features == 0 ||
        features > static_cast<std::uint64_t>(std::numeric_limits<Eigen::Index>::max()) ||
        !std::isfinite(rate) || rate <= 0.0 || rate > 1.0 || depth < -1 ||
        split < 2 || leaf < 1 || patience < 0 || !std::isfinite(tolerance) || tolerance < 0.0) {
        ML_THROW_DESERIALIZATION_ERROR("Invalid multiclass gradient boosting metadata", model_type);
    }
    auto categories = detail::boosting_read_categories(in, features, true, model_type);
    detail::boosting_read_checked(in, class_count, model_type);
    std::vector<double> classes, initial;
    if (class_count < 3 || class_count > classes.max_size() ||
        class_count > static_cast<std::uint64_t>(std::numeric_limits<Eigen::Index>::max())) {
        ML_THROW_DESERIALIZATION_ERROR("Invalid multiclass class count", model_type);
    }
    for (std::uint64_t i = 0; i < class_count; ++i) {
        double label = 0.0, logit = 0.0;
        detail::boosting_read_checked(in, label, model_type);
        detail::boosting_read_checked(in, logit, model_type);
        if (!std::isfinite(label) || !std::isfinite(logit) ||
            (!classes.empty() && !(classes.back() < label))) {
            ML_THROW_DESERIALIZATION_ERROR("Invalid multiclass class metadata", model_type);
        }
        classes.push_back(label);
        initial.push_back(logit);
    }
    detail::boosting_read_checked(in, tree_count, model_type);
    if (tree_count % class_count != 0 || tree_count / class_count > count ||
        (patience == 0 && tree_count / class_count != count)) {
        ML_THROW_DESERIALIZATION_ERROR("Invalid multiclass tree count", model_type);
    }
    GradientBoostingClassifier candidate(static_cast<std::size_t>(count), rate, depth, split,
                                         leaf, categories, patience, tolerance);
    if (tree_count > candidate.trees_.max_size()) {
        ML_THROW_DESERIALIZATION_ERROR("Invalid multiclass tree count", model_type);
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
    fitted_ = true;
    n_features_ = static_cast<Eigen::Index>(features);
    initial_prediction_ = 0.0;
    class0_ = class1_ = 0.0;
    classes_.swap(classes);
    initial_logits_.swap(initial);
    trees_.swap(candidate.trees_);
}

}  // namespace models
