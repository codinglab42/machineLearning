#include <gtest/gtest.h>
#include <Eigen/Dense>

#include "exceptions/ml_exception.h"
#include "models/gradient_boosting_classifier.h"
#include "models/gradient_boosting_regressor.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>

namespace {

double sigmoid(double value) {
    return 1.0 / (1.0 + std::exp(-value));
}

}  // namespace

TEST(GradientBoostingClassifierTest, ComputesWeightedAndSequentialResiduals) {
    Eigen::MatrixXd X(2, 1);
    X << 0, 1;
    Eigen::VectorXd y(2), weights(2);
    y << 2, 7;
    weights << 1, 3;
    models::GradientBoostingClassifier model(1, 0.1, 1);
    EXPECT_EQ(model.classes().size(), 0);
    model.fit(X, y);
    EXPECT_NEAR(model.predict_proba(X)(0, 1), sigmoid(-0.05), 1e-12);
    EXPECT_NEAR(model.predict_proba(X)(1, 1), sigmoid(0.05), 1e-12);
    EXPECT_DOUBLE_EQ(model.classes()(0), 2);
    EXPECT_DOUBLE_EQ(model.classes()(1), 7);
    EXPECT_DOUBLE_EQ(model.score(X, y), 1);

    model.fit(X, y, weights);
    EXPECT_NEAR(model.predict_proba(X)(0, 1), sigmoid(std::log(3.0) - 0.075), 1e-12);
    EXPECT_NEAR(model.predict_proba(X)(1, 1), sigmoid(std::log(3.0) + 0.025), 1e-12);

    models::GradientBoostingClassifier two(2, 0.1, 1);
    two.fit(X, y);
    const double second_logit = 0.05 + 0.1 * (1.0 - sigmoid(0.05));
    EXPECT_NEAR(two.predict_proba(X)(1, 1), sigmoid(second_logit), 1e-12);
}

TEST(GradientBoostingClassifierTest, TiesAndValidationPreserveFittedModel) {
    Eigen::MatrixXd X(2, 1);
    X << 0, 1;
    Eigen::VectorXd y(2);
    y << 7, 2;
    models::GradientBoostingClassifier model(1, 0.1, 0);
    model.fit(X, y);
    const Eigen::VectorXd previous = model.predict(X);
    EXPECT_DOUBLE_EQ(previous(0), 2);
    EXPECT_DOUBLE_EQ(previous(1), 2);
    models::Estimator& base = model;
    EXPECT_THROW(base.set_learning_rate(0.2), ml_exception::InvalidParameterException);
    EXPECT_THROW(base.set_optimizer(models::OptimizerType::SGD, 0.1),
                 ml_exception::InvalidParameterException);
    EXPECT_THROW(model.fit(X, y, Eigen::Vector2d(0, 1)),
                 ml_exception::InvalidParameterException);
    EXPECT_THROW(model.fit(X, Eigen::Vector2d(7, 7)),
                 ml_exception::InvalidParameterException);
    EXPECT_TRUE(model.predict(X).isApprox(previous));

    Eigen::VectorXd unknown(2);
    unknown << 2, 99;
    EXPECT_DOUBLE_EQ(model.score(X, unknown), 0.5);
}

TEST(GradientBoostingClassifierTest, SerializationAndFailedLoadKeepState) {
    Eigen::MatrixXd X(4, 1);
    X << 0, 1, std::numeric_limits<double>::quiet_NaN(), 3;
    Eigen::VectorXd y(4);
    y << 2, 2, 7, 7;
    models::GradientBoostingClassifier model(2, 0.1, 1);
    model.fit(X, y);
    std::stringstream stream;
    model.serialize_binary(stream);
    models::GradientBoostingClassifier restored;
    restored.deserialize_binary(stream);
    EXPECT_TRUE(restored.predict_proba(X).isApprox(model.predict_proba(X)));
    EXPECT_TRUE(restored.classes().isApprox(model.classes()));
    EXPECT_EQ(restored.tree_count(), 2U);

    std::string truncated = stream.str();
    truncated.pop_back();
    std::stringstream invalid(truncated);
    EXPECT_THROW(restored.deserialize_binary(invalid), ml_exception::DeserializationException);
    EXPECT_TRUE(restored.predict_proba(X).isApprox(model.predict_proba(X)));

    models::GradientBoostingRegressor regressor(1);
    std::stringstream wrong_type;
    regressor.serialize_binary(wrong_type);
    EXPECT_THROW(restored.deserialize_binary(wrong_type), ml_exception::DeserializationException);
    EXPECT_TRUE(restored.predict_proba(X).isApprox(model.predict_proba(X)));

    models::GradientBoostingClassifier empty(3, 0.3);
    std::stringstream empty_stream;
    empty.serialize_binary(empty_stream);
    restored.deserialize_binary(empty_stream);
    EXPECT_FALSE(restored.is_fitted());
    EXPECT_EQ(restored.classes().size(), 0);
    EXPECT_DOUBLE_EQ(restored.get_learning_rate(), 0.3);
}

TEST(GradientBoostingClassifierTest, StableForExtremelyUnbalancedWeights) {
    Eigen::MatrixXd X(2, 1);
    X << 0, 1;
    Eigen::VectorXd y(2), weights(2);
    y << 0, 1;
    weights << std::numeric_limits<double>::denorm_min(), 1.0;
    models::GradientBoostingClassifier model(1, 0.1, 1);
    model.fit(X, y, weights);
    const Eigen::MatrixXd probabilities = model.predict_proba(X);
    EXPECT_TRUE(probabilities.allFinite());
    EXPECT_NEAR(probabilities(0, 0) + probabilities(0, 1), 1.0, 1e-15);
    EXPECT_DOUBLE_EQ(probabilities(1, 1), 1.0);
}

TEST(GradientBoostingClassifierTest, MulticlassCategoricalEarlyStoppingAndRoundTrip) {
    Eigen::MatrixXd X(3, 1);
    X << 0, 1, 2;
    Eigen::MatrixXd X_val(3, 1);
    X_val << 99, 1, 0;
    Eigen::VectorXd y(3), reversed(3);
    y << 2, 7, 12;
    reversed << 12, 2, 7;
    models::GradientBoostingClassifier model(3, 0.3, 1, 2, 1, {0}, 2);
    model.fit(X, y, X_val, reversed);
    EXPECT_EQ(model.fitted_stages(), 0U);
    EXPECT_EQ(model.tree_count(), 0U);
    EXPECT_TRUE(model.predict_proba(X).isApprox(Eigen::MatrixXd::Constant(3, 3, 1.0 / 3.0)));

    std::stringstream stream;
    model.serialize_binary(stream);
    models::GradientBoostingClassifier restored;
    restored.deserialize_binary(stream);
    EXPECT_TRUE(restored.classes().isApprox(y));
    EXPECT_TRUE(restored.predict_proba(X).isApprox(model.predict_proba(X)));
    EXPECT_EQ(restored.categorical_features(), std::vector<Eigen::Index>({0}));

    model.fit(X, y, X, y);
    EXPECT_GT(model.fitted_stages(), 0U);
    EXPECT_EQ(model.tree_count(), model.fitted_stages() * 3);
    EXPECT_TRUE(model.predict(X).isApprox(y));
}
