#include <gtest/gtest.h>
#include <Eigen/Dense>

#include "exceptions/ml_exception.h"
#include "models/gradient_boosting_regressor.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>

TEST(GradientBoostingRegressorTest, CategoricalValidationAndStoppingRoundTrip) {
    Eigen::MatrixXd X(2, 1);
    X << 0, 1;
    Eigen::MatrixXd X_val(2, 1);
    X_val << 99, 0;
    Eigen::VectorXd y(2), reversed(2);
    y << 0, 1;
    reversed << 1, 0;
    models::GradientBoostingRegressor model(3, 0.1, 1, 2, 1, {0}, 2, 10.0);
    model.fit(X, y, X_val, reversed);
    EXPECT_TRUE(model.is_fitted());
    EXPECT_EQ(model.fitted_stages(), 0U);
    EXPECT_TRUE(model.predict(X).isApprox(Eigen::VectorXd::Constant(2, 0.5)));
    std::stringstream stream;
    model.serialize_binary(stream);
    models::GradientBoostingRegressor restored;
    restored.deserialize_binary(stream);
    EXPECT_EQ(restored.fitted_stages(), 0U);
    EXPECT_TRUE(restored.predict(X).isApprox(model.predict(X)));
}

TEST(GradientBoostingRegressorTest, ComputesSequentialWeightedResiduals) {
    Eigen::MatrixXd X(2, 1);
    X << 0, 1;
    Eigen::VectorXd y(2), weights(2);
    y << 0, 2;
    weights << 1, 3;
    models::GradientBoostingRegressor model(1, 0.1, 1);
    model.fit(X, y);
    EXPECT_NEAR(model.predict(X)(0), 0.9, 1e-12);
    EXPECT_NEAR(model.predict(X)(1), 1.1, 1e-12);
    model.fit(X, y, weights);
    EXPECT_NEAR(model.predict(X)(0), 1.35, 1e-12);
    EXPECT_NEAR(model.predict(X)(1), 1.55, 1e-12);

    models::GradientBoostingRegressor two(2, 0.1, 1);
    two.fit(X, y);
    EXPECT_NEAR(two.predict(X)(0), 0.81, 1e-12);
    EXPECT_NEAR(two.predict(X)(1), 1.19, 1e-12);
}

TEST(GradientBoostingRegressorTest, ErrorsPreserveFittedModel) {
    Eigen::MatrixXd X(2, 1);
    X << 0, 1;
    Eigen::VectorXd y(2);
    y << 0, 2;
    models::GradientBoostingRegressor model(1, 0.1, 1);
    model.fit(X, y);
    const Eigen::VectorXd predictions = model.predict(X);
    models::Estimator& base = model;
    EXPECT_DOUBLE_EQ(base.get_learning_rate(), 0.1);
    EXPECT_THROW(base.set_learning_rate(0.2), ml_exception::InvalidParameterException);
    EXPECT_THROW(base.set_optimizer(models::OptimizerType::SGD, 0.1),
                 ml_exception::InvalidParameterException);
    EXPECT_THROW(model.fit(X, y, Eigen::VectorXd::Zero(2)),
                 ml_exception::InvalidParameterException);
    EXPECT_TRUE(model.predict(X).isApprox(predictions));
    EXPECT_DOUBLE_EQ(model.get_learning_rate(), 0.1);
    y(0) = -std::numeric_limits<double>::max();
    y(1) = std::numeric_limits<double>::max();
    EXPECT_THROW(model.fit(X, y, (Eigen::Vector2d() << 0.0, 1.0).finished()),
                 ml_exception::InvalidParameterException);
    EXPECT_TRUE(model.predict(X).isApprox(predictions));
}

TEST(GradientBoostingRegressorTest, ValidatesParametersAndScoresSingleSample) {
    EXPECT_THROW(models::GradientBoostingRegressor(0),
                 ml_exception::InvalidParameterException);
    EXPECT_THROW(models::GradientBoostingRegressor(1, 0.0),
                 ml_exception::InvalidParameterException);
    Eigen::MatrixXd X = Eigen::MatrixXd::Ones(1, 1);
    Eigen::VectorXd y = Eigen::VectorXd::Constant(1, 4);
    models::GradientBoostingRegressor model(1);
    model.fit(X, y);
    EXPECT_DOUBLE_EQ(model.predict(X)(0), 4);
    EXPECT_TRUE(std::isnan(model.score(X, y)));
}

TEST(GradientBoostingRegressorTest, RoundTripAndTruncationPreserveState) {
    Eigen::MatrixXd X(2, 1);
    X << 0, std::numeric_limits<double>::quiet_NaN();
    Eigen::VectorXd y(2);
    y << 0, 2;
    models::GradientBoostingRegressor model(2, 0.1, 1);
    model.fit(X, y);
    std::stringstream stream;
    model.serialize_binary(stream);
    models::GradientBoostingRegressor restored;
    restored.deserialize_binary(stream);
    EXPECT_TRUE(restored.predict(X).isApprox(model.predict(X)));
    EXPECT_EQ(restored.tree_count(), 2U);

    std::string truncated = stream.str();
    truncated.pop_back();
    std::stringstream bad(truncated);
    EXPECT_THROW(restored.deserialize_binary(bad), ml_exception::MLException);
    EXPECT_TRUE(restored.predict(X).isApprox(model.predict(X)));

    std::string wrong_features = stream.str();
    constexpr std::size_t feature_offset =
        2 * sizeof(std::uint32_t) + sizeof(std::uint64_t) + sizeof(double) +
        3 * sizeof(std::int32_t) + sizeof(std::uint8_t);
    const std::uint64_t two_features = 2;
    wrong_features.replace(feature_offset, sizeof(two_features),
                           reinterpret_cast<const char*>(&two_features),
                           sizeof(two_features));
    std::stringstream inconsistent(wrong_features);
    EXPECT_THROW(restored.deserialize_binary(inconsistent), ml_exception::MLException);
    EXPECT_TRUE(restored.predict(X).isApprox(model.predict(X)));

    std::string wrong_type = stream.str();
    wrong_type[0] ^= 1;
    std::stringstream wrong_marker(wrong_type);
    EXPECT_THROW(restored.deserialize_binary(wrong_marker), ml_exception::MLException);
    EXPECT_TRUE(restored.predict(X).isApprox(model.predict(X)));

    models::GradientBoostingRegressor empty(3, 0.3);
    std::stringstream empty_stream;
    empty.serialize_binary(empty_stream);
    restored.deserialize_binary(empty_stream);
    EXPECT_FALSE(restored.is_fitted());
    EXPECT_EQ(restored.n_estimators(), 3U);
    EXPECT_DOUBLE_EQ(restored.get_learning_rate(), 0.3);
}
