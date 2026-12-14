#include <gtest/gtest.h>
#include <Eigen/Dense>

#include "exceptions/ml_exception.h"
#include "models/decision_tree_regressor.h"

#include <cmath>
#include <limits>
#include <sstream>

namespace {

class RegressorWithLearningRate : public models::DecisionTreeRegressor {
public:
    void set_learning_rate(double value) override { learning_rate_ = value; }
    double get_learning_rate() const override { return learning_rate_; }

private:
    double learning_rate_ = 0.1;
};

}  // namespace

TEST(EstimatorTest, LearningRateDispatchesThroughBaseReference) {
    RegressorWithLearningRate model;
    models::Estimator& estimator = model;
    EXPECT_DOUBLE_EQ(estimator.get_learning_rate(), 0.1);
    estimator.set_learning_rate(0.2);
    EXPECT_DOUBLE_EQ(estimator.get_learning_rate(), 0.2);
}

TEST(DecisionTreeRegressorTest, FitsNumericTargetsAndComputesPath) {
    Eigen::MatrixXd X(4, 2);
    X << 0, 7, 1, 7, 2, 7, 3, 7;
    Eigen::VectorXd y(4);
    y << 0, 0, 10, 10;
    models::DecisionTreeRegressor model;
    EXPECT_THROW(model.predict(X), ml_exception::NotFittedException);
    const auto path = model.cost_complexity_pruning_path(X, y);
    ASSERT_EQ(path.ccp_alphas.size(), 2);
    EXPECT_NEAR(path.ccp_alphas(1), 25, 1e-12);
    EXPECT_NEAR(path.impurities(1), 25, 1e-12);
    EXPECT_FALSE(model.is_fitted());
    model.fit(X, y);
    EXPECT_TRUE(model.predict(X).isApprox(y));
    EXPECT_DOUBLE_EQ(model.score(X, y), 1.0);
    EXPECT_NEAR(model.feature_importances()(0), 1, 1e-12);
    EXPECT_NEAR(model.feature_importances()(1), 0, 1e-12);
    EXPECT_EQ(model.decision_path(X).row(0).sum(), 2);
    EXPECT_NE(model.export_text().find("feature[0] <= "), std::string::npos);
}

TEST(DecisionTreeRegressorTest, WeightedMeansAndStableVariance) {
    Eigen::MatrixXd X = Eigen::MatrixXd::Ones(4, 1);
    Eigen::VectorXd y(4), weights(4);
    y << 0, 0, 0, 8;
    weights << 1, 1, 1, 3;
    models::DecisionTreeRegressor model;
    model.fit(X, y, weights);
    EXPECT_NEAR(model.predict(X)(0), 4, 1e-12);
    EXPECT_EQ(model.feature_importances().sum(), 0);

    X << 0, 1, 2, 3;
    y << 1e12, 1e12, 1e12 + 10, 1e12 + 10;
    model.fit(X, y);
    EXPECT_TRUE(model.predict(X).isApprox(y));
    EXPECT_EQ(model.node_count(), 3U);

    y << -1e308, -1e308, 1e308, 1e308;
    model.fit(X, y);
    EXPECT_TRUE(model.predict(X).allFinite());
    EXPECT_THROW(model.cost_complexity_pruning_path(X, y),
                 ml_exception::InvalidParameterException);
}

TEST(DecisionTreeRegressorTest, MissingAndGroupedCategoriesSurviveSerialization) {
    Eigen::MatrixXd X(6, 1);
    X << 0, 1, 2, 3, std::numeric_limits<double>::quiet_NaN(), 2;
    Eigen::VectorXd y(6);
    y << 0, 10, 0, 10, 0, 0;
    models::DecisionTreeRegressor grouped(1, 2, 1, {0}, 0, 0, 0, 0, 2, true);
    grouped.fit(X, y);
    EXPECT_TRUE(grouped.predict(X).isApprox(y));
    EXPECT_NE(grouped.export_text().find("in {0, 2}"), std::string::npos);
    Eigen::MatrixXd unknown(1, 1);
    unknown << 99;
    EXPECT_DOUBLE_EQ(grouped.predict(unknown)(0), 10);
    std::stringstream stream;
    grouped.serialize_binary(stream);
    models::DecisionTreeRegressor restored;
    restored.deserialize_binary(stream);
    EXPECT_TRUE(restored.group_categories());
    EXPECT_EQ(restored.max_leaf_nodes(), 2U);
    EXPECT_TRUE(restored.predict(X).isApprox(y));
    EXPECT_EQ(restored.decision_path(X), grouped.decision_path(X));
    EXPECT_EQ(restored.export_text(), grouped.export_text());
    EXPECT_DOUBLE_EQ(restored.predict(unknown)(0), 10);
    std::string truncated = stream.str();
    truncated.pop_back();
    std::stringstream invalid(truncated);
    EXPECT_THROW(restored.deserialize_binary(invalid), ml_exception::DeserializationException);
    EXPECT_TRUE(restored.predict(X).isApprox(y));
}

TEST(DecisionTreeRegressorTest, FeatureCountTracksFitAndDeserialization) {
    Eigen::MatrixXd X(3, 2);
    X << 0, 3, 1, 4, 2, 5;
    Eigen::VectorXd y(3);
    y << 0, 1, 2;
    models::DecisionTreeRegressor model;
    EXPECT_EQ(model.n_features(), 0);
    model.fit(X, y);

    std::stringstream stream;
    model.serialize_binary(stream);
    models::DecisionTreeRegressor restored;
    restored.deserialize_binary(stream);
    EXPECT_EQ(restored.n_features(), 2);
    EXPECT_TRUE(restored.predict(X).isApprox(model.predict(X)));

    std::string truncated = stream.str();
    truncated.pop_back();
    std::stringstream invalid(truncated);
    EXPECT_THROW(restored.deserialize_binary(invalid),
                 ml_exception::DeserializationException);
    EXPECT_EQ(restored.n_features(), 2);
    EXPECT_TRUE(restored.predict(X).isApprox(model.predict(X)));

    restored.fit(X.leftCols(1), y);
    EXPECT_EQ(restored.n_features(), 1);
}

TEST(DecisionTreeRegressorTest, GrowthAndPruningLimits) {
    Eigen::MatrixXd X(8, 1);
    X << 0, 1, 2, 3, 4, 5, 6, 7;
    Eigen::VectorXd y(8);
    y << 0, 0, 1, 0, 1, 1, 0, 1;
    models::DecisionTreeRegressor full;
    full.fit(X, y);
    models::DecisionTreeRegressor limited(-1, 2, 1, {}, 0, 0, 0, 0, 3);
    limited.fit(X, y);
    EXPECT_LE(limited.node_count(), 5U);
    EXPECT_LT(limited.node_count(), full.node_count());
    models::DecisionTreeRegressor high_gain(-1, 2, 1, {}, 0, 100);
    high_gain.fit(X, y);
    EXPECT_EQ(high_gain.node_count(), 1U);
    models::DecisionTreeRegressor pruned(-1, 2, 1, {}, 100);
    pruned.fit(X, y);
    EXPECT_EQ(pruned.node_count(), 1U);
}

TEST(DecisionTreeRegressorTest, RejectsInvalidInputsAndKeepsPreviousModel) {
    EXPECT_THROW(models::DecisionTreeRegressor(-2), ml_exception::InvalidParameterException);
    EXPECT_THROW(models::DecisionTreeRegressor(-1, 2, 1, {}, -1),
                 ml_exception::InvalidParameterException);
    Eigen::MatrixXd X(4, 1);
    X << 0, 1, 2, 3;
    Eigen::VectorXd y(4);
    y << 0, 1, 2, 3;
    models::DecisionTreeRegressor model;
    model.fit(X, y);
    EXPECT_THROW(model.fit(X, y, Eigen::VectorXd::Zero(4)),
                 ml_exception::InvalidParameterException);
    EXPECT_THROW(model.fit(X, y, Eigen::VectorXd::Ones(2)),
                 ml_exception::InvalidParameterException);
    EXPECT_TRUE(model.predict(X).isApprox(y));
    X(0, 0) = std::numeric_limits<double>::infinity();
    EXPECT_THROW(model.predict(X), ml_exception::InvalidParameterException);
}
