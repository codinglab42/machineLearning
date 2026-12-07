#include <gtest/gtest.h>

#include "models/random_forest_classifier.h"
#include "models/random_forest_common.h"
#include "models/random_forest_regressor.h"

#include <cmath>
#include <random>
#include <sstream>

TEST(RandomForestClassifier, AggregatesProbabilitiesAndSerializes) {
    Eigen::MatrixXd X(8, 1);
    X << 0, 1, 2, 3, 4, 5, 6, 7;
    Eigen::VectorXd y(8);
    y << -1, -1, -1, -1, 4, 4, 4, 4;

    models::RandomForestClassifier forest(
        11, -1, 2, 1, {}, models::SplitCriterion::Gini, 0.0, 0.0, 1, 42);
    forest.fit(X, y);

    EXPECT_EQ(forest.classes().size(), 2);
    EXPECT_EQ(forest.tree_count(), 11);
    EXPECT_GT(forest.score(X, y), 0.75);
    EXPECT_NEAR(forest.feature_importances().sum(), 1.0, 1e-12);
    EXPECT_TRUE(forest.predict_proba(X).rowwise().sum().isApprox(
        Eigen::VectorXd::Ones(X.rows()), 1e-12));

    std::stringstream stream;
    forest.serialize_binary(stream);
    models::RandomForestClassifier restored;
    restored.deserialize_binary(stream);
    EXPECT_TRUE(restored.predict(X).isApprox(forest.predict(X)));
    EXPECT_TRUE(restored.predict_proba(X).isApprox(forest.predict_proba(X)));
}

TEST(RandomForestRegressor, AveragesPredictionsAndSerializes) {
    Eigen::MatrixXd X(10, 1);
    Eigen::VectorXd y(10);
    for (Eigen::Index row = 0; row < X.rows(); ++row) {
        X(row, 0) = static_cast<double>(row);
        y(row) = static_cast<double>(row * row);
    }

    models::RandomForestRegressor forest(9, -1, 2, 1, {}, 0.0, 0.0, 1, 7);
    forest.fit(X, y);
    EXPECT_EQ(forest.tree_count(), 9);
    EXPECT_GT(forest.score(X, y), 0.8);
    EXPECT_NEAR(forest.feature_importances().sum(), 1.0, 1e-12);

    std::stringstream stream;
    forest.serialize_binary(stream);
    models::RandomForestRegressor restored;
    restored.deserialize_binary(stream);
    EXPECT_TRUE(restored.predict(X).isApprox(forest.predict(X)));
}

TEST(RandomForestClassifier, OobEstimatesAreDeterministicAcrossWorkerCounts) {
    Eigen::MatrixXd X(24, 2);
    Eigen::VectorXd y(24);
    for (Eigen::Index row = 0; row < X.rows(); ++row) {
        X(row, 0) = static_cast<double>(row);
        X(row, 1) = static_cast<double>(row % 3);
        y(row) = row < 12 ? 0.0 : 1.0;
    }

    models::RandomForestClassifier sequential(
        32, -1, 2, 1, {}, models::SplitCriterion::Gini, 0.0, 0.0, 1, 17,
        {}, false, 0, false, true, 1.0, 1, true);
    models::RandomForestClassifier parallel(
        32, -1, 2, 1, {}, models::SplitCriterion::Gini, 0.0, 0.0, 1, 17,
        {}, false, 0, false, true, 1.0, 3, true);
    sequential.fit(X, y);
    parallel.fit(X, y);

    EXPECT_TRUE(parallel.predict_proba(X).isApprox(
        sequential.predict_proba(X), 0.0));
    EXPECT_TRUE(parallel.oob_decision_function().isApprox(
        sequential.oob_decision_function(), 0.0));
    EXPECT_DOUBLE_EQ(parallel.oob_score(), sequential.oob_score());
    EXPECT_TRUE(std::isfinite(parallel.oob_score()));

    std::stringstream stream;
    parallel.serialize_binary(stream);
    models::RandomForestClassifier restored;
    restored.deserialize_binary(stream);
    EXPECT_EQ(restored.n_jobs(), 3);
    EXPECT_TRUE(restored.oob_decision_function().isApprox(
        parallel.oob_decision_function(), 0.0));
    EXPECT_DOUBLE_EQ(restored.oob_score(), parallel.oob_score());
}

TEST(RandomForestRegressor, OobEstimatesSurviveSerializationAndParallelFit) {
    Eigen::MatrixXd X(24, 1);
    Eigen::VectorXd y(24);
    for (Eigen::Index row = 0; row < X.rows(); ++row) {
        X(row, 0) = static_cast<double>(row);
        y(row) = static_cast<double>(row * row);
    }

    models::RandomForestRegressor forest(
        32, -1, 2, 1, {}, 0.0, 0.0, 1, 23, 0, false, true, 1.0, 3, true);
    forest.fit(X, y);
    EXPECT_TRUE(std::isfinite(forest.oob_score()));
    EXPECT_EQ(forest.oob_prediction().size(), y.size());

    std::stringstream stream;
    forest.serialize_binary(stream);
    models::RandomForestRegressor restored;
    restored.deserialize_binary(stream);
    EXPECT_EQ(restored.n_jobs(), 3);
    EXPECT_TRUE(restored.oob_prediction().isApprox(forest.oob_prediction()));
    EXPECT_DOUBLE_EQ(restored.oob_score(), forest.oob_score());
}

TEST(RandomForest, OobRequiresBootstrap) {
    EXPECT_THROW(
        models::RandomForestClassifier(
            10, -1, 2, 1, {}, models::SplitCriterion::Gini, 0.0, 0.0, 0, 0,
            {}, false, 0, false, false, 1.0, 1, true),
        ml_exception::InvalidParameterException);
}

TEST(RandomForestCommon, ConditionalBootstrapHandlesRarePositiveWeights) {
    std::vector<bool> positive_rows(100000, false);
    positive_rows.back() = true;
    const std::vector<std::size_t> minority_rows{positive_rows.size() - 1};
    std::mt19937_64 rng(42);

    for (int draw = 0; draw < 10; ++draw) {
        const auto indices =
            models::detail::random_forest_conditional_bootstrap_indices(
                positive_rows, 1, 1, minority_rows, true, rng);
        ASSERT_EQ(indices.size(), 1);
        EXPECT_EQ(indices.front(), positive_rows.size() - 1);
    }
}
