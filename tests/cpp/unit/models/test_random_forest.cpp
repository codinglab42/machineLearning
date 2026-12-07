#include <gtest/gtest.h>

#include "models/random_forest_classifier.h"
#include "models/random_forest_regressor.h"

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
