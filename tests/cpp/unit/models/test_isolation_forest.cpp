#include <gtest/gtest.h>

#include "models/isolation_forest.h"

#include <cmath>
#include <limits>
#include <sstream>

TEST(IsolationForest, ExactSmallSamplePathsAndDuplicateLeaves) {
    Eigen::MatrixXd X(3, 2);
    X << 0, 7, 0, 7, 1, 7;
    models::IsolationForest model(1, 3, 19);
    model.fit(X);
    const auto scores = model.anomaly_score(X);
    EXPECT_NEAR(scores(0), std::exp2(-2.0 / (5.0 / 3.0)), 1e-14);
    EXPECT_DOUBLE_EQ(scores(0), scores(1));
    EXPECT_NEAR(scores(2), std::exp2(-1.0 / (5.0 / 3.0)), 1e-14);
    EXPECT_GT(scores(2), scores(0));
}

TEST(IsolationForest, IdenticalRowsAndExtremeValuesRemainFinite) {
    Eigen::MatrixXd identical = Eigen::MatrixXd::Constant(4, 2, 5.0);
    models::IsolationForest model(5);
    model.fit(identical);
    EXPECT_TRUE(model.anomaly_score(identical).isApprox(
        Eigen::VectorXd::Constant(4, 0.5), 1e-14));

    Eigen::MatrixXd extremes(2, 1);
    extremes << -std::numeric_limits<double>::max(),
                 std::numeric_limits<double>::max();
    model.fit(extremes);
    EXPECT_TRUE(model.anomaly_score(extremes).allFinite());
    EXPECT_TRUE(model.anomaly_score(extremes).isApprox(
        Eigen::VectorXd::Constant(2, 0.5), 1e-14));
}

TEST(IsolationForest, ParallelAndRoundTripPreserveScores) {
    Eigen::MatrixXd X(40, 2);
    for (Eigen::Index i = 0; i < X.rows(); ++i) {
        X(i, 0) = static_cast<double>(i);
        X(i, 1) = static_cast<double>(i % 7);
    }
    models::IsolationForest sequential(13, 16, 42, 1);
    models::IsolationForest parallel(13, 16, 42, 3);
    sequential.fit(X);
    parallel.fit(X);
    EXPECT_TRUE(sequential.anomaly_score(X).isApprox(parallel.anomaly_score(X), 0.0));

    std::stringstream stream;
    parallel.serialize_binary(stream);
    models::IsolationForest restored;
    restored.deserialize_binary(stream);
    EXPECT_TRUE(restored.anomaly_score(X).isApprox(parallel.anomaly_score(X), 0.0));
    EXPECT_EQ(restored.n_jobs(), 3);

    std::string truncated = stream.str();
    truncated.pop_back();
    std::stringstream broken(truncated);
    EXPECT_THROW(restored.deserialize_binary(broken), ml_exception::DeserializationException);
    EXPECT_TRUE(restored.anomaly_score(X).isApprox(parallel.anomaly_score(X), 0.0));

    Eigen::MatrixXd invalid = X;
    invalid(0, 0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(restored.fit(invalid), ml_exception::InvalidParameterException);
    EXPECT_TRUE(restored.anomaly_score(X).isApprox(parallel.anomaly_score(X), 0.0));
}
