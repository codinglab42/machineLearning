#include <gtest/gtest.h>
#include "utils/minmax_scaler.h"
#include "utils/standard_scaler.h"
#include <cmath>
#include <memory>
#include <vector>

TEST(ScalerReferenceTest, StandardScalerUsesTrainingStatisticsAndRoundTrips) {
    ml::StandardScaler scaler;
    const std::vector<std::vector<double>> training{{1.0, 5.0}, {3.0, 5.0}};
    EXPECT_THROW(scaler.transform(training), ml_exception::MLException);
    scaler.fit(training);

    const auto scaled = scaler.transform(training);
    const double expected = 1.0 / std::sqrt(1.0 + 1e-8);
    EXPECT_NEAR(scaled[0][0], -expected, 1e-12);
    EXPECT_NEAR(scaled[1][0], expected, 1e-12);
    EXPECT_DOUBLE_EQ(scaled[0][1], 0.0);
    EXPECT_DOUBLE_EQ(scaled[1][1], 0.0);
    const auto restored = scaler.inverse_transform(scaled);
    for (std::size_t row = 0; row < training.size(); ++row) {
        for (std::size_t col = 0; col < training[row].size(); ++col) {
            EXPECT_NEAR(restored[row][col], training[row][col], 1e-12);
        }
    }
    EXPECT_NEAR(scaler.transform({{5.0, 5.0}})[0][0], 3.0 * expected, 1e-12);
}

TEST(ScalerReferenceTest, MinMaxScalerHandlesConstantFeatureAndOutOfRangeInput) {
    ml::MinMaxScaler scaler(-1.0, 1.0);
    const std::vector<std::vector<double>> training{{1.0, 5.0}, {3.0, 5.0}};
    EXPECT_THROW(scaler.transform(training), ml_exception::MLException);
    scaler.fit(training);

    const auto scaled = scaler.transform(training);
    EXPECT_DOUBLE_EQ(scaled[0][0], -1.0);
    EXPECT_DOUBLE_EQ(scaled[1][0], 1.0);
    EXPECT_DOUBLE_EQ(scaled[0][1], -1.0);
    EXPECT_DOUBLE_EQ(scaled[1][1], -1.0);
    const auto restored = scaler.inverse_transform(scaled);
    EXPECT_EQ(restored, training);
    const auto outside = scaler.transform({{5.0, 5.0}});
    EXPECT_DOUBLE_EQ(outside[0][0], 3.0);
    EXPECT_DOUBLE_EQ(outside[0][1], -1.0);
}

TEST(ScalerReferenceTest, RefitReplacesStatisticsAndFailedFitPreservesThem) {
    std::vector<std::unique_ptr<ml::Scaler>> reused;
    std::vector<std::unique_ptr<ml::Scaler>> fresh;
    reused.push_back(std::make_unique<ml::StandardScaler>());
    reused.push_back(std::make_unique<ml::MinMaxScaler>());
    fresh.push_back(std::make_unique<ml::StandardScaler>());
    fresh.push_back(std::make_unique<ml::MinMaxScaler>());

    for (std::size_t i = 0; i < reused.size(); ++i) {
        SCOPED_TRACE(reused[i]->get_type());
        reused[i]->fit({{1.0, 2.0}, {3.0, 4.0}});
        std::vector<std::vector<double>> second{{10.0, 20.0}, {14.0, 24.0}};
        const auto refitted = reused[i]->fit_transform(second);
        fresh[i]->fit(second);
        EXPECT_EQ(refitted, fresh[i]->transform(second));
        const auto midpoint = reused[i]->transform({{12.0, 22.0}});
        EXPECT_DOUBLE_EQ(midpoint[0][0], i == 0 ? 0.0 : 0.5);

        const std::vector<std::vector<double>> wider{{-4.0, 1.0, 8.0}, {2.0, 5.0, 8.0}};
        reused[i]->fit(wider);
        auto fresh_wider = i == 0
            ? std::unique_ptr<ml::Scaler>(std::make_unique<ml::StandardScaler>())
            : std::unique_ptr<ml::Scaler>(std::make_unique<ml::MinMaxScaler>());
        fresh_wider->fit(wider);
        const auto before_failure = reused[i]->transform(wider);
        EXPECT_EQ(before_failure, fresh_wider->transform(wider));
        EXPECT_THROW(reused[i]->fit({{-100.0, -200.0, -300.0}, {40.0}}), ml_exception::MLException);
        EXPECT_EQ(reused[i]->transform(wider), before_failure);
    }
}