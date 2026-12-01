#include <gtest/gtest.h>
#include <Eigen/Dense>
#include <cmath>
#include <limits>
#include "components/layers/dense_layer.h"
#include "components/loss/categorical_cross_entropy_loss.h"

using namespace loss;
using namespace Eigen;

class CategoricalCrossEntropyLossTest : public ::testing::Test {
protected:
    void SetUp() override {
        loss = std::make_unique<CategoricalCrossEntropyLoss>();
    }
    
    std::unique_ptr<CategoricalCrossEntropyLoss> loss;
};

TEST_F(CategoricalCrossEntropyLossTest, PerfectPredictions) {
    MatrixXd y_true(2, 3);
    MatrixXd y_pred(2, 3);
    y_true << 1, 0, 0,
              0, 1, 0;
    y_pred << 0.9, 0.05, 0.05,
              0.1, 0.8, 0.1;
    
    double loss_value = loss->compute(y_true, y_pred);
    EXPECT_GT(loss_value, 0);
    EXPECT_LT(loss_value, 1);
}

TEST_F(CategoricalCrossEntropyLossTest, VectorRepresentsOneSample) {
    VectorXd y_true(3), y_pred(3);
    y_true << 1, 0, 0;
    y_pred << 0.7, 0.2, 0.1;
    const MatrixXd true_row = y_true.transpose();
    const MatrixXd pred_row = y_pred.transpose();
    EXPECT_NEAR(loss->compute(y_true, y_pred), -std::log(0.7), 1e-12);
    EXPECT_NEAR(loss->compute(y_true, y_pred), loss->compute(true_row, pred_row), 1e-12);
    EXPECT_NEAR(loss->gradient(true_row, pred_row)(0, 0), -1.0 / 0.7, 1e-12);

    const VectorXd empty;
    EXPECT_THROW(loss->compute(empty, empty), ml_exception::EmptyDatasetException);
    const MatrixXd empty_matrix(1, 0);
    EXPECT_THROW(loss->compute(empty_matrix, empty_matrix), ml_exception::EmptyDatasetException);
    EXPECT_THROW(loss->gradient(empty_matrix, empty_matrix), ml_exception::EmptyDatasetException);
}

TEST_F(CategoricalCrossEntropyLossTest, RejectsNonFiniteInputs) {
    const double values[] = {std::numeric_limits<double>::quiet_NaN(),
                             std::numeric_limits<double>::infinity(),
                             -std::numeric_limits<double>::infinity()};
    for (double value : values) {
        for (bool invalid_target : {false, true}) {
            VectorXd y_true(2), y_pred(2);
            y_true << 1, 0;
            y_pred << 0.7, 0.3;
            (invalid_target ? y_true : y_pred)(0) = value;
            MatrixXd true_row = y_true.transpose();
            MatrixXd pred_row = y_pred.transpose();
            EXPECT_THROW(loss->compute(y_true, y_pred), ml_exception::MLException);
            EXPECT_THROW(loss->compute(true_row, pred_row), ml_exception::MLException);
            EXPECT_THROW(loss->gradient(true_row, pred_row), ml_exception::MLException);
        }
    }
}

TEST_F(CategoricalCrossEntropyLossTest, SoftmaxGradientMatchesFiniteDifferences) {
    layers::DenseLayer layer(3, "softmax", true);
    layer.set_input_shape(2);
    MatrixXd weights(2, 3), input(2, 2), targets(2, 3);
    VectorXd bias(3);
    weights << 0.2, -0.3, 0.1, -0.1, 0.4, -0.2;
    bias << 0.05, -0.05, 0;
    input << 0.5, -0.3, -0.2, 0.8;
    layer.set_weights(weights);
    layer.set_biases(bias);
    const double epsilon = 1e-6;

    for (bool soft : {false, true}) {
        if (soft) {
            targets << 0.8, 0.1, 0.1, 0.1, 0.7, 0.2;
        } else {
            targets << 1, 0, 0, 0, 1, 0;
        }
        MatrixXd prediction = layer.forward(input, true);
        MatrixXd input_gradient = layer.backward(loss->gradient(targets, prediction));
        MatrixXd weight_gradient = layer.get_weights_gradient();
        VectorXd bias_gradient = layer.get_bias_gradient();

        for (int i = 0; i < weights.rows(); ++i) {
            for (int j = 0; j < weights.cols(); ++j) {
                MatrixXd perturbed = weights;
                perturbed(i, j) += epsilon;
                layer.set_weights(perturbed);
                double plus = loss->compute(targets, layer.forward(input));
                perturbed(i, j) -= 2 * epsilon;
                layer.set_weights(perturbed);
                double minus = loss->compute(targets, layer.forward(input));
                EXPECT_NEAR(weight_gradient(i, j), (plus - minus) / (2 * epsilon), 1e-8);
            }
        }
        layer.set_weights(weights);
        for (int j = 0; j < bias.size(); ++j) {
            VectorXd perturbed = bias;
            perturbed(j) += epsilon;
            layer.set_biases(perturbed);
            double plus = loss->compute(targets, layer.forward(input));
            perturbed(j) -= 2 * epsilon;
            layer.set_biases(perturbed);
            double minus = loss->compute(targets, layer.forward(input));
            EXPECT_NEAR(bias_gradient(j), (plus - minus) / (2 * epsilon), 1e-8);
        }
        layer.set_biases(bias);
        for (int i = 0; i < input.rows(); ++i) {
            for (int j = 0; j < input.cols(); ++j) {
                input(i, j) += epsilon;
                double plus = loss->compute(targets, layer.forward(input));
                input(i, j) -= 2 * epsilon;
                double minus = loss->compute(targets, layer.forward(input));
                input(i, j) += epsilon;
                EXPECT_NEAR(input_gradient(i, j), (plus - minus) / (2 * epsilon), 1e-8);
            }
        }
    }
}

TEST_F(CategoricalCrossEntropyLossTest, ClippedProbabilityUsesBoundaryGradient) {
    MatrixXd target(1, 2), prediction(1, 2);
    target << 1, 0;
    prediction << 1e-10, 1 - 1e-10;
    EXPECT_NEAR(loss->compute(target, prediction), -std::log(1e-7), 1e-12);
    EXPECT_NEAR(loss->gradient(target, prediction)(0, 0), -1e7, 1e-8);
}

TEST_F(CategoricalCrossEntropyLossTest, Name) {
    EXPECT_EQ(loss->name(), "categorical_crossentropy");
}