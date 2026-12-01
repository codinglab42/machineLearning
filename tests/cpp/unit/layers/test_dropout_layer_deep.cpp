// tests/cpp/unit/layer/test_dropout_layer.cpp
#include <gtest/gtest.h>
#include <Eigen/Dense>
#include "components/layers/dropout_layer.h"

using namespace layers;
using namespace Eigen;

class DropoutLayerTest : public ::testing::Test {
protected:
    void SetUp() override {
        layer = std::make_unique<DropoutLayer>(0.5);
        
        input.resize(4, 10);
        input.setOnes();
    }
    
    std::unique_ptr<DropoutLayer> layer;
    MatrixXd input;
};

TEST_F(DropoutLayerTest, Construction) {
    EXPECT_FALSE(layer->has_weights());
    EXPECT_FALSE(layer->get_use_bias());
    EXPECT_EQ(layer->get_type(), "DropoutLayer");
    EXPECT_EQ(layer->get_layer_type(), LayerType::DROPOUT);
    EXPECT_EQ(layer->get_parameter_count(), 0);
}

TEST_F(DropoutLayerTest, InferenceModeNoChange) {
    MatrixXd output = layer->forward(input, false);
    
    EXPECT_TRUE(output.isApprox(input));
}

TEST_F(DropoutLayerTest, TrainingModeChangesOutput) {
    MatrixXd output1 = layer->forward(input, true);
    MatrixXd output2 = layer->forward(input, true);
    
    EXPECT_FALSE(output1.isApprox(input));
    EXPECT_FALSE(output2.isApprox(input));
}

TEST_F(DropoutLayerTest, BackwardPassesMaskedGradient) {
    std::mt19937 rng(42);
    layer->initialize_weights(rng);
    MatrixXd output = layer->forward(input, true);
    MatrixXd gradient(4, 10);
    for (int i = 0; i < gradient.rows(); ++i) {
        for (int j = 0; j < gradient.cols(); ++j) {
            gradient(i, j) = 1.0 + i * gradient.cols() + j;
        }
    }
    
    MatrixXd dX = layer->backward(gradient);
    EXPECT_GT((output.array() == 0.0).count(), 0);
    EXPECT_GT((output.array() == 2.0).count(), 0);
    for (int i = 0; i < output.rows(); ++i) {
        for (int j = 0; j < output.cols(); ++j) {
            EXPECT_TRUE(output(i, j) == 0.0 || output(i, j) == 2.0);
            EXPECT_DOUBLE_EQ(dX(i, j), gradient(i, j) * output(i, j));
        }
    }
}

TEST_F(DropoutLayerTest, InferenceBackwardNoChange) {
    layer->forward(input, false);
    MatrixXd gradient = MatrixXd::Ones(4, 10);
    
    MatrixXd dX = layer->backward(gradient);
    
    EXPECT_TRUE(dX.isApprox(gradient));
}