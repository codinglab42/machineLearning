// tests/cpp/unit/layers/test_batch_norm_layer_deep.cpp
#include <gtest/gtest.h>
#include <Eigen/Dense>
#include "components/layers/batch_norm_layer.h"
#include "exceptions/ml_exception.h"

using namespace layers;
using namespace Eigen;

class BatchNormLayerTest : public ::testing::Test {
protected:
    void SetUp() override {
        layer = std::make_unique<BatchNormLayer>(1e-5, 0.9);
        
        features = 8;
        batch_size = 4;
        input.resize(batch_size, features);
        input.setRandom();
        layer->set_input_shape(features);
        layer->initialize_weights();
    }
    
    std::unique_ptr<BatchNormLayer> layer;
    int features;
    int batch_size;
    MatrixXd input;
};

TEST_F(BatchNormLayerTest, Construction) {
    EXPECT_TRUE(layer->has_weights());
    EXPECT_TRUE(layer->get_use_bias());
    EXPECT_EQ(layer->get_type(), "BatchNormLayer");
    EXPECT_EQ(layer->get_layer_type(), LayerType::BATCH_NORM);
    EXPECT_EQ(layer->get_parameter_count(), 2 * features);
}

TEST_F(BatchNormLayerTest, ForwardShape) {
    MatrixXd output = layer->forward(input);
    
    EXPECT_EQ(output.rows(), batch_size);
    EXPECT_EQ(output.cols(), features);
}

TEST_F(BatchNormLayerTest, ForwardTrainingMode) {
    MatrixXd output = layer->forward(input, true);
    
    for (int f = 0; f < features; ++f) {
        double mean = output.col(f).mean();
        double std = std::sqrt((output.col(f).array() - mean).square().mean());
        
        EXPECT_NEAR(mean, 0.0, 1e-6);
        EXPECT_NEAR(std, 1.0, 0.5);
    }
}

TEST_F(BatchNormLayerTest, ForwardInferenceMode) {
    // First training pass to set running statistics
    layer->forward(input, true);
    
    MatrixXd output = layer->forward(input, false);
    
    EXPECT_EQ(output.rows(), batch_size);
    EXPECT_EQ(output.cols(), features);
}

TEST_F(BatchNormLayerTest, BackwardShape) {
    layer->forward(input, true);
    MatrixXd gradient(batch_size, features);
    gradient.setRandom();
    
    MatrixXd dX = layer->backward(gradient);
    const auto cache = std::dynamic_pointer_cast<BatchNormCache>(layer->get_cache());
    ASSERT_NE(cache, nullptr);
    const VectorXd expected_weight_gradient =
        (cache->x_norm.array() * gradient.array()).matrix().colwise().sum().transpose();
    const VectorXd expected_bias_gradient = gradient.colwise().sum().transpose();
    
    EXPECT_EQ(dX.rows(), batch_size);
    EXPECT_EQ(dX.cols(), features);
    EXPECT_EQ(layer->get_weights_gradient().rows(), features);
    EXPECT_EQ(layer->get_weights_gradient().cols(), 1);
    EXPECT_EQ(layer->get_bias_gradient().size(), features);
    EXPECT_TRUE(layer->get_weights_gradient().col(0).isApprox(expected_weight_gradient));
    EXPECT_TRUE(layer->get_bias_gradient().isApprox(expected_bias_gradient));
}

TEST_F(BatchNormLayerTest, BackwardRejectsMissingOrInvalidCache) {
    const MatrixXd gradient = MatrixXd::Ones(batch_size, features);
    EXPECT_THROW(layer->backward(gradient), ml_exception::NotFittedException);

    auto invalid_cache = std::make_shared<BatchNormCache>();
    invalid_cache->mutable_input() = input;
    invalid_cache->mutable_output() = MatrixXd::Zero(batch_size, features);
    layer->set_cache(invalid_cache);
    EXPECT_THROW(layer->backward(gradient), ml_exception::NotFittedException);
}

TEST_F(BatchNormLayerTest, BackwardRejectsMismatchedGradientDimensions) {
    layer->forward(input, true);
    EXPECT_THROW(
        layer->backward(MatrixXd::Ones(batch_size + 1, features)),
        ml_exception::DimensionMismatchException);
    EXPECT_THROW(
        layer->backward(MatrixXd::Ones(batch_size, features + 1)),
        ml_exception::DimensionMismatchException);
}

TEST_F(BatchNormLayerTest, SingleSampleTrainingHasFiniteOutputAndGradient) {
    MatrixXd single = input.topRows(1);
    MatrixXd output = layer->forward(single, true);
    MatrixXd gradient = layer->backward(MatrixXd::Ones(1, features));
    EXPECT_TRUE(output.allFinite());
    EXPECT_TRUE(gradient.allFinite());
    EXPECT_TRUE(layer->get_weights_gradient().allFinite());
    EXPECT_TRUE(output.isZero(1e-12));
    EXPECT_TRUE(gradient.isZero(1e-12));
}

TEST_F(BatchNormLayerTest, SetAndGetWeights) {
    MatrixXd new_weights = MatrixXd::Ones(features, 1);
    
    layer->set_weights(new_weights);
    MatrixXd retrieved = layer->get_weights();
    
    EXPECT_TRUE(retrieved.isApprox(new_weights));

    VectorXd new_biases = VectorXd::Constant(features, 0.5);
    layer->set_biases(new_biases);
    EXPECT_TRUE(layer->get_biases().isApprox(new_biases));

    EXPECT_ANY_THROW(layer->set_weights(MatrixXd::Ones(features, 2)));
    EXPECT_ANY_THROW(layer->set_biases(VectorXd::Zero(features + 1)));
}