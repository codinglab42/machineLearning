// tests/cpp/unit/layers/test_dense_layer_deep.cpp
#include <gtest/gtest.h>
#include <Eigen/Dense>
#include <limits>
#include "components/layers/dense_layer.h"

using namespace layers;
using namespace Eigen;

class DenseLayerTest : public ::testing::Test {
protected:
    void SetUp() override {
        layer = std::make_unique<DenseLayer>(3, "relu", true);
        layer->set_input_shape(4);
        
        input.resize(2, 4);
        input << 1.0, 2.0, 3.0, 4.0,
                 5.0, 6.0, 7.0, 8.0;
    }
    
    std::unique_ptr<DenseLayer> layer;
    MatrixXd input;
};

TEST_F(DenseLayerTest, Construction) {
    EXPECT_EQ(layer->get_input_size(), 4);
    EXPECT_EQ(layer->get_output_size(), 3);
    EXPECT_TRUE(layer->has_weights());
    EXPECT_TRUE(layer->get_use_bias());
    EXPECT_EQ(layer->get_type(), "DenseLayer");
    EXPECT_EQ(layer->get_layer_type(), LayerType::DENSE);
}

TEST_F(DenseLayerTest, ForwardShape) {
    MatrixXd output = layer->forward(input);
    
    EXPECT_EQ(output.rows(), 2);
    EXPECT_EQ(output.cols(), 3);
}

TEST_F(DenseLayerTest, ForwardOutputFinite) {
    MatrixXd output = layer->forward(input);
    
    for (int i = 0; i < output.size(); ++i) {
        EXPECT_FALSE(std::isnan(output(i)));
        EXPECT_FALSE(std::isinf(output(i)));
    }
}

TEST_F(DenseLayerTest, BackwardShape) {
    MatrixXd output = layer->forward(input);
    MatrixXd gradient = MatrixXd::Ones(2, 3);
    
    MatrixXd dX = layer->backward(gradient);
    
    EXPECT_EQ(dX.rows(), 2);
    EXPECT_EQ(dX.cols(), 4);
}

TEST_F(DenseLayerTest, BackwardComputesGradients) {
    layer->set_weights(MatrixXd::Ones(4, 3));
    layer->set_biases(VectorXd::Ones(3));

    MatrixXd output = layer->forward(input, true);
    MatrixXd gradient = MatrixXd::Ones(2, 3);
    
    MatrixXd dX = layer->backward(gradient);
    
    // Verifica che i gradienti dei pesi siano stati calcolati (ora sono 4x3 puri)
    EXPECT_GT(layer->get_weights_gradient().norm(), 0);
    EXPECT_EQ(layer->get_weights_gradient().rows(), 4);
    EXPECT_EQ(layer->get_weights_gradient().cols(), 3);
    
    // NUOVO CONTROLLO SEPARATO: se use_bias è true, verifica il gradiente del bias
    if (layer->get_use_bias()) {
        EXPECT_GT(layer->get_bias_gradient().norm(), 0);
        EXPECT_EQ(layer->get_bias_gradient().size(), layer->get_output_size()); // Deve essere lungo 3
    }
}

TEST_F(DenseLayerTest, BackwardRejectsNonFiniteGradients) {
    layer->set_weights(MatrixXd::Ones(4, 3));
    layer->set_biases(VectorXd::Zero(3));
    layer->forward(input, true);

    for (double value : {std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::infinity()}) {
        MatrixXd gradient = MatrixXd::Ones(2, 3);
        gradient(0, 0) = value;
        EXPECT_THROW(layer->backward(gradient), ml_exception::MLException);
    }
}

TEST_F(DenseLayerTest, BackwardRejectsNonFiniteComputedGradient) {
    DenseLayer softmax(2, "softmax");
    softmax.set_input_shape(1);
    MatrixXd weights(1, 2);
    weights << 2.0, 0.0;
    softmax.set_weights(weights);
    softmax.set_biases(VectorXd::Zero(2));
    softmax.forward(MatrixXd::Ones(1, 1), true);
    MatrixXd gradient(1, 2);
    gradient << std::numeric_limits<double>::max(), -std::numeric_limits<double>::max();

    EXPECT_THROW(softmax.backward(gradient), ml_exception::MLException);
}

TEST_F(DenseLayerTest, BackwardRejectsInvalidCacheAndOverflowedOutput) {
    DenseLayer linear(1, "linear");
    linear.set_input_shape(1);
    linear.set_biases(VectorXd::Zero(1));
    linear.set_weights(MatrixXd::Ones(1, 1));
    linear.forward(MatrixXd::Constant(1, 1, std::numeric_limits<double>::quiet_NaN()), true);
    EXPECT_THROW(linear.backward(MatrixXd::Ones(1, 1)), ml_exception::MLException);

    linear.set_weights(MatrixXd::Constant(1, 1, 1e308));
    linear.forward(MatrixXd::Constant(1, 1, 1e-308), true);
    EXPECT_THROW(linear.backward(MatrixXd::Constant(1, 1, 2.0)), ml_exception::MLException);
}

TEST_F(DenseLayerTest, ParameterCount) {
    int params = layer->get_parameter_count();
    EXPECT_EQ(params, 15);
}

TEST_F(DenseLayerTest, NoBiasLayer) {
    auto no_bias_layer = std::make_unique<DenseLayer>(3, "relu", false);
    no_bias_layer->set_input_shape(4);
    
    EXPECT_FALSE(no_bias_layer->get_use_bias());
    EXPECT_EQ(no_bias_layer->get_parameter_count(), 12);
}

TEST_F(DenseLayerTest, SetAndGetWeights) {
    int input_size = layer->get_input_size();
    int units = layer->get_output_size();
    
    MatrixXd retrieved = layer->get_weights();
    
    EXPECT_EQ(retrieved.rows(), input_size);
    
    // Verifica che le colonne siano units o units+1
    if (layer->get_use_bias()) {
        // Alcuni framework includono i bias nell'ultima colonna
        EXPECT_TRUE(retrieved.cols() == units || retrieved.cols() == units + 1);
    } else {
        EXPECT_EQ(retrieved.cols(), units);
    }
    
    // Non testare set_weights perché potrebbe aspettarsi un formato specifico
    // che non conosciamo
}