#include <gtest/gtest.h>
#include <Eigen/Dense>
#include <memory>
#include <sstream>

#include "models/neural_network.h"

TEST(NeuralNetworkFullArchitectureTest, AllLayerTypesSurviveRoundTrip) {
    models::NeuralNetwork original;
    original.add_layer(std::make_unique<layers::DenseLayer>(64, "relu", true));
    original.add_layer(std::make_unique<layers::Conv2DLayer>(1, 1, 1, "same", "linear"));
    original.add_layer(std::make_unique<layers::PoolingLayer>(2, 2, layers::PoolingLayer::MAX, 1));
    original.add_layer(std::make_unique<layers::PoolingLayer>(2, 2, layers::PoolingLayer::AVG, 1));
    original.add_layer(std::make_unique<layers::FlattenLayer>());
    original.add_layer(std::make_unique<layers::DropoutLayer>(0.25));
    original.add_layer(std::make_unique<layers::BatchNormLayer>());
    original.add_layer(std::make_unique<layers::SimpleRNNLayer>(4, 4));
    original.add_layer(std::make_unique<layers::LSTMLayer>(4, 4));
    original.add_layer(std::make_unique<layers::GRULayer>(3, 4));
    original.build(16, 3);

    std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
    original.serialize_binary(stream);
    stream.seekg(0);
    models::NeuralNetwork restored;
    restored.deserialize_binary(stream);

    const auto& original_layers = original.get_layers();
    const auto& restored_layers = restored.get_layers();
    ASSERT_EQ(original_layers.size(), 10);
    ASSERT_EQ(restored_layers.size(), original_layers.size());
    EXPECT_EQ(restored.get_input_size(), 16);
    EXPECT_EQ(restored.get_output_size(), 3);

    Eigen::MatrixXd expected = Eigen::RowVectorXd::LinSpaced(16, 0.1, 1.6);
    Eigen::MatrixXd actual = expected;
    for (size_t i = 0; i < original_layers.size(); ++i) {
        SCOPED_TRACE(i);
        EXPECT_EQ(restored_layers[i]->get_layer_type(), original_layers[i]->get_layer_type());
        expected = original_layers[i]->forward(expected, false);
        actual = restored_layers[i]->forward(actual, false);
        ASSERT_EQ(actual.rows(), expected.rows());
        ASSERT_EQ(actual.cols(), expected.cols());
        EXPECT_TRUE(actual.isApprox(expected, 1e-12));
    }
}
