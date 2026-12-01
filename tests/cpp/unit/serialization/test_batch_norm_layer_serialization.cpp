// tests/cpp/unit/serialization/test_batch_norm_layer_serialization.cpp
#include <gtest/gtest.h>
#include <sstream>
#include <fstream>
#include <cstdio>
#include <cstdint>
#include <limits>
#include "components/layers/batch_norm_layer.h"
#include "exceptions/ml_exception.h"

using namespace layers;
using namespace Eigen;

class BatchNormLayerSerializationTest : public ::testing::Test {
protected:
    void SetUp() override {
        layer = std::make_unique<BatchNormLayer>(1e-5, 0.9);
        layer->set_input_shape(8);
        
        input.resize(4, 8);
        input.setRandom();
        
        filename = "test_batchnorm_layer.bin";
    }
    
    void TearDown() override {
        std::remove(filename.c_str());
    }
    
    std::unique_ptr<BatchNormLayer> layer;
    MatrixXd input;
    std::string filename;
};

TEST_F(BatchNormLayerSerializationTest, SaveAndLoad) {
    layer->initialize_weights();
    MatrixXd gamma = MatrixXd::Constant(8, 1, 1.5);
    VectorXd beta = VectorXd::Constant(8, -0.25);
    layer->set_weights(gamma);
    layer->set_biases(beta);
    MatrixXd original_output = layer->forward(input, true);
    
    std::ofstream ofs(filename, std::ios::binary);
    layer->serialize(ofs);
    ofs.close();
    
    BatchNormLayer loaded_layer(1e-5, 0.9);
    std::ifstream ifs(filename, std::ios::binary);
    loaded_layer.deserialize(ifs);
    ifs.close();
    
    MatrixXd original_weights = layer->get_weights();
    MatrixXd loaded_weights = loaded_layer.get_weights();
    EXPECT_TRUE(original_weights.isApprox(loaded_weights));
    EXPECT_TRUE(layer->get_biases().isApprox(loaded_layer.get_biases()));
    
    MatrixXd loaded_output = loaded_layer.forward(input, true);
    EXPECT_TRUE(original_output.isApprox(loaded_output, 1e-6));
}

TEST_F(BatchNormLayerSerializationTest, DeserializeRejectsInvalidSettingsAndTruncatedData) {
    const auto expect_invalid_settings = [](double epsilon, double momentum) {
        std::ostringstream payload(std::ios::out | std::ios::binary);
        const int32_t input_size = 2;
        payload.write(reinterpret_cast<const char*>(&input_size), sizeof(input_size));
        payload.write(reinterpret_cast<const char*>(&epsilon), sizeof(epsilon));
        payload.write(reinterpret_cast<const char*>(&momentum), sizeof(momentum));

        std::istringstream input(payload.str(), std::ios::in | std::ios::binary);
        BatchNormLayer target;
        EXPECT_THROW(target.deserialize(input), ml_exception::DeserializationException);
    };

    expect_invalid_settings(0.0, 0.9);
    expect_invalid_settings(std::numeric_limits<double>::infinity(), 0.9);
    expect_invalid_settings(1e-5, 0.0);
    expect_invalid_settings(1e-5, 1.1);
    expect_invalid_settings(1e-5, std::numeric_limits<double>::quiet_NaN());

    std::ostringstream payload(std::ios::out | std::ios::binary);
    const int32_t input_size = 2;
    const double epsilon = 1e-5;
    payload.write(reinterpret_cast<const char*>(&input_size), sizeof(input_size));
    payload.write(reinterpret_cast<const char*>(&epsilon), sizeof(epsilon));
    std::istringstream truncated(payload.str(), std::ios::in | std::ios::binary);
    BatchNormLayer target;
    EXPECT_THROW(target.deserialize(truncated), ml_exception::DeserializationException);

    layer->initialize_weights();
    std::ostringstream complete_payload(std::ios::out | std::ios::binary);
    layer->serialize(complete_payload);
    std::string truncated_data = complete_payload.str();
    truncated_data.pop_back();
    std::istringstream truncated_vector(truncated_data, std::ios::in | std::ios::binary);
    EXPECT_THROW(target.deserialize(truncated_vector), ml_exception::DeserializationException);
}