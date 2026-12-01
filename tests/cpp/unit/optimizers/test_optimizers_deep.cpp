// test/optimizers/optimizer_test.cpp
#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <cmath>
#include <cstring>
#include <limits>
#include <sstream>
#include "utils/serializable.h"
#include "components/optimizers/sgd_optimizer.h"
#include "components/optimizers/momentum_optimizer.h"
#include "components/optimizers/adam_optimizer.h"
#include "components/optimizers/rmsprop_optimizer.h"
#include "components/optimizers/adagrad_optimizer.h"
#include "components/optimizers/optimizer_factory.h"
#include "exceptions/ml_exception.h"

using namespace models;
using namespace testing;

//=============================================================================
// TEST BASE PER TUTTI GLI OPTIMIZER
//=============================================================================

class OptimizerTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Inizializzazione comune
    }
};

TEST_F(OptimizerTest, LearningRateDecay) {
    SGDOptimizer optimizer(1.0, 0.1);  // lr=1.0, decay=0.1
    
    // iterations = 0
    EXPECT_DOUBLE_EQ(optimizer.get_current_learning_rate(), 1.0);
    
    // Simula alcune iterazioni
    Eigen::MatrixXd w(2, 2);
    Eigen::MatrixXd g(2, 2);
    w.setRandom();
    g.setOnes();
    
    for (int i = 0; i < 5; ++i) {
        optimizer.update_weights(w, g);
    }
    
    // Dopo 5 iterazioni: lr = 1.0 / (1.0 + 0.1*5) = 1.0/1.5 = 0.666...
    EXPECT_NEAR(optimizer.get_current_learning_rate(), 0.6666667, 1e-6);
    EXPECT_EQ(optimizer.get_iterations(), 5);
}

TEST_F(OptimizerTest, RejectsInvalidBaseParameters) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(SGDOptimizer(0.0), ml_exception::InvalidParameterException);
    EXPECT_THROW({
        SGDOptimizer invalid(nan);
    }, ml_exception::InvalidParameterException);
    EXPECT_THROW(SGDOptimizer(0.1, -0.1), ml_exception::InvalidParameterException);
    EXPECT_THROW(SGDOptimizer(0.1, std::numeric_limits<double>::infinity()),
                 ml_exception::InvalidParameterException);
    EXPECT_THROW(MomentumOptimizer(0.1, -0.1), ml_exception::InvalidParameterException);
    EXPECT_THROW(MomentumOptimizer(0.1, 1.0), ml_exception::InvalidParameterException);
    EXPECT_THROW({
        MomentumOptimizer invalid(0.1, nan);
    }, ml_exception::InvalidParameterException);
    EXPECT_THROW(AdamOptimizer(0.1, nan), ml_exception::InvalidParameterException);
    EXPECT_THROW(AdamOptimizer(0.1, 0.9, 0.999, nan),
                 ml_exception::InvalidParameterException);
    EXPECT_THROW(RMSpropOptimizer(0.1, nan), ml_exception::InvalidParameterException);
    EXPECT_THROW(RMSpropOptimizer(0.1, 0.9, nan),
                 ml_exception::InvalidParameterException);
    EXPECT_THROW(AdagradOptimizer(0.1, nan), ml_exception::InvalidParameterException);

    SGDOptimizer optimizer;
    EXPECT_THROW(optimizer.set_learning_rate(0.0), ml_exception::InvalidParameterException);
    EXPECT_THROW(optimizer.set_learning_rate(nan), ml_exception::InvalidParameterException);
    EXPECT_THROW(optimizer.set_decay(-0.1), ml_exception::InvalidParameterException);
    EXPECT_THROW(optimizer.set_decay(nan), ml_exception::InvalidParameterException);
}

TEST_F(OptimizerTest, RejectsInvalidSerializedOptimizerSettings) {
    SGDOptimizer original;
    std::ostringstream out(std::ios::binary);
    original.serialize(out);
    const std::string serialized = out.str();

    for (const auto& invalid : {
             std::pair<std::size_t, double>{0, std::numeric_limits<double>::quiet_NaN()},
             {sizeof(double), -0.1}}) {
        std::string data = serialized;
        std::memcpy(&data[invalid.first], &invalid.second, sizeof(invalid.second));
        std::istringstream in(data, std::ios::binary);
        SGDOptimizer restored;
        EXPECT_THROW(restored.deserialize(in), ml_exception::DeserializationException);
    }

    std::string invalid_iterations = serialized;
    const int iterations = -1;
    std::memcpy(&invalid_iterations[2 * sizeof(double)], &iterations, sizeof(iterations));
    std::istringstream in(invalid_iterations, std::ios::binary);
    SGDOptimizer restored;
    EXPECT_THROW(restored.deserialize(in), ml_exception::DeserializationException);
}

TEST_F(OptimizerTest, RejectsInvalidSerializedOptimizerHyperparameters) {
    {
        MomentumOptimizer original;
        std::ostringstream out(std::ios::binary);
        original.serialize(out);
        std::string data = out.str();
        const double momentum = 1.0;
        std::memcpy(&data[2 * sizeof(double) + sizeof(int)], &momentum, sizeof(momentum));
        std::istringstream in(data, std::ios::binary);
        MomentumOptimizer restored;
        EXPECT_THROW(restored.deserialize(in), ml_exception::DeserializationException);

        data = out.str();
        const char invalid_nesterov = 2;
        std::memcpy(&data[2 * sizeof(double) + sizeof(int) + sizeof(double)],
                    &invalid_nesterov, sizeof(invalid_nesterov));
        std::istringstream invalid_flag_in(data, std::ios::binary);
        MomentumOptimizer invalid_flag_restored;
        EXPECT_THROW(invalid_flag_restored.deserialize(invalid_flag_in),
                     ml_exception::DeserializationException);
    }
    {
        AdamOptimizer original;
        std::ostringstream out(std::ios::binary);
        original.serialize(out);
        std::string data = out.str();
        const double beta1 = 1.0;
        std::memcpy(&data[2 * sizeof(double) + sizeof(int)], &beta1, sizeof(beta1));
        std::istringstream in(data, std::ios::binary);
        AdamOptimizer restored;
        EXPECT_THROW(restored.deserialize(in), ml_exception::DeserializationException);
    }
    {
        RMSpropOptimizer original;
        std::ostringstream out(std::ios::binary);
        original.serialize(out);
        std::string data = out.str();
        const double rho = 1.0;
        std::memcpy(&data[2 * sizeof(double) + sizeof(int)], &rho, sizeof(rho));
        std::istringstream in(data, std::ios::binary);
        RMSpropOptimizer restored;
        EXPECT_THROW(restored.deserialize(in), ml_exception::DeserializationException);
    }
    {
        AdagradOptimizer original;
        std::ostringstream out(std::ios::binary);
        original.serialize(out);
        std::string data = out.str();
        const double epsilon = 0.0;
        std::memcpy(&data[2 * sizeof(double) + sizeof(int)], &epsilon, sizeof(epsilon));
        std::istringstream in(data, std::ios::binary);
        AdagradOptimizer restored;
        EXPECT_THROW(restored.deserialize(in), ml_exception::DeserializationException);
    }
}

TEST_F(OptimizerTest, Reset) {
    MomentumOptimizer optimizer(0.01, 0.9);
    
    Eigen::MatrixXd w(2, 2);
    Eigen::MatrixXd g(2, 2);
    w.setRandom();
    g.setOnes();
    
    optimizer.update_weights(w, g);
    EXPECT_EQ(optimizer.get_iterations(), 1);
    
    optimizer.reset();
    EXPECT_EQ(optimizer.get_iterations(), 0);
    
    // Dopo reset, lo stato interno dovrebbe essere vuoto
    auto clone = optimizer.clone();
    // Non possiamo testare direttamente, ma non dovrebbe crashare
}

TEST_F(OptimizerTest, PairedWeightsAndBiasUseTheSameDecayedStep) {
    for (auto type : {OptimizerType::SGD, OptimizerType::MOMENTUM, OptimizerType::ADAM,
                      OptimizerType::RMSPROP, OptimizerType::ADAGRAD}) {
        auto optimizer = OptimizerFactory::create(type, 0.1, {{"decay", 0.5}});
        Eigen::MatrixXd weights = Eigen::MatrixXd::Ones(1, 1);
        Eigen::VectorXd bias = Eigen::VectorXd::Ones(1);
        const Eigen::MatrixXd gradient = Eigen::MatrixXd::Constant(1, 1, 0.25);
        const Eigen::VectorXd bias_gradient = Eigen::VectorXd::Constant(1, 0.25);

        for (int step = 0; step < 3; ++step) {
            optimizer->update_weights(weights, gradient);
            optimizer->update_bias(bias, bias_gradient);
            EXPECT_NEAR(weights(0, 0), bias(0), 1e-12) << optimizer->get_type_str();
            EXPECT_EQ(optimizer->get_iterations(), step + 1);
        }
    }
}

TEST_F(OptimizerTest, AdamRejectsBiasBeforeWeights) {
    AdamOptimizer optimizer(0.1);
    Eigen::VectorXd bias = Eigen::VectorXd::Ones(1);
    const Eigen::VectorXd gradient = Eigen::VectorXd::Constant(1, 0.25);
    EXPECT_THROW(optimizer.update_bias(bias, gradient), ml_exception::NotFittedException);
}

TEST_F(OptimizerTest, DecayedUpdatesMatchScalarReferences) {
    struct Reference {
        OptimizerType type;
        double first;
        double second;
    };
    const Reference references[] = {
        {OptimizerType::SGD, 0.975, 1.008333333333333},
        {OptimizerType::MOMENTUM, 0.975, 0.985833333333333},
        {OptimizerType::ADAM, 0.900000004, 0.924406905185031},
        {OptimizerType::RMSPROP, 0.683772273983157, 0.874248453574994},
        {OptimizerType::ADAGRAD, 0.900000004, 0.959628482333328},
    };
    for (const auto& reference : references) {
        auto optimizer = OptimizerFactory::create(reference.type, 0.1, {{"decay", 0.5}});
        Eigen::MatrixXd weights = Eigen::MatrixXd::Ones(1, 1);
        Eigen::VectorXd bias = Eigen::VectorXd::Ones(1);
        for (int step = 0; step < 2; ++step) {
            const double value = step == 0 ? 0.25 : -0.5;
            const Eigen::MatrixXd gradient = Eigen::MatrixXd::Constant(1, 1, value);
            const Eigen::VectorXd bias_gradient = Eigen::VectorXd::Constant(1, value);
            optimizer->update_weights(weights, gradient);
            optimizer->update_bias(bias, bias_gradient);
            const double expected = step == 0 ? reference.first : reference.second;
            EXPECT_NEAR(weights(0, 0), expected, 1e-12) << optimizer->get_type_str();
            EXPECT_NEAR(bias(0), expected, 1e-12) << optimizer->get_type_str();
        }
        optimizer->reset();
        weights.setOnes();
        bias.setOnes();
        const Eigen::MatrixXd gradient = Eigen::MatrixXd::Constant(1, 1, 0.25);
        const Eigen::VectorXd bias_gradient = Eigen::VectorXd::Constant(1, 0.25);
        optimizer->update_weights(weights, gradient);
        optimizer->update_bias(bias, bias_gradient);
        EXPECT_NEAR(weights(0, 0), reference.first, 1e-12);
        EXPECT_NEAR(bias(0), reference.first, 1e-12);
    }
}

//=============================================================================
// SGD OPTIMIZER TESTS
//=============================================================================

class SGDOptimizerTest : public ::testing::Test {
protected:
    void SetUp() override {
        optimizer = std::make_unique<SGDOptimizer>(0.01, 0.0);
    }
    
    std::unique_ptr<SGDOptimizer> optimizer;
};

TEST_F(SGDOptimizerTest, BasicUpdate) {
    Eigen::MatrixXd w(2, 2);
    w << 1.0, 2.0,
         3.0, 4.0;
    
    Eigen::MatrixXd g(2, 2);
    g << 0.1, 0.1,
         0.1, 0.1;
    
    Eigen::MatrixXd expected = w - 0.01 * g;
    
    optimizer->update_weights(w, g);
    
    EXPECT_TRUE(w.isApprox(expected));
}

TEST_F(SGDOptimizerTest, BiasUpdate) {
    Eigen::VectorXd b(3);
    b << 1.0, 2.0, 3.0;
    
    Eigen::VectorXd g(3);
    g << 0.1, 0.1, 0.1;
    
    Eigen::VectorXd expected = b - 0.01 * g;
    
    optimizer->update_bias(b, g);
    
    EXPECT_TRUE(b.isApprox(expected));
}

TEST_F(SGDOptimizerTest, Clone) {
    auto clone = optimizer->clone();
    
    EXPECT_EQ(clone->get_type(), optimizer->get_type());
    EXPECT_EQ(clone->get_learning_rate(), optimizer->get_learning_rate());
    EXPECT_EQ(clone->get_decay(), optimizer->get_decay());
}

//=============================================================================
// MOMENTUM OPTIMIZER TESTS
//=============================================================================

class MomentumOptimizerTest : public ::testing::TestWithParam<bool> {
protected:
    void SetUp() override {
        nesterov = GetParam();
        optimizer = std::make_unique<MomentumOptimizer>(0.01, 0.9, 0.0, nesterov);
    }
    
    bool nesterov;
    std::unique_ptr<MomentumOptimizer> optimizer;
};

TEST_P(MomentumOptimizerTest, FirstUpdate) {
    Eigen::MatrixXd w(2, 2);
    w << 1.0, 2.0,
         3.0, 4.0;
    
    Eigen::MatrixXd g(2, 2);
    g << 0.1, 0.1,
         0.1, 0.1;
    
    Eigen::MatrixXd w_before = w;
    optimizer->update_weights(w, g);
    
    // Al primo update, velocity = -lr * g
    // weights += velocity (o formula Nesterov)
    EXPECT_FALSE(w.isApprox(w_before));  // Dovrebbe cambiare
}

TEST_P(MomentumOptimizerTest, SecondUpdate) {
    Eigen::MatrixXd w(2, 2);
    w << 1.0, 2.0,
         3.0, 4.0;
    
    Eigen::MatrixXd g(2, 2);
    g << 0.1, 0.1,
         0.1, 0.1;
    
    Eigen::MatrixXd w1 = w;
    optimizer->update_weights(w1, g);  // primo update
    
    Eigen::MatrixXd w2 = w1;
    optimizer->update_weights(w2, g);  // secondo update
    
    // Il secondo update dovrebbe essere diverso dal primo (momentum accumulato)
    EXPECT_FALSE((w2 - w1).isApprox(w1 - w));
}

TEST_P(MomentumOptimizerTest, BiasUpdate) {
    Eigen::VectorXd b(3);
    b << 1.0, 2.0, 3.0;
    
    Eigen::VectorXd g(3);
    g << 0.1, 0.1, 0.1;
    
    Eigen::VectorXd b_before = b;
    optimizer->update_bias(b, g);
    
    EXPECT_FALSE(b.isApprox(b_before));
}

TEST_P(MomentumOptimizerTest, Clone) {
    auto clone = optimizer->clone();
    
    EXPECT_EQ(clone->get_type(), optimizer->get_type());
    EXPECT_EQ(clone->get_learning_rate(), optimizer->get_learning_rate());
    
    // Test che lo stato venga copiato
    Eigen::MatrixXd w(2, 2);
    w.setRandom();
    Eigen::MatrixXd g(2, 2);
    g.setOnes();
    
    optimizer->update_weights(w, g);
    clone->update_weights(w, g);  // Dovrebbe funzionare
}

INSTANTIATE_TEST_SUITE_P(
    MomentumVariants,
    MomentumOptimizerTest,
    ::testing::Bool()
);

//=============================================================================
// ADAM OPTIMIZER TESTS
//=============================================================================

class AdamOptimizerTest : public ::testing::Test {
protected:
    void SetUp() override {
        optimizer = std::make_unique<AdamOptimizer>(0.001, 0.9, 0.999, 1e-8);
    }
    
    std::unique_ptr<AdamOptimizer> optimizer;
};

TEST_F(AdamOptimizerTest, FirstUpdate) {
    Eigen::MatrixXd w(2, 2);
    w << 1.0, 2.0,
         3.0, 4.0;
    
    Eigen::MatrixXd g(2, 2);
    g << 0.1, 0.1,
         0.1, 0.1;
    
    Eigen::MatrixXd w_before = w;
    optimizer->update_weights(w, g);
    
    EXPECT_FALSE(w.isApprox(w_before));
    EXPECT_EQ(optimizer->get_iterations(), 1);
}

TEST_F(AdamOptimizerTest, MultipleUpdates) {
    Eigen::MatrixXd w(2, 2);
    w << 1.0, 2.0,
         3.0, 4.0;
    
    Eigen::MatrixXd g(2, 2);
    g << 0.1, 0.1,
         0.1, 0.1;
    
    std::vector<Eigen::MatrixXd> steps;
    
    for (int i = 0; i < 5; ++i) {
        steps.push_back(w);
        optimizer->update_weights(w, g);
    }
    
    // Verifica che gli step siano diversi
    for (size_t i = 1; i < steps.size(); ++i) {
        EXPECT_FALSE(steps[i].isApprox(steps[i-1]));
    }
}

TEST_F(AdamOptimizerTest, BiasUpdate) {
    Eigen::VectorXd b(3);
    b << 1.0, 2.0, 3.0;
    
    Eigen::VectorXd g(3);
    g << 0.1, 0.1, 0.1;
    
    Eigen::VectorXd b_before = b;
    Eigen::MatrixXd weights = Eigen::MatrixXd::Ones(1, 3);
    Eigen::MatrixXd weight_gradient = Eigen::MatrixXd::Constant(1, 3, 0.1);
    optimizer->update_weights(weights, weight_gradient);
    optimizer->update_bias(b, g);
    
    EXPECT_FALSE(b.isApprox(b_before));
}

TEST_F(AdamOptimizerTest, Clone) {
    auto clone = optimizer->clone();
    
    EXPECT_EQ(clone->get_type(), optimizer->get_type());
    EXPECT_EQ(clone->get_learning_rate(), optimizer->get_learning_rate());
    
    // Test che lo stato venga copiato
    Eigen::MatrixXd w(2, 2);
    w.setRandom();
    Eigen::MatrixXd g(2, 2);
    g.setOnes();
    
    optimizer->update_weights(w, g);
    clone->update_weights(w, g);  // Dovrebbe funzionare
}

TEST_F(AdamOptimizerTest, ParameterBounds) {
    // Beta devono essere tra 0 e 1
    EXPECT_THROW(AdamOptimizer(0.001, 1.5, 0.999), ml_exception::InvalidParameterException);
    EXPECT_THROW(AdamOptimizer(0.001, 0.9, 1.5), ml_exception::InvalidParameterException);
    EXPECT_THROW(AdamOptimizer(0.001, 0.9, 0.999, -1e-8), ml_exception::InvalidParameterException);
}

//=============================================================================
// RMSPROP OPTIMIZER TESTS
//=============================================================================

TEST(RMSpropOptimizerTest, UpdatesWeightsAndBias) {
    RMSpropOptimizer optimizer(0.1, 0.9, 1e-8);
    Eigen::MatrixXd weights = Eigen::MatrixXd::Constant(1, 1, 1.0);
    Eigen::MatrixXd gradient = Eigen::MatrixXd::Constant(1, 1, 2.0);
    Eigen::VectorXd bias = Eigen::VectorXd::Constant(1, 1.0);
    Eigen::VectorXd bias_gradient = Eigen::VectorXd::Constant(1, 2.0);
    const double expected_step = 0.1 * 2.0 / (std::sqrt(0.4) + 1e-8);

    optimizer.update_weights(weights, gradient);
    optimizer.update_bias(bias, bias_gradient);

    EXPECT_NEAR(weights(0, 0), 1.0 - expected_step, 1e-12);
    EXPECT_NEAR(bias(0), 1.0 - expected_step, 1e-12);
    EXPECT_EQ(optimizer.get_iterations(), 1);
}

TEST(RMSpropOptimizerTest, AppliesMomentumAndReset) {
    RMSpropOptimizer optimizer(0.1, 0.9, 1e-8, 0.0, 0.5);
    Eigen::MatrixXd weights = Eigen::MatrixXd::Constant(1, 1, 1.0);
    const Eigen::MatrixXd gradient = Eigen::MatrixXd::Ones(1, 1);
    const double first_step = 0.1 / (std::sqrt(0.1) + 1e-8);
    const double second_step = 0.1 / (std::sqrt(0.19) + 1e-8);

    optimizer.update_weights(weights, gradient);
    optimizer.update_weights(weights, gradient);

    EXPECT_NEAR(weights(0, 0), 1.0 - first_step - (0.5 * first_step + second_step), 1e-12);
    EXPECT_EQ(optimizer.get_iterations(), 2);

    optimizer.reset();
    EXPECT_EQ(optimizer.get_iterations(), 0);
    weights.setConstant(1.0);
    optimizer.update_weights(weights, gradient);
    EXPECT_NEAR(weights(0, 0), 1.0 - first_step, 1e-12);
}

TEST(RMSpropOptimizerTest, RejectsInvalidParameters) {
    EXPECT_THROW(RMSpropOptimizer(0.0), ml_exception::InvalidParameterException);
    EXPECT_THROW(RMSpropOptimizer(0.1, 1.0), ml_exception::InvalidParameterException);
    EXPECT_THROW(RMSpropOptimizer(0.1, 0.9, 0.0), ml_exception::InvalidParameterException);
    EXPECT_THROW(RMSpropOptimizer(0.1, 0.9, 1e-8, -0.1), ml_exception::InvalidParameterException);
    EXPECT_THROW(RMSpropOptimizer(0.1, 0.9, 1e-8, 0.0, 1.0), ml_exception::InvalidParameterException);
}

TEST(RMSpropOptimizerTest, ClonePreservesOptimizerState) {
    RMSpropOptimizer optimizer(0.1, 0.9, 1e-8, 0.0, 0.5);
    Eigen::MatrixXd weights = Eigen::MatrixXd::Ones(1, 1);
    const Eigen::MatrixXd gradient = Eigen::MatrixXd::Ones(1, 1);
    optimizer.update_weights(weights, gradient);
    auto clone = optimizer.clone();

    Eigen::MatrixXd original_weights = Eigen::MatrixXd::Ones(1, 1);
    Eigen::MatrixXd cloned_weights = original_weights;
    optimizer.update_weights(original_weights, gradient);
    clone->update_weights(cloned_weights, gradient);

    EXPECT_TRUE(original_weights.isApprox(cloned_weights));
    EXPECT_EQ(clone->get_iterations(), optimizer.get_iterations());
}

//=============================================================================
// ADAGRAD OPTIMIZER TESTS
//=============================================================================

TEST(AdagradOptimizerTest, UpdatesWeightsAndBias) {
    AdagradOptimizer optimizer(0.1, 1e-8);
    Eigen::MatrixXd weights = Eigen::MatrixXd::Constant(1, 1, 1.0);
    Eigen::MatrixXd gradient = Eigen::MatrixXd::Constant(1, 1, 2.0);
    Eigen::VectorXd bias = Eigen::VectorXd::Constant(1, 1.0);
    Eigen::VectorXd bias_gradient = Eigen::VectorXd::Constant(1, 2.0);
    const double expected_step = 0.1 * 2.0 / (2.0 + 1e-8);

    optimizer.update_weights(weights, gradient);
    optimizer.update_bias(bias, bias_gradient);

    EXPECT_NEAR(weights(0, 0), 1.0 - expected_step, 1e-12);
    EXPECT_NEAR(bias(0), 1.0 - expected_step, 1e-12);
    EXPECT_EQ(optimizer.get_iterations(), 1);
}

TEST(AdagradOptimizerTest, AccumulatesGradientsAndReset) {
    AdagradOptimizer optimizer(0.1, 1e-8);
    Eigen::MatrixXd weights = Eigen::MatrixXd::Constant(1, 1, 1.0);
    const Eigen::MatrixXd gradient = Eigen::MatrixXd::Ones(1, 1);
    const double first_step = 0.1 / (1.0 + 1e-8);
    const double second_step = 0.1 / (std::sqrt(2.0) + 1e-8);

    optimizer.update_weights(weights, gradient);
    optimizer.update_weights(weights, gradient);

    EXPECT_NEAR(weights(0, 0), 1.0 - first_step - second_step, 1e-12);
    EXPECT_EQ(optimizer.get_iterations(), 2);

    optimizer.reset();
    EXPECT_EQ(optimizer.get_iterations(), 0);
    weights.setConstant(1.0);
    optimizer.update_weights(weights, gradient);
    EXPECT_NEAR(weights(0, 0), 1.0 - first_step, 1e-12);
}

TEST(AdagradOptimizerTest, RejectsInvalidParameters) {
    EXPECT_THROW(AdagradOptimizer(0.0), ml_exception::InvalidParameterException);
    EXPECT_THROW(AdagradOptimizer(0.1, 0.0), ml_exception::InvalidParameterException);
    EXPECT_THROW(AdagradOptimizer(0.1, 1e-8, -0.1), ml_exception::InvalidParameterException);
}

TEST(AdagradOptimizerTest, ClonePreservesOptimizerState) {
    AdagradOptimizer optimizer(0.1, 1e-8);
    Eigen::MatrixXd weights = Eigen::MatrixXd::Ones(1, 1);
    const Eigen::MatrixXd gradient = Eigen::MatrixXd::Ones(1, 1);
    optimizer.update_weights(weights, gradient);
    auto clone = optimizer.clone();

    Eigen::MatrixXd original_weights = Eigen::MatrixXd::Ones(1, 1);
    Eigen::MatrixXd cloned_weights = original_weights;
    optimizer.update_weights(original_weights, gradient);
    clone->update_weights(cloned_weights, gradient);

    EXPECT_TRUE(original_weights.isApprox(cloned_weights));
    EXPECT_EQ(clone->get_iterations(), optimizer.get_iterations());
}

//=============================================================================
// OPTIMIZER FACTORY TESTS
//=============================================================================

class OptimizerFactoryTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Inizializzazione
    }
};

TEST_F(OptimizerFactoryTest, CreateSGD) {
    auto optimizer = OptimizerFactory::create("sgd", 0.01);
    
    EXPECT_EQ(optimizer->get_type(), OptimizerType::SGD);
    EXPECT_EQ(optimizer->get_type_str(), "sgd");
    EXPECT_DOUBLE_EQ(optimizer->get_learning_rate(), 0.01);
}

TEST_F(OptimizerFactoryTest, CreateMomentum) {
    std::unordered_map<std::string, double> params;
    params["momentum"] = 0.9;
    
    auto optimizer = OptimizerFactory::create("momentum", 0.01, params);
    
    EXPECT_EQ(optimizer->get_type(), OptimizerType::MOMENTUM);
    EXPECT_EQ(optimizer->get_type_str(), "momentum");
}

TEST_F(OptimizerFactoryTest, CreateAdam) {
    std::unordered_map<std::string, double> params;
    params["beta1"] = 0.9;
    params["beta2"] = 0.999;
    params["epsilon"] = 1e-8;
    
    auto optimizer = OptimizerFactory::create("adam", 0.001, params);
    
    EXPECT_EQ(optimizer->get_type(), OptimizerType::ADAM);
    EXPECT_EQ(optimizer->get_type_str(), "adam");
}

TEST_F(OptimizerFactoryTest, CreateRMSpropAndAdagrad) {
    std::unordered_map<std::string, double> rmsprop_params{{"rho", 0.8}, {"momentum", 0.2}};
    auto rmsprop = OptimizerFactory::create("rmsprop", 0.01, rmsprop_params);
    auto adagrad = OptimizerFactory::create(OptimizerType::ADAGRAD, 0.02);

    EXPECT_EQ(rmsprop->get_type(), OptimizerType::RMSPROP);
    EXPECT_EQ(rmsprop->get_type_str(), "rmsprop");
    EXPECT_DOUBLE_EQ(rmsprop->get_learning_rate(), 0.01);
    EXPECT_EQ(adagrad->get_type(), OptimizerType::ADAGRAD);
    EXPECT_EQ(adagrad->get_type_str(), "adagrad");
    EXPECT_DOUBLE_EQ(adagrad->get_learning_rate(), 0.02);
}

TEST_F(OptimizerFactoryTest, InvalidType) {
    EXPECT_THROW(OptimizerFactory::create("invalid"), ml_exception::InvalidParameterException);
}

TEST_F(OptimizerFactoryTest, StringConversion) {
    EXPECT_EQ(OptimizerFactory::string_to_type("sgd"), OptimizerType::SGD);
    EXPECT_EQ(OptimizerFactory::string_to_type("momentum"), OptimizerType::MOMENTUM);
    EXPECT_EQ(OptimizerFactory::string_to_type("adam"), OptimizerType::ADAM);
    EXPECT_EQ(OptimizerFactory::string_to_type("rmsprop"), OptimizerType::RMSPROP);
    EXPECT_EQ(OptimizerFactory::string_to_type("adagrad"), OptimizerType::ADAGRAD);
    
    EXPECT_EQ(OptimizerFactory::type_to_string(OptimizerType::SGD), "sgd");
    EXPECT_EQ(OptimizerFactory::type_to_string(OptimizerType::MOMENTUM), "momentum");
    EXPECT_EQ(OptimizerFactory::type_to_string(OptimizerType::ADAM), "adam");
    EXPECT_EQ(OptimizerFactory::type_to_string(OptimizerType::RMSPROP), "rmsprop");
    EXPECT_EQ(OptimizerFactory::type_to_string(OptimizerType::ADAGRAD), "adagrad");
}

//=============================================================================
// SERIALIZATION TESTS
//=============================================================================

TEST_F(OptimizerTest, SGDSerialization) {
    SGDOptimizer original(0.01, 0.1);
    
    std::stringstream ss;
    original.serialize(ss);
    
    SGDOptimizer deserialized(0.01, 0.0);
    deserialized.deserialize(ss);
    
    EXPECT_DOUBLE_EQ(deserialized.get_learning_rate(), original.get_learning_rate());
    EXPECT_DOUBLE_EQ(deserialized.get_decay(), original.get_decay());
    EXPECT_EQ(deserialized.get_iterations(), original.get_iterations());
}

TEST_F(OptimizerTest, MomentumSerialization) {
    MomentumOptimizer original(0.01, 0.9, 0.1, true);
    
    std::stringstream ss;
    original.serialize(ss);
    
    MomentumOptimizer deserialized(0.01, 0.0);
    deserialized.deserialize(ss);
    
    EXPECT_DOUBLE_EQ(deserialized.get_learning_rate(), original.get_learning_rate());
    EXPECT_DOUBLE_EQ(deserialized.get_decay(), original.get_decay());
}

TEST_F(OptimizerTest, AdamSerialization) {
    AdamOptimizer original(0.001, 0.9, 0.999, 1e-8, 0.1);
    
    // Fai qualche update per popolare lo stato
    Eigen::MatrixXd w(2, 2);
    w.setRandom();
    Eigen::MatrixXd g(2, 2);
    g.setOnes();
    original.update_weights(w, g);
    
    std::stringstream ss;
    original.serialize(ss);
    
    AdamOptimizer deserialized;
    deserialized.deserialize(ss);
    
    EXPECT_DOUBLE_EQ(deserialized.get_learning_rate(), original.get_learning_rate());
    EXPECT_DOUBLE_EQ(deserialized.get_decay(), original.get_decay());
    EXPECT_EQ(deserialized.get_iterations(), original.get_iterations());
    
    // Dopo deserializzazione, un altro update dovrebbe funzionare
    EXPECT_NO_THROW(deserialized.update_weights(w, g));
}

TEST_F(OptimizerTest, RMSpropSerialization) {
    RMSpropOptimizer original(0.001, 0.8, 1e-7, 0.1, 0.2);
    Eigen::MatrixXd weights = Eigen::MatrixXd::Ones(2, 2);
    const Eigen::MatrixXd gradient = Eigen::MatrixXd::Constant(2, 2, 0.5);
    original.update_weights(weights, gradient);

    std::stringstream ss;
    original.serialize(ss);

    RMSpropOptimizer deserialized;
    deserialized.deserialize(ss);
    Eigen::MatrixXd original_next = Eigen::MatrixXd::Ones(2, 2);
    Eigen::MatrixXd deserialized_next = original_next;
    original.update_weights(original_next, gradient);
    deserialized.update_weights(deserialized_next, gradient);

    EXPECT_TRUE(original_next.isApprox(deserialized_next));
    EXPECT_EQ(deserialized.get_iterations(), original.get_iterations());
}

TEST_F(OptimizerTest, AdagradSerialization) {
    AdagradOptimizer original(0.01, 1e-7, 0.1);
    Eigen::MatrixXd weights = Eigen::MatrixXd::Ones(2, 2);
    const Eigen::MatrixXd gradient = Eigen::MatrixXd::Constant(2, 2, 0.5);
    original.update_weights(weights, gradient);

    std::stringstream ss;
    original.serialize(ss);

    AdagradOptimizer deserialized;
    deserialized.deserialize(ss);
    Eigen::MatrixXd original_next = Eigen::MatrixXd::Ones(2, 2);
    Eigen::MatrixXd deserialized_next = original_next;
    original.update_weights(original_next, gradient);
    deserialized.update_weights(deserialized_next, gradient);

    EXPECT_TRUE(original_next.isApprox(deserialized_next));
    EXPECT_EQ(deserialized.get_iterations(), original.get_iterations());
}

//=============================================================================
// MAIN
//=============================================================================

int main(int argc, char **argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}