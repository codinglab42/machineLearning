#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>

#include "models/decision_tree_classifier.h"
#include "models/neural_network.h"
#include "utils/math_utils.h"

using namespace models;
using namespace std::chrono;

void generate_binary_dataset(int n_samples, int n_features,
                             Eigen::MatrixXd& X, Eigen::VectorXd& y) {
    X.resize(n_samples, n_features);
    y.resize(n_samples);

    std::mt19937 generator(42);
    std::normal_distribution<> normal(0.0, 1.0);
    for (int row = 0; row < n_samples; ++row) {
        for (int feature = 0; feature < n_features; ++feature) {
            X(row, feature) = normal(generator);
        }
        const double signal =
            std::sin(X(row, 0)) + 0.5 * X(row, 1) * X(row, 2) +
            0.3 * X(row, 3) + std::normal_distribution<>(0.0, 0.3)(generator);
        y(row) = signal > 0.0 ? 1.0 : 0.0;
    }
}

double compute_accuracy(const NeuralNetwork& network,
                        const Eigen::MatrixXd& X,
                        const Eigen::VectorXd& y) {
    const Eigen::VectorXd predictions = network.predict(X);
    Eigen::Index correct = 0;
    for (Eigen::Index index = 0; index < y.size(); ++index) {
        if ((predictions(index) > 0.5) == (y(index) > 0.5)) {
            ++correct;
        }
    }
    return static_cast<double>(correct) / static_cast<double>(y.size());
}

int main() {
    constexpr int samples = 10000;
    constexpr int features = 10;

    Eigen::MatrixXd X;
    Eigen::VectorXd y;
    generate_binary_dataset(samples, features, X, y);
    const auto splits = utils::MathUtils::train_test_split(X, y, 0.2, 42);
    const double positive_fraction = splits[1].second.mean();
    const double baseline = std::max(positive_fraction, 1.0 - positive_fraction);
    if (baseline > 0.8) {
        throw std::runtime_error("Classifier comparison test split is unbalanced");
    }

    std::cout << std::fixed << std::setprecision(6)
              << "model,samples,train_samples,test_samples,features,time_ms,"
                 "accuracy,baseline,configuration\n";

    DecisionTreeClassifier tree(6, 2, 5);
    auto start = steady_clock::now();
    tree.fit(splits[0].first, splits[0].second);
    const double tree_time_ms =
        duration<double, std::milli>(steady_clock::now() - start).count();
    std::cout << "DecisionTree," << samples << ',' << splits[0].first.rows()
              << ',' << splits[1].first.rows() << ',' << features << ','
              << tree_time_ms << ','
              << tree.score(splits[1].first, splits[1].second) << ','
              << baseline
              << ",max_depth=6;min_samples_split=2;min_samples_leaf=5\n";

    NeuralNetwork dense({features, 32, 16, 1}, "relu", "sigmoid",
                        OptimizerType::ADAM, 0.01);
    dense.set_loss_function("binary_crossentropy");
    dense.set_epochs(100);
    dense.set_batch_size(32);
    dense.set_verbose(false);
    start = steady_clock::now();
    dense.fit(splits[0].first, splits[0].second);
    const double dense_time_ms =
        duration<double, std::milli>(steady_clock::now() - start).count();
    std::cout << "Dense," << samples << ',' << splits[0].first.rows() << ','
              << splits[1].first.rows() << ',' << features << ',' << dense_time_ms
              << ',' << compute_accuracy(dense, splits[1].first, splits[1].second)
              << ',' << baseline
              << ",layers=10-32-16-1;optimizer=Adam;learning_rate=0.01;"
                 "loss=binary_crossentropy;epochs=100;batch_size=32\n";
}
