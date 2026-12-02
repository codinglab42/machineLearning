#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "models/decision_tree_classifier.h"
#include "utils/math_utils.h"

using namespace models;
using namespace std::chrono;

struct Dataset {
    Eigen::MatrixXd features;
    Eigen::VectorXd labels;
};

Dataset make_dataset(int n_samples, int n_features, unsigned seed) {
    Dataset dataset{Eigen::MatrixXd(n_samples, n_features),
                    Eigen::VectorXd(n_samples)};
    std::mt19937 generator(seed);
    std::normal_distribution<double> normal(0.0, 1.0);

    for (int row = 0; row < n_samples; ++row) {
        for (int feature = 0; feature < n_features; ++feature) {
            dataset.features(row, feature) = normal(generator);
        }
        const double signal =
            std::sin(dataset.features(row, 0)) +
            0.5 * dataset.features(row, 1) * dataset.features(row, 2) +
            0.3 * dataset.features(row, 3) + 0.3 * normal(generator);
        dataset.labels(row) = signal > 0.0 ? 1.0 : 0.0;
    }
    return dataset;
}

void run_case(int value, int n_samples, int n_features, int max_depth) {
    const Dataset dataset = make_dataset(n_samples, n_features, 42);
    const auto splits =
        utils::MathUtils::train_test_split(dataset.features, dataset.labels, 0.2, 42);

    DecisionTreeClassifier model(max_depth, 2, 5);
    const auto start = steady_clock::now();
    model.fit(splits[0].first, splits[0].second);
    const double time_ms =
        duration<double, std::milli>(steady_clock::now() - start).count();
    const double accuracy = model.score(splits[1].first, splits[1].second);
    const double positive_fraction = splits[1].second.mean();
    const double baseline = std::max(positive_fraction, 1.0 - positive_fraction);

    std::cout << value << ' ' << time_ms << ' ' << accuracy << ' ' << baseline
              << '\n';
}

void print_section(const std::string& title, const std::string& heading) {
    std::cout << "\nDECISION TREE - " << title << '\n'
              << std::string(70, '-') << '\n'
              << heading << '\n';
}

int main() {
    std::cout << std::fixed << std::setprecision(4);
    print_section("Scaling con numero di campioni",
                  "Samples Time_ms Accuracy Baseline");
    for (const int samples : std::vector<int>{500, 1000, 5000, 10000}) {
        run_case(samples, samples, 10, 6);
    }

    print_section("Scaling con numero di feature",
                  "Features Time_ms Accuracy Baseline");
    for (const int features : std::vector<int>{5, 10, 20, 50}) {
        run_case(features, 5000, features, 6);
    }

    print_section("Impatto della profondita massima",
                  "MaxDepth Time_ms Accuracy Baseline");
    for (const int depth : std::vector<int>{2, 4, 6, 8}) {
        run_case(depth, 5000, 10, depth);
    }
}
