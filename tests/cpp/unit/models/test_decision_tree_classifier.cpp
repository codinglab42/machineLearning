#include <gtest/gtest.h>
#include <Eigen/Dense>

#include "exceptions/ml_exception.h"
#include "models/decision_tree_classifier.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {

template <typename T>
T read_payload_scalar(const std::string& payload, std::size_t offset) {
    if (offset > payload.size() || sizeof(T) > payload.size() - offset) {
        throw std::out_of_range("Payload scalar is out of range");
    }
    T value;
    std::memcpy(&value, payload.data() + offset, sizeof(T));
    return value;
}

template <typename T>
void write_payload_scalar(std::string& payload, std::size_t offset, T value) {
    if (offset > payload.size() || sizeof(T) > payload.size() - offset) {
        throw std::out_of_range("Payload scalar is out of range");
    }
    std::memcpy(payload.data() + offset, &value, sizeof(T));
}

template <typename T>
void append_payload_scalar(std::string& payload, T value) {
    payload.append(reinterpret_cast<const char*>(&value), sizeof(T));
}

struct SerializedNodeOffsets {
    std::size_t offset;
    std::size_t size;
    std::size_t left_child;
    bool is_leaf;
};

std::vector<SerializedNodeOffsets> serialized_node_offsets(
    const std::string& payload) {
    constexpr std::size_t n_classes_offset =
        2 * sizeof(std::uint32_t) + 3 * sizeof(std::int32_t) +
        sizeof(std::uint8_t) + sizeof(std::uint64_t);
    constexpr std::size_t n_nodes_offset = n_classes_offset + sizeof(std::uint64_t);
    constexpr std::size_t nodes_offset = n_nodes_offset + sizeof(std::uint64_t);
    const std::uint64_t n_classes =
        read_payload_scalar<std::uint64_t>(payload, n_classes_offset);
    const std::uint64_t n_nodes =
        read_payload_scalar<std::uint64_t>(payload, n_nodes_offset);
    std::size_t offset =
        nodes_offset + static_cast<std::size_t>(n_classes) * sizeof(double);
    std::vector<SerializedNodeOffsets> result;
    result.reserve(static_cast<std::size_t>(n_nodes));

    for (std::uint64_t index = 0; index < n_nodes; ++index) {
        const bool is_leaf = read_payload_scalar<std::uint8_t>(payload, offset) == 1;
        const std::size_t node_size =
            sizeof(std::uint8_t) + sizeof(std::int64_t) + sizeof(double) +
            2 * sizeof(std::uint64_t) +
            (is_leaf ? static_cast<std::size_t>(n_classes) * sizeof(double) : 0);
        result.push_back(
            {offset, node_size,
             offset + sizeof(std::uint8_t) + sizeof(std::int64_t) + sizeof(double),
             is_leaf});
        offset += node_size;
    }
    return result;
}

std::filesystem::path temporary_model_path(const std::string& suffix) {
    return std::filesystem::temp_directory_path() /
           ("decision_tree_classifier_" + suffix + ".bin");
}

std::string serialized_nested_tree() {
    Eigen::MatrixXd X(8, 1);
    X << 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0;
    Eigen::VectorXd y(8);
    y << 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0;
    models::DecisionTreeClassifier model;
    model.fit(X, y);

    std::stringstream output;
    model.serialize_binary(output);
    return output.str();
}

}  // namespace

TEST(DecisionTreeClassifierTest, ConstructorAndUnfittedState) {
    models::DecisionTreeClassifier model;

    EXPECT_EQ(model.get_model_type(), "DecisionTreeClassifier");
    EXPECT_FALSE(model.is_fitted());
    EXPECT_EQ(model.max_depth(), -1);
    EXPECT_EQ(model.min_samples_split(), 2);
    EXPECT_EQ(model.min_samples_leaf(), 1);
    EXPECT_THROW(model.predict(Eigen::MatrixXd::Ones(1, 1)),
                 ml_exception::NotFittedException);
    EXPECT_THROW(model.decision_path(Eigen::MatrixXd::Ones(1, 1)),
                 ml_exception::NotFittedException);
    EXPECT_THROW(model.export_text(), ml_exception::NotFittedException);
}

TEST(DecisionTreeClassifierTest, DecisionPathAndExportSurviveSerialization) {
    Eigen::MatrixXd X(6, 1);
    X << 0, 1, 2, 3, std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::quiet_NaN();
    Eigen::VectorXd y(6);
    y << 0, 0, 1, 1, 0, 0;
    models::DecisionTreeClassifier model;
    model.fit(X, y);
    ASSERT_EQ(model.node_count(), 3U);
    const Eigen::MatrixXi path = model.decision_path(X);
    ASSERT_EQ(path.rows(), 6);
    ASSERT_EQ(path.cols(), 3);
    for (Eigen::Index row = 0; row < X.rows(); ++row) {
        EXPECT_EQ(path(row, 0), 1);
        EXPECT_EQ(path.row(row).sum(), 2);
        EXPECT_EQ(path(row, 1), y(row) == 0 ? 1 : 0);
    }
    const std::string text = model.export_text();
    EXPECT_NE(text.find("node 0: feature[0] <= "), std::string::npos);
    EXPECT_NE(text.find("NaN=left"), std::string::npos);
    EXPECT_NE(text.find("node 1: class=0"), std::string::npos);
    EXPECT_NE(text.find("node 2: class=1"), std::string::npos);

    std::stringstream stream;
    model.serialize_binary(stream);
    models::DecisionTreeClassifier restored;
    restored.deserialize_binary(stream);
    EXPECT_EQ(restored.decision_path(X), path);
    EXPECT_EQ(restored.export_text(), text);

    X(0, 0) = std::numeric_limits<double>::infinity();
    EXPECT_THROW(model.decision_path(X), ml_exception::InvalidParameterException);
}

TEST(DecisionTreeClassifierTest, DecisionPathRespectsCategoricalAndPrunedTrees) {
    Eigen::MatrixXd X(4, 1);
    X << 0, 1, 2, 0;
    Eigen::VectorXd y(4);
    y << 1, 0, 1, 1;
    models::DecisionTreeClassifier categorical(1, 2, 1, {0});
    categorical.fit(X, y);
    EXPECT_NE(categorical.export_text().find("feature[0] == 1"), std::string::npos);
    const auto path = categorical.decision_path(X);
    EXPECT_EQ(path(1, 1), 1);
    EXPECT_EQ(path(0, 2), 1);
    models::DecisionTreeClassifier pruned(-1, 2, 1, {},
                                          models::SplitCriterion::Gini, 10.0);
    pruned.fit(X, y);
    EXPECT_EQ(pruned.decision_path(X).cols(), 1);
    EXPECT_EQ(pruned.decision_path(X).sum(), X.rows());
}

TEST(DecisionTreeClassifierTest, FitsBinaryTreeAndReturnsLabelsAndProbabilities) {
    Eigen::MatrixXd X(4, 1);
    X << 1.0, 2.0, 5.0, 6.0;
    Eigen::VectorXd y(4);
    y << 0.0, 0.0, 1.0, 1.0;

    models::DecisionTreeClassifier model;
    model.fit(X, y);

    EXPECT_TRUE(model.is_fitted());
    EXPECT_TRUE(model.classes().isApprox(
        (Eigen::VectorXd(2) << 0.0, 1.0).finished()));
    EXPECT_TRUE(model.predict(X).isApprox(y));

    const Eigen::MatrixXd probabilities = model.predict_proba(X);
    ASSERT_EQ(probabilities.rows(), 4);
    ASSERT_EQ(probabilities.cols(), 2);
    EXPECT_TRUE(probabilities.isApprox(
        (Eigen::MatrixXd(4, 2) << 1.0, 0.0,
         1.0, 0.0,
         0.0, 1.0,
         0.0, 1.0).finished()));

    Eigen::MatrixXd boundary(2, 1);
    boundary << 3.5, std::nextafter(3.5, std::numeric_limits<double>::infinity());
    EXPECT_TRUE(model.predict(boundary).isApprox(
        (Eigen::VectorXd(2) << 0.0, 1.0).finished()));
    EXPECT_DOUBLE_EQ(model.score(X, y), 1.0);
}

TEST(DecisionTreeClassifierTest, SupportsMulticlassAndSortsClasses) {
    Eigen::MatrixXd X(6, 1);
    X << 0.0, 1.0, 2.0, 3.0, 4.0, 5.0;
    Eigen::VectorXd y(6);
    y << 10.0, 10.0, -5.0, -5.0, 2.0, 2.0;

    models::DecisionTreeClassifier model;
    model.fit(X, y);

    Eigen::VectorXd expected_classes(3);
    expected_classes << -5.0, 2.0, 10.0;
    EXPECT_TRUE(model.classes().isApprox(expected_classes));
    EXPECT_TRUE(model.predict(X).isApprox(y));

    const Eigen::MatrixXd probabilities = model.predict_proba(X);
    ASSERT_EQ(probabilities.rows(), 6);
    ASSERT_EQ(probabilities.cols(), 3);
    EXPECT_TRUE(probabilities.row(0).isApprox(
        (Eigen::RowVectorXd(3) << 0.0, 0.0, 1.0).finished()));
    EXPECT_TRUE(probabilities.row(2).isApprox(
        (Eigen::RowVectorXd(3) << 1.0, 0.0, 0.0).finished()));
    EXPECT_TRUE(probabilities.row(4).isApprox(
        (Eigen::RowVectorXd(3) << 0.0, 1.0, 0.0).finished()));
}

TEST(DecisionTreeClassifierTest, LeafProbabilitiesAndClassTiesAreDeterministic) {
    Eigen::MatrixXd X = Eigen::MatrixXd::Constant(4, 1, 3.0);
    Eigen::VectorXd y(4);
    y << 20.0, 10.0, 10.0, 20.0;

    models::DecisionTreeClassifier model;
    model.fit(X, y);

    Eigen::VectorXd expected_classes(2);
    expected_classes << 10.0, 20.0;
    EXPECT_TRUE(model.classes().isApprox(expected_classes));
    EXPECT_TRUE(model.predict(X).isApprox(Eigen::VectorXd::Constant(4, 10.0)));

    const Eigen::MatrixXd probabilities = model.predict_proba(X);
    EXPECT_TRUE(probabilities.isApprox(
        (Eigen::MatrixXd(4, 2) << 0.5, 0.5,
         0.5, 0.5,
         0.5, 0.5,
         0.5, 0.5).finished()));
}

TEST(DecisionTreeClassifierTest, KeepsDuplicateFeatureValuesTogether) {
    Eigen::MatrixXd X(4, 1);
    X << 1.0, 1.0, 1.0, 5.0;
    Eigen::VectorXd y(4);
    y << 0.0, 0.0, 1.0, 1.0;

    models::DecisionTreeClassifier model;
    model.fit(X, y);

    Eigen::MatrixXd probes(2, 1);
    probes << 1.0, 5.0;
    EXPECT_TRUE(model.predict_proba(probes).isApprox(
        (Eigen::MatrixXd(2, 2) << 2.0 / 3.0, 1.0 / 3.0,
         0.0, 1.0).finished()));
}

TEST(DecisionTreeClassifierTest, HandlesExtremeAndAdjacentFiniteThresholds) {
    const auto check_split = [](double lower, double upper,
                                double probe_between) {
        Eigen::MatrixXd X(4, 1);
        X << lower, lower, upper, upper;
        Eigen::VectorXd y(4);
        y << 0.0, 0.0, 1.0, 1.0;

        models::DecisionTreeClassifier model;
        model.fit(X, y);

        Eigen::MatrixXd probes(3, 1);
        probes << lower, probe_between, upper;
        EXPECT_TRUE(model.predict(probes).isApprox(
            (Eigen::VectorXd(3) << 0.0, 0.0, 1.0).finished()));
    };

    check_split(-std::numeric_limits<double>::max(),
                std::numeric_limits<double>::max(), 0.0);
    check_split(1.0, std::nextafter(1.0,
                                   std::numeric_limits<double>::infinity()),
                1.0);
}

TEST(DecisionTreeClassifierTest, HonorsExactSplitAndLeafMinimumBoundaries) {
    Eigen::MatrixXd X(6, 1);
    X << 0.0, 1.0, 2.0, 3.0, 4.0, 5.0;
    Eigen::VectorXd y(6);
    y << 0.0, 0.0, 0.0, 1.0, 1.0, 1.0;

    models::DecisionTreeClassifier exact_limits(-1, 6, 3);
    exact_limits.fit(X, y);
    EXPECT_TRUE(exact_limits.predict(X).isApprox(y));

    models::DecisionTreeClassifier impossible_leaf_size(-1, 6, 4);
    impossible_leaf_size.fit(X, y);
    EXPECT_TRUE(impossible_leaf_size.predict_proba(X).isApprox(
        Eigen::MatrixXd::Constant(6, 2, 0.5)));
}

TEST(DecisionTreeClassifierTest, ResolvesEqualGainFeatureTiesByFeatureOrder) {
    Eigen::MatrixXd X(4, 2);
    X << 0.0, 3.0,
         1.0, 2.0,
         2.0, 1.0,
         3.0, 0.0;
    Eigen::VectorXd y(4);
    y << 0.0, 0.0, 1.0, 1.0;

    models::DecisionTreeClassifier model;
    model.fit(X, y);

    Eigen::MatrixXd probes(2, 2);
    probes << 0.0, 0.0,
              3.0, 3.0;
    EXPECT_TRUE(model.predict(probes).isApprox(
        (Eigen::VectorXd(2) << 0.0, 1.0).finished()));
}

TEST(DecisionTreeClassifierTest, HonorsDepthAndSampleLimits) {
    Eigen::MatrixXd X(4, 1);
    X << 0.0, 1.0, 2.0, 3.0;
    Eigen::VectorXd y(4);
    y << 1.0, 0.0, 0.0, 0.0;

    models::DecisionTreeClassifier stump(0);
    stump.fit(X, y);
    const Eigen::MatrixXd stump_probabilities =
        (Eigen::MatrixXd(4, 2) << 0.75, 0.25,
         0.75, 0.25,
         0.75, 0.25,
         0.75, 0.25).finished();
    EXPECT_TRUE(stump.predict_proba(X).isApprox(stump_probabilities));

    models::DecisionTreeClassifier split_limited(-1, 5, 1);
    split_limited.fit(X, y);
    EXPECT_TRUE(split_limited.predict_proba(X).isApprox(stump.predict_proba(X)));

    models::DecisionTreeClassifier leaf_limited(-1, 2, 2);
    leaf_limited.fit(X, y);
    EXPECT_DOUBLE_EQ(leaf_limited.predict_proba(X)(0, 1), 0.5);
}

TEST(DecisionTreeClassifierTest, SupportsSingleClassAndUnseenScoreLabels) {
    Eigen::MatrixXd X(3, 2);
    X << 0.0, 1.0,
         1.0, 2.0,
         2.0, 3.0;
    Eigen::VectorXd y = Eigen::VectorXd::Constant(3, 7.0);
    models::DecisionTreeClassifier model;
    model.fit(X, y);

    EXPECT_TRUE(model.classes().isApprox(Eigen::VectorXd::Constant(1, 7.0)));
    EXPECT_TRUE(model.predict(X).isApprox(y));
    EXPECT_TRUE(model.predict_proba(X).isApprox(
        Eigen::MatrixXd::Ones(3, 1)));
    EXPECT_DOUBLE_EQ(model.score(X, y), 1.0);

    Eigen::VectorXd unseen = Eigen::VectorXd::Constant(3, 8.0);
    EXPECT_DOUBLE_EQ(model.score(X, unseen), 0.0);
}

TEST(DecisionTreeClassifierTest, RejectsInvalidInputsAndParameters) {
    EXPECT_THROW(models::DecisionTreeClassifier(-2),
                 ml_exception::InvalidParameterException);
    EXPECT_THROW(models::DecisionTreeClassifier(-1, 1, 1),
                 ml_exception::InvalidParameterException);
    EXPECT_THROW(models::DecisionTreeClassifier(-1, 2, 0),
                 ml_exception::InvalidParameterException);

    models::DecisionTreeClassifier model;
    Eigen::MatrixXd X(2, 1);
    X << 0.0, std::numeric_limits<double>::infinity();
    Eigen::VectorXd y(2);
    y << 0.0, 1.0;
    EXPECT_THROW(model.fit(X, y), ml_exception::InvalidParameterException);

    X << 0.0, 1.0;
    EXPECT_THROW(model.predict(X), ml_exception::NotFittedException);
    y(1) = std::numeric_limits<double>::infinity();
    EXPECT_THROW(model.fit(X, y), ml_exception::InvalidParameterException);

    y << 0.0, 1.0;
    model.fit(X, y);
    Eigen::MatrixXd infinite_X(1, 1);
    infinite_X << -std::numeric_limits<double>::infinity();
    EXPECT_THROW(model.predict(infinite_X),
                 ml_exception::InvalidParameterException);
    EXPECT_THROW(model.predict(Eigen::MatrixXd::Ones(1, 2)),
                 ml_exception::FeatureMismatchException);
    EXPECT_THROW(model.predict(Eigen::MatrixXd(0, 1)),
                 ml_exception::EmptyDatasetException);
}

TEST(DecisionTreeClassifierTest, SavesAndLoadsAnUnfittedModel) {
    const auto path = temporary_model_path("unfitted");
    models::DecisionTreeClassifier original(4, 6, 3);
    original.save(path.string());

    models::DecisionTreeClassifier restored;
    restored.load(path.string());
    std::remove(path.string().c_str());

    EXPECT_FALSE(restored.is_fitted());
    EXPECT_EQ(restored.max_depth(), 4);
    EXPECT_EQ(restored.min_samples_split(), 6);
    EXPECT_EQ(restored.min_samples_leaf(), 3);
    EXPECT_THROW(restored.predict(Eigen::MatrixXd::Ones(1, 1)),
                 ml_exception::NotFittedException);

    Eigen::MatrixXd X(2, 1);
    X << 0.0, 1.0;
    Eigen::VectorXd y(2);
    y << 0.0, 1.0;
    EXPECT_NO_THROW(restored.fit(X, y));
    EXPECT_TRUE(restored.is_fitted());
}

TEST(DecisionTreeClassifierTest, TrainedRoundTripPreservesPredictions) {
    const auto path = temporary_model_path("trained");
    Eigen::MatrixXd X(6, 1);
    X << 0.0, 1.0, 2.0, 3.0, 4.0, 5.0;
    Eigen::VectorXd y(6);
    y << -1.0, -1.0, 0.0, 0.0, 1.0, 1.0;

    models::DecisionTreeClassifier original(5, 2, 1);
    original.fit(X, y);
    original.save(path.string());

    models::DecisionTreeClassifier restored;
    restored.load(path.string());
    std::remove(path.string().c_str());

    EXPECT_TRUE(restored.classes().isApprox(original.classes()));
    EXPECT_TRUE(restored.predict(X).isApprox(original.predict(X)));
    EXPECT_TRUE(restored.predict_proba(X).isApprox(original.predict_proba(X)));
    EXPECT_DOUBLE_EQ(restored.score(X, y), original.score(X, y));
}

TEST(DecisionTreeClassifierTest, RejectsTruncatedPayloadWithoutChangingModel) {
    Eigen::MatrixXd X(4, 1);
    X << 0.0, 1.0, 2.0, 3.0;
    Eigen::VectorXd y(4);
    y << 0.0, 0.0, 1.0, 1.0;
    models::DecisionTreeClassifier model;
    model.fit(X, y);
    const Eigen::VectorXd predictions_before = model.predict(X);

    std::stringstream output;
    model.serialize_binary(output);
    std::string payload = output.str();
    ASSERT_GT(payload.size(), 1U);
    payload.pop_back();
    std::stringstream truncated(payload);

    EXPECT_THROW(model.deserialize_binary(truncated),
                 ml_exception::DeserializationException);
    EXPECT_TRUE(model.is_fitted());
    EXPECT_TRUE(model.predict(X).isApprox(predictions_before));
}

TEST(DecisionTreeClassifierTest, RejectsWrongPayloadMarkerWithoutChangingModel) {
    Eigen::MatrixXd X(2, 1);
    X << 0.0, 1.0;
    Eigen::VectorXd y(2);
    y << 0.0, 1.0;
    models::DecisionTreeClassifier model;
    model.fit(X, y);
    const Eigen::VectorXd predictions_before = model.predict(X);

    std::stringstream output;
    model.serialize_binary(output);
    std::string payload = output.str();
    ASSERT_FALSE(payload.empty());
    payload[0] = static_cast<char>(payload[0] ^ 0x7f);
    std::stringstream corrupted(payload);

    EXPECT_THROW(model.deserialize_binary(corrupted),
                 ml_exception::DeserializationException);
    EXPECT_TRUE(model.predict(X).isApprox(predictions_before));
}

TEST(DecisionTreeClassifierTest, RejectsUnsupportedPayloadVersionsWithoutChangingModel) {
    Eigen::MatrixXd X(2, 1);
    X << 0.0, 1.0;
    Eigen::VectorXd y(2);
    y << 0.0, 1.0;
    models::DecisionTreeClassifier model;
    model.fit(X, y);
    const Eigen::VectorXd predictions_before = model.predict(X);

    for (const std::uint32_t version : {0U, 9U}) {
        std::stringstream output;
        model.serialize_binary(output);
        std::string payload = output.str();
        write_payload_scalar(payload, sizeof(std::uint32_t), version);
        std::stringstream corrupted(payload);

        EXPECT_THROW(model.deserialize_binary(corrupted),
                     ml_exception::DeserializationException);
        EXPECT_TRUE(model.is_fitted());
        EXPECT_TRUE(model.predict(X).isApprox(predictions_before));
    }
}

TEST(DecisionTreeClassifierTest, RejectsCycleInTreePayload) {
    std::string payload = serialized_nested_tree();
    const auto nodes = serialized_node_offsets(payload);
    ASSERT_EQ(nodes.size(), 5U);
    ASSERT_FALSE(nodes[2].is_leaf);
    write_payload_scalar(payload, nodes[2].left_child, std::uint64_t{0});
    std::stringstream corrupted(payload);

    models::DecisionTreeClassifier restored;
    EXPECT_THROW(restored.deserialize_binary(corrupted),
                 ml_exception::DeserializationException);
}

TEST(DecisionTreeClassifierTest, RejectsSharedChildInTreePayload) {
    std::string payload = serialized_nested_tree();
    const auto nodes = serialized_node_offsets(payload);
    ASSERT_EQ(nodes.size(), 5U);
    ASSERT_FALSE(nodes[2].is_leaf);
    write_payload_scalar(payload, nodes[0].left_child, std::uint64_t{3});
    std::stringstream corrupted(payload);

    models::DecisionTreeClassifier restored;
    EXPECT_THROW(restored.deserialize_binary(corrupted),
                 ml_exception::DeserializationException);
}

TEST(DecisionTreeClassifierTest, RejectsUnreachableNodeInPayload) {
    Eigen::MatrixXd X(4, 1);
    X << 0.0, 1.0, 2.0, 3.0;
    Eigen::VectorXd y(4);
    y << 0.0, 0.0, 1.0, 1.0;
    models::DecisionTreeClassifier model;
    model.fit(X, y);

    std::stringstream output;
    model.serialize_binary(output);
    std::string payload = output.str();
    const auto nodes = serialized_node_offsets(payload);
    ASSERT_EQ(nodes.size(), 3U);
    ASSERT_TRUE(nodes[1].is_leaf);
    payload.append(payload, nodes[1].offset, nodes[1].size);
    constexpr std::size_t n_nodes_offset =
        2 * sizeof(std::uint32_t) + 3 * sizeof(std::int32_t) +
        sizeof(std::uint8_t) + 2 * sizeof(std::uint64_t);
    write_payload_scalar(payload, n_nodes_offset, std::uint64_t{4});
    std::stringstream corrupted(payload);

    models::DecisionTreeClassifier restored;
    EXPECT_THROW(restored.deserialize_binary(corrupted),
                 ml_exception::DeserializationException);
}

TEST(DecisionTreeClassifierTest, RejectsOutOfRangeChildIndex) {
    Eigen::MatrixXd X(4, 1);
    X << 0.0, 1.0, 2.0, 3.0;
    Eigen::VectorXd y(4);
    y << 0.0, 0.0, 1.0, 1.0;
    models::DecisionTreeClassifier model;
    model.fit(X, y);

    std::stringstream output;
    model.serialize_binary(output);
    std::string payload = output.str();
    const auto nodes = serialized_node_offsets(payload);
    ASSERT_FALSE(nodes.empty());
    ASSERT_GE(payload.size(),
              nodes[0].left_child + sizeof(std::uint64_t));
    const std::uint64_t invalid_child = std::numeric_limits<std::uint64_t>::max();
    write_payload_scalar(payload, nodes[0].left_child, invalid_child);
    std::stringstream corrupted(payload);

    models::DecisionTreeClassifier restored;
    EXPECT_THROW(restored.deserialize_binary(corrupted),
                 ml_exception::DeserializationException);
    EXPECT_FALSE(restored.is_fitted());
}

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

Eigen::MatrixXd single_value(double value) {
    Eigen::MatrixXd X(1, 1);
    X << value;
    return X;
}

}  // namespace

TEST(DecisionTreeClassifierTest, RoutesMissingValuesToTheBestTrainingSide) {
    Eigen::MatrixXd X(6, 1);
    X << 0.0, 1.0, 2.0, 3.0, kNaN, kNaN;
    Eigen::VectorXd right_labels(6);
    right_labels << 0.0, 0.0, 1.0, 1.0, 1.0, 1.0;
    models::DecisionTreeClassifier right_model;
    right_model.fit(X, right_labels);
    EXPECT_EQ(right_model.predict(single_value(kNaN))(0), 1.0);
    EXPECT_DOUBLE_EQ(right_model.score(X, right_labels), 1.0);

    Eigen::VectorXd left_labels(6);
    left_labels << 0.0, 0.0, 1.0, 1.0, 0.0, 0.0;
    models::DecisionTreeClassifier left_model;
    left_model.fit(X, left_labels);
    EXPECT_EQ(left_model.predict(single_value(kNaN))(0), 0.0);
    EXPECT_DOUBLE_EQ(left_model.score(X, left_labels), 1.0);
    EXPECT_DOUBLE_EQ(left_model.predict_proba(single_value(kNaN))(0, 0), 1.0);
}

TEST(DecisionTreeClassifierTest, SendsUnseenMissingValuesToTheLargerBranch) {
    Eigen::MatrixXd X(5, 1);
    X << 0.0, 1.0, 2.0, 3.0, 4.0;
    Eigen::VectorXd y(5);
    y << 0.0, 0.0, 1.0, 1.0, 1.0;
    models::DecisionTreeClassifier model;
    model.fit(X, y);

    EXPECT_EQ(model.predict(single_value(kNaN))(0), 1.0);
}

TEST(DecisionTreeClassifierTest, IgnoresFeaturesThatAreMissingEverywhere) {
    Eigen::MatrixXd X(4, 2);
    X << kNaN, 0.0,
         kNaN, 1.0,
         kNaN, 2.0,
         kNaN, 3.0;
    Eigen::VectorXd y(4);
    y << 0.0, 0.0, 1.0, 1.0;
    models::DecisionTreeClassifier model;
    model.fit(X, y);

    EXPECT_DOUBLE_EQ(model.score(X, y), 1.0);
}

TEST(DecisionTreeClassifierTest, RespectsMinSamplesLeafWhenAssigningMissingValues) {
    Eigen::MatrixXd X(5, 1);
    X << 0.0, 1.0, 2.0, kNaN, kNaN;
    Eigen::VectorXd y(5);
    y << 0.0, 1.0, 1.0, 0.0, 0.0;
    models::DecisionTreeClassifier model(-1, 2, 2);
    model.fit(X, y);

    EXPECT_DOUBLE_EQ(model.predict_proba(single_value(kNaN)).row(0).sum(), 1.0);
    EXPECT_EQ(model.predict(single_value(kNaN))(0), 0.0);
}

TEST(DecisionTreeClassifierTest, PreservesMissingValueRoutingAfterSerialization) {
    Eigen::MatrixXd X(6, 1);
    X << 0.0, 1.0, 2.0, 3.0, kNaN, kNaN;
    Eigen::VectorXd y(6);
    y << 0.0, 0.0, 1.0, 1.0, 0.0, 0.0;
    models::DecisionTreeClassifier original;
    original.fit(X, y);

    std::stringstream payload;
    original.serialize_binary(payload);
    models::DecisionTreeClassifier restored;
    restored.deserialize_binary(payload);

    EXPECT_EQ(restored.predict(single_value(kNaN))(0), 0.0);
    EXPECT_TRUE(restored.predict(X).isApprox(original.predict(X)));
}

TEST(DecisionTreeClassifierTest, SplitsCategoricalFeaturesByEquality) {
    // Le classi seguono le categorie 0 e 2, non l'ordine numerico dei codici
    Eigen::MatrixXd X(8, 1);
    X << 0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 2.0;
    Eigen::VectorXd y(8);
    y << 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0;

    models::DecisionTreeClassifier numeric(1);
    numeric.fit(X, y);
    EXPECT_LT(numeric.score(X, y), 1.0);

    models::DecisionTreeClassifier categorical(1, 2, 1, {0});
    categorical.fit(X, y);
    EXPECT_DOUBLE_EQ(categorical.score(X, y), 1.0);
    EXPECT_EQ(categorical.categorical_features(), std::vector<Eigen::Index>{0});
    // Una categoria mai vista finisce nel ramo "altre"
    EXPECT_EQ(categorical.predict(single_value(7.0))(0), 1.0);
}

TEST(DecisionTreeClassifierTest, CombinesCategoricalAndMissingValues) {
    Eigen::MatrixXd X(6, 2);
    X << 0.0, 0.0,
         1.0, 1.0,
         1.0, 2.0,
         kNaN, 3.0,
         kNaN, 4.0,
         0.0, 5.0;
    Eigen::VectorXd y(6);
    y << 0.0, 1.0, 1.0, 1.0, 1.0, 0.0;
    models::DecisionTreeClassifier model(-1, 2, 1, {0});
    model.fit(X, y);

    EXPECT_DOUBLE_EQ(model.score(X, y), 1.0);
    Eigen::MatrixXd query(1, 2);
    query << kNaN, 0.0;
    EXPECT_EQ(model.predict(query)(0), 1.0);
}

TEST(DecisionTreeClassifierTest, ValidatesCategoricalFeatures) {
    EXPECT_THROW(models::DecisionTreeClassifier(-1, 2, 1, {-1}),
                 ml_exception::InvalidParameterException);
    EXPECT_THROW(models::DecisionTreeClassifier(-1, 2, 1, {1, 1}),
                 ml_exception::InvalidParameterException);

    Eigen::MatrixXd X(2, 1);
    X << 0.0, 1.5;
    Eigen::VectorXd y(2);
    y << 0.0, 1.0;
    models::DecisionTreeClassifier fractional(-1, 2, 1, {0});
    EXPECT_THROW(fractional.fit(X, y), ml_exception::InvalidParameterException);
    models::DecisionTreeClassifier out_of_range(-1, 2, 1, {1});
    X << 0.0, 1.0;
    EXPECT_THROW(out_of_range.fit(X, y), ml_exception::InvalidParameterException);
}

TEST(DecisionTreeClassifierTest, GroupedCategoriesAreOptInAndRoundTrip) {
    Eigen::MatrixXd X(6, 1);
    X << 0, 1, 2, 3, std::numeric_limits<double>::quiet_NaN(), 2;
    Eigen::VectorXd y(6);
    y << 0, 1, 0, 1, 0, 0;
    models::DecisionTreeClassifier original(1, 2, 1, {0});
    original.fit(X, y);
    EXPECT_LT(original.score(X, y), 1.0);
    for (const auto criterion : {models::SplitCriterion::Gini,
                                 models::SplitCriterion::Entropy}) {
        models::DecisionTreeClassifier grouped(1, 2, 1, {0}, criterion,
                                                0, 0, 0, 0, {}, false, 2, true);
        Eigen::VectorXd weights = Eigen::VectorXd::Ones(6);
        weights(5) = 2;
        grouped.fit(X, y, weights);
        EXPECT_DOUBLE_EQ(grouped.score(X, y), 1.0);
        EXPECT_NE(grouped.export_text().find("in {0, 2}"), std::string::npos);
        Eigen::MatrixXd unknown(1, 1);
        unknown << 99;
        EXPECT_DOUBLE_EQ(grouped.predict(unknown)(0), 1.0);

        std::stringstream stream;
        grouped.serialize_binary(stream);
        models::DecisionTreeClassifier restored;
        restored.deserialize_binary(stream);
        EXPECT_TRUE(restored.group_categories());
        EXPECT_TRUE(restored.predict(X).isApprox(grouped.predict(X)));
        EXPECT_EQ(restored.decision_path(X), grouped.decision_path(X));
        EXPECT_EQ(restored.export_text(), grouped.export_text());
        EXPECT_DOUBLE_EQ(restored.predict(unknown)(0), 1.0);

        std::string payload = stream.str();
        write_payload_scalar(payload, payload.size() - 3 * sizeof(double),
                             std::uint64_t{11});
        std::stringstream corrupted(payload);
        EXPECT_THROW(restored.deserialize_binary(corrupted),
                     ml_exception::DeserializationException);
        EXPECT_TRUE(restored.predict(X).isApprox(grouped.predict(X)));
    }
}

TEST(DecisionTreeClassifierTest, GroupedCategoriesLimitAndMissingOnlySplit) {
    Eigen::MatrixXd X(11, 1);
    Eigen::VectorXd y(11);
    for (Eigen::Index i = 0; i < 11; ++i) {
        X(i, 0) = static_cast<double>(i);
        y(i) = static_cast<double>(i % 2);
    }
    models::DecisionTreeClassifier grouped(1, 2, 1, {0},
                                           models::SplitCriterion::Gini,
                                           0, 0, 0, 0, {}, false, 0, true);
    grouped.fit(X.topRows(10), y.head(10));
    EXPECT_THROW(grouped.fit(X, y), ml_exception::InvalidParameterException);
    EXPECT_TRUE(grouped.is_fitted());

    Eigen::MatrixXd missing(4, 1);
    missing << 1, 1, std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::quiet_NaN();
    Eigen::VectorXd labels(4);
    labels << 0, 0, 1, 1;
    grouped.fit(missing, labels);
    EXPECT_DOUBLE_EQ(grouped.score(missing, labels), 1.0);
}

TEST(DecisionTreeClassifierTest, PreservesCategoricalFeaturesAfterSerialization) {
    Eigen::MatrixXd X(8, 1);
    X << 0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 2.0;
    Eigen::VectorXd y(8);
    y << 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0;

    models::DecisionTreeClassifier original(1, 2, 1, {0});
    original.fit(X, y);
    std::stringstream fitted_payload;
    original.serialize_binary(fitted_payload);
    models::DecisionTreeClassifier restored;
    restored.deserialize_binary(fitted_payload);
    EXPECT_EQ(restored.categorical_features(), std::vector<Eigen::Index>{0});
    EXPECT_TRUE(restored.predict(X).isApprox(original.predict(X)));

    models::DecisionTreeClassifier unfitted(3, 4, 2, {2, 0});
    std::stringstream unfitted_payload;
    unfitted.serialize_binary(unfitted_payload);
    models::DecisionTreeClassifier restored_unfitted;
    restored_unfitted.deserialize_binary(unfitted_payload);
    EXPECT_EQ(restored_unfitted.categorical_features(),
              (std::vector<Eigen::Index>{0, 2}));
}

TEST(DecisionTreeClassifierTest, ReadsVersionOnePayloadsWithoutCategoricalSection) {
    Eigen::MatrixXd X(4, 1);
    X << 0.0, 1.0, 2.0, 3.0;
    Eigen::VectorXd y(4);
    y << 0.0, 0.0, 1.0, 1.0;
    models::DecisionTreeClassifier model;
    model.fit(X, y);

    std::stringstream output;
    model.serialize_binary(output);
    std::string payload = output.str();
    write_payload_scalar(payload, sizeof(std::uint32_t), std::uint32_t{1});
    // Rimuove categoriche, opzioni e importanze.
    payload.resize(payload.size() - 67);
    std::stringstream legacy(payload);

    models::DecisionTreeClassifier restored;
    restored.deserialize_binary(legacy);
    EXPECT_TRUE(restored.categorical_features().empty());
    EXPECT_TRUE(restored.predict(X).isApprox(model.predict(X)));
}

TEST(DecisionTreeClassifierTest, ReadsVersionTwoPayloadsWithoutImportances) {
    Eigen::MatrixXd X(4, 1);
    X << 0.0, 1.0, 2.0, 3.0;
    Eigen::VectorXd y(4);
    y << 0.0, 0.0, 1.0, 1.0;
    models::DecisionTreeClassifier model;
    model.fit(X, y);

    std::stringstream output;
    model.serialize_binary(output);
    std::string payload = output.str();
    write_payload_scalar(payload, sizeof(std::uint32_t), std::uint32_t{2});
    payload.resize(payload.size() - 59);
    std::stringstream legacy(payload);

    models::DecisionTreeClassifier restored;
    restored.deserialize_binary(legacy);
    EXPECT_TRUE(restored.predict(X).isApprox(model.predict(X)));
    EXPECT_THROW(restored.feature_importances(), ml_exception::MLException);
}

TEST(DecisionTreeClassifierTest, ReadsVersionThreePayloadsWithoutOptions) {
    Eigen::MatrixXd X(4, 1);
    X << 0.0, 1.0, 2.0, 3.0;
    Eigen::VectorXd y(4);
    y << 0.0, 0.0, 1.0, 1.0;
    models::DecisionTreeClassifier model(-1, 2, 1, {}, models::SplitCriterion::Entropy, 0.1);
    model.fit(X, y);

    std::stringstream output;
    model.serialize_binary(output);
    std::string payload = output.str();
    write_payload_scalar(payload, sizeof(std::uint32_t), std::uint32_t{3});
    payload.erase(payload.size() - sizeof(double) - 51, 51);
    std::stringstream legacy(payload);

    models::DecisionTreeClassifier restored;
    restored.deserialize_binary(legacy);
    EXPECT_EQ(restored.criterion(), models::SplitCriterion::Gini);
    EXPECT_EQ(restored.ccp_alpha(), 0.0);
    EXPECT_TRUE(restored.predict(X).isApprox(model.predict(X)));
}

TEST(DecisionTreeClassifierTest, MinImpurityDecreaseStopsWeakSplits) {
    Eigen::MatrixXd X(8, 1);
    X << 0, 1, 2, 3, 4, 5, 6, 7;
    Eigen::VectorXd y(8);
    y << 0, 0, 1, 0, 1, 1, 0, 1;
    models::DecisionTreeClassifier full;
    full.fit(X, y);
    models::DecisionTreeClassifier limited(-1, 2, 1, {}, models::SplitCriterion::Gini,
                                           0.0, 0.1);
    limited.fit(X, y);
    models::DecisionTreeClassifier huge(-1, 2, 1, {}, models::SplitCriterion::Gini,
                                        0.0, 1.0);
    huge.fit(X, y);
    EXPECT_LT(limited.node_count(), full.node_count());
    EXPECT_EQ(huge.node_count(), 1U);
}

TEST(DecisionTreeClassifierTest, MaxFeaturesIsReproducibleAndSerialized) {
    Eigen::MatrixXd X(12, 4);
    Eigen::VectorXd y(12);
    for (Eigen::Index row = 0; row < 12; ++row) {
        for (Eigen::Index col = 0; col < 4; ++col) {
            X(row, col) = static_cast<double>((row * (col + 3) + col) % 7);
        }
        y(row) = static_cast<double>(row % 2);
    }
    models::DecisionTreeClassifier first(-1, 2, 1, {}, models::SplitCriterion::Gini,
                                         0.0, 0.0, 1, 42);
    models::DecisionTreeClassifier second(-1, 2, 1, {}, models::SplitCriterion::Gini,
                                          0.0, 0.0, 1, 42);
    first.fit(X, y);
    second.fit(X, y);
    EXPECT_EQ(first.node_count(), second.node_count());
    EXPECT_TRUE(first.predict_proba(X).isApprox(second.predict_proba(X)));

    std::stringstream stream;
    first.serialize_binary(stream);
    models::DecisionTreeClassifier restored;
    restored.deserialize_binary(stream);
    EXPECT_EQ(restored.max_features(), 1U);
    EXPECT_EQ(restored.random_state(), 42U);
    EXPECT_TRUE(restored.predict(X).isApprox(first.predict(X)));
}

TEST(DecisionTreeClassifierTest, RejectsInvalidMinImpurityDecrease) {
    EXPECT_THROW(models::DecisionTreeClassifier(-1, 2, 1, {}, models::SplitCriterion::Gini,
                                                0.0, -0.1),
                 ml_exception::InvalidParameterException);
}

TEST(DecisionTreeClassifierTest, EntropyCriterionFitsAndRoundTrips) {
    Eigen::MatrixXd X(6, 2);
    X << 0, 0, 1, 0, 2, 1, 3, 1, 4, 0, 5, 1;
    Eigen::VectorXd y(6);
    y << 0, 0, 1, 1, 0, 1;
    models::DecisionTreeClassifier model(-1, 2, 1, {}, models::SplitCriterion::Entropy);
    model.fit(X, y);
    EXPECT_TRUE(model.predict(X).isApprox(y));

    std::stringstream stream;
    model.serialize_binary(stream);
    models::DecisionTreeClassifier restored;
    restored.deserialize_binary(stream);
    EXPECT_EQ(restored.criterion(), models::SplitCriterion::Entropy);
    EXPECT_TRUE(restored.predict(X).isApprox(y));
}

TEST(DecisionTreeClassifierTest, CcpAlphaPrunesTree) {
    Eigen::MatrixXd X(8, 1);
    X << 0, 1, 2, 3, 4, 5, 6, 7;
    Eigen::VectorXd y(8);
    y << 0, 0, 1, 0, 1, 1, 0, 1;
    models::DecisionTreeClassifier full;
    full.fit(X, y);
    models::DecisionTreeClassifier mild(-1, 2, 1, {}, models::SplitCriterion::Gini, 0.1);
    mild.fit(X, y);
    models::DecisionTreeClassifier huge(-1, 2, 1, {}, models::SplitCriterion::Gini, 10.0);
    huge.fit(X, y);
    EXPECT_LT(mild.node_count(), full.node_count());
    EXPECT_EQ(huge.node_count(), 1U);
    EXPECT_NEAR(huge.feature_importances().sum(), 0.0, 1e-12);
}

TEST(DecisionTreeClassifierTest, RejectsInvalidCcpAlpha) {
    EXPECT_THROW(models::DecisionTreeClassifier(-1, 2, 1, {}, models::SplitCriterion::Gini, -0.1),
                 ml_exception::InvalidParameterException);
    EXPECT_THROW(models::DecisionTreeClassifier(-1, 2, 1, {}, models::SplitCriterion::Gini, std::nan("")),
                 ml_exception::InvalidParameterException);
}

TEST(DecisionTreeClassifierTest, WeightsShapeLeafProbabilities) {
    Eigen::MatrixXd X = Eigen::MatrixXd::Ones(4, 1);
    Eigen::VectorXd y(4);
    y << 0.0, 0.0, 0.0, 1.0;
    Eigen::VectorXd weights(4);
    weights << 1.0, 1.0, 1.0, 3.0;
    models::DecisionTreeClassifier model;
    model.fit(X, y, weights);

    const Eigen::MatrixXd probabilities = model.predict_proba(X.topRows(1));
    EXPECT_DOUBLE_EQ(probabilities(0, 0), 0.5);
    EXPECT_DOUBLE_EQ(probabilities(0, 1), 0.5);
}

TEST(DecisionTreeClassifierTest, ClassWeightsCombineWithSampleWeights) {
    Eigen::MatrixXd X = Eigen::MatrixXd::Ones(4, 1);
    Eigen::VectorXd y(4);
    y << 0, 0, 0, 1;
    Eigen::VectorXd sample_weight(4);
    sample_weight << 1, 1, 1, 2;
    const std::map<double, double> weights{{0, 2}, {1, 3}};
    models::DecisionTreeClassifier model(-1, 2, 1, {}, models::SplitCriterion::Gini,
                                         0, 0, 0, 0, weights);
    model.fit(X, y, sample_weight);
    EXPECT_NEAR(model.predict_proba(X)(0, 0), 0.5, 1e-12);
    EXPECT_NEAR(model.predict_proba(X)(0, 1), 0.5, 1e-12);

    std::stringstream stream;
    model.serialize_binary(stream);
    models::DecisionTreeClassifier restored;
    restored.deserialize_binary(stream);
    EXPECT_EQ(restored.class_weight(), weights);
    restored.fit(X, y, sample_weight);
    EXPECT_TRUE(restored.predict_proba(X).isApprox(model.predict_proba(X)));
}

TEST(DecisionTreeClassifierTest, BalancedClassWeightAndValidation) {
    Eigen::MatrixXd X = Eigen::MatrixXd::Ones(4, 1);
    Eigen::VectorXd y(4);
    y << 0, 0, 0, 1;
    models::DecisionTreeClassifier balanced(-1, 2, 1, {},
                                             models::SplitCriterion::Gini,
                                             0, 0, 0, 0, {}, true);
    balanced.fit(X, y);
    EXPECT_NEAR(balanced.predict_proba(X)(0, 0), 0.5, 1e-12);
    std::stringstream stream;
    balanced.serialize_binary(stream);
    models::DecisionTreeClassifier restored;
    restored.deserialize_binary(stream);
    EXPECT_TRUE(restored.balanced_class_weight());
    restored.fit(X, y);
    EXPECT_TRUE(restored.predict_proba(X).isApprox(balanced.predict_proba(X)));
    models::DecisionTreeClassifier unfitted(-1, 2, 1, {},
                                             models::SplitCriterion::Gini,
                                             0, 0, 0, 0, {}, true);
    std::stringstream unfitted_stream;
    unfitted.serialize_binary(unfitted_stream);
    models::DecisionTreeClassifier restored_unfitted;
    restored_unfitted.deserialize_binary(unfitted_stream);
    EXPECT_FALSE(restored_unfitted.is_fitted());
    EXPECT_TRUE(restored_unfitted.balanced_class_weight());

    const std::map<double, double> incomplete{{0, 1}};
    models::DecisionTreeClassifier missing(-1, 2, 1, {}, models::SplitCriterion::Gini,
                                           0, 0, 0, 0, incomplete);
    EXPECT_THROW(missing.fit(X, y), ml_exception::InvalidParameterException);
    const std::map<double, double> zero{{0, 0}, {1, 0}};
    models::DecisionTreeClassifier zero_model(-1, 2, 1, {},
                                               models::SplitCriterion::Gini,
                                               0, 0, 0, 0, zero);
    EXPECT_THROW(zero_model.fit(X, y), ml_exception::InvalidParameterException);
    const std::map<double, double> invalid{{0, -1}};
    EXPECT_THROW((models::DecisionTreeClassifier(-1, 2, 1, {},
                      models::SplitCriterion::Gini, 0, 0, 0, 0, invalid)),
                 ml_exception::InvalidParameterException);
}

TEST(DecisionTreeClassifierTest, ReadsVersionFiveWithoutClassWeights) {
    Eigen::MatrixXd X(4, 1);
    X << 0, 1, 2, 3;
    Eigen::VectorXd y(4);
    y << 0, 0, 1, 1;
    models::DecisionTreeClassifier original;
    original.fit(X, y);
    std::stringstream stream;
    original.serialize_binary(stream);
    std::string payload = stream.str();
    write_payload_scalar(payload, sizeof(std::uint32_t), std::uint32_t{5});
    payload.erase(payload.size() - sizeof(double) - 18, 18);
    std::stringstream legacy(payload);
    models::DecisionTreeClassifier restored;
    restored.deserialize_binary(legacy);
    EXPECT_FALSE(restored.balanced_class_weight());
    EXPECT_TRUE(restored.class_weight().empty());
    EXPECT_TRUE(restored.predict(X).isApprox(original.predict(X)));
}

TEST(DecisionTreeClassifierTest, ReadsVersionSixWithoutLeafLimit) {
    Eigen::MatrixXd X(4, 1);
    X << 0, 1, 2, 3;
    Eigen::VectorXd y(4);
    y << 0, 0, 1, 1;
    const std::map<double, double> weights{{0, 2}, {1, 3}};
    models::DecisionTreeClassifier original(-1, 2, 1, {},
                                             models::SplitCriterion::Gini,
                                             0, 0, 0, 0, weights, false, 2);
    original.fit(X, y);
    std::stringstream stream;
    original.serialize_binary(stream);
    std::string payload = stream.str();
    write_payload_scalar(payload, sizeof(std::uint32_t), std::uint32_t{6});
    payload.erase(payload.size() - sizeof(double) - sizeof(std::uint64_t) - 1,
                  sizeof(std::uint64_t) + 1);
    std::stringstream legacy(payload);
    models::DecisionTreeClassifier restored;
    restored.deserialize_binary(legacy);
    EXPECT_EQ(restored.max_leaf_nodes(), 0U);
    EXPECT_EQ(restored.class_weight(), weights);
    EXPECT_TRUE(restored.predict(X).isApprox(original.predict(X)));
}

TEST(DecisionTreeClassifierTest, ReadsVersionSevenWithoutGroupedCategories) {
    Eigen::MatrixXd X(4, 1);
    X << 0, 1, 2, 3;
    Eigen::VectorXd y(4);
    y << 0, 1, 0, 1;
    models::DecisionTreeClassifier original(1, 2, 1, {0});
    original.fit(X, y);
    std::stringstream stream;
    original.serialize_binary(stream);
    std::string payload = stream.str();
    write_payload_scalar(payload, sizeof(std::uint32_t), std::uint32_t{7});
    payload.erase(payload.size() - sizeof(double) - 1, 1);
    std::stringstream legacy(payload);
    models::DecisionTreeClassifier restored;
    restored.deserialize_binary(legacy);
    EXPECT_FALSE(restored.group_categories());
    EXPECT_TRUE(restored.predict(X).isApprox(original.predict(X)));
}

TEST(DecisionTreeClassifierTest, MaxLeafNodesExpandsBestCandidateFirst) {
    Eigen::MatrixXd X(9, 1);
    X << 0, 1, 2, 3, 4, 5, 6, 7, 8;
    Eigen::VectorXd y(9);
    y << 0, 0, 1, 0, 0, 0, 1, 1, 0;
    models::DecisionTreeClassifier limited(-1, 2, 1, {},
                                            models::SplitCriterion::Gini,
                                            0, 0, 0, 0, {}, false, 3);
    limited.fit(X, y);
    ASSERT_EQ(limited.node_count(), 5U);
    const auto path = limited.decision_path(X);
    // The right branch reduces weighted impurity more than the left.
    EXPECT_EQ(path.row(0).sum(), 2);
    EXPECT_EQ(path.row(6).sum(), 3);
    EXPECT_EQ(path(0, 1), 1);
    EXPECT_EQ(path(6, 2), 1);

    std::stringstream stream;
    limited.serialize_binary(stream);
    models::DecisionTreeClassifier restored;
    restored.deserialize_binary(stream);
    EXPECT_EQ(restored.max_leaf_nodes(), 3U);
    EXPECT_TRUE(restored.predict(X).isApprox(limited.predict(X)));
    restored.fit(X, y);
    EXPECT_EQ(restored.node_count(), 5U);
    EXPECT_EQ(restored.decision_path(X), path);

    models::DecisionTreeClassifier pruned(-1, 2, 1, {},
                                           models::SplitCriterion::Gini,
                                           10, 0, 0, 0, {}, false, 3);
    pruned.fit(X, y);
    EXPECT_EQ(pruned.node_count(), 1U);
    EXPECT_THROW((models::DecisionTreeClassifier(-1, 2, 1, {},
                       models::SplitCriterion::Gini, 0, 0, 0, 0, {}, false, 1)),
                 ml_exception::InvalidParameterException);
}

TEST(DecisionTreeClassifierTest, PruningPathReturnsWeakestLinkSequence) {
    Eigen::MatrixXd X(9, 1);
    X << 0, 1, 2, 3, 4, 5, 6, 7, 8;
    Eigen::VectorXd y(9);
    y << 0, 0, 1, 0, 0, 0, 1, 1, 0;
    models::DecisionTreeClassifier model(-1, 2, 1, {},
                                          models::SplitCriterion::Gini, 10.0);
    const auto path = model.cost_complexity_pruning_path(X, y);
    EXPECT_FALSE(model.is_fitted());
    ASSERT_EQ(path.ccp_alphas.size(), 3);
    ASSERT_EQ(path.impurities.size(), 3);
    EXPECT_NEAR(path.ccp_alphas(0), 0.0, 1e-12);
    EXPECT_NEAR(path.ccp_alphas(1), 5.0 / 54.0, 1e-12);
    EXPECT_NEAR(path.ccp_alphas(2), 7.0 / 54.0, 1e-12);
    EXPECT_NEAR(path.impurities(0), 0.0, 1e-12);
    EXPECT_NEAR(path.impurities(1), 5.0 / 27.0, 1e-12);
    EXPECT_NEAR(path.impurities(2), 4.0 / 9.0, 1e-12);
    model.fit(X, y);
    const auto before = model.predict(X);
    model.cost_complexity_pruning_path(X, y);
    EXPECT_TRUE(model.predict(X).isApprox(before));
}

TEST(DecisionTreeClassifierTest, PruningPathUsesEffectiveWeights) {
    Eigen::MatrixXd X(4, 1);
    X << 0, 1, 2, 3;
    Eigen::VectorXd y(4);
    y << 0, 0, 1, 1;
    Eigen::VectorXd weights(4);
    weights << 1, 1, 1, 2;
    const std::map<double, double> class_weights{{0, 1}, {1, 2}};
    models::DecisionTreeClassifier model(-1, 2, 1, {},
                                          models::SplitCriterion::Gini,
                                          0, 0, 0, 0, class_weights);
    const auto path = model.cost_complexity_pruning_path(X, y, weights);
    ASSERT_EQ(path.ccp_alphas.size(), 2);
    EXPECT_NEAR(path.ccp_alphas(1), 3.0 / 8.0, 1e-12);
    EXPECT_NEAR(path.impurities(1), 3.0 / 8.0, 1e-12);

    models::DecisionTreeClassifier single(0);
    const auto one = single.cost_complexity_pruning_path(X, y);
    ASSERT_EQ(one.ccp_alphas.size(), 1);
    ASSERT_EQ(one.impurities.size(), 1);
    EXPECT_NEAR(one.ccp_alphas(0), 0.0, 1e-12);
    EXPECT_NEAR(one.impurities(0), 0.5, 1e-12);
    EXPECT_THROW(model.cost_complexity_pruning_path(X, y, Eigen::VectorXd::Ones(2)),
                 ml_exception::InvalidParameterException);
}

TEST(DecisionTreeClassifierTest, IntegerWeightsMatchDuplicatedSamples) {
    Eigen::MatrixXd X(5, 1);
    X << 0.0, 1.0, 2.0, 3.0, 4.0;
    Eigen::VectorXd y(5);
    y << 0.0, 0.0, 1.0, 1.0, 0.0;
    Eigen::VectorXd weights(5);
    weights << 1.0, 3.0, 1.0, 1.0, 2.0;

    Eigen::MatrixXd duplicated_X(8, 1);
    duplicated_X << 0.0, 1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 4.0;
    Eigen::VectorXd duplicated_y(8);
    duplicated_y << 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0;

    models::DecisionTreeClassifier weighted;
    weighted.fit(X, y, weights);
    models::DecisionTreeClassifier duplicated;
    duplicated.fit(duplicated_X, duplicated_y);

    EXPECT_TRUE(weighted.predict_proba(X).isApprox(duplicated.predict_proba(X)));
    EXPECT_TRUE(weighted.feature_importances().isApprox(
        duplicated.feature_importances()));
}

TEST(DecisionTreeClassifierTest, ZeroWeightSamplesDoNotInfluenceTheSplit) {
    Eigen::MatrixXd X(6, 1);
    X << 0.0, 1.0, 2.0, 3.0, 10.0, 11.0;
    Eigen::VectorXd y(6);
    y << 0.0, 0.0, 1.0, 1.0, 0.0, 0.0;
    Eigen::VectorXd weights(6);
    weights << 1.0, 1.0, 1.0, 1.0, 0.0, 0.0;
    models::DecisionTreeClassifier model(1);
    model.fit(X, y, weights);

    EXPECT_TRUE(model.predict(X.topRows(4)).isApprox(y.head(4)));
}

TEST(DecisionTreeClassifierTest, RejectsInvalidSampleWeights) {
    Eigen::MatrixXd X(3, 1);
    X << 0.0, 1.0, 2.0;
    Eigen::VectorXd y(3);
    y << 0.0, 1.0, 1.0;
    models::DecisionTreeClassifier model;

    EXPECT_THROW(model.fit(X, y, Eigen::VectorXd::Ones(2)),
                 ml_exception::InvalidParameterException);
    EXPECT_THROW(model.fit(X, y, Eigen::VectorXd::Zero(3)),
                 ml_exception::InvalidParameterException);
    Eigen::VectorXd negative = Eigen::VectorXd::Ones(3);
    negative(1) = -1.0;
    EXPECT_THROW(model.fit(X, y, negative),
                 ml_exception::InvalidParameterException);
    Eigen::VectorXd not_finite = Eigen::VectorXd::Ones(3);
    not_finite(0) = kNaN;
    EXPECT_THROW(model.fit(X, y, not_finite),
                 ml_exception::InvalidParameterException);
    EXPECT_FALSE(model.is_fitted());
}

TEST(DecisionTreeClassifierTest, ComputesNormalizedFeatureImportances) {
    Eigen::MatrixXd X(6, 2);
    X << 0.0, 5.0,
         1.0, 5.0,
         2.0, 5.0,
         3.0, 5.0,
         4.0, 5.0,
         5.0, 5.0;
    Eigen::VectorXd y(6);
    y << 0.0, 0.0, 0.0, 1.0, 1.0, 1.0;
    models::DecisionTreeClassifier model;
    EXPECT_THROW(model.feature_importances(), ml_exception::NotFittedException);
    model.fit(X, y);

    const Eigen::VectorXd importances = model.feature_importances();
    ASSERT_EQ(importances.size(), 2);
    EXPECT_DOUBLE_EQ(importances(0), 1.0);
    EXPECT_DOUBLE_EQ(importances(1), 0.0);

    std::stringstream payload;
    model.serialize_binary(payload);
    models::DecisionTreeClassifier restored;
    restored.deserialize_binary(payload);
    EXPECT_TRUE(restored.feature_importances().isApprox(importances));

    models::DecisionTreeClassifier single_class;
    single_class.fit(X, Eigen::VectorXd::Zero(6));
    EXPECT_TRUE(single_class.feature_importances().isZero());
}
