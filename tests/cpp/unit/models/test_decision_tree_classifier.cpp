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
    X << 0.0, std::numeric_limits<double>::quiet_NaN();
    Eigen::VectorXd y(2);
    y << 0.0, 1.0;
    EXPECT_THROW(model.fit(X, y), ml_exception::InvalidParameterException);

    X << 0.0, 1.0;
    y(1) = std::numeric_limits<double>::infinity();
    EXPECT_THROW(model.fit(X, y), ml_exception::InvalidParameterException);

    y << 0.0, 1.0;
    model.fit(X, y);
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

    for (const std::uint32_t version : {0U, 2U}) {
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
