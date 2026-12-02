#ifndef DECISION_TREE_CLASSIFIER_H
#define DECISION_TREE_CLASSIFIER_H

#include "estimator.h"

#include <cstdint>
#include <vector>

namespace models {

class DecisionTreeClassifier : public Estimator {
public:
    DecisionTreeClassifier();
    DecisionTreeClassifier(int max_depth, int min_samples_split = 2,
                           int min_samples_leaf = 1);

    void fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y) override;
    Eigen::VectorXd predict(const Eigen::MatrixXd& X) const override;
    Eigen::MatrixXd predict_proba(const Eigen::MatrixXd& X) const;
    double score(const Eigen::MatrixXd& X, const Eigen::VectorXd& y) const override;

    std::string to_string() const override;
    void serialize_binary(std::ostream& out) const override;
    void deserialize_binary(std::istream& in) override;
    std::string get_model_type() const override { return "DecisionTreeClassifier"; }

    Eigen::VectorXd classes() const { return classes_; }
    bool is_fitted() const { return fitted_; }
    int max_depth() const { return max_depth_; }
    int min_samples_split() const { return min_samples_split_; }
    int min_samples_leaf() const { return min_samples_leaf_; }

private:
    struct Node {
        bool is_leaf = true;
        Eigen::Index feature_index = -1;
        double threshold = 0.0;
        std::uint64_t left_child = UINT64_MAX;
        std::uint64_t right_child = UINT64_MAX;
        Eigen::VectorXd probabilities;
    };

    static constexpr std::uint32_t SERIALIZATION_MARKER = 0x31435444;
    static constexpr std::uint32_t SERIALIZATION_VERSION = 1;
    static constexpr std::uint64_t NO_CHILD = UINT64_MAX;

    int max_depth_;
    int min_samples_split_;
    int min_samples_leaf_;
    Eigen::Index n_features_;
    bool fitted_;
    Eigen::VectorXd classes_;
    std::vector<Node> nodes_;

    std::uint64_t build_node(
        const Eigen::MatrixXd& X,
        const std::vector<std::size_t>& samples,
        const std::vector<std::size_t>& encoded_labels,
        std::size_t n_classes,
        int depth,
        std::vector<Node>& nodes) const;
    void validate_prediction_input(const Eigen::MatrixXd& X) const;
};

}  // namespace models

#endif
