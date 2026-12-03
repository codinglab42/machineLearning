#ifndef DECISION_TREE_CLASSIFIER_H
#define DECISION_TREE_CLASSIFIER_H

#include "estimator.h"
#include "decision_tree_common.h"

#include <cstdint>
#include <map>
#include <random>
#include <vector>

namespace models {

enum class SplitCriterion { Gini, Entropy };

class DecisionTreeClassifier : public Estimator {
public:
    DecisionTreeClassifier();
    DecisionTreeClassifier(int max_depth, int min_samples_split = 2,
                           int min_samples_leaf = 1,
                           std::vector<Eigen::Index> categorical_features = {},
                           SplitCriterion criterion = SplitCriterion::Gini,
                           double ccp_alpha = 0.0,
                           double min_impurity_decrease = 0.0,
                           std::size_t max_features = 0,
                           std::uint64_t random_state = 0,
                           std::map<double, double> class_weight = {},
                           bool balanced_class_weight = false,
                           std::size_t max_leaf_nodes = 0,
                           bool group_categories = false);

    void fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y) override;
    void fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
             const Eigen::VectorXd& sample_weight);
    Eigen::VectorXd predict(const Eigen::MatrixXd& X) const override;
    Eigen::MatrixXd predict_proba(const Eigen::MatrixXd& X) const;
    Eigen::MatrixXi decision_path(const Eigen::MatrixXd& X) const;
    std::string export_text() const;
    CostComplexityPruningPath cost_complexity_pruning_path(
        const Eigen::MatrixXd& X, const Eigen::VectorXd& y) const;
    CostComplexityPruningPath cost_complexity_pruning_path(
        const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
        const Eigen::VectorXd& sample_weight) const;
    double score(const Eigen::MatrixXd& X, const Eigen::VectorXd& y) const override;

    std::string to_string() const override;
    void serialize_binary(std::ostream& out) const override;
    void deserialize_binary(std::istream& in) override;
    std::string get_model_type() const override { return "DecisionTreeClassifier"; }

    Eigen::VectorXd classes() const { return classes_; }
    // Riduzione di impurità pesata per feature, normalizzata a somma 1
    // (tutti zeri se l'albero non ha split)
    Eigen::VectorXd feature_importances() const;
    bool is_fitted() const { return fitted_; }
    int max_depth() const { return max_depth_; }
    int min_samples_split() const { return min_samples_split_; }
    int min_samples_leaf() const { return min_samples_leaf_; }
    SplitCriterion criterion() const { return criterion_; }
    double ccp_alpha() const { return ccp_alpha_; }
    double min_impurity_decrease() const { return min_impurity_decrease_; }
    // 0 = tutte le feature; altrimenti sottoinsieme casuale per ogni split
    std::size_t max_features() const { return max_features_; }
    std::uint64_t random_state() const { return random_state_; }
    const std::map<double, double>& class_weight() const { return class_weight_; }
    bool balanced_class_weight() const { return balanced_class_weight_; }
    std::size_t max_leaf_nodes() const { return max_leaf_nodes_; }
    bool group_categories() const { return group_categories_; }
    std::size_t node_count() const { return nodes_.size(); }
    const std::vector<Eigen::Index>& categorical_features() const {
        return categorical_features_;
    }

private:
    struct Node {
        bool is_leaf = true;
        Eigen::Index feature_index = -1;
        double threshold = 0.0;
        bool missing_go_left = false;
        bool categorical = false;
        std::vector<double> categories;
        // Solo in addestramento (non serializzati): peso e costo di impurità
        double weight = 0.0;
        double cost = 0.0;
        std::uint64_t left_child = UINT64_MAX;
        std::uint64_t right_child = UINT64_MAX;
        Eigen::VectorXd probabilities;
    };

    struct SplitCandidate {
        std::uint64_t node_index;
        long double gain;
        Eigen::Index feature;
        double threshold;
        bool missing_go_left;
        bool categorical;
        std::vector<double> categories;
        int depth;
        std::vector<std::size_t> left_samples;
        std::vector<std::size_t> right_samples;

        bool operator<(const SplitCandidate& other) const {
            return gain < other.gain ||
                   (gain == other.gain && node_index > other.node_index);
        }
    };

    static constexpr std::uint32_t SERIALIZATION_MARKER = 0x31435444;
    static constexpr std::uint32_t SERIALIZATION_VERSION = 8;
    static constexpr std::size_t MAX_GROUP_CATEGORIES = 10;
    static constexpr std::uint64_t NO_CHILD = UINT64_MAX;

    int max_depth_;
    int min_samples_split_;
    int min_samples_leaf_;
    std::vector<Eigen::Index> categorical_features_;
    SplitCriterion criterion_;
    double ccp_alpha_;
    double min_impurity_decrease_;
    std::size_t max_features_;
    std::uint64_t random_state_;
    std::map<double, double> class_weight_;
    bool balanced_class_weight_;
    std::size_t max_leaf_nodes_;
    bool group_categories_;
    Eigen::Index n_features_;
    bool fitted_;
    Eigen::VectorXd classes_;
    Eigen::VectorXd feature_importances_;
    std::vector<Node> nodes_;

    std::uint64_t build_node(
        const Eigen::MatrixXd& X,
        const std::vector<std::size_t>& samples,
        const std::vector<std::size_t>& encoded_labels,
        const std::vector<long double>& weights,
        std::size_t n_classes,
        int depth,
        long double root_weight,
        std::mt19937_64& rng,
        std::vector<Node>& nodes,
        std::vector<SplitCandidate>* candidates = nullptr) const;
    void prune_nodes(std::vector<Node>& nodes) const;
    void validate_prediction_input(const Eigen::MatrixXd& X) const;
    bool is_categorical(Eigen::Index feature) const;
    std::uint64_t next_node(const Node& node, double value) const;
    const Node& find_leaf(const Eigen::MatrixXd& X, Eigen::Index row) const;
};

}  // namespace models

#endif
