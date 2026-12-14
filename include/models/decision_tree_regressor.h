#ifndef DECISION_TREE_REGRESSOR_H
#define DECISION_TREE_REGRESSOR_H

#include "estimator.h"
#include "decision_tree_common.h"

#include <cstdint>
#include <random>
#include <vector>

namespace models {

class DecisionTreeRegressor : public Estimator {
public:
    DecisionTreeRegressor(int max_depth = -1, int min_samples_split = 2,
                          int min_samples_leaf = 1,
                          std::vector<Eigen::Index> categorical_features = {},
                          double ccp_alpha = 0.0,
                          double min_impurity_decrease = 0.0,
                          std::size_t max_features = 0,
                          std::uint64_t random_state = 0,
                          std::size_t max_leaf_nodes = 0,
                          bool group_categories = false);

    void fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y) override;
    void fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
             const Eigen::VectorXd& sample_weight);
    Eigen::VectorXd predict(const Eigen::MatrixXd& X) const override;
    double score(const Eigen::MatrixXd& X, const Eigen::VectorXd& y) const override;
    Eigen::MatrixXi decision_path(const Eigen::MatrixXd& X) const;
    std::string export_text() const;
    CostComplexityPruningPath cost_complexity_pruning_path(
        const Eigen::MatrixXd& X, const Eigen::VectorXd& y) const;
    CostComplexityPruningPath cost_complexity_pruning_path(
        const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
        const Eigen::VectorXd& sample_weight) const;

    std::string to_string() const override;
    void serialize_binary(std::ostream& out) const override;
    void deserialize_binary(std::istream& in) override;
    std::string get_model_type() const override { return "DecisionTreeRegressor"; }

    Eigen::VectorXd feature_importances() const;
    bool is_fitted() const { return fitted_; }
    /** Number of training features, or zero before fitting. */
    Eigen::Index n_features() const { return n_features_; }
    int max_depth() const { return max_depth_; }
    int min_samples_split() const { return min_samples_split_; }
    int min_samples_leaf() const { return min_samples_leaf_; }
    double ccp_alpha() const { return ccp_alpha_; }
    double min_impurity_decrease() const { return min_impurity_decrease_; }
    std::size_t max_features() const { return max_features_; }
    std::uint64_t random_state() const { return random_state_; }
    std::size_t max_leaf_nodes() const { return max_leaf_nodes_; }
    bool group_categories() const { return group_categories_; }
    std::size_t node_count() const { return nodes_.size(); }
    const std::vector<Eigen::Index>& categorical_features() const {
        return categorical_features_;
    }

private:
    struct Node {
        bool is_leaf = true;
        bool missing_go_left = false;
        bool categorical = false;
        Eigen::Index feature = -1;
        double threshold = 0.0;
        double value = 0.0;
        std::uint64_t left = UINT64_MAX;
        std::uint64_t right = UINT64_MAX;
        std::vector<double> categories;
        long double weight = 0.0L;
        long double cost = 0.0L;
    };
    struct Candidate {
        std::uint64_t node;
        long double gain;
        Eigen::Index feature;
        double threshold;
        bool missing_go_left;
        bool categorical;
        std::vector<double> categories;
        int depth;
        std::vector<std::size_t> left;
        std::vector<std::size_t> right;
        bool operator<(const Candidate& other) const {
            return gain < other.gain || (gain == other.gain && node > other.node);
        }
    };
    static constexpr std::uint64_t NO_CHILD = UINT64_MAX;
    static constexpr std::size_t MAX_GROUP_CATEGORIES = 10;

    int max_depth_;
    int min_samples_split_;
    int min_samples_leaf_;
    std::vector<Eigen::Index> categorical_features_;
    double ccp_alpha_;
    double min_impurity_decrease_;
    std::size_t max_features_;
    std::uint64_t random_state_;
    std::size_t max_leaf_nodes_;
    bool group_categories_;
    bool fitted_ = false;
    Eigen::Index n_features_ = 0;
    Eigen::VectorXd feature_importances_;
    std::vector<Node> nodes_;

    std::uint64_t build_node(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
                             const Eigen::VectorXd& weights,
                             const std::vector<std::size_t>& samples, int depth,
                             long double root_weight, std::mt19937_64& rng,
                             std::vector<Node>& nodes,
                             std::vector<Candidate>* candidates) const;
    void prune_nodes(std::vector<Node>& nodes) const;
    void validate_prediction_input(const Eigen::MatrixXd& X) const;
    std::uint64_t next_node(const Node& node, double value) const;
};

}  // namespace models

#endif
