#ifndef RANDOM_FOREST_REGRESSOR_H
#define RANDOM_FOREST_REGRESSOR_H

#include "decision_tree_regressor.h"
#include "estimator.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace models {

class RandomForestRegressor : public Estimator {
public:
    RandomForestRegressor(
        std::size_t n_estimators = 100, int max_depth = -1,
        int min_samples_split = 2, int min_samples_leaf = 1,
        std::vector<Eigen::Index> categorical_features = {},
        double ccp_alpha = 0.0, double min_impurity_decrease = 0.0,
        std::size_t max_features = 0, std::uint64_t random_state = 0,
        std::size_t max_leaf_nodes = 0, bool group_categories = false,
        bool bootstrap = true, double sample_ratio = 1.0);

    void fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y) override;
    void fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
             const Eigen::VectorXd& sample_weight);
    Eigen::VectorXd predict(const Eigen::MatrixXd& X) const override;
    double score(const Eigen::MatrixXd& X, const Eigen::VectorXd& y) const override;

    std::string to_string() const override;
    void serialize_binary(std::ostream& out) const override;
    void deserialize_binary(std::istream& in) override;
    std::string get_model_type() const override { return "RandomForestRegressor"; }

    Eigen::VectorXd feature_importances() const;
    bool is_fitted() const { return fitted_; }
    std::size_t n_estimators() const { return n_estimators_; }
    std::size_t max_features() const { return max_features_; }
    bool bootstrap() const { return bootstrap_; }
    double sample_ratio() const { return sample_ratio_; }
    std::uint64_t random_state() const { return random_state_; }
    std::size_t tree_count() const { return trees_.size(); }

private:
    std::size_t n_estimators_;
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
    bool bootstrap_;
    double sample_ratio_;
    Eigen::Index n_features_ = 0;
    bool fitted_ = false;
    Eigen::VectorXd feature_importances_;
    std::vector<std::unique_ptr<DecisionTreeRegressor>> trees_;
};

}  // namespace models

#endif
