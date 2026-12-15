#ifndef GRADIENT_BOOSTING_CLASSIFIER_H
#define GRADIENT_BOOSTING_CLASSIFIER_H

#include "decision_tree_regressor.h"

#include <cstddef>
#include <memory>
#include <vector>

namespace models {

class GradientBoostingClassifier : public Estimator {
public:
    GradientBoostingClassifier(std::size_t n_estimators = 100, double learning_rate = 0.1,
                               int max_depth = 3, int min_samples_split = 2,
                               int min_samples_leaf = 1,
                               std::vector<Eigen::Index> categorical_features = {},
                               int n_iter_no_change = 0, double tol = 0.0);

    void fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y) override;
    void fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
             const Eigen::VectorXd& sample_weight);
    void fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
             const Eigen::MatrixXd& X_val, const Eigen::VectorXd& y_val);
    void fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
             const Eigen::VectorXd& sample_weight, const Eigen::MatrixXd& X_val,
             const Eigen::VectorXd& y_val);
    void fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
             const Eigen::VectorXd& sample_weight, const Eigen::MatrixXd& X_val,
             const Eigen::VectorXd& y_val, const Eigen::VectorXd& sample_weight_val);
    Eigen::VectorXd predict(const Eigen::MatrixXd& X) const override;
    Eigen::MatrixXd predict_proba(const Eigen::MatrixXd& X) const;
    double score(const Eigen::MatrixXd& X, const Eigen::VectorXd& y) const override;

    void set_learning_rate(double learning_rate) override;
    double get_learning_rate() const override { return learning_rate_; }
    void set_optimizer(OptimizerType type, double learning_rate) override;
    std::string get_model_type() const override { return "GradientBoostingClassifier"; }
    std::string to_string() const override;
    void serialize_binary(std::ostream& out) const override;
    void deserialize_binary(std::istream& in) override;

    Eigen::VectorXd classes() const;
    bool is_fitted() const { return fitted_; }
    std::size_t n_estimators() const { return n_estimators_; }
    int max_depth() const { return max_depth_; }
    int min_samples_split() const { return min_samples_split_; }
    int min_samples_leaf() const { return min_samples_leaf_; }
    std::size_t tree_count() const { return trees_.size(); }
    std::size_t fitted_stages() const {
        return classes_.empty() ? trees_.size() : trees_.size() / classes_.size();
    }
    const std::vector<Eigen::Index>& categorical_features() const {
        return categorical_features_;
    }

private:
    std::size_t n_estimators_;
    double learning_rate_;
    int max_depth_;
    int min_samples_split_;
    int min_samples_leaf_;
    std::vector<Eigen::Index> categorical_features_;
    int n_iter_no_change_;
    double tol_;
    bool fitted_ = false;
    Eigen::Index n_features_ = 0;
    double initial_prediction_ = 0.0;
    double class0_ = 0.0;
    double class1_ = 0.0;
    std::vector<double> classes_;
    std::vector<double> initial_logits_;
    std::vector<std::unique_ptr<DecisionTreeRegressor>> trees_;
    void fit_impl(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
                  const Eigen::VectorXd& weights, const Eigen::MatrixXd* X_val,
                  const Eigen::VectorXd* y_val, const Eigen::VectorXd* weights_val);
    void fit_multiclass(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
                        const Eigen::VectorXd& weights, const std::vector<double>& classes,
                        const Eigen::MatrixXd* X_val, const Eigen::VectorXd* y_val,
                        const Eigen::VectorXd* weights_val);
    void deserialize_multiclass(std::istream& in);
};

}  // namespace models

#endif
