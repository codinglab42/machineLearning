#ifndef RANDOM_FOREST_CLASSIFIER_H
#define RANDOM_FOREST_CLASSIFIER_H

#include "decision_tree_classifier.h"
#include "estimator.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <vector>

namespace models {

class RandomForestClassifier : public Estimator {
public:
    RandomForestClassifier(
        std::size_t n_estimators = 100, int max_depth = -1,
        int min_samples_split = 2, int min_samples_leaf = 1,
        std::vector<Eigen::Index> categorical_features = {},
        SplitCriterion criterion = SplitCriterion::Gini, double ccp_alpha = 0.0,
        double min_impurity_decrease = 0.0, std::size_t max_features = 0,
        std::uint64_t random_state = 0,
        std::map<double, double> class_weight = {},
        bool balanced_class_weight = false, std::size_t max_leaf_nodes = 0,
        bool group_categories = false, bool bootstrap = true,
        double sample_ratio = 1.0, int n_jobs = 1, bool oob_score = false);

    void fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y) override;
    void fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
             const Eigen::VectorXd& sample_weight);
    Eigen::VectorXd predict(const Eigen::MatrixXd& X) const override;
    Eigen::MatrixXd predict_proba(const Eigen::MatrixXd& X) const;
    double score(const Eigen::MatrixXd& X, const Eigen::VectorXd& y) const override;

    /**
     * Returns per-class out-of-bag probabilities; rows without OOB votes are NaN.
     * Requires `oob_score=true` in the constructor.
     */
    Eigen::MatrixXd oob_decision_function() const;

    /** Returns out-of-bag class predictions; rows without OOB votes are NaN. */
    Eigen::VectorXd oob_prediction() const;

    /** Returns OOB accuracy, or NaN if no training rows received OOB votes. */
    double oob_score() const;

    std::string to_string() const override;
    void serialize_binary(std::ostream& out) const override;
    void deserialize_binary(std::istream& in) override;
    std::string get_model_type() const override { return "RandomForestClassifier"; }

    Eigen::VectorXd classes() const { return classes_; }
    Eigen::VectorXd feature_importances() const;
    bool is_fitted() const { return fitted_; }
    std::size_t n_estimators() const { return n_estimators_; }
    std::size_t max_features() const { return max_features_; }
    bool bootstrap() const { return bootstrap_; }
    double sample_ratio() const { return sample_ratio_; }
    int n_jobs() const { return n_jobs_; }
    bool oob_score_enabled() const { return oob_score_enabled_; }
    std::uint64_t random_state() const { return random_state_; }
    std::size_t tree_count() const { return trees_.size(); }

private:
    std::size_t n_estimators_;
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
    bool bootstrap_;
    double sample_ratio_;
    int n_jobs_;
    bool oob_score_enabled_;
    Eigen::Index n_features_ = 0;
    bool fitted_ = false;
    Eigen::VectorXd classes_;
    Eigen::VectorXd feature_importances_;
    Eigen::MatrixXd oob_decision_function_;
    std::vector<std::uint64_t> oob_counts_;
    double oob_score_ = std::numeric_limits<double>::quiet_NaN();
    std::vector<std::unique_ptr<DecisionTreeClassifier>> trees_;
};

}  // namespace models

#endif
