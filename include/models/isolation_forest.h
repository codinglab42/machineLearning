#ifndef ISOLATION_FOREST_H
#define ISOLATION_FOREST_H

#include "utils/serializable.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace models {

class IsolationForest : public utils::SerializableModel {
public:
    IsolationForest(std::size_t n_estimators = 100, std::size_t max_samples = 0,
                    std::uint64_t random_state = 0, int n_jobs = 1);

    void fit(const Eigen::MatrixXd& X);
    Eigen::VectorXd anomaly_score(const Eigen::MatrixXd& X) const;

    std::string to_string() const override;
    std::string get_model_type() const override { return "IsolationForest"; }
    void serialize_binary(std::ostream& out) const override;
    void deserialize_binary(std::istream& in) override;

    bool is_fitted() const { return fitted_; }
    std::size_t n_estimators() const { return n_estimators_; }
    std::size_t max_samples() const { return max_samples_; }
    std::uint64_t random_state() const { return random_state_; }
    int n_jobs() const { return n_jobs_; }

private:
    struct Node {
        std::int64_t feature = -1;
        double threshold = 0.0;
        std::uint64_t count = 0;
        std::uint64_t left = 0;
        std::uint64_t right = 0;
        double correction = 0.0;
    };

    using Tree = std::vector<Node>;
    std::size_t n_estimators_;
    std::size_t max_samples_;
    std::uint64_t random_state_;
    int n_jobs_;
    bool fitted_ = false;
    Eigen::Index n_features_ = 0;
    std::size_t sample_count_ = 0;
    double normalization_ = 0.0;
    std::vector<Tree> trees_;
};

}  // namespace models

#endif
