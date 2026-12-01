#include <memory>
#include <Eigen/Dense>
#include "exceptions/exception_macros.h"
#include "components/optimizers/momentum_optimizer.h"
#include "utils/serializable.h"
#include <cmath>
#include <cstring>

namespace models {

    MomentumOptimizer::MomentumOptimizer(double learning_rate, 
                                         double momentum,
                                         double decay,
                                         bool nesterov)
        : Optimizer(learning_rate, decay),
          momentum_(momentum),
          nesterov_(nesterov) {
        if (!std::isfinite(momentum_) || momentum_ < 0.0 || momentum_ >= 1.0) {
            ML_THROW_PARAMETER_ERROR("momentum", "must be finite and in [0, 1)", "MomentumOptimizer");
        }
    }

    void MomentumOptimizer::initialize_if_needed(int rows, int cols) {
        if (velocity_w_.rows() != rows || velocity_w_.cols() != cols) {
            velocity_w_ = Eigen::MatrixXd::Zero(rows, cols);
        }
    }

    void MomentumOptimizer::initialize_if_needed(int size) {
        if (velocity_b_.size() != size) {
            velocity_b_ = Eigen::VectorXd::Zero(size);
        }
    }

    void MomentumOptimizer::update_weights(Eigen::Ref<Eigen::MatrixXd> weights, const Eigen::Ref<const Eigen::MatrixXd>& gradient) {
        double lr = get_current_learning_rate();
        initialize_if_needed(weights.rows(), weights.cols());
        
        iterations_++;
        
        // Aggiorna velocità
        velocity_w_ = momentum_ * velocity_w_ - lr * gradient;
        
        if (nesterov_) {
            // Nesterov momentum
            weights += momentum_ * velocity_w_ - lr * gradient;
        } else {
            // Standard momentum
            weights += velocity_w_;
        }
    }

    void MomentumOptimizer::update_bias(Eigen::Ref<Eigen::VectorXd> bias, const Eigen::Ref<const Eigen::VectorXd>& gradient) {
        double lr = get_bias_learning_rate();
        initialize_if_needed(bias.size());
        
        velocity_b_ = momentum_ * velocity_b_ - lr * gradient;
        
        if (nesterov_) {
            bias += momentum_ * velocity_b_ - lr * gradient;
        } else {
            bias += velocity_b_;
        }
    }

    void MomentumOptimizer::reset() {
        iterations_ = 0;
        velocity_w_.resize(0, 0);
        velocity_b_.resize(0);
    }

    void MomentumOptimizer::serialize(std::ostream& out) const {
        Optimizer::serialize(out);
        
        utils::write_scalar(out, momentum_);
        utils::write_scalar(out, nesterov_);
        
        // Usa le nuove funzioni
        utils::write_eigen_matrix(out, velocity_w_);
        utils::write_eigen_vector(out, velocity_b_);
    }

    void MomentumOptimizer::deserialize(std::istream& in) {
        Optimizer::deserialize(in);

        utils::read_scalar(in, momentum_);
        char nesterov_data[sizeof(bool)]{};
        in.read(nesterov_data, sizeof(nesterov_data));
        if (!in) {
            ML_THROW_DESERIALIZATION_ERROR("Truncated momentum settings", "MomentumOptimizer");
        }
        const bool false_value = false;
        const bool true_value = true;
        if (std::memcmp(nesterov_data, &false_value, sizeof(bool)) != 0 &&
            std::memcmp(nesterov_data, &true_value, sizeof(bool)) != 0) {
            ML_THROW_DESERIALIZATION_ERROR("Invalid Nesterov flag", "MomentumOptimizer");
        }
        if (!std::isfinite(momentum_) || momentum_ < 0.0 || momentum_ >= 1.0) {
            ML_THROW_DESERIALIZATION_ERROR("Invalid momentum", "MomentumOptimizer");
        }
        nesterov_ = std::memcmp(nesterov_data, &true_value, sizeof(bool)) == 0;

        // Usa le nuove funzioni
        utils::read_eigen_matrix(in, velocity_w_);
        utils::read_eigen_vector(in, velocity_b_);
        if (!in) {
            ML_THROW_DESERIALIZATION_ERROR("Truncated momentum state", "MomentumOptimizer");
        }
    }
    std::unique_ptr<Optimizer> MomentumOptimizer::clone() const {
        auto clone = std::make_unique<MomentumOptimizer>(learning_rate_, momentum_, decay_, nesterov_);
        clone->velocity_w_ = velocity_w_;
        clone->velocity_b_ = velocity_b_;
        clone->iterations_ = iterations_;
        return clone;
    }

} // namespace models

