#include <memory>
#include <Eigen/Dense>
#include "components/regularizers/elastic_net_regularizer.h"
#include "exceptions/exception_macros.h"
#include "utils/serializable.h"
#include <cmath>

namespace models {

    ElasticNetRegularizer::ElasticNetRegularizer(double strength, double l1_ratio)
        : Regularizer(strength), l1_ratio_(l1_ratio) {
        if (!std::isfinite(l1_ratio_) || l1_ratio_ < 0.0 || l1_ratio_ > 1.0) {
            ML_THROW_PARAMETER_ERROR("l1_ratio", "must be finite and in [0, 1]", "ElasticNetRegularizer");
        }
    }

    void ElasticNetRegularizer::set_l1_ratio(double ratio) {
        if (!std::isfinite(ratio) || ratio < 0.0 || ratio > 1.0) {
            ML_THROW_PARAMETER_ERROR("l1_ratio", "must be finite and in [0, 1]", "ElasticNetRegularizer");
        }
        l1_ratio_ = ratio;
    }

    double ElasticNetRegularizer::compute_loss(const Eigen::MatrixXd& weights) const {
        // Elastic Net = lambda * [l1_ratio * L1 + (1-l1_ratio) * 0.5 * L2]
        double l1_term = l1_ratio_ * weights.array().abs().sum();
        double l2_term = (1.0 - l1_ratio_) * 0.5 * weights.array().square().sum();
        return strength_ * (l1_term + l2_term);
    }

    double ElasticNetRegularizer::compute_loss(const Eigen::VectorXd& bias) const {
        double l1_term = l1_ratio_ * bias.array().abs().sum();
        double l2_term = (1.0 - l1_ratio_) * 0.5 * bias.array().square().sum();
        return strength_ * (l1_term + l2_term);
    }

    Eigen::MatrixXd ElasticNetRegularizer::compute_gradient(const Eigen::MatrixXd& weights) const {
        Eigen::MatrixXd grad(weights.rows(), weights.cols());
        
        for (int i = 0; i < weights.size(); ++i) {
            // Gradiente L1
            double l1_grad = (weights(i) > 0) ? 1.0 : (weights(i) < 0) ? -1.0 : 0.0;
            
            // Gradiente combinato
            grad(i) = strength_ * (l1_ratio_ * l1_grad + (1.0 - l1_ratio_) * weights(i));
        }
        
        return grad;
    }

    Eigen::VectorXd ElasticNetRegularizer::compute_gradient(const Eigen::VectorXd& bias) const {
        Eigen::VectorXd grad(bias.size());
        
        for (int i = 0; i < bias.size(); ++i) {
            double l1_grad = (bias(i) > 0) ? 1.0 : (bias(i) < 0) ? -1.0 : 0.0;
            grad(i) = strength_ * (l1_ratio_ * l1_grad + (1.0 - l1_ratio_) * bias(i));
        }
        
        return grad;
    }

    void ElasticNetRegularizer::serialize(std::ostream& out) const {
        Regularizer::serialize(out);
        using namespace utils;
        out.write(reinterpret_cast<const char*>(&l1_ratio_), sizeof(double));
    }

    void ElasticNetRegularizer::deserialize(std::istream& in) {
        double strength = 0.0;
        double l1_ratio = 0.0;
        if (!in.read(reinterpret_cast<char*>(&strength), sizeof(strength))) {
            ML_THROW_DESERIALIZATION_ERROR("Truncated regularizer settings", "ElasticNetRegularizer");
        }
        if (!in.read(reinterpret_cast<char*>(&l1_ratio), sizeof(l1_ratio))) {
            ML_THROW_DESERIALIZATION_ERROR("Truncated Elastic Net settings", "ElasticNetRegularizer");
        }
        if (!std::isfinite(strength) || strength < 0.0) {
            ML_THROW_DESERIALIZATION_ERROR("Invalid regularizer strength", "ElasticNetRegularizer");
        }
        if (!std::isfinite(l1_ratio) || l1_ratio < 0.0 || l1_ratio > 1.0) {
            ML_THROW_DESERIALIZATION_ERROR("Invalid Elastic Net ratio", "ElasticNetRegularizer");
        }
        strength_ = strength;
        l1_ratio_ = l1_ratio;
    }

    std::unique_ptr<Regularizer> ElasticNetRegularizer::clone() const {
        return std::make_unique<ElasticNetRegularizer>(strength_, l1_ratio_);
    }

} // namespace models

