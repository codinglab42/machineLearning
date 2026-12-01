#include <memory>
#include <Eigen/Dense>
#include "components/layers/batch_norm_layer.h"
#include "exceptions/exception_macros.h"
#include <sstream>
#include <cmath>

namespace layers {

BatchNormLayer::BatchNormLayer(double epsilon, double momentum)
    : epsilon_(epsilon), momentum_(momentum), input_size_(0), use_bias_(true) {
    
    ML_CHECK_PARAM(std::isfinite(epsilon) && epsilon > 0,
                   "epsilon", "must be finite and > 0", "BatchNormLayer");
    ML_CHECK_PARAM(momentum > 0 && momentum <= 1, "momentum", "must be in (0,1]", "BatchNormLayer");
    
    cache_ = nullptr;
    weights_gradient_.resize(0, 0);
    bias_gradient_.resize(0);
}

void BatchNormLayer::set_input_shape(int input_size) {
    ML_CHECK_PARAM(input_size > 0, "input_size", "must be > 0", "BatchNormLayer");
    
    if (input_size_ == input_size && gamma_.size() > 0) {
        return;
    }
    
    input_size_ = input_size;
    
    // Solo ridimensiona, NON inizializzare i valori!
    gamma_.resize(input_size);
    beta_.resize(input_size);
    running_mean_.resize(input_size);
    running_var_.resize(input_size);
    
    weights_gradient_.resize(input_size, 1);
    weights_gradient_.setZero();
    bias_gradient_.resize(input_size);
    bias_gradient_.setZero();
}

void BatchNormLayer::initialize_weights() {
    ML_CHECK_PARAM(input_size_ > 0, "input_size", "must be > 0", "BatchNormLayer");
    
    gamma_.setOnes();
    beta_.setZero();
    running_mean_.setZero();
    running_var_.setOnes();  // ← CRUCIALE! Inizializza a 1, non 0!
}

Eigen::MatrixXd BatchNormLayer::forward(const Eigen::MatrixXd& input) {
    return forward(input, false);
}

Eigen::MatrixXd BatchNormLayer::forward(const Eigen::MatrixXd& input, bool training) {
    ML_CHECK_NOT_EMPTY(input, "input", "BatchNormLayer");
    
    if (input.cols() != input_size_) {
        ML_THROW_DIMENSION_MISMATCH("forward input",
            input.rows(), input_size_,
            input.rows(), input.cols(), "BatchNormLayer");
    }
    
    if (!cache_) {
        cache_ = std::make_shared<BatchNormCache>();
    }
    
    cache_->input_cache = input;
    cache_->training = training;
    
    int batch_size = input.rows();
    
    if (training) {
        const int variance_denominator = batch_size > 1 ? batch_size - 1 : 1;
        // Calcola media e varianza del batch
        cache_->batch_mean = input.colwise().mean();
        cache_->x_centered = input.rowwise() - cache_->batch_mean.transpose();
        cache_->batch_var = (cache_->x_centered.array().square()).colwise().sum() / variance_denominator;
        cache_->inv_std = (cache_->batch_var.array() + epsilon_).sqrt().inverse();
        cache_->x_norm = cache_->x_centered.array().rowwise() * cache_->inv_std.transpose().array();
        
        // Aggiorna running statistics
        running_mean_ = momentum_ * running_mean_ + (1.0 - momentum_) * cache_->batch_mean;
        running_var_ = momentum_ * running_var_ + (1.0 - momentum_) * cache_->batch_var;
    } else {
        // Inference: usa running statistics
        Eigen::MatrixXd centered = input.rowwise() - running_mean_.transpose();
        cache_->x_norm = centered.array().rowwise() / (running_var_.transpose().array() + epsilon_).sqrt();
    }
    
    // Applica scala e shift
    Eigen::MatrixXd output = cache_->x_norm.array().rowwise() * gamma_.transpose().array();
    output = output.rowwise() + beta_.transpose();
    
    cache_->output_cache = output;
    return output;
}

// ============================================================================
// BACKWARD - CALCOLA SOLO I GRADIENTI, NON AGGIORNA I PESI!
// ============================================================================
Eigen::MatrixXd BatchNormLayer::backward(const Eigen::MatrixXd& gradient) {
    if (!cache_) {
        ML_THROW_FITTING_ERROR("BatchNormLayer", "cache not initialized. Call forward first.");
    }
    
    auto bn_cache = get_specific_cache();
    if (!bn_cache || !bn_cache->is_valid()) {
        ML_THROW_FITTING_ERROR("BatchNormLayer", "cache is invalid. Call forward first.");
    }

    const Eigen::Index batch_size = bn_cache->input_cache.rows();
    if (gradient.rows() != batch_size || gradient.cols() != input_size_) {
        ML_THROW_DIMENSION_MISMATCH("backward gradient",
            batch_size, input_size_,
            gradient.rows(), gradient.cols(), "BatchNormLayer");
    }

    const bool training_cache_valid =
        !bn_cache->training ||
        (bn_cache->x_centered.rows() == batch_size &&
         bn_cache->x_centered.cols() == input_size_ &&
         bn_cache->inv_std.size() == input_size_);
    if (bn_cache->input_cache.cols() != input_size_ ||
        bn_cache->output_cache.rows() != batch_size ||
        bn_cache->output_cache.cols() != input_size_ ||
        bn_cache->x_norm.rows() != batch_size ||
        bn_cache->x_norm.cols() != input_size_ ||
        !training_cache_valid) {
        ML_THROW_FITTING_ERROR("BatchNormLayer", "cache dimensions are invalid. Call forward again.");
    }

    // 1. Gradiente per i parametri (gamma e beta)
    Eigen::VectorXd dgamma = (bn_cache->x_norm.array() * gradient.array()).matrix().colwise().sum();
    Eigen::VectorXd dbeta = gradient.colwise().sum();
    
    weights_gradient_ = dgamma;
    bias_gradient_ = dbeta;
    
    // 2. Gradiente rispetto all'input normalizzato (dx_norm)
    Eigen::MatrixXd dx_norm = gradient.array().rowwise() * gamma_.transpose().array();
    
    if (bn_cache->training) {
        const Eigen::Index variance_denominator = batch_size > 1 ? batch_size - 1 : 1;
        // Prepariamo i termini intermedi
        Eigen::ArrayXd inv_std = bn_cache->inv_std.array();
        
        // dvar = sum(dx_norm * (x - mean) * -0.5 * inv_std^3)
        Eigen::VectorXd dvar = (dx_norm.array() * bn_cache->x_centered.array()).colwise().sum();
        dvar.array() *= -0.5 * inv_std.pow(3);
        
        // dx_centered1 = dx_norm * inv_std
        Eigen::MatrixXd dx_centered1 = dx_norm.array().rowwise() * inv_std.transpose();
        
        // dmean = sum(-dx_centered1) + dvar * sum(-2 * (x - mean)) / (N-1)
        Eigen::VectorXd dmean = -dx_centered1.colwise().sum();
        Eigen::VectorXd sum_centered = bn_cache->x_centered.colwise().sum();
        dmean.array() += dvar.array() * (sum_centered.array() * -2.0 / variance_denominator);
        
        // 3. Gradiente finale rispetto all'input (dx)
        Eigen::MatrixXd dx = dx_centered1;
        dx.array() += bn_cache->x_centered.array().rowwise() * (dvar.array() * 2.0 / variance_denominator).transpose();
        dx.array() += dmean.transpose().replicate(batch_size, 1).array() / batch_size;
        
        return dx;
    }
    
    // In modalità inference, propaga il gradiente attraverso i valori fissi
    Eigen::ArrayXd running_inv_std = (running_var_.array() + epsilon_).sqrt().inverse();
    return dx_norm.array().rowwise() * running_inv_std.transpose();
}

Eigen::MatrixXd BatchNormLayer::get_weights() const {
    Eigen::MatrixXd weights(gamma_.size(), 1);
    weights.col(0) = gamma_;
    return weights;
}

void BatchNormLayer::set_weights(const Eigen::MatrixXd& weights) {
    if (weights.rows() != gamma_.size() || weights.cols() != 1) {
        ML_THROW_PARAMETER_ERROR("weights", "invalid dimensions", "BatchNormLayer");
    }
    gamma_ = weights.col(0);
}

void BatchNormLayer::set_biases(const Eigen::VectorXd& biases) {
    if (biases.size() != beta_.size()) {
        ML_THROW_PARAMETER_ERROR("biases", "invalid dimensions", "BatchNormLayer");
    }
    beta_ = biases;
}

int BatchNormLayer::get_parameter_count() const {
    return gamma_.size() + beta_.size();
}

void BatchNormLayer::serialize(std::ostream& out) const {
    // 1. Scrivi input_size (int32_t)
    int32_t input_size = input_size_;
    out.write(reinterpret_cast<const char*>(&input_size), sizeof(int32_t));
    
    // 2. Scrivi epsilon
    out.write(reinterpret_cast<const char*>(&epsilon_), sizeof(double));
    
    // 3. Scrivi momentum
    out.write(reinterpret_cast<const char*>(&momentum_), sizeof(double));
    
    // 4. Scrivi gamma
    out.write(reinterpret_cast<const char*>(gamma_.data()), input_size_ * sizeof(double));
    
    // 5. Scrivi beta
    out.write(reinterpret_cast<const char*>(beta_.data()), input_size_ * sizeof(double));
    
    // 6. Scrivi running_mean
    out.write(reinterpret_cast<const char*>(running_mean_.data()), input_size_ * sizeof(double));
    
    // 7. Scrivi running_var
    out.write(reinterpret_cast<const char*>(running_var_.data()), input_size_ * sizeof(double));
    
    // 8. Scrivi gradienti (opzionale)
    // out.write(reinterpret_cast<const char*>(weights_gradient_.data()), input_size_ * sizeof(double));
    // out.write(reinterpret_cast<const char*>(bias_gradient_.data()), input_size_ * sizeof(double));
    
    if (!out.good()) {
        ML_THROW_SERIALIZATION_ERROR("Failed to write BatchNormLayer", "BatchNormLayer");
    }
}


void BatchNormLayer::deserialize(std::istream& in) {
    int32_t input_size = 0;
    if (!in.read(reinterpret_cast<char*>(&input_size), sizeof(input_size))) {
        ML_THROW_DESERIALIZATION_ERROR("Truncated input_size", "BatchNormLayer");
    }

    if (input_size <= 0) {
        ML_THROW_DESERIALIZATION_ERROR(
            "Invalid input_size: " + std::to_string(input_size), "BatchNormLayer");
    }

    double epsilon = 0.0;
    double momentum = 0.0;
    if (!in.read(reinterpret_cast<char*>(&epsilon), sizeof(epsilon)) ||
        !in.read(reinterpret_cast<char*>(&momentum), sizeof(momentum))) {
        ML_THROW_DESERIALIZATION_ERROR("Truncated BatchNormLayer settings", "BatchNormLayer");
    }
    if (!std::isfinite(epsilon) || epsilon <= 0.0) {
        ML_THROW_DESERIALIZATION_ERROR("Invalid epsilon", "BatchNormLayer");
    }
    if (!std::isfinite(momentum) || momentum <= 0.0 || momentum > 1.0) {
        ML_THROW_DESERIALIZATION_ERROR("Invalid momentum", "BatchNormLayer");
    }

    const auto vector_bytes =
        static_cast<std::streamsize>(input_size) * static_cast<std::streamsize>(sizeof(double));
    Eigen::VectorXd gamma(input_size);
    Eigen::VectorXd beta(input_size);
    Eigen::VectorXd running_mean(input_size);
    Eigen::VectorXd running_var(input_size);
    const auto read_vector = [&in, vector_bytes](Eigen::VectorXd& vector, const char* name) {
        if (!in.read(reinterpret_cast<char*>(vector.data()), vector_bytes)) {
            ML_THROW_DESERIALIZATION_ERROR(
                std::string("Truncated ") + name, "BatchNormLayer");
        }
    };
    read_vector(gamma, "gamma");
    read_vector(beta, "beta");
    read_vector(running_mean, "running_mean");
    read_vector(running_var, "running_var");

    input_size_ = input_size;
    epsilon_ = epsilon;
    momentum_ = momentum;
    gamma_ = std::move(gamma);
    beta_ = std::move(beta);
    running_mean_ = std::move(running_mean);
    running_var_ = std::move(running_var);
    weights_gradient_ = Eigen::MatrixXd::Zero(input_size_, 1);
    bias_gradient_ = Eigen::VectorXd::Zero(input_size_);
    cache_ = std::make_shared<BatchNormCache>();
}

std::string BatchNormLayer::get_config() const {
    std::ostringstream oss;
    oss << "BatchNormLayer(epsilon=" << epsilon_
        << ", momentum=" << momentum_
        << ", input_size=" << input_size_ << ")";
    return oss.str();
}

} // namespace layers