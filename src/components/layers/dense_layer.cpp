// src/components/layers/dense_layer.cpp
#include <random>
#include <memory>
#include <Eigen/Dense>
#include "components/layers/dense_layer.h"
#include "exceptions/exception_macros.h"
#include <sstream>
#include <cmath>

namespace layers {

DenseLayer::DenseLayer(int units, const std::string& activation, bool use_bias)
    : units_(units), activation_(activation), use_bias_(use_bias) {
    
    ML_CHECK_PARAM(units > 0, "units", "must be > 0", "DenseLayer");
    cache_ = nullptr;
    
    // Inizializza gradienti vuoti
    weights_gradient_.resize(0, 0);
    bias_gradient_.resize(0);
}

void DenseLayer::set_input_shape(int input_size) {
    ML_CHECK_PARAM(input_size > 0, "input_size", "must be > 0", "DenseLayer");
    
    // Se non è cambiato, esci (utile per deserializzazione)
    if (input_size_ == input_size && weights_.size() > 0) {
        return;
    }
    
    input_size_ = input_size;
    output_size_ = units_;
    
    // Solo ridimensiona, non inizializzare ancora!
    weights_.resize(input_size, units_);
    
    if (use_bias_) {
        bias_.resize(units_);
        bias_.setZero();  // Bias a zero di default
    }
    
    /*
    // ⭐ IMPORTANTE: weights_gradient_ deve avere DIMENSIONI CORRETTE
    if (use_bias_) {
        // Quando c'è bias, weights_gradient_ deve avere una colonna in più
        weights_gradient_.resize(input_size, units_ + 1);
    } else {
        weights_gradient_.resize(input_size, units_);
    }
    */

    // weights_gradient_ deve rispecchiare esattamente weights_
    weights_gradient_.resize(input_size, units_);
    weights_gradient_.setZero();
    
    if (use_bias_) {
        bias_gradient_.resize(units_);
        bias_gradient_.setZero();
    }
    
    // Cache
    if (!cache_) {
        cache_ = std::make_shared<DenseCache>();
    }
}

void DenseLayer::initialize_weights() {
    std::random_device device;
    std::mt19937 generator(device());
    initialize_weights(generator);
}

void DenseLayer::initialize_weights(std::mt19937& generator) {
    ML_CHECK_PARAM(input_size_ > 0, "input_size", "must be > 0", "DenseLayer");
    ML_CHECK_PARAM(units_ > 0, "units", "must be > 0", "DenseLayer");
    
    // He (Kaiming) initialization per ReLU, Xavier/Glorot per le altre attivazioni
    double scale = (activation_ == "relu") 
        ? std::sqrt(2.0 / input_size_) 
        : std::sqrt(2.0 / (input_size_ + units_));
    
    std::normal_distribution<double> dist(0.0, scale);
    
    for (int i = 0; i < weights_.rows(); ++i) {
        for (int j = 0; j < weights_.cols(); ++j) {
            weights_(i, j) = dist(generator);
        }
    }
    
    if (use_bias_) { 
        // Un piccolo bias positivo (0.01) evita le ReLU "morte" all'inizializzazione
        if (activation_ == "relu") {
            bias_.setConstant(0.01);
        } else {
            bias_.setZero();
        }
    }
}


Eigen::MatrixXd DenseLayer::forward(const Eigen::MatrixXd& input) {
    return forward(input, false);
}

Eigen::MatrixXd DenseLayer::forward(const Eigen::MatrixXd& input, bool training) {
    ML_CHECK_NOT_EMPTY(input, "input", "DenseLayer");
    
    if (input.cols() != input_size_) {
        ML_THROW_DIMENSION_MISMATCH("forward input", 
            input.rows(), input_size_,
            input.rows(), input.cols(), "DenseLayer");
    }
    
    if (!cache_) {
        cache_ = std::make_shared<DenseCache>();
    }
    
    // Calcolo forward
    Eigen::MatrixXd z = input * weights_;
    
    if (use_bias_) {
        z.rowwise() += bias_.transpose();
    }
    
    Eigen::MatrixXd output = apply_activation(z);
    
    // Salva nella cache (solo dati temporanei!)
    cache_->input_cache = input;
    cache_->z_cache = z;
    cache_->output_cache = output;
    
    return output;
}

Eigen::MatrixXd DenseLayer::backward(const Eigen::MatrixXd& gradient) {
    if (!cache_) {
        ML_THROW_FITTING_ERROR("DenseLayer", "cache not initialized. Call forward first.");
    }
    
    if (gradient.rows() != cache_->input_cache.rows() || 
        gradient.cols() != units_) {
        ML_THROW_DIMENSION_MISMATCH("backward gradient",
            cache_->input_cache.rows(), units_,
            gradient.rows(), gradient.cols(), "DenseLayer");
    }

    ML_CHECK_VALID_MATRIX(gradient, "DenseLayer", "backward gradient");
    ML_CHECK_VALID_MATRIX(cache_->input_cache, "DenseLayer", "backward cached input");
    ML_CHECK_VALID_MATRIX(cache_->z_cache, "DenseLayer", "backward cached pre-activation");

    Eigen::MatrixXd dZ;
    if (activation_ == "linear") {
        dZ = gradient;
    } else if (activation_ == "softmax") {
        const Eigen::VectorXd projection =
            (gradient.array() * cache_->output_cache.array()).rowwise().sum();
        dZ = cache_->output_cache.array() *
            (gradient.colwise() - projection).array();
    } else {
        dZ = gradient.array() * apply_activation_derivative(cache_->z_cache).array();
    }
    ML_CHECK_VALID_MATRIX(dZ, "DenseLayer", "backward activation gradient");

    // Clip leggero per evitare esplosioni di gradienti in fasi iniziali instabili
    dZ = dZ.unaryExpr([](double v) {
        if (v > 50.0) return 50.0;
        if (v < -50.0) return -50.0;
        return v;
    });
    
    // Il gradiente dei pesi deve avere la stessa dimensione di weights_ (input_cache.cols() x dZ.cols())
    weights_gradient_ = cache_->input_cache.transpose() * dZ;
    ML_CHECK_VALID_MATRIX(weights_gradient_, "DenseLayer", "backward weights gradient");
    
    if (use_bias_) {
        // Il gradiente del bias ha dimensione (1 x units) o (units x 1)
        bias_gradient_ = dZ.colwise().sum().transpose();
        ML_CHECK_VALID_MATRIX(bias_gradient_, "DenseLayer", "backward bias gradient");
    }
    
    // Ritorna il gradiente per il layer precedente
    Eigen::MatrixXd input_gradient = dZ * weights_.transpose();
    ML_CHECK_VALID_MATRIX(input_gradient, "DenseLayer", "backward input gradient");
    return input_gradient;
}

void DenseLayer::set_weights(const Eigen::MatrixXd& weights) {
    if (weights.rows() != input_size_ || weights.cols() != units_) {
        ML_THROW_PARAMETER_ERROR("weights", 
            "expected " + std::to_string(input_size_) + "x" + std::to_string(units_) + 
            ", got " + std::to_string(weights.rows()) + "x" + std::to_string(weights.cols()), 
            "DenseLayer");
    }
    weights_ = weights;
}

Eigen::MatrixXd DenseLayer::get_weights() const { 
    
    return weights_;
}

void DenseLayer::set_biases(const Eigen::VectorXd& biases) {
    if (use_bias_) {
        if (biases.size() != units_) {
            ML_THROW_PARAMETER_ERROR("biases", "invalid size", "DenseLayer");
        }
        bias_ = biases;
    }
}

int DenseLayer::get_parameter_count() const {
    return weights_.size() + (use_bias_ ? bias_.size() : 0);
}

Eigen::MatrixXd DenseLayer::apply_activation(const Eigen::MatrixXd& z) const {
    if (activation_ == "relu") {
        return z.cwiseMax(0.0);
    } else if (activation_ == "sigmoid") {
        // Clip precauzionale per evitare exp(>700) che genera inf
        Eigen::MatrixXd z_clipped = z.cwiseMax(-50.0).cwiseMin(50.0);
        return (1.0 / (1.0 + (-z_clipped).array().exp())).matrix();
    } else if (activation_ == "tanh") {
        Eigen::MatrixXd z_clipped = z.cwiseMax(-50.0).cwiseMin(50.0);
        return z_clipped.array().tanh().matrix();
    } else if (activation_ == "softmax") {
        // Trucco di stabilità: sottrai il massimo coeff di ogni riga
        Eigen::VectorXd row_max = z.rowwise().maxCoeff();
        Eigen::MatrixXd shifted_z = z.colwise() - row_max;
        
        Eigen::MatrixXd exp_z = shifted_z.array().exp().matrix();
        Eigen::VectorXd sum = exp_z.rowwise().sum().array() + 1e-15; // Evita divisioni per zero
        
        return (exp_z.array().colwise() / sum.array()).matrix();
    } else if (activation_ == "linear") {
        return z;
    }
    return z.cwiseMax(0.0);
}

Eigen::MatrixXd DenseLayer::apply_activation_derivative(const Eigen::MatrixXd& z) const {
    Eigen::MatrixXd z_clipped = z.cwiseMax(-50.0).cwiseMin(50.0);
    
    if (activation_ == "relu") {
        return (z.array() > 0.0).cast<double>().matrix();
    } else if (activation_ == "sigmoid") {
        Eigen::MatrixXd sig = (1.0 / (1.0 + (-z_clipped).array().exp())).matrix();
        return (sig.array() * (1.0 - sig.array()) *
                ((z.array() >= -50.0) && (z.array() <= 50.0)).cast<double>()).matrix();
    } else if (activation_ == "tanh") {
        Eigen::MatrixXd tanh_z = z_clipped.array().tanh().matrix();
        return ((1.0 - tanh_z.array().square()) *
                ((z.array() >= -50.0) && (z.array() <= 50.0)).cast<double>()).matrix();
    } else if (activation_ == "linear") {
        return Eigen::MatrixXd::Ones(z.rows(), z.cols());
    }
    return (z.array() > 0.0).cast<double>().matrix();
}

void DenseLayer::serialize(std::ostream& out) const {
    // 1. Scrivi dimensioni (int32_t)
    int32_t input_size = input_size_;
    int32_t units = units_;
    out.write(reinterpret_cast<const char*>(&input_size), sizeof(int32_t));
    out.write(reinterpret_cast<const char*>(&units), sizeof(int32_t));
    
    // 2. Scrivi activation (int32_t per lunghezza)
    int32_t act_len = static_cast<int32_t>(activation_.size());
    out.write(reinterpret_cast<const char*>(&act_len), sizeof(int32_t));
    out.write(activation_.c_str(), act_len);
    
    // 3. Scrivi use_bias (int8_t)
    int8_t use_bias_flag = use_bias_ ? 1 : 0;
    out.write(reinterpret_cast<const char*>(&use_bias_flag), sizeof(int8_t));
    
    // 4. Scrivi weights
    int32_t rows = weights_.rows();
    int32_t cols = weights_.cols();
    out.write(reinterpret_cast<const char*>(&rows), sizeof(int32_t));
    out.write(reinterpret_cast<const char*>(&cols), sizeof(int32_t));
    out.write(reinterpret_cast<const char*>(weights_.data()), 
             rows * cols * sizeof(double));
    
    // 5. Scrivi bias (se presente)
    if (use_bias_) {
        int32_t bias_rows = bias_.rows();
        int32_t bias_cols = bias_.cols();
        out.write(reinterpret_cast<const char*>(&bias_rows), sizeof(int32_t));
        out.write(reinterpret_cast<const char*>(&bias_cols), sizeof(int32_t));
        out.write(reinterpret_cast<const char*>(bias_.data()), 
                 bias_rows * bias_cols * sizeof(double));
    }
    
    if (!out.good()) {
        ML_THROW_SERIALIZATION_ERROR("Failed to write DenseLayer", "DenseLayer");
    }
}


void DenseLayer::deserialize(std::istream& in) {
    // 1. Leggi dimensioni (usa int32_t)
    int32_t input_size, units;
    in.read(reinterpret_cast<char*>(&input_size), sizeof(int32_t));
    in.read(reinterpret_cast<char*>(&units), sizeof(int32_t));
    
    if (input_size <= 0 || units <= 0) {
        ML_THROW_DESERIALIZATION_ERROR(
            "Invalid dimensions: input_size=" + std::to_string(input_size) +
            ", units=" + std::to_string(units), "DenseLayer");
    }
    
    input_size_ = input_size;
    units_ = units;
    output_size_ = units;  // Importante!
    
    // 2. Leggi activation (usa int32_t per lunghezza)
    int32_t act_len;
    in.read(reinterpret_cast<char*>(&act_len), sizeof(int32_t));
    
    if (act_len < 0 || act_len > 1024) {
        ML_THROW_DESERIALIZATION_ERROR(
            "Invalid activation length: " + std::to_string(act_len), "DenseLayer");
    }
    
    std::vector<char> buffer(act_len + 1, '\0');
    in.read(buffer.data(), act_len);
    activation_ = std::string(buffer.data());
    
    // 3. Leggi use_bias (usa int8_t invece di bool per dimensione fissa)
    int8_t use_bias_flag;
    in.read(reinterpret_cast<char*>(&use_bias_flag), sizeof(int8_t));
    use_bias_ = (use_bias_flag != 0);
    
    // 4. Alloca le matrici con le dimensioni corrette PRIMA di leggere i pesi
    // Alloca strutture
    weights_.resize(input_size_, units_);
    weights_gradient_.resize(input_size_, units_);
    weights_gradient_.setZero();
    
    if (use_bias_) {
        bias_.resize(units_);
        bias_gradient_.resize(units_);
        bias_gradient_.setZero();
    }
    
    // ==========================================
    // 5. Leggi la matrice dei pesi (Corretto)
    // ==========================================
    int32_t rows, cols;
    in.read(reinterpret_cast<char*>(&rows), sizeof(int32_t));
    in.read(reinterpret_cast<char*>(&cols), sizeof(int32_t));
    
    if (rows != input_size_ || cols != units_) {
        ML_THROW_DESERIALIZATION_ERROR(
            "Weight dimensions mismatch: expected " + 
            std::to_string(input_size_) + "x" + std::to_string(units_) +
            ", got " + std::to_string(rows) + "x" + std::to_string(cols), "DenseLayer");
    }
    
    in.read(reinterpret_cast<char*>(weights_.data()), rows * cols * sizeof(double));
    
    // ==========================================
    // 6. Leggi bias (se presente) - GARANTISCE L'ALLINEAMENTO
    // ==========================================
    // ==========================================
    // 6. Leggi bias (se presente) - GARANTISCE L'ALLINEAMENTO LINEARE
    // ==========================================
    if (use_bias_) {
        int32_t bias_rows, bias_cols;
        in.read(reinterpret_cast<char*>(&bias_rows), sizeof(int32_t));
        in.read(reinterpret_cast<char*>(&bias_cols), sizeof(int32_t));
        
        size_t total_bias_elements = static_cast<size_t>(bias_rows) * static_cast<size_t>(bias_cols);
        
        if (total_bias_elements != static_cast<size_t>(units_)) {
            ML_THROW_DESERIALIZATION_ERROR(
                "Bias dimensions mismatch: expected total elements " + std::to_string(units_) +
                ", got " + std::to_string(bias_rows) + "x" + std::to_string(bias_cols), "DenseLayer");
        }
        
        // Forziamo il ripristino come VectorXd pulito (monodimensionale)
        bias_.resize(units_);
        in.read(reinterpret_cast<char*>(bias_.data()), units_ * sizeof(double));
    }
    
    // 7. Ricrea cache
    cache_ = std::make_shared<DenseCache>();
    
    // 8. Verifica finale
    if (!in.good() && !in.eof()) {
        ML_THROW_SERIALIZATION_ERROR("Stream error while reading DenseLayer", "DenseLayer");
    }
}

std::string DenseLayer::get_config() const {
    std::ostringstream oss;
    oss << "DenseLayer(units=" << units_ 
        << ", activation=" << activation_
        << ", use_bias=" << (use_bias_ ? "true" : "false")
        << ", input_size=" << input_size_ << ")";
    return oss.str();
}

} // namespace layers