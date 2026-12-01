#include <random>
#include <memory>
#include <Eigen/Dense>
#include "components/layers/gru_layer.h"
#include "exceptions/exception_macros.h"
#include <sstream>
#include <cmath>

namespace layers {

namespace {
bool supported_activation(const std::string& activation) {
    return activation == "tanh" || activation == "sigmoid" ||
           activation == "relu" || activation == "linear";
}
}

// ============================================================================
// COSTRUTTORI
// ============================================================================

GRULayer::GRULayer(int units, int input_size, 
                   const std::string& activation,
                   const std::string& recurrent_activation,
                   bool use_bias)
    : units_(units), input_size_(input_size), activation_(activation),
      recurrent_activation_(recurrent_activation), use_bias_(use_bias) {
    
    ML_CHECK_PARAM(units > 0, "units", "must be > 0", "GRULayer");
    ML_CHECK_PARAM(input_size > 0, "input_size", "must be > 0", "GRULayer");
    ML_CHECK_PARAM(supported_activation(activation), "activation",
                   "must be tanh, sigmoid, relu or linear", "GRULayer");
    ML_CHECK_PARAM(supported_activation(recurrent_activation), "recurrent_activation",
                   "must be tanh, sigmoid, relu or linear", "GRULayer");
    
    double scale = std::sqrt(2.0 / (input_size + units));
    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<double> dist(0.0, scale);
    
    auto init = [&](Eigen::MatrixXd& mat, int rows, int cols) {
        mat.resize(rows, cols);
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j)
                mat(i, j) = dist(gen);
    };
    
    // Kernel weights (input to hidden) per i 3 gate
    init(kernel_r, input_size, units);
    init(kernel_z, input_size, units);
    init(kernel_h, input_size, units);
    
    // Recurrent weights (hidden to hidden) per i 3 gate
    init(recurrent_r, units, units);
    init(recurrent_z, units, units);
    init(recurrent_h, units, units);
    
    if (use_bias_) {
        bias_r.setZero(units);
        bias_z.setZero(units);
        bias_h.setZero(units);
    }
    
    hidden_state_.resize(0, 0);
    cache_ = nullptr;
    weights_gradient_ = Eigen::MatrixXd::Zero((input_size_ + units_) * 3, units_);
    bias_gradient_ = Eigen::VectorXd::Zero(use_bias_ ? units_ * 3 : 0);
}

// ============================================================================
// DIMENSIONI
// ============================================================================

void GRULayer::set_input_shape(int input_size) {
    clear_cache();
    ML_CHECK_PARAM(input_size > 0, "input_size", "must be > 0", "GRULayer");
    
    const bool input_size_changed = input_size_ != input_size;
    input_size_ = input_size;
    output_size_ = units_;
    
    // Ridimensiona kernel weights
    kernel_r.resize(input_size_, units_);
    kernel_z.resize(input_size_, units_);
    kernel_h.resize(input_size_, units_);
    if (input_size_changed) {
        std::random_device rd;
        std::mt19937 gen(rd());
        initialize_input_kernels({&kernel_r, &kernel_z, &kernel_h}, input_size_, gen);
    }
    
    // Ridimensiona recurrent weights
    recurrent_r.resize(units_, units_);
    recurrent_z.resize(units_, units_);
    recurrent_h.resize(units_, units_);
    
    // Ridimensiona bias
    if (use_bias_) {
        bias_r.resize(units_);
        bias_z.resize(units_);
        bias_h.resize(units_);
        if (!input_size_changed) {
            bias_r.setZero();
            bias_z.setZero();
            bias_h.setZero();
        }
    }
    
    // ALLOCAZIONE GRADIENTI ISOLATA (Pesi e Bias separati)
    int total_rows = (input_size_ + units_) * 3;
    weights_gradient_.resize(total_rows, units_); 
    weights_gradient_.setZero();
    
    if (use_bias_) {
        bias_gradient_.resize(units_ * 3);
        bias_gradient_.setZero();
    } else {
        bias_gradient_.resize(0);
    }
    
    // Ridimensiona stato nascosto
    hidden_state_.resize(1, units_);
    hidden_state_.setZero();
}

// ============================================================================
// INIZIALIZZAZIONE PESI
// ============================================================================

void GRULayer::initialize_weights() {
    std::random_device rd;
    std::mt19937 gen(rd());
    initialize_weights(gen);
}

void GRULayer::initialize_weights(std::mt19937& gen) {
    ML_CHECK_PARAM(input_size_ > 0, "input_size", "must be > 0", "GRULayer");
    ML_CHECK_PARAM(units_ > 0, "units", "must be > 0", "GRULayer");
    
    initialize_input_kernels({&kernel_r, &kernel_z, &kernel_h}, input_size_, gen);
    
    double rec_scale = std::sqrt(1.0 / units_);
    std::normal_distribution<double> rec_dist(0.0, rec_scale);
    
    auto init_rec = [&](Eigen::MatrixXd& mat) {
        for (int i = 0; i < mat.rows(); ++i)
            for (int j = 0; j < mat.cols(); ++j)
                mat(i, j) = rec_dist(gen);
    };
    
    init_rec(recurrent_r);
    init_rec(recurrent_z);
    init_rec(recurrent_h);
    
    if (use_bias_) {
        bias_r.setZero();
        bias_z.setZero();
        bias_h.setZero();
    }
}

// ============================================================================
// STATO
// ============================================================================

void GRULayer::reset_state() {
    hidden_state_.resize(0, 0);
    clear_cache();
}

Eigen::MatrixXd GRULayer::get_hidden_state() const {
    return hidden_state_;
}

// ============================================================================
// FORWARD PASS
// ============================================================================

Eigen::MatrixXd GRULayer::forward(const Eigen::MatrixXd& input) {
    return forward(input, false);
}

Eigen::MatrixXd GRULayer::forward(const Eigen::MatrixXd& input, bool training) {
    clear_sequence_cache();
    ML_CHECK_NOT_EMPTY(input, "input", "GRULayer");
    ML_CHECK_PARAM(input_size_ > 0, "input_size", "layer not initialized", "GRULayer");
    
    if (input.cols() != input_size_) {
        ML_THROW_DIMENSION_MISMATCH("forward input", input.rows(), input_size_,
                                    input.rows(), input.cols(), "GRULayer");
    }
    
    if (!cache_) {
        cache_ = std::make_shared<GRUCache>();
    }
    
    int batch_size = input.rows();
    
    cache_->input_cache = input;
    cache_->output_cache.resize(batch_size, units_);
    cache_->batch_size = batch_size;
    cache_->timesteps = 1;
    cache_->input_size = input_size_;
    cache_->hidden_size = units_;
    cache_->training = training;
    
    if (training) {
        cache_->hidden_states.clear();
        cache_->reset_gates.clear();
        cache_->update_gates.clear();
        cache_->candidate_hidden.clear();
        cache_->z_r.clear();
        cache_->z_z.clear();
        cache_->z_h.clear();
    }
    
    if (hidden_state_.rows() != batch_size || hidden_state_.cols() != units_) {
        hidden_state_ = Eigen::MatrixXd::Zero(batch_size, units_);
    }

    if (training) {
        cache_->previous_hidden_state = hidden_state_;
    }
    
    // Calcolo reset gate (r_t) e update gate (z_t)
    Eigen::MatrixXd z_r = input * kernel_r + hidden_state_ * recurrent_r;
    Eigen::MatrixXd z_z = input * kernel_z + hidden_state_ * recurrent_z;
    
    if (use_bias_) {
        z_r.rowwise() += bias_r.transpose();
        z_z.rowwise() += bias_z.transpose();
    }
    
    Eigen::MatrixXd r_t = apply_activation(z_r, recurrent_activation_);
    Eigen::MatrixXd z_t = apply_activation(z_z, recurrent_activation_);
    
    // Calcolo candidate hidden (h_tilde)
    Eigen::MatrixXd h_prev_weighted = r_t.array() * hidden_state_.array();
    Eigen::MatrixXd z_h = input * kernel_h + h_prev_weighted * recurrent_h;
    
    if (use_bias_) {
        z_h.rowwise() += bias_h.transpose();
    }
    
    Eigen::MatrixXd h_tilde = apply_activation(z_h, activation_);
    
    // Aggiornamento hidden state
    Eigen::MatrixXd h_t = (1.0 - z_t.array()) * hidden_state_.array() + z_t.array() * h_tilde.array();
    
    if (training) {
        cache_->hidden_states.push_back(h_t);
        cache_->reset_gates.push_back(r_t);
        cache_->update_gates.push_back(z_t);
        cache_->candidate_hidden.push_back(h_tilde);
        cache_->z_r.push_back(z_r);
        cache_->z_z.push_back(z_z);
        cache_->z_h.push_back(z_h);
    }
    
    hidden_state_ = h_t;
    cache_->output_cache = h_t;
    
    return h_t;
}

// ============================================================================
// BACKWARD PASS
// ============================================================================

Eigen::MatrixXd GRULayer::backward(const Eigen::MatrixXd& gradient) {
    Eigen::MatrixXd previous_hidden_gradient, previous_cell_gradient;
    return backward_step(gradient, Eigen::MatrixXd(), previous_hidden_gradient, previous_cell_gradient);
}

Eigen::MatrixXd GRULayer::backward_step(const Eigen::MatrixXd& gradient,
                                        const Eigen::MatrixXd&,
                                        Eigen::MatrixXd& previous_hidden_gradient,
                                        Eigen::MatrixXd& previous_cell_gradient) {
    if (!cache_ || !cache_->training) {
        ML_THROW_FITTING_ERROR("GRULayer", "backward requires a training forward pass.");
    }
    
    auto gru_cache = get_specific_cache();
    if (!gru_cache) {
        ML_THROW_FITTING_ERROR("GRULayer", "invalid training cache.");
    }
    
    int batch_size = gru_cache->batch_size;
    
    if (gradient.rows() != batch_size || gradient.cols() != units_) {
        ML_THROW_DIMENSION_MISMATCH("backward gradient", batch_size, units_,
                                    gradient.rows(), gradient.cols(), "GRULayer");
    }
    
    // 1. Recupera valori stabili dalla cache
    const Eigen::MatrixXd& r_t = gru_cache->reset_gates[0];
    const Eigen::MatrixXd& z_t = gru_cache->update_gates[0];
    const Eigen::MatrixXd& h_tilde = gru_cache->candidate_hidden[0];
    const Eigen::MatrixXd& z_r = gru_cache->z_r[0];
    const Eigen::MatrixXd& z_z = gru_cache->z_z[0];
    const Eigen::MatrixXd& z_h = gru_cache->z_h[0];
    const Eigen::MatrixXd& input = gru_cache->input_cache;
    
    const Eigen::MatrixXd& prev_h = gru_cache->previous_hidden_state;
    
    Eigen::MatrixXd dH = gradient;
    
    // 2. Calcolo dei gradienti intermedi dei Gate
    Eigen::MatrixXd dZ_t = dH.array() * (h_tilde - prev_h).array() * apply_activation_derivative(z_z, recurrent_activation_).array();
    Eigen::MatrixXd dH_tilde = dH.array() * z_t.array() * apply_activation_derivative(z_h, activation_).array();
    Eigen::MatrixXd dR_t = (dH_tilde * recurrent_h.transpose()).array() * prev_h.array() * apply_activation_derivative(z_r, recurrent_activation_).array();
    previous_hidden_gradient =
        (dH.array() * (1.0 - z_t.array())).matrix() +
        dZ_t * recurrent_z.transpose() + dR_t * recurrent_r.transpose() +
        ((dH_tilde * recurrent_h.transpose()).array() * r_t.array()).matrix();
    previous_cell_gradient.resize(0, 0);
    
    // 3. Gradienti dei Pesi dei Kernel (Input -> Hidden)
    Eigen::MatrixXd dKernel_r = input.transpose() * dR_t;
    Eigen::MatrixXd dKernel_z = input.transpose() * dZ_t;
    Eigen::MatrixXd dKernel_h = input.transpose() * dH_tilde;
    
    // 4. Gradienti dei Pesi Ricorrenti (Hidden -> Hidden)
    Eigen::MatrixXd h_weighted = r_t.array() * prev_h.array();
    Eigen::MatrixXd dRecurrent_r = prev_h.transpose() * dR_t;
    Eigen::MatrixXd dRecurrent_z = prev_h.transpose() * dZ_t;
    Eigen::MatrixXd dRecurrent_h = h_weighted.transpose() * dH_tilde;
    
    // 5. Assemblaggio esplicito dentro weights_gradient_
    int current_row = 0;
    weights_gradient_.block(current_row, 0, input_size_, units_) = dKernel_r; current_row += input_size_;
    weights_gradient_.block(current_row, 0, input_size_, units_) = dKernel_z; current_row += input_size_;
    weights_gradient_.block(current_row, 0, input_size_, units_) = dKernel_h; current_row += input_size_;
    
    weights_gradient_.block(current_row, 0, units_, units_) = dRecurrent_r; current_row += units_;
    weights_gradient_.block(current_row, 0, units_, units_) = dRecurrent_z; current_row += units_;
    weights_gradient_.block(current_row, 0, units_, units_) = dRecurrent_h; current_row += units_;
    
    // 6. Calcolo e assemblaggio del Bias Gradient (con trasposizione forzata)
    if (use_bias_) {
        if (bias_gradient_.size() != units_ * 3) {
            bias_gradient_.resize(units_ * 3);
        }
        bias_gradient_.head(units_) = dR_t.colwise().sum().transpose();
        bias_gradient_.segment(units_, units_) = dZ_t.colwise().sum().transpose();
        bias_gradient_.segment(units_ * 2, units_) = dH_tilde.colwise().sum().transpose();
    }
    
    // 7. Gradiente dell'Input da passare indietro (dX)
    Eigen::MatrixXd dX = dR_t * kernel_r.transpose() + 
                         dZ_t * kernel_z.transpose() + 
                         dH_tilde * kernel_h.transpose();
    
    return dX;
}

// ============================================================================
// GETTER/SETTER PESI
// ============================================================================

Eigen::MatrixXd GRULayer::get_weights() const {
    int total_rows = (input_size_ + units_) * 3;
    Eigen::MatrixXd weights(total_rows, units_);
    weights.setZero();
    
    int current_row = 0;
    
    // Kernel weights
    weights.block(current_row, 0, input_size_, units_) = kernel_r; current_row += input_size_;
    weights.block(current_row, 0, input_size_, units_) = kernel_z; current_row += input_size_;
    weights.block(current_row, 0, input_size_, units_) = kernel_h; current_row += input_size_;
    
    // Recurrent weights
    weights.block(current_row, 0, units_, units_) = recurrent_r; current_row += units_;
    weights.block(current_row, 0, units_, units_) = recurrent_z; current_row += units_;
    weights.block(current_row, 0, units_, units_) = recurrent_h; current_row += units_;
    
    return weights;
}

void GRULayer::set_weights(const Eigen::MatrixXd& weights) {
    if (weights.rows() != (input_size_ + units_) * 3 || weights.cols() != units_) {
        ML_THROW_PARAMETER_ERROR("weights", "invalid dimensions for GRU weights matrix", "GRULayer");
    }
    int current_row = 0;
    
    kernel_r = weights.block(current_row, 0, input_size_, units_); current_row += input_size_;
    kernel_z = weights.block(current_row, 0, input_size_, units_); current_row += input_size_;
    kernel_h = weights.block(current_row, 0, input_size_, units_); current_row += input_size_;
    
    recurrent_r = weights.block(current_row, 0, units_, units_); current_row += units_;
    recurrent_z = weights.block(current_row, 0, units_, units_); current_row += units_;
    recurrent_h = weights.block(current_row, 0, units_, units_); current_row += units_;
}

Eigen::VectorXd GRULayer::get_biases() const {
    if (!use_bias_) return Eigen::VectorXd();
    Eigen::VectorXd biases(3 * units_);
    biases.segment(0, units_) = bias_r;
    biases.segment(units_, units_) = bias_z;
    biases.segment(2 * units_, units_) = bias_h;
    return biases;
}

void GRULayer::set_biases(const Eigen::VectorXd& biases) {
    if (!use_bias_) return;
    if (biases.size() != 3 * units_) {
        ML_THROW_PARAMETER_ERROR("biases", "size must be 3*units", "GRULayer");
    }
    bias_r = biases.segment(0, units_);
    bias_z = biases.segment(units_, units_);
    bias_h = biases.segment(2 * units_, units_);
}

int GRULayer::get_parameter_count() const {
    return 3 * (input_size_ * units_ + units_ * units_) + (use_bias_ ? 3 * units_ : 0);
}

// ============================================================================
// SERIALIZZAZIONE
// ============================================================================

void GRULayer::serialize(std::ostream& out) const {
    int32_t in_size = input_size_, u = units_;
    out.write(reinterpret_cast<const char*>(&in_size), sizeof(int32_t));
    out.write(reinterpret_cast<const char*>(&u), sizeof(int32_t));
    
    auto write_str = [&](const std::string& s) {
        int32_t len = static_cast<int32_t>(s.size());
        out.write(reinterpret_cast<const char*>(&len), sizeof(int32_t));
        out.write(s.c_str(), len);
    };
    
    write_str(activation_);
    write_str(recurrent_activation_);
    
    int8_t use_bias_flag = use_bias_ ? 1 : 0;
    out.write(reinterpret_cast<const char*>(&use_bias_flag), sizeof(int8_t));
    
    auto write_mat = [&](const Eigen::MatrixXd& m) {
        int32_t rows = static_cast<int32_t>(m.rows());
        int32_t cols = static_cast<int32_t>(m.cols());
        out.write(reinterpret_cast<const char*>(&rows), sizeof(int32_t));
        out.write(reinterpret_cast<const char*>(&cols), sizeof(int32_t));
        out.write(reinterpret_cast<const char*>(m.data()), rows * cols * sizeof(double));
    };
    
    // Scrivi kernel weights
    write_mat(kernel_r);
    write_mat(kernel_z);
    write_mat(kernel_h);
    
    // Scrivi recurrent weights
    write_mat(recurrent_r);
    write_mat(recurrent_z);
    write_mat(recurrent_h);
    
    // Scrivi bias
    if (use_bias_) {
        write_mat(bias_r);
        write_mat(bias_z);
        write_mat(bias_h);
    }

    const int8_t return_sequences_flag = return_sequences_ ? 1 : 0;
    out.write(reinterpret_cast<const char*>(&return_sequences_flag), sizeof(return_sequences_flag));

    const int32_t state_rows = static_cast<int32_t>(hidden_state_.rows());
    const int32_t state_cols = static_cast<int32_t>(hidden_state_.cols());
    out.write(reinterpret_cast<const char*>(&state_rows), sizeof(state_rows));
    out.write(reinterpret_cast<const char*>(&state_cols), sizeof(state_cols));
    if (state_rows > 0 && state_cols > 0) {
        out.write(reinterpret_cast<const char*>(hidden_state_.data()),
                  state_rows * state_cols * sizeof(double));
    }
    
    if (!out.good()) {
        throw ml_exception::SerializationException("Failed to write GRULayer", "GRULayer");
    }
}

void GRULayer::deserialize(std::istream& in) {
    deserialize_versioned(in, 0);
}

void GRULayer::deserialize_versioned(std::istream& in, uint32_t version) {
    clear_cache();
    if (version > get_version()) {
        throw ml_exception::DeserializationException("Unsupported GRULayer version", "GRULayer");
    }
    int32_t in_size, u;
    in.read(reinterpret_cast<char*>(&in_size), sizeof(int32_t));
    in.read(reinterpret_cast<char*>(&u), sizeof(int32_t));
    
    if (in_size <= 0 || u <= 0) {
        throw ml_exception::DeserializationException(
            "Invalid dimensions: input_size=" + std::to_string(in_size) +
            ", units=" + std::to_string(u), "GRULayer");
    }
    
    input_size_ = in_size;
    units_ = u;
    output_size_ = u;
    
    auto read_str = [&]() {
        int32_t len;
        in.read(reinterpret_cast<char*>(&len), sizeof(int32_t));
        std::vector<char> buf(len + 1, '\0');
        in.read(buf.data(), len);
        return std::string(buf.data());
    };
    
    activation_ = read_str();
    recurrent_activation_ = read_str();
    if (!supported_activation(activation_) || !supported_activation(recurrent_activation_)) {
        throw ml_exception::DeserializationException("Unsupported GRU activation", "GRULayer");
    }
    
    int8_t use_bias_flag;
    in.read(reinterpret_cast<char*>(&use_bias_flag), sizeof(int8_t));
    use_bias_ = (use_bias_flag != 0);
    
    auto read_mat = [&]() {
        int32_t rows, cols;
        in.read(reinterpret_cast<char*>(&rows), sizeof(int32_t));
        in.read(reinterpret_cast<char*>(&cols), sizeof(int32_t));
        Eigen::MatrixXd m(rows, cols);
        in.read(reinterpret_cast<char*>(m.data()), rows * cols * sizeof(double));
        return m;
    };
    
    // Leggi kernel weights
    kernel_r = read_mat();
    kernel_z = read_mat();
    kernel_h = read_mat();
    
    // Leggi recurrent weights
    recurrent_r = read_mat();
    recurrent_z = read_mat();
    recurrent_h = read_mat();
    
    // Leggi bias
    if (use_bias_) {
        bias_r = read_mat();
        bias_z = read_mat();
        bias_h = read_mat();
    }

    return_sequences_ = false;
    if (version >= 2 || (version == 0 && in.peek() != std::char_traits<char>::eof())) {
        int8_t return_sequences_flag = 0;
        if (!in.read(reinterpret_cast<char*>(&return_sequences_flag), sizeof(return_sequences_flag)) ||
            (return_sequences_flag != 0 && return_sequences_flag != 1)) {
            throw ml_exception::DeserializationException("Invalid return_sequences flag", "GRULayer");
        }
        return_sequences_ = return_sequences_flag != 0;
    }
    
    // Alloca gradienti
    int total_rows = (input_size_ + units_) * 3;
    weights_gradient_.resize(total_rows, units_);
    weights_gradient_.setZero();
    
    if (use_bias_) {
        bias_gradient_.resize(3 * units_);
        bias_gradient_.setZero();
    } else {
        bias_r.resize(0);
        bias_z.resize(0);
        bias_h.resize(0);
        bias_gradient_.resize(0);
    }
    
    // Inizializza stato
    hidden_state_.resize(1, units_);
    hidden_state_.setZero();
    if (version >= 3 || (version == 0 && in.peek() != std::char_traits<char>::eof())) {
        int32_t rows = 0;
        int32_t cols = 0;
        in.read(reinterpret_cast<char*>(&rows), sizeof(rows));
        in.read(reinterpret_cast<char*>(&cols), sizeof(cols));
        if (rows < 0 || cols < 0 || (rows == 0 ? cols != 0 : cols != units_)) {
            throw ml_exception::DeserializationException("Invalid hidden state dimensions", "GRULayer");
        }
        hidden_state_.resize(rows, cols);
        if (rows > 0 &&
            !in.read(reinterpret_cast<char*>(hidden_state_.data()),
                     static_cast<std::streamsize>(rows) * cols * sizeof(double))) {
            throw ml_exception::DeserializationException("Truncated hidden state", "GRULayer");
        }
    }
    
    // Ricrea cache
    cache_ = std::make_shared<GRUCache>();
    
    if (!in.good() && !in.eof()) {
        throw ml_exception::DeserializationException("Stream error", "GRULayer");
    }
}

// ============================================================================
// CONFIG
// ============================================================================

std::string GRULayer::get_config() const {
    std::ostringstream oss;
    oss << "GRULayer(units=" << units_
        << ", input_size=" << input_size_
        << ", activation=" << activation_
        << ", recurrent_activation=" << recurrent_activation_
        << ", use_bias=" << (use_bias_ ? "true" : "false")
        << ", return_sequences=" << (return_sequences_ ? "true" : "false") << ")";
    return oss.str();
}

} // namespace layers