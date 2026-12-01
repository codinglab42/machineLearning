#include "components/optimizers/optimizer.h"
#include "exceptions/exception_macros.h"
#include "utils/serializable.h"
#include <cmath>

namespace models {

    Optimizer::Optimizer(double learning_rate, double decay)
        : learning_rate_(learning_rate), decay_(decay), iterations_(0) {
        if (!std::isfinite(learning_rate_) || learning_rate_ <= 0.0) {
            ML_THROW_PARAMETER_ERROR("learning_rate", "must be finite and > 0", "Optimizer");
        }
        if (!std::isfinite(decay_) || decay_ < 0.0) {
            ML_THROW_PARAMETER_ERROR("decay", "must be finite and >= 0", "Optimizer");
        }
    }

    double Optimizer::get_current_learning_rate() const {
        if (decay_ == 0.0) {
            return learning_rate_;
        }
        return learning_rate_ / (1.0 + decay_ * iterations_);
    }

    double Optimizer::get_bias_learning_rate() const {
        const int step = iterations_ > 0 ? iterations_ - 1 : 0;
        return learning_rate_ / (1.0 + decay_ * step);
    }

    void Optimizer::set_learning_rate(double learning_rate) {
        if (!std::isfinite(learning_rate) || learning_rate <= 0.0) {
            ML_THROW_PARAMETER_ERROR("learning_rate", "must be finite and > 0", "Optimizer");
        }
        learning_rate_ = learning_rate;
    }

    void Optimizer::set_decay(double decay) {
        if (!std::isfinite(decay) || decay < 0.0) {
            ML_THROW_PARAMETER_ERROR("decay", "must be finite and >= 0", "Optimizer");
        }
        decay_ = decay;
    }

    void Optimizer::serialize(std::ostream& out) const {
        using namespace utils;
        
        out.write(reinterpret_cast<const char*>(&learning_rate_), sizeof(double));
        out.write(reinterpret_cast<const char*>(&decay_), sizeof(double));
        out.write(reinterpret_cast<const char*>(&iterations_), sizeof(int));
    }

    void Optimizer::deserialize(std::istream& in) {
        using namespace utils;

        double learning_rate = 0.0;
        double decay = 0.0;
        int iterations = 0;
        if (!in.read(reinterpret_cast<char*>(&learning_rate), sizeof(learning_rate)) ||
            !in.read(reinterpret_cast<char*>(&decay), sizeof(decay)) ||
            !in.read(reinterpret_cast<char*>(&iterations), sizeof(iterations))) {
            ML_THROW_DESERIALIZATION_ERROR("Truncated optimizer settings", "Optimizer");
        }
        if (!std::isfinite(learning_rate) || learning_rate <= 0.0 ||
            !std::isfinite(decay) || decay < 0.0 || iterations < 0) {
            ML_THROW_DESERIALIZATION_ERROR("Invalid optimizer settings", "Optimizer");
        }
        learning_rate_ = learning_rate;
        decay_ = decay;
        iterations_ = iterations;
    }

} // namespace models
