#include "components/regularizers/regularizer.h"
#include "exceptions/exception_macros.h"
#include "utils/serializable.h"
#include <cmath>

namespace models {

    Regularizer::Regularizer(double strength)
        : strength_(strength) {
        if (!std::isfinite(strength_) || strength_ < 0.0) {
            ML_THROW_PARAMETER_ERROR("strength", "must be finite and >= 0", "Regularizer");
        }
    }

    void Regularizer::set_strength(double strength) {
        if (!std::isfinite(strength) || strength < 0.0) {
            ML_THROW_PARAMETER_ERROR("strength", "must be finite and >= 0", "Regularizer");
        }
        strength_ = strength;
    }

    void Regularizer::serialize(std::ostream& out) const {
        using namespace utils;
        out.write(reinterpret_cast<const char*>(&strength_), sizeof(double));
    }

    void Regularizer::deserialize(std::istream& in) {
        using namespace utils;
        double strength = 0.0;
        if (!in.read(reinterpret_cast<char*>(&strength), sizeof(strength))) {
            ML_THROW_DESERIALIZATION_ERROR("Truncated regularizer settings", "Regularizer");
        }
        if (!std::isfinite(strength) || strength < 0.0) {
            ML_THROW_DESERIALIZATION_ERROR("Invalid regularizer strength", "Regularizer");
        }
        strength_ = strength;
    }

} // namespace models
