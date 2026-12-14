#include "gradient_boosting_regressor.h"

#include "gradient_boosting_bindings.h"
#include "models/gradient_boosting_regressor.h"

void bind_gradient_boosting_regressor(pybind11::module_& m) {
    bind_gradient_boosting_common<models::GradientBoostingRegressor>(
        m, "GradientBoostingRegressor");
}
