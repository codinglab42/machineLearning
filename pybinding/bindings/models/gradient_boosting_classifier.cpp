#include "gradient_boosting_classifier.h"

#include "gradient_boosting_bindings.h"
#include "models/gradient_boosting_classifier.h"

void bind_gradient_boosting_classifier(pybind11::module_& m) {
    namespace py = pybind11;
    using models::GradientBoostingClassifier;
    auto cls = bind_gradient_boosting_common<GradientBoostingClassifier>(
        m, "GradientBoostingClassifier");
    cls.def("predict_proba",
            [](const GradientBoostingClassifier& self, PyArrayDouble X) {
                return self.predict_proba(array_to_matrix(X, "X"));
            }, py::arg("X"))
        .def_property_readonly("classes_", &GradientBoostingClassifier::classes);
}
