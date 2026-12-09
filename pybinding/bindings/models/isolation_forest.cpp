#include "models/isolation_forest.h"

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>

#include <optional>

#include "exceptions/exception_macros.h"
#include "utils/binding_utils.h"

namespace py = pybind11;

void bind_isolation_forest(py::module_& m) {
    py::class_<models::IsolationForest>(m, "IsolationForest")
        .def(py::init([](int n_estimators, std::optional<int> max_samples,
                         std::uint64_t random_state, int n_jobs) {
                 ML_CHECK_PARAM(n_estimators >= 1, "n_estimators", "must be >= 1",
                                "IsolationForest");
                 ML_CHECK_PARAM(!max_samples || *max_samples >= 2, "max_samples",
                                "must be >= 2 or None", "IsolationForest");
                 return models::IsolationForest(
                     static_cast<std::size_t>(n_estimators),
                     max_samples ? static_cast<std::size_t>(*max_samples) : 0,
                     random_state, n_jobs);
             }),
             py::arg("n_estimators") = 100, py::arg("max_samples") = py::none(),
             py::arg("random_state") = 0, py::arg("n_jobs") = 1)
        .def("fit", [](models::IsolationForest& self, PyArrayDouble X) {
                 self.fit(array_to_matrix(X, "X"));
             }, py::arg("X"))
        .def("anomaly_score", [](const models::IsolationForest& self, PyArrayDouble X) {
                 return self.anomaly_score(array_to_matrix(X, "X"));
             }, py::arg("X"))
        .def("save", &models::IsolationForest::save, py::arg("filename"))
        .def("load", &models::IsolationForest::load, py::arg("filename"))
        .def("to_string", &models::IsolationForest::to_string)
        .def("get_model_type", &models::IsolationForest::get_model_type)
        .def_property_readonly("is_fitted", &models::IsolationForest::is_fitted)
        .def_property_readonly("n_estimators", &models::IsolationForest::n_estimators)
        .def_property_readonly("max_samples", [](const models::IsolationForest& self)
                 -> std::optional<std::size_t> {
                 return self.max_samples() ? std::optional<std::size_t>(self.max_samples())
                                           : std::nullopt;
             })
        .def_property_readonly("random_state", &models::IsolationForest::random_state)
        .def_property_readonly("n_jobs", &models::IsolationForest::n_jobs)
        .def("__repr__", &models::IsolationForest::to_string);
}
