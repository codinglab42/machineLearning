#ifndef GRADIENT_BOOSTING_BINDINGS_H
#define GRADIENT_BOOSTING_BINDINGS_H

#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <limits>
#include <optional>

#include "exceptions/exception_macros.h"
#include "models/estimator.h"
#include "utils/binding_utils.h"

template <typename Model>
pybind11::class_<Model, models::Estimator, std::shared_ptr<Model>>
bind_gradient_boosting_common(pybind11::module_& m, const char* name) {
    namespace py = pybind11;
    py::class_<Model, models::Estimator, std::shared_ptr<Model>> cls(m, name);
    cls.def(py::init([name](py::int_ n_estimators, double learning_rate, int max_depth,
                            int min_samples_split, int min_samples_leaf) {
           const auto count = PyLong_AsUnsignedLongLong(n_estimators.ptr());
           if (PyErr_Occurred()) throw py::error_already_set();
           ML_CHECK_PARAM(count >= 1 && count <= std::numeric_limits<std::size_t>::max(),
                          "n_estimators", "must be >= 1 and representable", name);
           return std::make_shared<Model>(static_cast<std::size_t>(count), learning_rate,
                                          max_depth, min_samples_split, min_samples_leaf);
       }),
       py::arg("n_estimators") = 100, py::arg("learning_rate") = 0.1,
       py::arg("max_depth") = 3, py::arg("min_samples_split") = 2,
       py::arg("min_samples_leaf") = 1)
        .def("fit",
             [](Model& self, PyArrayDouble X, PyArrayDouble y,
                std::optional<PyArrayDouble> sample_weight) {
                 const auto x_map = array_to_matrix(X, "X");
                 const auto y_map = array_to_vector(y, "y");
                 if (sample_weight) {
                     self.fit(x_map, y_map, array_to_vector(*sample_weight, "sample_weight"));
                 } else {
                     self.fit(x_map, y_map);
                 }
             },
             py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none())
        .def("predict",
             [](const Model& self, PyArrayDouble X) {
                 return self.predict(array_to_matrix(X, "X"));
             }, py::arg("X"))
        .def("score",
             [](const Model& self, PyArrayDouble X, PyArrayDouble y) {
                 return self.score(array_to_matrix(X, "X"), array_to_vector(y, "y"));
             }, py::arg("X"), py::arg("y"))
        .def_property_readonly("is_fitted", &Model::is_fitted)
        .def_property_readonly("n_estimators", &Model::n_estimators)
        .def_property_readonly("max_depth", &Model::max_depth)
        .def_property_readonly("min_samples_split", &Model::min_samples_split)
        .def_property_readonly("min_samples_leaf", &Model::min_samples_leaf)
        .def("__repr__", &Model::to_string);
    return cls;
}

#endif
