#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>

#include "models/decision_tree_classifier.h"
#include "utils/binding_utils.h"

namespace py = pybind11;

void bind_decision_tree_classifier(py::module_& m) {
    py::class_<models::DecisionTreeClassifier, models::Estimator,
               std::shared_ptr<models::DecisionTreeClassifier>> cls(
        m, "DecisionTreeClassifier");

    cls.def(py::init<>())
        .def(py::init<int, int, int>(),
             py::arg("max_depth") = -1,
             py::arg("min_samples_split") = 2,
             py::arg("min_samples_leaf") = 1)
        .def("fit",
             [](models::DecisionTreeClassifier& self, PyArrayDouble X,
                PyArrayDouble y) {
                 const auto X_map = array_to_matrix(X, "X");
                 const auto y_map = array_to_vector(y, "y");
                 self.fit(X_map, y_map);
             },
             py::arg("X"), py::arg("y"))
        .def("predict",
             [](const models::DecisionTreeClassifier& self, PyArrayDouble X) {
                 return self.predict(array_to_matrix(X, "X"));
             },
             py::arg("X"))
        .def("predict_proba",
             [](const models::DecisionTreeClassifier& self, PyArrayDouble X) {
                 return self.predict_proba(array_to_matrix(X, "X"));
             },
             py::arg("X"))
        .def("score",
             [](const models::DecisionTreeClassifier& self, PyArrayDouble X,
                PyArrayDouble y) {
                 const auto X_map = array_to_matrix(X, "X");
                 const auto y_map = array_to_vector(y, "y");
                 return self.score(X_map, y_map);
             },
             py::arg("X"), py::arg("y"))
        .def("to_string", &models::DecisionTreeClassifier::to_string)
        .def("get_model_type", &models::DecisionTreeClassifier::get_model_type)
        .def_property_readonly("classes_",
                               &models::DecisionTreeClassifier::classes)
        .def_property_readonly("is_fitted",
                               &models::DecisionTreeClassifier::is_fitted)
        .def_property_readonly("max_depth",
                               &models::DecisionTreeClassifier::max_depth)
        .def_property_readonly("min_samples_split",
                               &models::DecisionTreeClassifier::min_samples_split)
        .def_property_readonly("min_samples_leaf",
                               &models::DecisionTreeClassifier::min_samples_leaf)
        .def("__repr__", &models::DecisionTreeClassifier::to_string);
}
