#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>

#include <optional>

#include "exceptions/exception_macros.h"
#include "models/decision_tree_regressor.h"
#include "utils/binding_utils.h"

namespace py = pybind11;

void bind_decision_tree_regressor(py::module_& m) {
    py::class_<models::DecisionTreeRegressor, models::Estimator,
               std::shared_ptr<models::DecisionTreeRegressor>>(m, "DecisionTreeRegressor")
        .def(py::init([](int max_depth, int min_samples_split, int min_samples_leaf,
                         std::vector<Eigen::Index> categorical_features,
                         const std::string& criterion, double ccp_alpha,
                         double min_impurity_decrease, std::optional<int> max_features,
                         std::uint64_t random_state, std::optional<int> max_leaf_nodes,
                         bool group_categories) {
                 ML_CHECK_PARAM(criterion == "squared_error", "criterion",
                                "must be 'squared_error'", "DecisionTreeRegressor");
                 ML_CHECK_PARAM(!max_features || *max_features >= 1, "max_features",
                                "must be >= 1 or None", "DecisionTreeRegressor");
                 ML_CHECK_PARAM(!max_leaf_nodes || *max_leaf_nodes >= 2, "max_leaf_nodes",
                                "must be >= 2 or None", "DecisionTreeRegressor");
                 return std::make_shared<models::DecisionTreeRegressor>(
                     max_depth, min_samples_split, min_samples_leaf,
                     std::move(categorical_features), ccp_alpha, min_impurity_decrease,
                     max_features ? static_cast<std::size_t>(*max_features) : 0,
                     random_state,
                     max_leaf_nodes ? static_cast<std::size_t>(*max_leaf_nodes) : 0,
                     group_categories);
             }),
             py::arg("max_depth") = -1, py::arg("min_samples_split") = 2,
             py::arg("min_samples_leaf") = 1,
             py::arg("categorical_features") = std::vector<Eigen::Index>{},
             py::arg("criterion") = "squared_error", py::arg("ccp_alpha") = 0.0,
             py::arg("min_impurity_decrease") = 0.0, py::arg("max_features") = py::none(),
             py::arg("random_state") = 0, py::arg("max_leaf_nodes") = py::none(),
             py::arg("group_categories") = false)
        .def("fit", [](models::DecisionTreeRegressor& self, PyArrayDouble X, PyArrayDouble y,
                       std::optional<PyArrayDouble> sample_weight) {
            const auto X_map = array_to_matrix(X, "X");
            const auto y_map = array_to_vector(y, "y");
            if (sample_weight) self.fit(X_map, y_map, array_to_vector(*sample_weight, "sample_weight"));
            else self.fit(X_map, y_map);
        }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none())
        .def("predict", [](const models::DecisionTreeRegressor& self, PyArrayDouble X) {
            return self.predict(array_to_matrix(X, "X"));
        }, py::arg("X"))
        .def("score", [](const models::DecisionTreeRegressor& self, PyArrayDouble X,
                         PyArrayDouble y) {
            return self.score(array_to_matrix(X, "X"), array_to_vector(y, "y"));
        }, py::arg("X"), py::arg("y"))
        .def("decision_path", [](const models::DecisionTreeRegressor& self, PyArrayDouble X) {
            return self.decision_path(array_to_matrix(X, "X"));
        }, py::arg("X"))
        .def("export_text", &models::DecisionTreeRegressor::export_text)
        .def("cost_complexity_pruning_path",
             [](const models::DecisionTreeRegressor& self, PyArrayDouble X, PyArrayDouble y,
                std::optional<PyArrayDouble> sample_weight) {
                 const auto X_map = array_to_matrix(X, "X");
                 const auto y_map = array_to_vector(y, "y");
                 const auto path = sample_weight
                     ? self.cost_complexity_pruning_path(
                           X_map, y_map, array_to_vector(*sample_weight, "sample_weight"))
                     : self.cost_complexity_pruning_path(X_map, y_map);
                 py::dict result;
                 result["ccp_alphas"] = py::cast(path.ccp_alphas);
                 result["impurities"] = py::cast(path.impurities);
                 return result;
             }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none())
        .def_property_readonly("criterion", [](const models::DecisionTreeRegressor&) {
            return "squared_error";
        })
        .def_property_readonly("feature_importances_",
                               &models::DecisionTreeRegressor::feature_importances)
        .def_property_readonly("is_fitted", &models::DecisionTreeRegressor::is_fitted)
        .def_property_readonly("max_depth", &models::DecisionTreeRegressor::max_depth)
        .def_property_readonly("min_samples_split", &models::DecisionTreeRegressor::min_samples_split)
        .def_property_readonly("min_samples_leaf", &models::DecisionTreeRegressor::min_samples_leaf)
        .def_property_readonly("categorical_features", &models::DecisionTreeRegressor::categorical_features)
        .def_property_readonly("ccp_alpha", &models::DecisionTreeRegressor::ccp_alpha)
        .def_property_readonly("min_impurity_decrease", &models::DecisionTreeRegressor::min_impurity_decrease)
        .def_property_readonly("random_state", &models::DecisionTreeRegressor::random_state)
        .def_property_readonly("group_categories", &models::DecisionTreeRegressor::group_categories)
        .def_property_readonly("node_count", &models::DecisionTreeRegressor::node_count)
        .def_property_readonly("max_features", [](const models::DecisionTreeRegressor& self)
            -> std::optional<std::size_t> {
            return self.max_features() ? std::optional<std::size_t>(self.max_features()) : std::nullopt;
        })
        .def_property_readonly("max_leaf_nodes", [](const models::DecisionTreeRegressor& self)
            -> std::optional<std::size_t> {
            return self.max_leaf_nodes() ? std::optional<std::size_t>(self.max_leaf_nodes()) : std::nullopt;
        })
        .def("to_string", &models::DecisionTreeRegressor::to_string)
        .def("get_model_type", &models::DecisionTreeRegressor::get_model_type)
        .def("__repr__", &models::DecisionTreeRegressor::to_string);
}
