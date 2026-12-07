#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <optional>

#include "exceptions/exception_macros.h"
#include "models/random_forest_regressor.h"
#include "utils/binding_utils.h"

namespace py = pybind11;

void bind_random_forest_regressor(py::module_& m) {
    py::class_<models::RandomForestRegressor, models::Estimator,
               std::shared_ptr<models::RandomForestRegressor>>(
        m, "RandomForestRegressor")
        .def(py::init([](int n_estimators, int max_depth, int min_samples_split,
                         int min_samples_leaf,
                         std::vector<Eigen::Index> categorical_features,
                         double ccp_alpha, double min_impurity_decrease,
                         std::optional<int> max_features,
                         std::uint64_t random_state,
                         std::optional<int> max_leaf_nodes,
                         bool group_categories, bool bootstrap,
                         double sample_ratio, int n_jobs, bool oob_score) {
                 ML_CHECK_PARAM(n_estimators >= 1, "n_estimators", "must be >= 1",
                                "RandomForestRegressor");
                 ML_CHECK_PARAM(!max_features || *max_features >= 1, "max_features",
                                "must be >= 1 or None", "RandomForestRegressor");
                 ML_CHECK_PARAM(!max_leaf_nodes || *max_leaf_nodes >= 2,
                                "max_leaf_nodes", "must be >= 2 or None",
                                "RandomForestRegressor");
                 ML_CHECK_PARAM(n_jobs == -1 || n_jobs >= 1, "n_jobs",
                                "must be -1 or >= 1", "RandomForestRegressor");
                 ML_CHECK_PARAM(!oob_score || bootstrap, "oob_score",
                                "requires bootstrap=True", "RandomForestRegressor");
                 return std::make_shared<models::RandomForestRegressor>(
                     static_cast<std::size_t>(n_estimators), max_depth,
                     min_samples_split, min_samples_leaf,
                     std::move(categorical_features), ccp_alpha,
                     min_impurity_decrease,
                     max_features ? static_cast<std::size_t>(*max_features) : 0,
                     random_state,
                     max_leaf_nodes ? static_cast<std::size_t>(*max_leaf_nodes) : 0,
                     group_categories, bootstrap, sample_ratio, n_jobs, oob_score);
             }),
             py::arg("n_estimators") = 100, py::arg("max_depth") = -1,
             py::arg("min_samples_split") = 2, py::arg("min_samples_leaf") = 1,
             py::arg("categorical_features") = std::vector<Eigen::Index>{},
             py::arg("ccp_alpha") = 0.0,
             py::arg("min_impurity_decrease") = 0.0,
             py::arg("max_features") = py::none(), py::arg("random_state") = 0,
             py::arg("max_leaf_nodes") = py::none(),
             py::arg("group_categories") = false, py::arg("bootstrap") = true,
             py::arg("sample_ratio") = 1.0, py::arg("n_jobs") = 1,
             py::arg("oob_score") = false)
        .def("fit",
             [](models::RandomForestRegressor& self, PyArrayDouble X,
                PyArrayDouble y, std::optional<PyArrayDouble> sample_weight) {
                 const auto X_map = array_to_matrix(X, "X");
                 const auto y_map = array_to_vector(y, "y");
                 if (sample_weight) {
                     self.fit(X_map, y_map,
                              array_to_vector(*sample_weight, "sample_weight"));
                 } else {
                     self.fit(X_map, y_map);
                 }
             },
             py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none())
        .def("predict",
             [](const models::RandomForestRegressor& self, PyArrayDouble X) {
                 return self.predict(array_to_matrix(X, "X"));
             },
             py::arg("X"))
        .def("oob_prediction", &models::RandomForestRegressor::oob_prediction)
        .def("oob_score", &models::RandomForestRegressor::oob_score)
        .def("score",
             [](const models::RandomForestRegressor& self, PyArrayDouble X,
                PyArrayDouble y) {
                 return self.score(array_to_matrix(X, "X"),
                                   array_to_vector(y, "y"));
             },
             py::arg("X"), py::arg("y"))
        .def("to_string", &models::RandomForestRegressor::to_string)
        .def("get_model_type", &models::RandomForestRegressor::get_model_type)
        .def_property_readonly(
            "feature_importances_",
            &models::RandomForestRegressor::feature_importances)
        .def_property_readonly("is_fitted",
                               &models::RandomForestRegressor::is_fitted)
        .def_property_readonly("n_estimators",
                               &models::RandomForestRegressor::n_estimators)
        .def_property_readonly(
            "max_features",
            [](const models::RandomForestRegressor& self)
                -> std::optional<std::size_t> {
                if (self.max_features() == 0) {
                    return std::nullopt;
                }
                return self.max_features();
            })
        .def_property_readonly("bootstrap",
                               &models::RandomForestRegressor::bootstrap)
        .def_property_readonly("sample_ratio",
                               &models::RandomForestRegressor::sample_ratio)
        .def_property_readonly("n_jobs",
                               &models::RandomForestRegressor::n_jobs)
        .def_property_readonly("oob_score_enabled",
                               &models::RandomForestRegressor::oob_score_enabled)
        .def_property_readonly("oob_prediction_",
                               &models::RandomForestRegressor::oob_prediction)
        .def_property_readonly("oob_score_",
                               &models::RandomForestRegressor::oob_score)
        .def_property_readonly("random_state",
                               &models::RandomForestRegressor::random_state)
        .def("__repr__", &models::RandomForestRegressor::to_string);
}
