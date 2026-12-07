#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <map>
#include <optional>

#include "exceptions/exception_macros.h"
#include "models/random_forest_classifier.h"
#include "utils/binding_utils.h"

namespace py = pybind11;

void bind_random_forest_classifier(py::module_& m) {
    py::class_<models::RandomForestClassifier, models::Estimator,
               std::shared_ptr<models::RandomForestClassifier>>(
        m, "RandomForestClassifier")
        .def(py::init([](int n_estimators, int max_depth, int min_samples_split,
                         int min_samples_leaf,
                         std::vector<Eigen::Index> categorical_features,
                         const std::string& criterion, double ccp_alpha,
                         double min_impurity_decrease,
                         std::optional<int> max_features,
                         std::uint64_t random_state, py::object class_weight,
                         std::optional<int> max_leaf_nodes,
                         bool group_categories, bool bootstrap,
                         double sample_ratio, int n_jobs, bool oob_score) {
                 ML_CHECK_PARAM(n_estimators >= 1, "n_estimators", "must be >= 1",
                                "RandomForestClassifier");
                 ML_CHECK_PARAM(criterion == "gini" || criterion == "entropy",
                                "criterion", "must be 'gini' or 'entropy'",
                                "RandomForestClassifier");
                 ML_CHECK_PARAM(!max_features || *max_features >= 1, "max_features",
                                "must be >= 1 or None", "RandomForestClassifier");
                 ML_CHECK_PARAM(!max_leaf_nodes || *max_leaf_nodes >= 2,
                                "max_leaf_nodes", "must be >= 2 or None",
                                "RandomForestClassifier");
                 ML_CHECK_PARAM(n_jobs == -1 || n_jobs >= 1, "n_jobs",
                                "must be -1 or >= 1", "RandomForestClassifier");
                 ML_CHECK_PARAM(!oob_score || bootstrap, "oob_score",
                                "requires bootstrap=True",
                                "RandomForestClassifier");
                 std::map<double, double> weights;
                 bool balanced = false;
                 if (py::isinstance<py::str>(class_weight)) {
                     ML_CHECK_PARAM(class_weight.cast<std::string>() == "balanced",
                                    "class_weight",
                                    "must be None, 'balanced', or a dict",
                                    "RandomForestClassifier");
                     balanced = true;
                 } else if (py::isinstance<py::dict>(class_weight)) {
                     ML_CHECK_PARAM(py::len(class_weight) > 0, "class_weight",
                                    "dict must not be empty",
                                    "RandomForestClassifier");
                     for (const auto& entry : class_weight.cast<py::dict>()) {
                         const double label = py::cast<double>(entry.first);
                         const double weight = py::cast<double>(entry.second);
                         ML_CHECK_PARAM(std::isfinite(label) && std::isfinite(weight) &&
                                            weight >= 0.0,
                                        "class_weight",
                                        "labels must be finite and weights finite and non-negative",
                                        "RandomForestClassifier");
                         weights.emplace(label, weight);
                     }
                 } else {
                     ML_CHECK_PARAM(class_weight.is_none(), "class_weight",
                                    "must be None, 'balanced', or a dict",
                                    "RandomForestClassifier");
                 }
                 return std::make_shared<models::RandomForestClassifier>(
                     static_cast<std::size_t>(n_estimators), max_depth,
                     min_samples_split, min_samples_leaf,
                     std::move(categorical_features),
                     criterion == "gini" ? models::SplitCriterion::Gini
                                         : models::SplitCriterion::Entropy,
                     ccp_alpha, min_impurity_decrease,
                     max_features ? static_cast<std::size_t>(*max_features) : 0,
                     random_state, std::move(weights), balanced,
                     max_leaf_nodes ? static_cast<std::size_t>(*max_leaf_nodes) : 0,
                     group_categories, bootstrap, sample_ratio, n_jobs, oob_score);
             }),
             py::arg("n_estimators") = 100, py::arg("max_depth") = -1,
             py::arg("min_samples_split") = 2, py::arg("min_samples_leaf") = 1,
             py::arg("categorical_features") = std::vector<Eigen::Index>{},
             py::arg("criterion") = "gini", py::arg("ccp_alpha") = 0.0,
             py::arg("min_impurity_decrease") = 0.0,
             py::arg("max_features") = py::none(), py::arg("random_state") = 0,
             py::arg("class_weight") = py::none(),
             py::arg("max_leaf_nodes") = py::none(),
             py::arg("group_categories") = false, py::arg("bootstrap") = true,
             py::arg("sample_ratio") = 1.0, py::arg("n_jobs") = 1,
             py::arg("oob_score") = false)
        .def("fit",
             [](models::RandomForestClassifier& self, PyArrayDouble X,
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
             [](const models::RandomForestClassifier& self, PyArrayDouble X) {
                 return self.predict(array_to_matrix(X, "X"));
             },
             py::arg("X"))
        .def("predict_proba",
             [](const models::RandomForestClassifier& self, PyArrayDouble X) {
                 return self.predict_proba(array_to_matrix(X, "X"));
             },
             py::arg("X"))
        .def("oob_decision_function",
             &models::RandomForestClassifier::oob_decision_function)
        .def("oob_prediction", &models::RandomForestClassifier::oob_prediction)
        .def("oob_score", &models::RandomForestClassifier::oob_score)
        .def("score",
             [](const models::RandomForestClassifier& self, PyArrayDouble X,
                PyArrayDouble y) {
                 return self.score(array_to_matrix(X, "X"),
                                   array_to_vector(y, "y"));
             },
             py::arg("X"), py::arg("y"))
        .def("to_string", &models::RandomForestClassifier::to_string)
        .def("get_model_type", &models::RandomForestClassifier::get_model_type)
        .def_property_readonly("classes_",
                               &models::RandomForestClassifier::classes)
        .def_property_readonly(
            "feature_importances_",
            &models::RandomForestClassifier::feature_importances)
        .def_property_readonly("is_fitted",
                               &models::RandomForestClassifier::is_fitted)
        .def_property_readonly("n_estimators",
                               &models::RandomForestClassifier::n_estimators)
        .def_property_readonly(
            "max_features",
            [](const models::RandomForestClassifier& self)
                -> std::optional<std::size_t> {
                if (self.max_features() == 0) {
                    return std::nullopt;
                }
                return self.max_features();
            })
        .def_property_readonly("bootstrap",
                               &models::RandomForestClassifier::bootstrap)
        .def_property_readonly("sample_ratio",
                               &models::RandomForestClassifier::sample_ratio)
        .def_property_readonly("n_jobs",
                               &models::RandomForestClassifier::n_jobs)
        .def_property_readonly("oob_score_enabled",
                               &models::RandomForestClassifier::oob_score_enabled)
        .def_property_readonly(
            "oob_decision_function_",
            &models::RandomForestClassifier::oob_decision_function)
        .def_property_readonly("oob_prediction_",
                               &models::RandomForestClassifier::oob_prediction)
        .def_property_readonly("oob_score_",
                               &models::RandomForestClassifier::oob_score)
        .def_property_readonly("random_state",
                               &models::RandomForestClassifier::random_state)
        .def("__repr__", &models::RandomForestClassifier::to_string);
}
