#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <cmath>
#include <map>
#include <optional>

#include "exceptions/exception_macros.h"
#include "models/decision_tree_classifier.h"
#include "utils/binding_utils.h"

namespace py = pybind11;

void bind_decision_tree_classifier(py::module_& m) {
    py::class_<models::DecisionTreeClassifier, models::Estimator,
               std::shared_ptr<models::DecisionTreeClassifier>> cls(
        m, "DecisionTreeClassifier");

    cls.def(py::init<>())
        .def(py::init([](int max_depth, int min_samples_split,
                         int min_samples_leaf,
                         std::vector<Eigen::Index> categorical_features,
                         const std::string& criterion, double ccp_alpha,
                         double min_impurity_decrease,
                         std::optional<int> max_features,
                         std::uint64_t random_state,
                         py::object class_weight,
                         std::optional<int> max_leaf_nodes,
                         bool group_categories) {
                 if (criterion != "gini" && criterion != "entropy") {
                     ML_CHECK_PARAM(false, "criterion",
                                    "must be 'gini' or 'entropy'",
                                    "DecisionTreeClassifier");
                 }
                 ML_CHECK_PARAM(!max_features || *max_features >= 1,
                                "max_features", "must be >= 1 or None",
                                "DecisionTreeClassifier");
                 ML_CHECK_PARAM(!max_leaf_nodes || *max_leaf_nodes >= 2,
                                "max_leaf_nodes", "must be >= 2 or None",
                                "DecisionTreeClassifier");
                 std::map<double, double> weights;
                 bool balanced = false;
                 if (py::isinstance<py::str>(class_weight)) {
                     ML_CHECK_PARAM(class_weight.cast<std::string>() == "balanced",
                                    "class_weight", "must be None, 'balanced', or a dict",
                                    "DecisionTreeClassifier");
                     balanced = true;
                 } else if (py::isinstance<py::dict>(class_weight)) {
                     ML_CHECK_PARAM(py::len(class_weight) > 0, "class_weight",
                                    "dict must not be empty",
                                    "DecisionTreeClassifier");
                     for (const auto& entry : class_weight.cast<py::dict>()) {
                         const double label = py::cast<double>(entry.first);
                         const double weight = py::cast<double>(entry.second);
                         ML_CHECK_PARAM(std::isfinite(label) && std::isfinite(weight) &&
                                            weight >= 0.0,
                                        "class_weight",
                                        "labels must be finite and weights finite and non-negative",
                                        "DecisionTreeClassifier");
                         weights.emplace(label, weight);
                     }
                 } else {
                     ML_CHECK_PARAM(class_weight.is_none(), "class_weight",
                                    "must be None, 'balanced', or a dict",
                                    "DecisionTreeClassifier");
                 }
                 return std::make_shared<models::DecisionTreeClassifier>(
                     max_depth, min_samples_split, min_samples_leaf,
                     std::move(categorical_features),
                     criterion == "gini" ? models::SplitCriterion::Gini
                                         : models::SplitCriterion::Entropy,
                     ccp_alpha, min_impurity_decrease,
                     max_features ? static_cast<std::size_t>(*max_features) : 0,
                     random_state, std::move(weights), balanced,
                     max_leaf_nodes ? static_cast<std::size_t>(*max_leaf_nodes) : 0,
                     group_categories);
             }),
             py::arg("max_depth") = -1,
             py::arg("min_samples_split") = 2,
             py::arg("min_samples_leaf") = 1,
             py::arg("categorical_features") = std::vector<Eigen::Index>{},
             py::arg("criterion") = "gini",
             py::arg("ccp_alpha") = 0.0,
             py::arg("min_impurity_decrease") = 0.0,
             py::arg("max_features") = py::none(),
             py::arg("random_state") = 0,
             py::arg("class_weight") = py::none(),
             py::arg("max_leaf_nodes") = py::none(),
             py::arg("group_categories") = false)
        .def("fit",
             [](models::DecisionTreeClassifier& self, PyArrayDouble X,
                PyArrayDouble y, std::optional<PyArrayDouble> sample_weight) {
                 const auto X_map = array_to_matrix(X, "X");
                 const auto y_map = array_to_vector(y, "y");
                 if (sample_weight) {
                     const auto weight_map =
                         array_to_vector(*sample_weight, "sample_weight");
                     self.fit(X_map, y_map, weight_map);
                 } else {
                     self.fit(X_map, y_map);
                 }
             },
             py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none())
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
        .def("decision_path",
             [](const models::DecisionTreeClassifier& self, PyArrayDouble X) {
                 return self.decision_path(array_to_matrix(X, "X"));
             },
             py::arg("X"))
        .def("export_text", &models::DecisionTreeClassifier::export_text)
        .def("cost_complexity_pruning_path",
             [](const models::DecisionTreeClassifier& self, PyArrayDouble X,
                PyArrayDouble y, std::optional<PyArrayDouble> sample_weight) {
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
             },
             py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none())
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
        .def_property_readonly(
            "feature_importances_",
            &models::DecisionTreeClassifier::feature_importances)
        .def_property_readonly(
            "criterion",
            [](const models::DecisionTreeClassifier& self) {
                return self.criterion() == models::SplitCriterion::Gini
                           ? "gini"
                           : "entropy";
            })
        .def_property_readonly("ccp_alpha",
                               &models::DecisionTreeClassifier::ccp_alpha)
        .def_property_readonly(
            "min_impurity_decrease",
            &models::DecisionTreeClassifier::min_impurity_decrease)
        .def_property_readonly(
            "max_features",
            [](const models::DecisionTreeClassifier& self)
                -> std::optional<std::size_t> {
                if (self.max_features() == 0) {
                    return std::nullopt;
                }
                return self.max_features();
            })
        .def_property_readonly("random_state",
                               &models::DecisionTreeClassifier::random_state)
        .def_property_readonly(
            "class_weight",
            [](const models::DecisionTreeClassifier& self) -> py::object {
                if (self.balanced_class_weight()) {
                    return py::str("balanced");
                }
                if (!self.class_weight().empty()) {
                    return py::cast(self.class_weight());
                }
                return py::none();
            })
        .def_property_readonly(
            "max_leaf_nodes",
            [](const models::DecisionTreeClassifier& self)
                -> std::optional<std::size_t> {
                if (self.max_leaf_nodes() == 0) {
                    return std::nullopt;
                }
                return self.max_leaf_nodes();
            })
        .def_property_readonly("node_count",
                               &models::DecisionTreeClassifier::node_count)
        .def_property_readonly("group_categories",
                               &models::DecisionTreeClassifier::group_categories)
        .def_property_readonly("is_fitted",
                               &models::DecisionTreeClassifier::is_fitted)
        .def_property_readonly("max_depth",
                               &models::DecisionTreeClassifier::max_depth)
        .def_property_readonly("min_samples_split",
                               &models::DecisionTreeClassifier::min_samples_split)
        .def_property_readonly("min_samples_leaf",
                               &models::DecisionTreeClassifier::min_samples_leaf)
        .def_property_readonly(
            "categorical_features",
            &models::DecisionTreeClassifier::categorical_features)
        .def("__repr__", &models::DecisionTreeClassifier::to_string);
}
