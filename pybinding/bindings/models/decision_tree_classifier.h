#ifndef BINDINGS_MODELS_DECISION_TREE_CLASSIFIER_H
#define BINDINGS_MODELS_DECISION_TREE_CLASSIFIER_H

#include <pybind11/pybind11.h>

namespace py = pybind11;

void bind_decision_tree_classifier(py::module_& m);

#endif
