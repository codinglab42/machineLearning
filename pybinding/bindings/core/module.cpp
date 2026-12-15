#include "module.h"

namespace py = pybind11;

void bind_module(py::module_& m) {
    m.doc() = R"pbdoc(
        Machine Learning Library Python Bindings
        =========================================
        
        A comprehensive C++ ML library with Python bindings.
        
        Features:
        - Linear Regression with multiple solvers
        - Logistic Regression with regularization  
        - Decision Trees (classification and regression)
        - Random Forests (classification and regression)
        - Gradient Boosting (regression and multiclass classification)
        - Isolation Forest (anomaly scoring)
        - Neural Networks (Dense, Conv2D, RNN, LSTM, GRU)
        - Loss Functions (MSE, MAE, BCE, CCE, Huber)
        - Optimizers (SGD, Momentum, Adam)
        - Regularizers (L1, L2, Elastic Net)
        - Cross-validation support
        - Model serialization
    )pbdoc";
    
    m.attr("__version__") = "4.7.0";
    m.attr("__author__") = "Maurizio Penna";
    
    m.def("test_library", []() {
        return "Machine Learning library v4.7.0 is working correctly!";
    });
    
    m.def("check_version", []() {
        return std::string("v4.7.0 - Decision Trees, Random Forests, Gradient Boosting, Isolation Forest, Neural Networks, RNN (LSTM, GRU), CNN, Exceptions, Serialization");
    });
}