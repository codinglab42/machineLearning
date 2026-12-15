# Models Binding

## Overview

This module exposes all machine learning models available in the ML library as Python objects. Models provide high-level APIs for training, prediction, and evaluation.

## File Structure

bindings/models/
├── README.md # This file
├── estimator.h/cpp # Base Estimator class
├── linear_regression.h/cpp # LinearRegression model
├── logistic_regression.h/cpp # LogisticRegression model
├── decision_tree_classifier.h/cpp # DecisionTreeClassifier model
├── decision_tree_regressor.h/cpp # DecisionTreeRegressor model
├── random_forest_classifier.h/cpp # RandomForestClassifier model
├── random_forest_regressor.h/cpp # RandomForestRegressor model
├── isolation_forest.h/cpp # IsolationForest model
└── neural_network.h/cpp # NeuralNetwork model


## Available Models

### 1. Estimator (Base Class)

Base class for supervised models providing common functionality. Isolation
Forest has a separate unsupervised API and does not inherit from `Estimator`.

**Methods:**
```python
fit(X: MatrixXd, y: VectorXd) -> None
predict(X: MatrixXd) -> VectorXd
score(X: MatrixXd, y: VectorXd) -> float
save(filename: str) -> None
load(filename: str) -> None
to_string() -> str
get_model_type() -> str
set_learning_rate(lr: float) -> None
get_learning_rate() -> float
set_optimizer(type: OptimizerType, learning_rate: float = 0.01) -> None
```

2. LinearRegression

Linear regression model with multiple solvers.

Constructors:
LinearRegression()
LinearRegression(learning_rate: float = 0.01, max_iter: int = 1000,
                 lambda: float = 0.0,
                 solver: LinearSolver = LinearSolver.GRADIENT_DESCENT)

Parameters:

    learning_rate: Learning rate for gradient descent

    max_iter: Maximum number of iterations

    lambda: L2 regularization strength (Ridge)

    solver: Solver type (GRADIENT_DESCENT, NORMAL_EQUATION, SVD)

Main Methods:

fit(X: MatrixXd, y: VectorXd) -> None
predict(X: MatrixXd) -> VectorXd
predict_single(x: VectorXd) -> float
score(X: MatrixXd, y: VectorXd) -> float  # R² score
mse(X: MatrixXd, y: VectorXd) -> float
mae(X: MatrixXd, y: VectorXd) -> float
r2_score(X: MatrixXd, y: VectorXd) -> float
save(filename: str) -> None
load(filename: str) -> None
to_string() -> str

Static Methods:

cross_val_score(X: MatrixXd, y: VectorXd, cv: int = 5,
                solver: LinearSolver = LinearSolver.GRADIENT_DESCENT) -> VectorXd

Properties:

@coefficients  # Model coefficients (theta)
@intercept     # Model intercept
@cost_history  # History of cost values during training

3. LogisticRegression

Logistic regression for binary classification.

Constructors:

LogisticRegression()
LogisticRegression(learning_rate: float = 0.1, max_iter: int = 1000,
                   lambda: float = 0.0, tolerance: float = 1e-4,
                   verbose: bool = False)

Parameters:

    learning_rate: Learning rate for gradient descent

    max_iter: Maximum number of iterations

    lambda: L2 regularization strength

    tolerance: Convergence tolerance

    verbose: Whether to print progress

Main Methods:

fit(X: MatrixXd, y: VectorXd) -> None
predict(X: MatrixXd) -> VectorXd  # Probability predictions
predict_class(X: MatrixXd, threshold: float = 0.5) -> VectorXi
score(X: MatrixXd, y: VectorXd) -> float  # Accuracy
precision_recall_f1(X: MatrixXd, y: VectorXd, threshold: float = 0.5) -> Vector3d
confusion_matrix(X: MatrixXd, y: VectorXd, threshold: float = 0.5) -> MatrixXd
save(filename: str) -> None
load(filename: str) -> None
to_string() -> str

Properties:

@coefficients     # Model coefficients
@intercept        # Model intercept
@cost_history     # History of cost values
@accuracy_history # History of accuracy values

4. DecisionTreeClassifier

Decision tree classifier for binary and multiclass tasks with numeric and
integer-coded categorical features. Class labels must be finite numeric values.
`classes_` contains the distinct
labels in ascending order and defines the columns returned by `predict_proba`.

Constructor:

```python
DecisionTreeClassifier(max_depth=-1, min_samples_split=2, min_samples_leaf=1,
                       categorical_features=[], criterion="gini", ccp_alpha=0.0,
                       min_impurity_decrease=0.0, max_features=None,
                       random_state=0, class_weight=None, max_leaf_nodes=None,
                       group_categories=False)
```

`max_depth=-1` allows unrestricted growth; `max_depth=0` creates a single-leaf
tree. `predict` returns class labels, `predict_proba` returns a matrix with
shape `(n_samples, n_classes)`, and `score` returns accuracy. Feature values
must not be infinite. `NaN` is treated as a missing value: during `fit` each
split sends missing values to the side that gives the best impurity gain, and
during prediction they follow that side (or the larger branch when the feature
had no missing values while training). `categorical_features` lists the column
indices holding integer category codes (`NaN` allowed); each split on such a
column isolates one category (`code == c` goes left, everything else, including
categories unseen during training, goes right). Text categories must be encoded
as integers beforehand. With `group_categories=True`, each candidate
categorical feature is split using an exhaustive search over groups of its
observed categories; an error is raised if a feature being evaluated at a node
has more than 10 distinct non-NaN categories. Unseen categories go right.

`fit(X, y, sample_weight=None)` accepts one finite, non-negative weight per
sample (positive sum). Weights drive the impurity computation and the leaf
probabilities; `min_samples_split` and `min_samples_leaf` still count samples.
`class_weight=None`, `"balanced"`, or a dictionary mapping each observed class
to a finite non-negative weight controls class weighting. Balanced weights are
`n_samples / (n_classes * class_count)` and are multiplied by `sample_weight`.
An explicit dictionary must be nonempty and include every class in `y`; the
effective weights must have a positive sum. The option is preserved when saving
a model.
`feature_importances_` returns the weighted impurity decrease per feature,
normalized to sum to 1 (all zeros for a tree without splits). Models saved by
older library versions do not store it and raise an error on access.
Model files written for trees with missing-value routing cannot be read by
older versions of the library.
`criterion="gini"|"entropy"` selects the impurity measure. `ccp_alpha` (>= 0,
default 0) enables minimal cost-complexity pruning: subtrees whose impurity
reduction per removed leaf does not exceed `ccp_alpha` are collapsed.
`min_impurity_decrease` (>= 0) discards splits whose weighted impurity decrease,
relative to the total weight, is below the threshold. `max_features` (int >= 1
or `None` for all) evaluates a random subset of features at every node;
`random_state` seeds that draw, so fits are reproducible. The properties
`criterion`, `ccp_alpha`, `min_impurity_decrease`, `max_features`,
`random_state` and `node_count` are read-only. `max_leaf_nodes=None` allows
unlimited leaves; an integer >= 2 grows the tree best-first, expanding the
eligible leaf with the greatest weighted impurity decrease until the limit is
reached. When `max_features` is set, features are drawn in this best-first
order. Pruning can subsequently reduce the number of leaves.
`decision_path(X)` returns a dense integer matrix of shape
`(n_samples, node_count)`, with 1 for each node visited by a sample, including
the root and leaf. `export_text()` describes the nodes, split conditions,
missing-value routing and leaf class probabilities; its node IDs correspond to
the columns of `decision_path`. Both methods also work on loaded models.
`cost_complexity_pruning_path(X, y, sample_weight=None)` returns a dictionary
with NumPy arrays `ccp_alphas` and `impurities`. It fits a temporary tree using
the current growth and weighting options but `ccp_alpha=0`, then successively
prunes the weakest link; impurities are the sums of weighted leaf impurities
divided by the total effective weight. The original model is not modified.
Positive returned thresholds can be used as `ccp_alpha` to include the
corresponding pruning step; thresholds are compared at double precision.
`ccp_alpha=0` leaves the grown tree unpruned.
Unfitted models can be saved and loaded with their constructor parameters.

### IsolationForest

```python
IsolationForest(n_estimators=100, max_samples=None, random_state=0, n_jobs=1)
```

`fit(X)` builds isolation trees from numeric, finite two-dimensional data with
at least two rows. `anomaly_score(X)` returns a one-dimensional array: higher
values indicate greater anomaly, not a probability. It requires the same
number of features as training and rejects empty, NaN and infinite input.
Threshold selection and binary decisions are left to the application.

Each tree samples without replacement: `max_samples=None` uses `min(256, n)`;
an explicit value must be at least 2 and is capped at the training row count.
The maximum tree depth is `ceil(log2(sample_count))`, with a path-length
correction for leaves containing multiple rows. Identical training rows yield
uniform scores and cannot be distinguished. `n_jobs=1` is sequential; a
positive count or `-1` trains trees in parallel. Scores are deterministic across
worker counts for the same build, data and seed.

`save(filename)` and `load(filename)` preserve fitted models, options and
scores; saving requires a fitted model. A failed fit or load leaves the prior
model intact. `is_fitted`, `n_estimators`, `max_samples`, `random_state` and
`n_jobs` are read-only properties. The C++ API uses `max_samples=0` for auto.

5. DecisionTreeRegressor

```python
DecisionTreeRegressor(max_depth=-1, min_samples_split=2, min_samples_leaf=1,
                      categorical_features=[], criterion="squared_error",
                      ccp_alpha=0.0, min_impurity_decrease=0.0,
                      max_features=None, random_state=0, max_leaf_nodes=None,
                      group_categories=False)
```

Predicts continuous finite targets using weighted means at leaves and weighted
squared error for split selection and pruning. `fit(X, y, sample_weight=None)`
accepts finite non-negative weights with positive total. The growth parameters,
missing values, categorical splits (including optional grouped categories),
feature importances, `decision_path`, `export_text`, and
`cost_complexity_pruning_path` have the same semantics as the classifier.
`score` returns R²: for constant targets it returns 1 for perfect predictions
and 0 otherwise; with fewer than two samples it returns NaN. Models support
`save` and `load`.

GradientBoostingRegressor and GradientBoostingClassifier (in development)

```python
GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3,
                          min_samples_split=2, min_samples_leaf=1,
                          categorical_features=[], n_iter_no_change=0, tol=0.0)
GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3,
                           min_samples_split=2, min_samples_leaf=1,
                           categorical_features=[], n_iter_no_change=0, tol=0.0)
```

Fit regression trees sequentially to first-order residuals: squared-error
for regression and binary or multiclass log-loss for classification.
`n_estimators >= 1`, `0 < learning_rate <= 1`, `max_depth >= -1`,
`min_samples_split >= 2`, and `min_samples_leaf >= 1`. The learning rate
cannot be changed after fitting. `fit(X, y, sample_weight=None)` accepts
finite non-negative weights with positive total; `y` and weights accept
shapes `(n,)` or `(n, 1)`. Feature `NaN` values are routed by each tree;
infinite features and non-finite targets are rejected. `predict` returns
shape `(n,)`; `score` returns unweighted R² or classification accuracy.
The classifier requires at least two finite classes, each with positive
weight, and exposes sorted `classes_` and `predict_proba(X)` with shape
`(n, n_classes)`. Probabilities are not guaranteed to be calibrated.
Optional `categorical_features` identifies columns of integer codes or NaN;
the caller must maintain the same encoding at prediction time. Splits compare
one category with the rest, and unseen codes take the nonmatching branch.

With `n_iter_no_change > 0`, `fit` requires `X_val` and `y_val`, and accepts
optional `sample_weight_val`. It minimizes weighted validation loss, retaining
the best stage including the initial zero-tree prediction. `n_estimators_`
reports retained stages. When early stopping is disabled, validation data
must not be supplied. Models support `save` and `load`; new model formats are
not guaranteed to be readable by older versions.

6. RandomForestClassifier

```python
RandomForestClassifier(n_estimators=100, max_depth=-1, min_samples_split=2,
                       min_samples_leaf=1, categorical_features=[],
                       criterion="gini", ccp_alpha=0.0,
                       min_impurity_decrease=0.0, max_features=None,
                       random_state=0, class_weight=None, max_leaf_nodes=None,
                       group_categories=False, bootstrap=True,
                       sample_ratio=1.0, n_jobs=1, oob_score=False)
```

Fits decision trees on bootstrap samples and considers random feature subsets
at every split. `max_features=None` uses `sqrt(n_features)` (minimum 1).
`sample_ratio` is the bootstrap sample size relative to the training rows;
the number of draws is rounded up. With `bootstrap=False`, each tree uses all
training rows. `predict_proba` averages tree probabilities and `predict`
returns the most probable class. Sample weights, class weights, feature
importances, and model serialization are supported.
`n_jobs` sets the number of training workers (`-1` uses available hardware
threads; the default `1` is sequential). Each worker materializes its own
bootstrap sample, so peak memory can grow with `n_jobs`; use an explicit worker
count for large datasets. With `oob_score=True` and
`bootstrap=True`, `oob_decision_function_`, `oob_prediction_`, and `oob_score_`
provide out-of-bag class probabilities, labels, and accuracy. Uncovered rows
contain `NaN`; `oob_score_` is `NaN` if no row has an OOB vote.

7. RandomForestRegressor

```python
RandomForestRegressor(n_estimators=100, max_depth=-1, min_samples_split=2,
                      min_samples_leaf=1, categorical_features=[],
                      ccp_alpha=0.0, min_impurity_decrease=0.0,
                      max_features=None, random_state=0, max_leaf_nodes=None,
                      group_categories=False, bootstrap=True,
                      sample_ratio=1.0, n_jobs=1, oob_score=False)
```

Uses the same bootstrap, split, and sample-weight behavior as the classifier.
For regression, `max_features=None` uses `max(1, n_features // 3)`. `predict`
averages tree predictions; `score` returns R². Both forest types use the
existing decision-tree API and can be saved and loaded. With
`oob_score=True` and `bootstrap=True`, `oob_prediction_` and `oob_score_`
provide out-of-bag predictions and R². Uncovered rows contain `NaN`; the score
is `NaN` when fewer than two rows have OOB predictions. `n_jobs` has the same
parallel-training behavior as the classifier.

8. NeuralNetwork

Flexible neural network with multiple layer types.

Constructors:

NeuralNetwork()
NeuralNetwork(layer_sizes: List[int], activation: str = "relu",
              output_activation: str = "softmax",
              optimizer_type: OptimizerType = OptimizerType.SGD,
              learning_rate: float = 0.01,
              regularizer_type: RegularizerType = RegularizerType.NONE,
              regularizer_strength: float = 0.01, seed: int = 42)

Layer Building Methods:

add_dense_layer(units: int, activation: str = "relu", use_bias: bool = True)
add_conv2d_layer(filters: int, kernel_size: int, strides: int = 1,
                 padding: str = "valid", activation: str = "relu")
add_pooling_layer(pool_size: int = 2, strides: int = 2, pool_type: str = "max")
add_flatten_layer()
add_dropout_layer(rate: float)
add_batch_norm_layer()
add_recurrent_layer(type: RecurrentType, units: int,
                    return_sequences: bool = False, activation: str = "tanh")

Training Methods:

build(n_features: int, n_classes: int) -> None
fit(X: MatrixXd, y: VectorXd) -> None
fit(X: MatrixXd, y: MatrixXd) -> None
fit_advanced(X: MatrixXd, y: VectorXd, epochs: int, batch_size: int, verbose: bool = False)
fit_advanced(X: MatrixXd, y: MatrixXd, epochs: int, batch_size: int, verbose: bool = False)

Prediction Methods:

predict(X: MatrixXd) -> VectorXd
predict_proba(X: MatrixXd) -> MatrixXd
score(X: MatrixXd, y: VectorXd) -> float

Network Information:

summary() -> None
get_summary() -> str
get_training_history() -> Tuple[List[float], List[float], List[float]]
num_layers, num_parameters, input_size, output_size, is_fitted  # read-only properties

Configuration Methods:

set_batch_size(batch_size: int) -> None
set_epochs(epochs: int) -> None
set_validation_split(split: float) -> None
set_verbose(verbose: bool) -> None
set_loss_function(loss: str) -> None  # "mse", "mae", "binary_crossentropy", etc.
set_regularizer(type: RegularizerType, strength: float = 0.01,
                params: Dict[str, float] = {}) -> None
set_optimizer(type: OptimizerType, learning_rate: float = 0.01) -> None

Layer Access Methods:

get_layer(idx: int) -> Layer
get_weights_for_layer(idx: int) -> MatrixXd
set_weights_for_layer(idx: int, weights: MatrixXd) -> None
get_layer_type(idx: int) -> str
get_layer_config(idx: int) -> str

Serialization:

save(filename: str) -> None
load(filename: str) -> None
to_string() -> str
reset() -> None
reset_history() -> None

Properties:

@num_layers        # Number of layers
@num_parameters    # Total parameters
@loss_history      # Training loss history
@val_loss_history  # Validation loss history
@accuracy_history  # Accuracy history
@input_size        # Input dimension
@output_size       # Output dimension
@is_fitted         # Whether the model is trained

## Usage Examples
### Example 1: Linear Regression

```python
import ml_core as ml
import numpy as np

# Generate synthetic data
X = np.random.randn(100, 3)
y = 2.0 * X[:, 0] + 1.5 * X[:, 1] + 0.5 + np.random.randn(100) * 0.1

# Create and train model
model = ml.LinearRegression(learning_rate=0.01, max_iter=1000)
model.fit(X, y)

# Make predictions
predictions = model.predict(X)
print(f"R² score: {model.score(X, y)}")
print(f"Coefficients: {model.coefficients}")
print(f"Intercept: {model.intercept}")

# Cross-validation
scores = ml.LinearRegression.cross_val_score(X, y, cv=5)
print(f"Cross-validation scores: {scores}")
print(f"Mean CV score: {np.mean(scores)}")

# Save and load
model.save("linear_model.bin")
loaded_model = ml.LinearRegression()
loaded_model.load("linear_model.bin")

```
### Example 2: Logistic Regression

```python
import ml_core as ml
import numpy as np

# Generate binary classification data
X = np.random.randn(200, 4)
y = (X[:, 0] + X[:, 1] > 0).astype(float)

# Create and train model
model = ml.LogisticRegression(learning_rate=0.1, max_iter=1000)
model.fit(X, y)

# Make predictions
probabilities = model.predict(X)
predictions = model.predict_class(X)
accuracy = model.score(X, y)

print(f"Accuracy: {accuracy}")
print(f"Coefficients: {model.coefficients}")
print(f"Intercept: {model.intercept}")

# Get metrics
precision, recall, f1 = model.precision_recall_f1(X, y)
print(f"Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1:.3f}")

# Confusion matrix
conf_matrix = model.confusion_matrix(X, y)
print(f"Confusion Matrix:\n{conf_matrix}")

```
### Example 3: Neural Network for Classification

```python
import ml_core as ml
import numpy as np

# Generate synthetic data
X = np.random.randn(500, 10)
y = (np.sum(X[:, :3], axis=1) > 0).astype(float)

# Create neural network
nn = ml.NeuralNetwork([10, 64], "relu", "relu")
nn.add_dropout_layer(0.2)
nn.add_dense_layer(32, activation="relu")
nn.add_dense_layer(1, activation="sigmoid")

# Configure training
nn.set_loss_function("binary_crossentropy")
nn.set_optimizer(ml.OptimizerType.ADAM, learning_rate=0.001)
nn.set_epochs(100)
nn.set_batch_size(32)
nn.set_verbose(True)

# Build and train
nn.build(n_features=10, n_classes=1)
nn.fit(X, y)

# Make predictions
predictions = nn.predict(X)
score = nn.score(X, y)
print(f"Accuracy: {score:.3f}")

# Get training history
loss_history, val_loss_history, acc_history = nn.get_training_history()

# Save and load
nn.save("model.bin")
loaded_nn = ml.NeuralNetwork()
loaded_nn.load("model.bin")

```
### Example 4: Neural Network for Regression

```python
import ml_core as ml
import numpy as np

# Generate regression data
X = np.random.randn(500, 5)
y = np.sin(X[:, 0]) + np.cos(X[:, 1]) + np.random.randn(500) * 0.1

# Create neural network for regression
nn = ml.NeuralNetwork([5, 128], "relu", "relu")
nn.add_batch_norm_layer()
nn.add_dense_layer(64, activation="relu")
nn.add_dense_layer(1, activation="linear")  # linear for regression

# Configure
nn.set_loss_function("mse")
nn.set_optimizer(ml.OptimizerType.ADAM, learning_rate=0.001)
nn.set_epochs(150)
nn.set_batch_size(32)

# Build and train
nn.build(n_features=5, n_classes=1)
nn.fit(X, y)

# Make predictions
predictions = nn.predict(X)
r2_score = nn.score(X, y)  # R² for regression
print(f"R² score: {r2_score:.3f}")

# Save
nn.save("regression_model.bin")

```
### Example 5: Neural Network with Layer Access

```python
import ml_core as ml
import numpy as np

# Create network
nn = ml.NeuralNetwork([10, 32, 16, 1], "relu", "sigmoid")
nn.build(10, 1)

# Access individual layers
num_layers = nn.num_layers
print(f"Number of layers: {num_layers}")

for i in range(num_layers):
    layer_type = nn.get_layer_type(i)
    config = nn.get_layer_config(i)
    weights = nn.get_weights_for_layer(i)
    print(f"Layer {i}: {layer_type}, config: {config}, weights shape: {weights.shape}")

# Modify weights of first layer
new_weights = np.random.randn(10, 32) * 0.1  # input_size=10, units=32; bias is separate
nn.set_weights_for_layer(0, new_weights)

# Get a specific layer
first_layer = nn.get_layer(0)
print(f"First layer type: {first_layer.get_type()}")
print(f"First layer config: {first_layer.get_config()}")

```
### Example 6: Using NeuralNetwork with Matrix y (Multi-class)

```python
import ml_core as ml
import numpy as np

X = np.random.randn(300, 8)
y = np.zeros((300, 3))
for i in range(300):
    cls = int(np.sum(X[i, :3]) % 3)
    y[i, cls] = 1.0

nn = ml.NeuralNetwork([8, 64], "relu", "relu")
nn.add_dense_layer(32, activation="relu")
nn.add_dense_layer(3, activation="softmax")
nn.set_loss_function("categorical_crossentropy")
nn.set_optimizer(ml.OptimizerType.ADAM, learning_rate=0.001)
nn.set_epochs(100)
nn.set_batch_size(32)
nn.fit(X, y)

probabilities = nn.predict_proba(X)
predictions = np.argmax(probabilities, axis=1)
print(f"Predictions shape: {predictions.shape}")
```

## Important Notes

    Build Before Training: fit can build an unbuilt network from the input and target shapes. When adding a Dense layer first, initialize the network with layer_sizes so its input size is known.

    Input Normalization: For best results, normalize your input features before training.

    Loss Functions: Choose the appropriate loss function:

        "mse" / "mae" for regression

        "binary_crossentropy" for binary classification

        "categorical_crossentropy" for multi-class classification

    Output Activation: Match activation to task:

        "linear" for regression

        "sigmoid" for binary classification

        "softmax" for multi-class classification

    Training Verbosity: set_verbose(True) to monitor training progress.

    Layer Access: Use layer access methods for fine-grained control and debugging.

    Serialization: Models are saved in binary format. Ensure compatibility between versions.

    Memory Management: Large models may require significant memory. Use clear_cache() when needed.

Dependencies

    bindings/core/enums.h - for OptimizerType, RegularizerType

    bindings/core/exceptions.h - for exception translator

    bindings/layers/ - for layer bindings

    components/models/*.h - C++ model headers

    Eigen3 - for matrix operations

Testing

To test the models binding:

cd build
python3 -c "
import ml_core as ml
import numpy as np

# Test Linear Regression
X = np.random.randn(100, 3)
y = np.random.randn(100)
model = ml.LinearRegression()
model.fit(X, y)
print('LinearRegression OK!')

# Test Neural Network
nn = ml.NeuralNetwork([5, 10, 1], 'relu', 'sigmoid')
nn.build(5, 1)
print('NeuralNetwork OK!')

print('All tests passed!')
"

Version Information
Model	Version	Notes
Estimator	1	Base class
LinearRegression	1	Supports 3 solvers
LogisticRegression	1	With L2 regularization
DecisionTreeClassifier	1	Binary and multiclass classification
DecisionTreeRegressor	1	Regression with squared-error splits
RandomForestClassifier	1	Bootstrap ensemble for classification
RandomForestRegressor	1	Bootstrap ensemble for regression
NeuralNetwork	2	Full layer support
Troubleshooting
Issue	Solution
NotFittedException	Call fit() before predict() or score()
Dimension mismatch	Check input shape matches n_features
NaN/Inf in loss	Reduce learning rate, normalize input
Slow training	Increase batch size, reduce network size
Overfitting	Add dropout, L2 regularization, reduce epochs
References

    [Layer bindings](../layers/README.md)
    [Loss bindings](../loss/README.md)
    [Optimizer bindings](../optimizers/README.md)
    [Regularizer bindings](../regularizers/README.md)


