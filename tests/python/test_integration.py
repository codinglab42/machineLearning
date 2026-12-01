#!/usr/bin/env python3
"""
Integration tests for ML Library Python Bindings
"""

import unittest
import os
import numpy as np

import ml_core as ml

class TestFullPipeline(unittest.TestCase):
    """Integration tests for full ML pipeline"""
    
    def setUp(self):
        np.random.seed(42)
        self.X_classification = np.random.randn(300, 10)
        # MODIFICA: y deve essere 2D [m, 1]
        self.y_classification = (np.sum(self.X_classification[:, :5], axis=1) > 0).astype(float).reshape(-1, 1)
        
        self.X_regression = np.random.randn(300, 5)
        # MODIFICA: y deve essere 2D [m, 1]
        self.y_regression = (np.sin(self.X_regression[:, 0]) + np.cos(self.X_regression[:, 1]) + \
                            np.random.randn(300) * 0.05).reshape(-1, 1)
    
    def test_neural_network_with_scaler(self):
        """Test NeuralNetwork with StandardScaler"""
        # Scale data
        scaler = ml.StandardScaler()
        X_scaled = scaler.fit_transform(self.X_classification)
        X_scaled = np.array(X_scaled)
        
        # Create network with architecture list: [inputs, hidden1, hidden2, output]
        nn = ml.NeuralNetwork([10, 32, 16, 1], "relu", "sigmoid", ml.OptimizerType.ADAM, 0.001)
        nn.set_loss_function("binary_crossentropy")
        nn.set_epochs(100)
        nn.set_batch_size(32)
        nn.set_verbose(False)
        nn.build(10, 1)  # MODIFICA: output_dim = 1 (binary classification)
        
        # Train
        nn.fit(X_scaled, self.y_classification)
        score = nn.score(X_scaled, self.y_classification)
        self.assertGreater(score, 0.70)

    def test_batch_norm_training_with_single_sample_remainder(self):
        X = np.arange(15, dtype=float).reshape(5, 3) / 10
        y = X[:, 0] + 0.25
        nn = ml.NeuralNetwork([3, 4], "linear", "linear", ml.OptimizerType.ADAM, 0.01)
        nn.add_batch_norm_layer()
        nn.add_dense_layer(1, "linear")
        nn.set_loss_function("mse")
        nn.fit_advanced(X, y, epochs=3, batch_size=2)
        self.assertTrue(np.isfinite(nn.predict(X)).all())
        self.assertTrue(np.isfinite(nn.loss_history).all())

    def test_multiclass_matrix_targets(self):
        X = np.tile(np.eye(3), (10, 1))
        y = X.copy()
        nn = ml.NeuralNetwork([3, 3], "linear", "softmax", ml.OptimizerType.ADAM, 0.03)
        nn.set_loss_function("categorical_crossentropy")
        nn.fit_advanced(X, y, epochs=100, batch_size=10)
        probabilities = nn.predict_proba(X)
        self.assertEqual(probabilities.shape, (30, 3))
        self.assertTrue(np.isfinite(probabilities).all())
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
        self.assertLess(nn.loss_history[-1], 0.1)
        np.testing.assert_array_equal(probabilities.argmax(axis=1), y.argmax(axis=1))

    def test_two_output_default_loss_with_matrix_targets(self):
        X = np.array([[0.0, 0.0], [1.0, 1.0]])
        y = np.array([[1.0, 0.0], [0.0, 1.0]])
        nn = ml.NeuralNetwork([2, 2])
        nn.fit_advanced(X, y, epochs=2, batch_size=2)
        probabilities = nn.predict_proba(X)
        self.assertEqual(probabilities.shape, (2, 2))
        self.assertTrue(np.isfinite(probabilities).all())
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    
    def test_neural_network_with_regularization(self):
        """Test NeuralNetwork with L2 regularization"""
        nn = ml.NeuralNetwork([10, 32, 16, 1], "relu", "sigmoid", ml.OptimizerType.ADAM, 0.001)
        nn.set_loss_function("binary_crossentropy")
        
        # Chiamata al metodo corretto esportato dai binding
        if hasattr(nn, 'set_regularizer'):
            nn.set_regularizer(ml.RegularizerType.L2, 0.001)
        
        nn.set_epochs(100)
        nn.set_batch_size(32)
        nn.set_verbose(False)
        nn.build(10, 1)  # MODIFICA: output_dim = 1 (binary classification)
        
        nn.fit(self.X_classification, self.y_classification)
        score = nn.score(self.X_classification, self.y_classification)
        self.assertGreater(score, 0.70)
    
    def test_neural_network_regression_with_scaler(self):
        """Test NeuralNetwork regression with StandardScaler"""
        # Scale data
        scaler = ml.StandardScaler()
        X_scaled = scaler.fit_transform(self.X_regression)
        X_scaled = np.array(X_scaled)
        
        # Scale target
        y_mean = np.mean(self.y_regression)
        y_std = np.std(self.y_regression)
        y_scaled = (self.y_regression - y_mean) / y_std
        
        nn = ml.NeuralNetwork([5, 32, 16, 1], "relu", "linear", ml.OptimizerType.ADAM, 0.001)
        nn.set_loss_function("mse")
        nn.set_epochs(150)
        nn.set_batch_size(32)
        nn.set_verbose(False)
        nn.build(5, 1)  # MODIFICA: output_dim = 1 (regression)
        
        nn.fit(X_scaled, y_scaled)
        r2 = nn.score(X_scaled, y_scaled)
        self.assertGreater(r2, 0.70)
    
    def test_logistic_regression_with_scaler(self):
        """Test LogisticRegression with StandardScaler"""
        scaler = ml.StandardScaler()
        X_scaled = scaler.fit_transform(self.X_classification)
        X_scaled = np.array(X_scaled)
        
        model = ml.LogisticRegression(learning_rate=0.1, max_iter=500, verbose=False)
        model.fit(X_scaled, self.y_classification)
        acc = model.score(X_scaled, self.y_classification)
        self.assertGreater(acc, 0.70)
    
    def test_cross_validation(self):
        """Test LinearRegression cross-validation"""
        X = np.random.randn(150, 3)
        # y come vettore 1D (shape: [150]) invece di 2D [150, 1]
        y = (2.0 * X[:, 0] + 1.5 * X[:, 1] + 0.5 + np.random.randn(150) * 0.1).ravel()
        
        scores = ml.LinearRegression.cross_val_score(X, y, cv=5)
        self.assertEqual(len(scores), 5)
        self.assertGreater(np.mean(scores), 0.80)


class TestSerialization(unittest.TestCase):
    """Integration tests for serialization"""
    
    def setUp(self):
        np.random.seed(42)
        self.X = np.random.randn(100, 5)
        # MODIFICA: y deve essere 2D [m, 1]
        self.y = (np.sum(self.X[:, :3], axis=1) > 0).astype(float).reshape(-1, 1)
        self.filename = "test_model.bin"
    
    def tearDown(self):
        if os.path.exists(self.filename):
            os.remove(self.filename)
    
    def test_neural_network_save_load(self):
        """Test saving and loading NeuralNetwork"""
        nn = ml.NeuralNetwork([5, 16, 8, 1], "relu", "sigmoid", ml.OptimizerType.ADAM, 0.001)
        nn.set_epochs(20)
        nn.set_verbose(False)
        nn.build(5, 1)  # MODIFICA: output_dim = 1
        nn.fit(self.X, self.y)
        
        # Save
        nn.save(self.filename)
        self.assertTrue(os.path.exists(self.filename))
        
        # Load
        nn_loaded = ml.NeuralNetwork()
        nn_loaded.load(self.filename)
        
        # Compare predictions
        y_pred_original = nn.predict(self.X)
        y_pred_loaded = nn_loaded.predict(self.X)
        diff = np.linalg.norm(y_pred_original - y_pred_loaded)
        self.assertLess(diff, 1e-5)
    
    def test_linear_regression_save_load(self):
        """Test saving and loading LinearRegression"""
        X = np.random.randn(100, 3)
        # MODIFICA: y deve essere 2D [m, 1]
        y = (2.0 * X[:, 0] + 1.5 * X[:, 1] + 0.5 + np.random.randn(100) * 0.1).reshape(-1, 1)
        
        model = ml.LinearRegression(learning_rate=0.01, max_iter=200)
        model.fit(X, y)
        
        # Save
        model.save(self.filename)
        self.assertTrue(os.path.exists(self.filename))
        
        # Load
        model_loaded = ml.LinearRegression()
        model_loaded.load(self.filename)
        
        # Compare predictions
        y_pred_original = model.predict(X)
        y_pred_loaded = model_loaded.predict(X)
        diff = np.linalg.norm(y_pred_original - y_pred_loaded)
        self.assertLess(diff, 1e-5)


class TestOptimizerIntegration(unittest.TestCase):
    """Integration tests for optimizers with layers"""
    
    def test_adam_training_convergence(self):
        """Test Adam optimizer converges"""
        X = np.random.randn(100, 3)
        # MODIFICA: y deve essere 2D [m, 1]
        y = (2.0 * X[:, 0] + 1.5 * X[:, 1] + 0.5).reshape(-1, 1)
        
        nn = ml.NeuralNetwork([3, 8, 1], "relu", "linear", ml.OptimizerType.ADAM, 0.01)
        nn.set_loss_function("mse")
        nn.set_epochs(200)
        nn.set_batch_size(32)
        nn.set_verbose(False)
        nn.build(3, 1)
        nn.fit(X, y)
        
        r2 = nn.score(X, y)
        self.assertGreater(r2, 0.85)
    
    def test_sgd_training_convergence(self):
        """Test SGD optimizer converges"""
        X = np.random.randn(100, 3)
        # MODIFICA: y deve essere 2D [m, 1]
        y = (X[:, 0] + X[:, 1] > 0).astype(float).reshape(-1, 1)
        
        nn = ml.NeuralNetwork([3, 8, 1], "relu", "sigmoid", ml.OptimizerType.SGD, 0.1)
        nn.set_loss_function("binary_crossentropy")
        nn.set_epochs(300)
        nn.set_batch_size(32)
        nn.set_verbose(False)
        nn.build(3, 1)  # MODIFICA: output_dim = 1
        nn.fit(X, y)
        
        score = nn.score(X, y)
        self.assertGreater(score, 0.70)


class TestLossIntegration(unittest.TestCase):
    """Integration tests for loss functions with neural network"""
    
    def test_bce_with_neural_network(self):
        """Test binary cross entropy loss"""
        X = np.random.randn(200, 5)
        # MODIFICA: y deve essere 2D [m, 1]
        y = (np.sum(X[:, :3], axis=1) > 0).astype(float).reshape(-1, 1)
        
        nn = ml.NeuralNetwork([5, 16, 8, 1], "relu", "sigmoid", ml.OptimizerType.ADAM, 0.001)
        nn.set_loss_function("binary_crossentropy")
        nn.set_epochs(100)
        nn.set_verbose(False)
        nn.build(5, 1)  # MODIFICA: output_dim = 1
        nn.fit(X, y)
        
        loss, val_loss, acc = nn.get_training_history()
        # Verifica che la loss sia diminuita tra inizio e fine
        self.assertGreater(loss[0], loss[-1])
        
        # Se la storia contiene l'accuracy verifichiamo acc[-1], altrimenti usiamo .score()
        if len(acc) > 0:
            self.assertGreater(acc[-1], 0.65)
        else:
            score = nn.score(X, y)
            self.assertGreater(score, 0.65)
    
    def test_mse_with_neural_network(self):
        """Test MSE loss"""
        X = np.random.randn(200, 5)
        # MODIFICA: y deve essere 2D [m, 1]
        y = (np.sin(X[:, 0]) + np.cos(X[:, 1]) + np.random.randn(200) * 0.05).reshape(-1, 1)
        
        nn = ml.NeuralNetwork([5, 32, 16, 1], "relu", "linear", ml.OptimizerType.ADAM, 0.001)
        nn.set_loss_function("mse")
        nn.set_epochs(150)
        nn.set_verbose(False)
        nn.build(5, 1)  # MODIFICA: output_dim = 1
        nn.fit(X, y)
        
        loss, val_loss, acc = nn.get_training_history()
        self.assertGreater(loss[0], loss[-1])
        r2 = nn.score(X, y)
        self.assertGreater(r2, 0.75)


if __name__ == "__main__":
    unittest.main()