import struct

import numpy as np
import pytest

import ml_core as ml


def test_weighted_classification_and_round_trip(tmp_path):
    x = np.array([[0.0], [1.0]])
    y = np.array([[2.0], [7.0]])
    model = ml.GradientBoostingClassifier(n_estimators=1, max_depth=1)
    assert model.classes_.size == 0
    model.fit(x, y, sample_weight=np.array([[1.0], [3.0]]))
    expected = 1.0 / (1.0 + np.exp(-np.array([np.log(3) - 0.075, np.log(3) + 0.025])))
    proba = model.predict_proba(x)
    assert proba.shape == (2, 2)
    np.testing.assert_allclose(proba[:, 1], expected, atol=1e-12)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    np.testing.assert_array_equal(model.classes_, [2, 7])
    assert model.predict(x).shape == (2,)

    path = str(tmp_path / "model.bin")
    model.save(path)
    restored = ml.GradientBoostingClassifier()
    restored.load(path)
    np.testing.assert_array_equal(restored.predict_proba(x), proba)
    np.testing.assert_array_equal(restored.classes_, [2, 7])


def test_invalid_fit_and_load_preserve_model(tmp_path):
    x = np.array([[0.0], [1.0]])
    y = np.array([2.0, 7.0])
    model = ml.GradientBoostingClassifier(n_estimators=1)
    model.fit(x, y)
    previous = model.predict_proba(x)
    with pytest.raises(ValueError):
        model.fit(x, y, sample_weight=np.array([0.0, 1.0]))
    with pytest.raises(ValueError):
        model.set_learning_rate(0.2)
    path = tmp_path / "model.bin"
    model.save(str(path))
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(RuntimeError):
        model.load(str(path))
    np.testing.assert_array_equal(model.predict_proba(x), previous)


def test_tie_unknown_score_and_invalid_classes():
    x = np.array([[0.0], [1.0]])
    model = ml.GradientBoostingClassifier(n_estimators=1, max_depth=0)
    model.fit(x, np.array([2.0, 7.0]))
    np.testing.assert_array_equal(model.predict(x), [2.0, 2.0])
    assert model.score(x, np.array([2.0, 99.0])) == 0.5
    with pytest.raises(ValueError):
        model.fit(x, np.array([2.0, 2.0]))
    with pytest.raises(ValueError):
        model.fit(np.arange(3.0).reshape(-1, 1), np.array([2.0, 7.0, 9.0]),
                  sample_weight=np.array([1.0, 1.0, 0.0]))


def test_missing_values_and_model_type_mismatch(tmp_path):
    x = np.array([[0.0], [1.0], [np.nan], [3.0]])
    y = np.array([2.0, 2.0, 7.0, 7.0])
    model = ml.GradientBoostingClassifier(n_estimators=2, max_depth=1)
    model.fit(x, y)
    previous = model.predict_proba(x)
    restored = ml.GradientBoostingClassifier(n_estimators=2, max_depth=1)
    restored.fit(x, y)
    np.testing.assert_array_equal(restored.predict_proba(x), previous)

    path = str(tmp_path / "regressor.bin")
    ml.GradientBoostingRegressor().save(path)
    with pytest.raises(RuntimeError):
        model.load(path)
    np.testing.assert_array_equal(model.predict_proba(x), previous)


def test_missing_values_follow_learned_tree_route():
    x = np.array([[0.0], [1.0], [np.nan], [3.0]])
    model = ml.GradientBoostingClassifier(n_estimators=1, max_depth=1)
    model.fit(x, np.array([2.0, 2.0, 7.0, 7.0]))
    low, high = 1 / (1 + np.exp(0.05)), 1 / (1 + np.exp(-0.05))
    np.testing.assert_allclose(model.predict_proba(x)[:, 1], [low, low, high, high],
                               atol=1e-12)


def test_invalid_class_metadata_preserves_model(tmp_path):
    x = np.array([[0.0], [1.0]])
    y = np.array([2.0, 7.0])
    model = ml.GradientBoostingClassifier(n_estimators=1, max_depth=1)
    model.fit(x, y)
    previous = model.predict_proba(x)
    path = tmp_path / "classifier.bin"
    model.save(str(path))
    payload = bytearray(path.read_bytes())
    class_offset = 8 + struct.calcsize("=IIQdiiiBQd")
    struct.pack_into("=dd", payload, class_offset, 7.0, 2.0)
    path.write_bytes(payload)
    with pytest.raises(RuntimeError):
        model.load(str(path))
    np.testing.assert_array_equal(model.predict_proba(x), previous)
    np.testing.assert_array_equal(model.classes_, [2.0, 7.0])


def test_multiclass_residuals_and_round_trip(tmp_path):
    x = np.array([[0.0], [1.0], [2.0]])
    y = np.array([2.0, 7.0, 12.0])
    model = ml.GradientBoostingClassifier(n_estimators=1, learning_rate=0.3, max_depth=1)
    model.fit(x, y)
    assert model.n_estimators_ == 1
    np.testing.assert_array_equal(model.classes_, y)
    expected = np.exp(np.array([0.2, -0.1, -0.1]))
    expected /= expected.sum()
    np.testing.assert_allclose(model.predict_proba(x)[0], expected, atol=1e-12)
    np.testing.assert_array_equal(model.predict(x), y)
    path = tmp_path / "multiclass.bin"
    model.save(str(path))
    restored = ml.GradientBoostingClassifier()
    restored.load(str(path))
    np.testing.assert_array_equal(restored.predict_proba(x), model.predict_proba(x))
    np.testing.assert_array_equal(restored.classes_, y)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(RuntimeError):
        restored.load(str(path))
    np.testing.assert_array_equal(restored.predict_proba(x), model.predict_proba(x))
    with pytest.raises(ValueError):
        restored.fit(x, y, sample_weight=np.array([1.0, 1.0, 0.0]))
    np.testing.assert_array_equal(restored.predict_proba(x), model.predict_proba(x))


def test_multiclass_early_stopping_zero_and_categories(tmp_path):
    x = np.array([[0.0], [1.0], [2.0]])
    y = np.array([2.0, 7.0, 12.0])
    model = ml.GradientBoostingClassifier(
        n_estimators=5, n_iter_no_change=2, categorical_features=[0], max_depth=1
    )
    model.fit(x, y, X_val=x, y_val=np.roll(y, 1))
    assert model.n_estimators_ == 0
    np.testing.assert_allclose(model.predict_proba(x), np.full((3, 3), 1.0 / 3.0))
    path = tmp_path / "multiclass-zero.bin"
    model.save(str(path))
    restored = ml.GradientBoostingClassifier()
    restored.load(str(path))
    assert restored.n_estimators_ == 0
    assert restored.categorical_features == [0]
    np.testing.assert_array_equal(restored.predict_proba(x), model.predict_proba(x))
    with pytest.raises(ValueError):
        restored.fit(x, y, X_val=x, y_val=np.array([2.0, 7.0, 99.0]))


def test_multiclass_weighted_prior_and_ties():
    x = np.zeros((3, 1))
    y = np.array([12.0, 2.0, 7.0])
    model = ml.GradientBoostingClassifier(n_estimators=1, max_depth=0)
    model.fit(x, y, sample_weight=np.array([3.0, 1.0, 2.0]))
    np.testing.assert_array_equal(model.classes_, [2.0, 7.0, 12.0])
    np.testing.assert_allclose(model.predict_proba(x), np.tile([1/6, 2/6, 3/6], (3, 1)))
    np.testing.assert_array_equal(model.predict(x), [12.0] * 3)
    model.fit(x, y)
    np.testing.assert_array_equal(model.predict(x), [2.0] * 3)
