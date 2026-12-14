import struct

import numpy as np
import pytest

import ml_core as ml


def test_weighted_fit_and_round_trip(tmp_path):
    x = np.array([[0.0], [1.0]])
    y = np.array([[0.0], [2.0]])
    model = ml.GradientBoostingRegressor(n_estimators=1, max_depth=1)
    model.fit(x, y, sample_weight=np.array([[1.0], [3.0]]))
    np.testing.assert_allclose(model.predict(x), [1.35, 1.55], atol=1e-12)
    assert model.predict(x).shape == (2,)
    assert model.get_learning_rate() == 0.1
    with pytest.raises(ValueError):
        model.set_learning_rate(0.2)

    path = str(tmp_path / "model.bin")
    model.save(path)
    restored = ml.GradientBoostingRegressor()
    restored.load(path)
    np.testing.assert_array_equal(restored.predict(x), model.predict(x))


def test_invalid_input_does_not_replace_fit():
    x = np.array([[0.0], [1.0]])
    y = np.array([0.0, 2.0])
    model = ml.GradientBoostingRegressor(n_estimators=1)
    model.fit(x, y)
    previous = model.predict(x)
    with pytest.raises(ValueError):
        model.fit(x, y, sample_weight=np.zeros(2))
    np.testing.assert_array_equal(model.predict(x), previous)


def test_missing_values_round_trip_and_refit(tmp_path):
    x = np.array([[0.0], [1.0], [np.nan], [3.0]])
    y = np.array([0.0, 0.0, 2.0, 2.0])
    model = ml.GradientBoostingRegressor(n_estimators=3, max_depth=1)
    model.fit(x, y)
    predictions = model.predict(x)
    path = tmp_path / "model.bin"
    model.save(str(path))
    restored = ml.GradientBoostingRegressor()
    restored.load(str(path))
    np.testing.assert_array_equal(restored.predict(x), predictions)
    restored.fit(x, y)
    np.testing.assert_array_equal(restored.predict(x), predictions)
    assert restored.score(x, y[:, None]) == pytest.approx(model.score(x, y))


def test_missing_values_follow_learned_tree_route():
    x = np.array([[0.0], [1.0], [np.nan], [3.0]])
    model = ml.GradientBoostingRegressor(n_estimators=1, max_depth=1)
    model.fit(x, np.array([0.0, 0.0, 2.0, 2.0]))
    np.testing.assert_allclose(model.predict(x), [0.9, 0.9, 1.1, 1.1], atol=1e-12)


@pytest.mark.parametrize("count", [0, -1])
def test_rejects_nonpositive_estimator_count(count):
    with pytest.raises((ValueError, OverflowError)):
        ml.GradientBoostingRegressor(n_estimators=count)


def test_rejects_bad_shapes_and_nonfinite_data():
    model = ml.GradientBoostingRegressor(n_estimators=1)
    x = np.array([[0.0], [1.0]])
    y = np.array([0.0, 2.0])
    with pytest.raises(ValueError):
        model.fit(x, np.ones((2, 2)))
    with pytest.raises(ValueError):
        model.fit(np.array([[np.inf], [1.0]]), y)
    with pytest.raises(ValueError):
        model.fit(x, np.array([0.0, np.nan]))


def test_zero_weight_rows_still_count_toward_leaf_size():
    x = np.arange(4.0).reshape(-1, 1)
    y = np.array([0.0, 10.0, 2.0, 10.0])
    model = ml.GradientBoostingRegressor(n_estimators=1, max_depth=1, min_samples_leaf=2)
    model.fit(x, y, sample_weight=np.array([1.0, 0.0, 1.0, 0.0]))
    np.testing.assert_allclose(model.predict(x), [0.9, 0.9, 1.1, 1.1], atol=1e-12)
    model.fit(x[[0, 2]], y[[0, 2]])
    np.testing.assert_allclose(model.predict(x), [1.0] * 4, atol=1e-12)


def test_nested_tree_parameter_corruption_preserves_model(tmp_path):
    x = np.array([[0.0], [1.0]])
    y = np.array([0.0, 2.0])
    model = ml.GradientBoostingRegressor(n_estimators=1, max_depth=1)
    model.fit(x, y)
    previous = model.predict(x)
    path = tmp_path / "model.bin"
    model.save(str(path))
    payload = bytearray(path.read_bytes())
    # Common file header, booster header, then the nested tree marker and version.
    tree_depth_offset = 8 + struct.calcsize("=IIQdiiiBQdQ") + 8
    struct.pack_into("=i", payload, tree_depth_offset, 2)
    path.write_bytes(payload)
    with pytest.raises(RuntimeError, match="Inconsistent gradient boosting tree"):
        model.load(str(path))
    np.testing.assert_array_equal(model.predict(x), previous)


def test_prediction_accumulation_overflow_is_rejected(tmp_path):
    x = np.ones((2, 1))
    model = ml.GradientBoostingRegressor(n_estimators=1, learning_rate=1.0, max_depth=0)
    model.fit(x, np.zeros(2))
    path = tmp_path / "large.bin"
    model.save(str(path))
    payload = bytearray(path.read_bytes())
    initial_offset = 8 + struct.calcsize("=IIQdiiiBQ")
    tree_offset = 8 + struct.calcsize("=IIQdiiiBQdQ")
    leaf_value_offset = tree_offset + struct.calcsize("=IIiiiddQQQBBQQQBBqd")
    struct.pack_into("=d", payload, initial_offset, np.finfo(float).max)
    struct.pack_into("=d", payload, leaf_value_offset, np.finfo(float).max)
    path.write_bytes(payload)
    model.load(str(path))
    with pytest.raises(ValueError, match="prediction"):
        model.predict(x)
