import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from src.v2.methods import features, specification
from src.v2.metrics import evaluate
from v3.methods import Spec, build_features, decide, fit_scale, sample_indices, scale_features
from v3.run import partition


def test_sampling_keeps_actual_budget_and_caps_shortage():
    mask = np.ones((2, 5, 10), bool)
    y = np.repeat([0, 1, 2, 3], [10, 2, 43, 45]).reshape(mask.shape)
    original = sample_indices(mask, y, 40, 9)
    selected = sample_indices(mask, y, 40, 9, .15)
    assert len(original) == len(selected) == len(np.unique(selected))
    assert (y.ravel()[selected] == 1).sum() == 2
    assert (y.ravel()[selected] > 0).all()
    np.testing.assert_array_equal(selected, sample_indices(mask, y, 40, 9, .15))


def test_spatial_identity_and_combined_layout():
    x = np.arange(120, dtype=np.float32).reshape(4, 5, 6)
    mask = x > 4
    spacing = np.array([.9, 2., 1.1])
    legacy = features(x, mask, spacing, specification("spatial"))[mask]
    a = build_features(x, mask, spacing, Spec(), 1.5)
    np.testing.assert_array_equal(a, legacy)
    scaler, z = fit_scale(a, 1)
    np.testing.assert_array_equal(z, StandardScaler().fit_transform(legacy))
    half = scale_features(scaler, a, .5)
    np.testing.assert_array_equal(half[:, 1:4], z[:, 1:4] / 2)
    np.testing.assert_array_equal(half[:, 0], z[:, 0])
    fused = build_features(x, mask, spacing, Spec(("mean", "std")), 1.5)
    assert fused.shape == (mask.sum(), 6)
    np.testing.assert_array_equal(fused[:, :4], legacy)


def test_rejection_ties_strict_boundary_and_zero_distance():
    y = np.array([[1, 2, 2, 2]])
    d = np.array([[0., 1., 1., 0.]])
    a = decide(y, d, [None, .5, .6], weighted=True)
    assert (a[None][0], a[.5][0], a[.6][0]) == (1, 1, 0)
    assert decide(np.array([[2, 1, 1]]), np.array([[0., 1., 1.]]), [.8], weighted=True)[.8][0] == 2


def test_isolation_and_full_confusion():
    fold = {"train": ["a", "b", "c", "d"], "test": ["e"], "fold": 0}
    tr, val = partition(fold, 17)
    assert not set(tr) & set(val) and set(tr + val) == set(fold["train"])
    with pytest.raises(ValueError):
        partition(dict(fold, test=["a"]), 17)
    m = evaluate(np.array([0, 1, 2, 3]), np.array([1, 0, 2, 3]))
    assert m["background_false_positives"] == 1
    assert m["CSF_fp"] == m["CSF_fn"] == 1
    assert m["macro_f1"] == pytest.approx(2/3)

