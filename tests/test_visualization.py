import numpy as np
import pytest

from visualization.brain import error_map, split_labels, tissue_channel


def test_tissue_channels_recompose_without_mutation():
    labels = np.array([[0, 1, 2], [3, 2, 1]])
    np.testing.assert_array_equal(sum(tissue_channel(labels, c) for c in (1, 2, 3)), labels)


def test_split_keeps_source_coordinates():
    left = np.arange(15).reshape(3, 5)
    right = 10 + left
    split = split_labels(left, right)
    np.testing.assert_array_equal(split[:, :2], left[:, :2])
    np.testing.assert_array_equal(split[:, 2:], right[:, 2:])


def test_gate_masks_are_disjoint_and_validate_tissue_labels():
    truth = np.array([0, 1, 2, 0, 1, 2])
    before = np.array([1, 1, 1, 2, 3, 2])
    after = np.array([0, 0, 0, 2, 3, 2])
    np.testing.assert_array_equal(error_map(truth,before,after), [1,2,3,4,5,0])
    with pytest.raises(ValueError):
        error_map(truth,before,np.ones(6))
