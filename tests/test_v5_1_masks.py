from dataclasses import replace

import numpy as np

from src.v5.masks import operations
from src.v5_1.masks import Recipe, ellipsoid, finish, prefix


def test_original_stages_match_v5():
    image = np.zeros((35, 36, 37), np.float32)
    image[5:-5, 5:-5, 5:-5] = 100
    image[15:19, 15:19, 15:19] = 0
    spacing = np.array([1., 1.5, 2.5])
    first = list(prefix(image, spacing, Recipe()))
    stages = first + list(finish(first[-1][1], spacing, Recipe()))
    for (name, mask), (expected_name, expected) in zip(stages, operations(image, spacing, 4, True), strict=True):
        assert name == expected_name
        assert mask.shape == image.shape and mask.dtype == bool
        np.testing.assert_array_equal(mask, expected)


def test_disabled_steps_leave_3d_fill_active():
    mask = np.zeros((9, 9, 9), bool)
    mask[1:-1, 1:-1, 1:-1] = True
    mask[4, 4, 4] = False
    recipe = replace(Recipe(), closing_radius_mm=0, enable_slice_fill=False)
    closed, planar, filled = (m for _, m in finish(mask, [1, 1, 2], recipe))
    assert closed is mask and planar is mask
    assert filled.sum() == mask.sum() + 1


def test_physical_ellipsoid_respects_spacing():
    footprint = ellipsoid(4, [1, 2, 4])
    assert footprint.shape == (9, 5, 3)
    assert footprint[8, 2, 1] and footprint[4, 4, 1] and footprint[4, 2, 2]
    assert not footprint[5, 2, 2]
