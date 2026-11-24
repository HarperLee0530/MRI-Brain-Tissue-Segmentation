import numpy as np

from src.data.load_data import foreground_mask
from src.v5.masks import operations, quality


def test_legacy_mask_with_anisotropic_spacing():
    image = np.zeros((35, 35, 35), dtype=np.float32)
    image[7:28, 7:28, 7:28] = 200
    image[15:20, 15:20, 15:20] = 0
    spacing = np.array([1., 2., 3.])
    candidate = list(operations(image, spacing, 4, True))[-1][1]
    assert candidate.dtype == np.bool_
    np.testing.assert_array_equal(candidate, foreground_mask(image, spacing))
    assert not np.array_equal(candidate, list(operations(image, spacing, 4, False))[-1][1])


def test_quality_counts_tissue_outside_mask():
    truth = np.array([[[0, 1, 2, 3, 3]]])
    mask = np.array([[[True, True, True, True, False]]])
    result = quality(mask, truth, [1, 1, 2])
    assert result["coverage"] == result["precision"] == result["dice"] == .75
    assert result["wm_coverage"] == .5
    assert result["fp"] == result["fn"] == 1
    assert result["volume_mm3"] == 8
