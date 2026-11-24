import numpy as np
import pytest

from reports.v5_1_downstream import error_counts


def test_full_volume_error_categories_are_separate():
    confusion = np.array([[10, 1, 2, 0], [4, 6, 2, 0], [2, 3, 8, 1], [0, 0, 0, 4]])
    assert error_counts(confusion, 4) == dict(mask_outside_fn=4, inside_mask_tissue_fn=2,
                                              other_to_tissue=3, wrong_tissue=6)


def test_mask_outside_misses_cannot_exceed_full_volume_misses():
    with pytest.raises(ValueError, match="mask-excluded"):
        error_counts(np.eye(4, dtype=int), 1)
