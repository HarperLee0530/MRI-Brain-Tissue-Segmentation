import numpy as np
from diagnostics.bottleneck import oracle_matrices, distance_to_exterior, overlap
from src.v2.metrics import from_confusion


def test_mask_oracle_and_forced_matrices_conserve_volume():
    y = np.array([0, 0, 1, 1, 2, 3])
    mask = np.array([True, False, True, False, True, True])
    a, b, cases = oracle_matrices(y, mask)
    assert a.tolist() == [1, 1, 1, 1] and b.tolist() == [1, 1, 0, 0]
    allowed = from_confusion(cases["oracle_allow_other"])
    assert allowed["CSF_f1"] == 2/3 and allowed["background_false_positives"] == 0
    for name, cm in cases.items():
        assert cm.sum() == 6
        if name.startswith("forced"):
            assert cm[0,1:].sum() == 1


def test_physical_depth_and_diagnostic_overlap():
    mask = np.ones((5, 5, 5), bool)
    d = distance_to_exterior(mask, (1, 2, 3))
    assert d[0, 2, 2] == 1 and d[2, 0, 2] == 2 and d[2, 2, 2] == 3
    report = overlap(np.array([0, 0, 1, 1]), np.array([0, 0, 1, 1]))
    assert report["overlap"] == 0 and report["separability"] == 1

