import numpy as np
import pytest
from src.v2.metrics import evaluate,from_confusion

def test_manual_four_class_confusion():
    m=evaluate([0,0,1,1,2,2,3,3],[0,1,1,0,2,3,3,2])
    assert m['confusion_matrix_4']==[[1,1,0,0],[1,1,0,0],[0,0,1,1],[0,0,1,1]]
    assert m['macro_f1']==pytest.approx(.5)
    assert m['CSF_tp']==1 and m['CSF_fp']==1 and m['CSF_fn']==1
    assert m['background_false_positive_rate']==.5
    assert m['predicted_tissue_contamination']==pytest.approx(1/6)
    assert m['tissue_only_macro_f1']==pytest.approx((2/3+.5+.5)/3)

@pytest.mark.parametrize('truth,pred,expected',[([0,1,2,3],[0,1,2,3],1),([0,1,2,3],[0,0,0,0],0),([0,0],[1,2],0),([0,0],[0,0],0),([1,2,3],[1,1,1],1/6)])
def test_missing_classes_and_zero_division(truth,pred,expected):
    m=evaluate(truth,pred); assert m['macro_f1']==pytest.approx(expected)
    assert np.isfinite(m['macro_f1'])

def test_shape_rejection():
    with pytest.raises(ValueError): evaluate(np.zeros((2,2)),np.zeros(4))
    with pytest.raises(ValueError): evaluate([4],[0])
    with pytest.raises(ValueError): from_confusion(np.zeros((4,4),int))
