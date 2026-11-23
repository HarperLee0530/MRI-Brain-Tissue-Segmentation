import numpy as np
from src.data.load_data import foreground_mask

def test_mri_only_component_excludes_separate_noise():
    x=np.zeros((40,40,40),np.float32)
    x[12:28,12:28,12:28]=100
    x[3:5,3:5,3:5]=200
    m=foreground_mask(x)
    assert m[20,20,20] and not m[3,3,3] and not m[0,0,0]
    assert np.array_equal(m,foreground_mask(x.copy()))
