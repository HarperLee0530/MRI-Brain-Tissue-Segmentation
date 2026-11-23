import numpy as np
import pytest
from scipy.ndimage import gaussian_filter
from src.preprocessing.smoothing import smooth
from src.preprocessing.features import local_std,construct
from src.preprocessing.noise import noise_seed,reference_intensity,add_noise

def test_physical_smoothing():
    a=np.zeros((7,7,7),dtype=np.float32); a[3,3,3]=1
    assert np.allclose(smooth(a,1,[1,2,1]),gaussian_filter(a,[1,.5,1],mode='reflect'))
    assert np.array_equal(smooth(a,0,[1,2,1]),a)
    with pytest.raises(ValueError): smooth(a,1,[1,0,1])

def test_std_against_explicit_neighborhood():
    a=np.arange(125,dtype=np.float32).reshape(5,5,5)
    assert local_std(a)[2,2,2]==pytest.approx(a[1:4,1:4,1:4].std(),rel=1e-5)
    assert np.all(local_std(np.ones((5,5,5)))==0)
    d=construct(a,'D',1,[1,1,1]); b=construct(a,'B',1,[1,1,1])
    assert np.allclose(d[...,0],b[...,0]) and np.allclose(d[...,1],local_std(b[...,0]))

def test_same_noise_across_algorithms_and_configurations():
    a=np.arange(1000,dtype=np.float32).reshape(10,10,10)
    seed=noise_seed(4043,'100_23'); ref=reference_intensity(a,np.ones_like(a,bool))
    n3=add_noise(a,.03,seed,ref); n5=add_noise(a,.05,seed,ref)
    assert np.array_equal(n3,add_noise(a,.03,seed,ref))
    assert np.array_equal(add_noise(a,0,seed,ref),a)
    assert np.allclose((n3-a)/.03,(n5-a)/.05,atol=.003)
    assert noise_seed(4043,'100_23')!=noise_seed(4043,'110_3')
