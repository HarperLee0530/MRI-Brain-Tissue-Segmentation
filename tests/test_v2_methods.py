import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier
from src.v2.methods import normalize,physical_window,features,specification,coordinates,sample

def test_observed_image_normalization_without_labels():
    x=np.arange(125,dtype=np.float32).reshape(5,5,5); mask=x>20
    n=normalize(x,mask,'zscore'); assert abs(n[mask].mean())<1e-6 and n[mask].std()==pytest.approx(1)
    assert np.isfinite(normalize(np.ones_like(x),mask,'zscore')).all()

def test_sampling_budget_and_csf_balance():
    y=np.zeros((10,10,10),np.uint8); y.ravel()[:10]=1; y.ravel()[10:300]=2; y.ravel()[300:800]=3
    mask=np.ones_like(y,bool)
    a=sample(mask,y,90,'balanced',4043)
    assert len(a)<=90 and np.count_nonzero(y.ravel()[a]==1)==10
    assert np.array_equal(a,sample(mask,y,90,'balanced',4043))
    o=sample(mask,y,90,'other',4043); assert set(y.ravel()[o])=={0,1,2,3}

def test_physical_gradient_and_neighborhood():
    assert physical_window(1.5,[1,3,1])==(5,3,5)
    x=np.indices((7,7,7))[0].astype(np.float32)*2
    f=features(x,np.ones_like(x,bool),[2,1,1],specification('gradient'))
    assert np.allclose(f[...,1],1)

def test_relative_spatial_coordinates():
    mask=np.ones((7,5,3),bool); xyz=coordinates(mask.shape,mask,np.array([1,3,1]))
    assert np.allclose([a[3,2,1] for a in xyz],0)
    assert xyz[0][-1,2,1]>xyz[0][0,2,1] and xyz[1][3,-1,1]>xyz[1][3,0,1]

def test_weighted_knn_zero_distance_and_other():
    m=KNeighborsClassifier(3,weights='distance').fit([[0],[0],[10],[20]],[0,0,1,2])
    assert m.predict([[0]])[0]==0
