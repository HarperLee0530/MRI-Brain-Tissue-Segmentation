import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from src.v2 import experiment

def test_full_volume_scoring_includes_other_and_outside_mask(monkeypatch):
    image=np.ones((3,3,3),np.float32); y=np.zeros_like(image,np.uint8); y[1,1,1]=1
    mask=np.zeros_like(y,bool); mask[1,:,:]=True
    monkeypatch.setattr(experiment,'load_subject',lambda sid:(image,y,np.ones(3)))
    monkeypatch.setattr(experiment,'foreground_mask',lambda x,s:mask)
    monkeypatch.setattr(experiment,'candidate',lambda x,s,r:mask)
    monkeypatch.setattr(experiment,'features',lambda *a,**k:image[...,None])
    class Scaler:
        def transform(self,x): return x
    model=KNeighborsClassifier(1).fit([[1.]],[1])
    spec=dict(experiment.specification('baseline'),algorithm='KNN')
    scores,_,_,_=experiment.score_subject('test',spec,0,Scaler(),model,[1],5)
    m=scores[1]
    assert m['valid_volume_voxels']==27 and m['background_false_positives']==8
    assert m['CSF_tp']==1 and m['CSF_fp']==8
    assert m['macro_f1']==(2/10)/3
