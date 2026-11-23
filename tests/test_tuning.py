import numpy as np
from src.experiments import runner

def test_tuning_never_receives_outer_test_subject(monkeypatch):
    calls=[]
    class Scaler:
        def transform(self,x): return x
    class Model:
        def predict(self,x): return np.ones(len(x),dtype=np.uint8)
    def fit(ids,*args):
        calls.append(('fit',set(ids)))
        return Scaler(),Model(),{}
    def load(subject):
        calls.append(('validation',{subject}))
        return np.ones((3,3,3),np.float32),np.ones((3,3,3),np.uint8),np.ones(3)
    monkeypatch.setattr(runner,'fit_model',fit)
    monkeypatch.setattr(runner,'load_subject',load)
    ids=['train1','train2','train3','train4']
    best,meta=runner.tune(ids,'KNN','A',{'knn_neighbors':[3,5],'validation_voxels_per_subject':5},4043)
    assert not set(meta['inner_train'])&set(meta['validation_subjects'])
    assert all(s<=set(ids) for _,s in calls)
    assert best['k']==3
