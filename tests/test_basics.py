import numpy as np
import pandas as pd
import pytest
from src.data.load_data import decode_labels,foreground_mask
from src.data.splits import make_folds,inner_split
from src.evaluation.metrics import evaluate,f1_drop,summarize,timed
from src.models.kmeans_model import TissueKMeans
from src.models.knn_model import TissueKNN
from src.preprocessing.normalize import fit_scaler

def test_labels_follow_readme():
    assert decode_labels([0,128.003845,192.001892,254]).tolist()==[0,1,2,3]
    with pytest.raises(ValueError): decode_labels([16513,24769,32767])

def test_subject_split_no_leakage():
    folds=make_folds([str(i) for i in range(20)])
    assert folds==make_folds([str(i) for i in range(20)])
    tests=[]
    for f in folds:
        assert len(f['train'])==16 and len(f['test'])==4
        a,b=inner_split(f['train'])
        assert not set(a)&set(b) and not (set(a)|set(b))&set(f['test'])
        tests.extend(f['test'])
    assert len(set(tests))==20

def test_metrics_hand_calculation_and_misses():
    m=evaluate([0,1,1,2,3],[3,1,2,2,0])
    assert m['confusion_matrix']==[[1,1,0],[0,1,0],[0,0,0]]
    assert m['missed_tissue']==[0,0,1]
    assert m['CSF_precision']==1 and m['CSF_recall']==.5
    assert m['GM_precision']==.5 and m['GM_recall']==1
    assert m['macro_f1']==pytest.approx(4/9)
    assert m['normalized_confusion_matrix'][0]==[.5,.5,0]
    assert f1_drop(.8,.6)==pytest.approx(.2)
    with pytest.raises(ValueError): evaluate([0],[0])
    with pytest.raises(ValueError): evaluate([1],[4])

def test_summary_and_timer():
    a=evaluate([1,2,3],[1,2,3]); b=evaluate([1,2,3],[2,3,1])
    t=summarize(pd.DataFrame([dict(group='x',**a),dict(group='x',**b)]),['group'])
    assert t.loc['x',('macro_f1','mean')]==.5
    assert t.loc['x',('macro_f1','std')]==pytest.approx(np.sqrt(.5))
    elapsed={}
    with timed(elapsed,'seconds'): pass
    assert elapsed['seconds']>=0

def test_models_training_mapping_and_batches():
    x=np.repeat([[0.],[10.],[20.]],10,axis=0); y=np.repeat([3,1,2],10)
    for model in (TissueKMeans(),TissueKNN(3)):
        model.fit(x,y)
        assert np.array_equal(model.predict(x,7),y)
        assert np.array_equal(model.predict(x,7),model.predict(x,100))

def test_scaler_train_only_and_mask_no_label_argument():
    s=fit_scaler([[0],[2]])
    assert s.mean_[0]==1
    s.transform([[100]])
    assert s.mean_[0]==1
    x=np.zeros((5,5,5)); x[1:4,1:4,1:4]=1
    assert foreground_mask(x).sum()==27
