import joblib
import numpy as np
import pytest

from v4.gate import (assess, binary_labels, combine, confusion_by_votes, evaluate,
                     evaluate_vote_table, fit_gate, sample_labels, training_plan, vote_counts)
from v4.run import choose, splits


def test_sampling_and_binary_labels():
    y=np.array([0]*8+[1]*5+[2]*4+[3]*3)
    np.testing.assert_array_equal(binary_labels(np.arange(4)),[0,1,1,1])
    expected=sample_labels(y,14,31,"balanced")
    assert len(expected)==len(np.unique(expected))==14
    assert (y[expected]==0).sum()==7
    np.testing.assert_array_equal(expected,sample_labels(y,14,31,"balanced"))
    assert len(sample_labels(y,14,31,"natural"))==14
    assert len(sample_labels(y[:8],15,31,"balanced"))==8


class Bank:
    def __init__(self):
        self.data=np.arange(72,dtype=np.float32).reshape(12,6)
        self.labels=np.array([0,0,0,0,1,1,2,2,3,3,0,1])
        self.mask=np.ones(12,bool)

    def subject(self,sid):
        y=self.labels if sid!="empty" else np.array([],dtype=np.uint8)
        return None,y,None,self.mask if sid!="empty" else np.zeros(0,bool)

    def channels(self,sid,norm,noise):
        return self.data + (500 if sid=="validation" else 0),0.


def test_training_scalers_equal_plans_and_saved_reproducibility(tmp_path):
    bank=Bank()
    plan=training_plan(bank,["train"],10,7,"balanced")
    a=fit_gate(bank,plan,"G1",5)
    b=fit_gate(bank,plan,"G2",5)
    assert len(a[1]._y)==len(b[1]._y)==10
    np.testing.assert_array_equal(a[1]._y,b[1]._y)
    np.testing.assert_allclose(a[0].mean_,bank.data[plan["train"][0]][:,[0,4,5]].mean(0))
    assert np.max(b[0].mean_)<100
    path=tmp_path/"model.joblib"
    joblib.dump(a,path)
    before=vote_counts(bank,"validation","G1",0.,a,[1,3,5],4)
    after=vote_counts(bank,"validation","G1",0.,joblib.load(path),[1,3,5],8)
    for k in before:
        np.testing.assert_array_equal(before[k],after[k])
    assert vote_counts(bank,"empty","G1",0.,a,[1],4)[1].size==0
    zero=vote_counts(bank,"train","G1",0.,a,[1],3)[1]
    np.testing.assert_array_equal(zero[plan["train"][0]],plan["train"][1])


def test_gate_threshold_identity_oracle_votes_and_full_evaluation():
    y=np.array([0,1,2,3,2],dtype=np.uint8)
    p=np.array([2,1,2,3,0],dtype=np.uint8)
    mask=p>0
    votes=np.array([0,2,1,2],dtype=np.uint8)
    np.testing.assert_array_equal(combine(p,mask),p)
    gated=combine(p,mask,votes,5,.4)
    np.testing.assert_array_equal(gated,[0,1,0,3,0])
    actual=evaluate(y,gated,p,mask)
    assert actual["rejected_Other"]==actual["rejected_GM"]==1
    assert actual["background_false_positives"]==0
    assert actual["GM_fn"]==2
    fixed=np.zeros((4,4),int);fixed[2,0]=1
    cm=evaluate_vote_table(fixed,confusion_by_votes(y[mask],p[mask],votes,5),5,.4)
    np.testing.assert_array_equal(cm,actual["confusion_matrix_4"])


def test_splits_recall_guardrail_and_disabled_fallback():
    fold={"fold":0,"train":[str(i) for i in range(16)],"test":["outside"]}
    train,val,a,b=splits(fold,{"seed":4043},"full")
    assert set(a+b)==set(train) and not set(train)&set(val)
    with pytest.raises(ValueError):
        splits(dict(fold,test=["1"]),{"seed":4043},"full")
    baseline=dict(macro_f1=.60,CSF_recall=.60,GM_recall=.80,WM_recall=.80,tissue_recall=.98)
    reject=dict(baseline,macro_f1=.70,CSF_recall=.57)
    assert assess(reject,baseline,.02)[1]==["CSF_recall"]
    trials=[dict(spec={"group":g},mean=reject) for g in ("G1","G2")]
    assert choose(trials,baseline,.02)[1] is None
    trials.append(dict(spec={"group":"G1"},mean=dict(baseline,macro_f1=.62,CSF_recall=.58)))
    assert choose(trials,baseline,.02)[1]=={"group":"G1"}

