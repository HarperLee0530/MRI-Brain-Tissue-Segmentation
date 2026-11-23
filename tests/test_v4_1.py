from pathlib import Path

import numpy as np
import pytest

from src.v2.metrics import confusion
from v3.run import read
from v4.gate import combine, evaluate, rejected_votes
from v4_1.selection import RECALLS,boundary,decisions,replay_original

CONFIG={"thresholds":[.15,.25,.35,.50],"mean_tolerance":.01,"subject_tolerance":.05}
REFERENCE=Path("results/v4/full/938375f4829c/selection")


@pytest.mark.parametrize("fold,threshold",[(0,.15),(1,None),(2,.25),(3,.50),(4,.35)])
def test_original_replay_and_no_outer_evidence(fold,threshold):
    plan=read(REFERENCE/f"f{fold}.json")
    expected=replay_original(plan)
    assert (expected["threshold"] if expected else None)==threshold
    supports={sid:{r:20 for r in RECALLS} for sid in plan["validation"]}
    a=decisions(plan,supports,CONFIG)
    plan["test"]=["changed-metadata"]
    assert decisions(plan,supports,CONFIG)==a
    if a["new"]["spec"]:
        assert all(x<=.01+1e-12 for x in a["new"]["mean_loss"].values())
        assert all(x<=.05+1e-12 for x in a["new"]["worst_loss"].values())


def simulated(drops):
    scores={}
    for i,delta in enumerate(drops):
        scores[str(i)]={"macro_f1":.55,**{r:.8 for r in RECALLS}}
    base={"subjects":scores,"mean":dict(macro_f1=.55,**{r:.8 for r in RECALLS})}
    trials=[]
    for g in ("G1","G2"):
        for t in CONFIG["thresholds"]:
            spec=dict(group=g,sampling="natural",k=5,threshold=t)
            values={i:dict(v,macro_f1=.60 if g=="G2" else .58,CSF_recall=.8-delta)
                    for (i,v),delta in zip(scores.items(),drops)}
            mean=dict(base["mean"],macro_f1=.60 if g=="G2" else .58,
                      CSF_recall=np.mean([v["CSF_recall"] for v in values.values()]))
            trials.append(dict(spec=spec,subjects=values,mean=mean))
    groups={g:dict(group=g,sampling="natural",k=5,threshold=.15) for g in ("G1","G2")}
    return dict(validation=list(scores),disabled=base,trials=trials,groups=groups,G3=groups["G2"])


def test_mean_guardrail_and_disabled():
    r=simulated([.011]*6)
    s={i:{m:10 for m in RECALLS} for i in r["validation"]}
    result=decisions(r,s,CONFIG)
    assert result["new"]["spec"] is None
    assert "mean:CSF_recall" in result["candidates"][1]["reasons"]


def test_worst_subject_and_undefined_class_fail_closed():
    r=simulated([.054,0,0,0,0,0])
    s={i:{m:10 for m in RECALLS} for i in r["validation"]}
    result=decisions(r,s,CONFIG)
    assert result["new"]["spec"] is None
    assert "subject:CSF_recall" in result["candidates"][1]["reasons"]
    assert "mean:CSF_recall" not in result["candidates"][1]["reasons"]
    s["0"]["CSF_recall"]=0
    result=decisions(r,s,CONFIG)
    assert result["new"]["spec"] is None and result["new"]["mean_loss"]["CSF_recall"] is None
    assert "undefined:0:CSF_recall" in result["candidates"][1]["reasons"]


def test_discrete_equivalence_and_monotonicity():
    assert [boundary(5,t) for t in CONFIG["thresholds"]]==[0,1,1,2]
    low=rejected_votes(np.arange(6),5,.25)
    np.testing.assert_array_equal(low,rejected_votes(np.arange(6),5,.35))
    assert (low<=rejected_votes(np.arange(6),5,.5)).all()


def test_frozen_baselines_and_saved_prediction(tmp_path):
    y=np.array([0,1,2,3,3],dtype=np.uint8)
    base=np.array([2,1,2,3,0],dtype=np.uint8)
    mask=base>0
    p=combine(base,mask,np.array([0,1,3,4]),5,.25)
    np.testing.assert_array_equal(combine(base,mask),base)
    assert p.tolist()==[0,0,2,3,0]
    path=tmp_path/"saved.npz"
    np.savez_compressed(path,prediction=p)
    with np.load(path) as pack:
        m=evaluate(y,pack["prediction"],base,mask)
    np.testing.assert_array_equal(m["confusion_matrix_4"],confusion(y,p))
    assert m["rejected_Other"]==m["rejected_CSF"]==1

