"""Replay original choices and select thresholds without reading outer outcomes."""
from copy import deepcopy
from math import isclose, isfinite
import numpy as np

from v4.gate import rejected_votes
from v4.run import average, choose

RECALLS = ("CSF_recall","GM_recall","WM_recall","tissue_recall")


def boundary(k, threshold):
    """Largest rejected vote count. Disabled is represented by -1."""
    if threshold is None:
        return -1
    counts=np.flatnonzero(rejected_votes(np.arange(k+1),k,threshold))
    return int(counts.max()) if len(counts) else -1


def replay_original(record):
    subjects=set(record["validation"])
    catalog=deepcopy(record["trials"])
    for trial in [record["disabled"],*catalog]:
        if set(trial["subjects"])!=subjects:
            raise ValueError("Incomplete inner subject evidence")
        means=average(trial["subjects"])
        if not all(isclose(val,trial["mean"][key],abs_tol=1e-12,rel_tol=0) for key,val in means.items()):
            raise ValueError("Inner aggregate differs from per-subject evidence")
    _groups, final=choose(catalog,record["disabled"]["mean"],.02)
    if final!=record["G3"] or _groups!=record["groups"]:
        raise ValueError("V4 replay disagrees with the archived choices")
    return final


def recall_losses(base, candidate, support):
    if set(base)!=set(candidate) or set(base)!=set(support):
        raise ValueError("Recall evidence has a different validation population")
    by_subject={}
    missing=[]
    for sid in base:
        by_subject[sid]={}
        for metric in RECALLS:
            outcomes=(base[sid].get(metric),candidate[sid].get(metric))
            valid=(support[sid][metric]>0 and all(v is not None and isfinite(v) for v in outcomes))
            by_subject[sid][metric]=outcomes[0]-outcomes[1] if valid else None
            if not valid:
                missing.append(f"undefined:{sid}:{metric}")
    def summarize(metric, aggregate):
        values=[d[metric] for d in by_subject.values()]
        return aggregate(values) if values and all(v is not None for v in values) else None
    means={m:summarize(m,lambda x:sum(x)/len(x)) for m in RECALLS}
    worst={m:summarize(m,max) for m in RECALLS}
    return dict(by_subject=by_subject,mean_loss=means,worst_loss=worst,undefined=missing)


def decisions(record, support, config):
    previous=replay_original(record)
    base=record["disabled"]
    off=dict(spec=None,inner_macro=base["mean"]["macro_f1"],gain=0.,max_rejected_votes=-1,
             equivalents=[None],reasons=[],**recall_losses(base["subjects"],base["subjects"],support))
    if previous is None:
        return dict(old=off,new=off,candidates=[off],reason="V4 gate disabled; identity preserved")
    choices=[]
    accepted_boundaries={}
    for t in config["thresholds"]:
        spec=dict(previous,threshold=t)
        matches=[trial for trial in record["trials"] if trial["spec"]==spec]
        if len(matches)!=1:
            raise ValueError(f"Expected one archived candidate {spec}")
        trial=matches[0]
        losses=recall_losses(base["subjects"],trial["subjects"],support)
        reasons=list(losses["undefined"])
        for m,val in losses["mean_loss"].items():
            if val is not None and val>config["mean_tolerance"]+1e-12:
                reasons.append("mean:"+m)
        for m,val in losses["worst_loss"].items():
            if val is not None and val>config["subject_tolerance"]+1e-12:
                reasons.append("subject:"+m)
        gain=trial["mean"]["macro_f1"]-base["mean"]["macro_f1"]
        if gain<=1e-12:
            reasons.append("no strictly positive Macro-F1 gain")
        cut=boundary(spec["k"],t)
        result=dict(spec=spec,inner_macro=trial["mean"]["macro_f1"],gain=gain,
                    max_rejected_votes=cut,equivalents=[t],reasons=reasons,**losses)
        if cut in accepted_boundaries:
            first=accepted_boundaries[cut]
            if trial["subjects"]!=first["evidence"]:
                raise ValueError("Equivalent vote boundaries disagree in stored validation evidence")
            first["row"]["equivalents"].append(t)
            if spec==previous:
                first["row"]["spec"]=spec
        else:
            accepted_boundaries[cut]=dict(row=result,evidence=trial["subjects"])
            choices.append(result)
        if spec==previous:
            old=result
    eligible=[c for c in choices if not c["reasons"]]
    pick=max(eligible,key=lambda c:(c["inner_macro"],-c["max_rejected_votes"])) if eligible else off
    return dict(old=old,new=pick,candidates=[off,*choices],
                reason="highest feasible inner Macro-F1" if eligible else "no enabled candidate passed")

