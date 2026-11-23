"""Binary KNN gate with matched sampling and a fixed rejection policy."""
from dataclasses import dataclass

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from src.preprocessing.noise import noise_seed
from src.v2.metrics import confusion, from_confusion


@dataclass(frozen=True)
class GateSpec:
    group: str
    sampling: str
    k: int
    threshold: float


def binary_labels(labels):
    labels = np.asarray(labels)
    if not np.isin(labels,[0,1,2,3]).all():
        raise ValueError("Expected IBSR label codes 0–3")
    return (labels > 0).astype(np.uint8)


def sample_labels(labels, budget, seed, policy):
    """Return positions within the mask without replacement or invented samples."""
    labels = binary_labels(labels)
    n = min(budget,len(labels))
    rng = np.random.default_rng(seed)
    if policy == "natural":
        return np.sort(rng.choice(len(labels),n,replace=False))
    if policy != "balanced":
        raise ValueError(f"Unknown gate sampling policy: {policy}")
    other = np.flatnonzero(labels==0)
    tissue = np.flatnonzero(labels==1)
    n_other = min(len(other),max(n-len(tissue),n//2))
    return np.sort(np.r_[rng.choice(other,n_other,replace=False),
                          rng.choice(tissue,n-n_other,replace=False)])


def channels(matrix, group):
    if matrix.ndim != 2 or matrix.shape[1] != 6:
        raise ValueError("Expected gray, X, Y, Z, local mean, local Std")
    if group=="G1":
        return matrix[:,[0,4,5]]
    if group=="G2":
        return matrix[:,[0,4,5,1,2,3]]
    raise ValueError(group)


def training_plan(bank, ids, budget, seed, sampling):
    plan = {}
    for sid in ids:
        _, truth, _, mask = bank.subject(sid)
        if not mask.any():
            raise ValueError(f"Empty training mask: {sid}")
        idx = sample_labels(truth[mask],budget,noise_seed(seed,sid),sampling)
        y = binary_labels(truth[mask][idx])
        plan[sid] = idx,y,np.bincount(y,minlength=2).tolist()
    return plan


def fit_gate(bank, plan, group, largest_k):
    ids = list(plan)
    xx = np.concatenate([channels(bank.channels(sid,"zscore",0.)[0][plan[sid][0]],group)
                         for sid in ids])
    yy = np.concatenate([plan[sid][1] for sid in ids])
    if len(yy)<largest_k or set(yy)!={0,1}:
        raise ValueError("Binary training pool lacks samples or a class")
    scaler = StandardScaler().fit(xx)
    model = KNeighborsClassifier(largest_k,weights="uniform",algorithm="kd_tree",n_jobs=1)
    model.fit(scaler.transform(xx),yy)
    return scaler,model


def vote_counts(bank, sid, group, level, fitted, ks, batch):
    """Uniform KNN votes. Zero-distance neighbors each contribute one vote."""
    _,_,_,mask = bank.subject(sid)
    kept = {k:np.empty(int(mask.sum()),np.uint8) for k in ks}
    if not mask.any():
        return kept
    scaler,model = fitted
    active = channels(bank.channels(sid,"zscore",level)[0],group)
    for off in range(0,len(active),batch):
        sl = slice(off,off+batch)
        idx = model.kneighbors(scaler.transform(active[sl]),n_neighbors=max(ks),return_distance=False)
        votes = np.cumsum(model.classes_[model._y[idx]]==1,axis=1)
        for k in ks:
            kept[k][sl] = votes[:,k-1]
    return kept


def rejected_votes(votes, k, threshold):
    # Accept equality. Odd k avoids majority ties at 0.5.
    return votes / k < threshold


def combine(baseline, mask, votes=None, k=None, threshold=None):
    if votes is None:
        return baseline.copy()
    if len(votes)!=int(mask.sum()) or np.any(baseline[~mask]!=0):
        raise ValueError("Gate and frozen prediction do not share the same mask")
    result = baseline.copy()
    active = result[mask]
    active[rejected_votes(votes,k,threshold)] = 0
    result[mask] = active
    return result


def confusion_by_votes(y, original, votes, k):
    return np.bincount((y.astype(np.int64)*4+original)*(k+1)+votes,
                       minlength=16*(k+1)).reshape(4,4,k+1)


def evaluate_vote_table(fixed, table, k, threshold):
    levels = np.arange(k+1)
    reject = rejected_votes(levels,k,threshold)
    rejected = table[:,:,reject].sum(2)
    kept = table[:,:,~reject].sum(2)+fixed
    kept[:,0] += rejected.sum(1)
    return kept


def evaluate(y,pred,baseline,mask):
    cm = confusion(y,pred)
    m = from_confusion(cm)
    rejects = (baseline>0)&(pred==0)
    assert not np.any((pred!=baseline)&~rejects)
    rejected = np.bincount(y[rejects],minlength=4)
    active = np.bincount(y[mask],minlength=4)
    tissue = cm[1:,:].sum()
    m.update(tissue_recall=float(cm[1:,1:].sum()/tissue),
             tissue_missed_detection_rate=float(cm[1:,0].sum()/tissue),
             gate_tissue_recall=float(1-rejected[1:].sum()/active[1:].sum()) if active[1:].sum() else None,
             gate_other_recall=float(rejected[0]/active[0]) if active[0] else None,
             rejected_total=int(rejected.sum()),rejected_Other=int(rejected[0]),
             rejected_CSF=int(rejected[1]),rejected_GM=int(rejected[2]),rejected_WM=int(rejected[3]))
    return m


def validation_metrics(matrix):
    m = from_confusion(matrix)
    return {**{key:m[key] for key in ["macro_f1","CSF_recall","GM_recall","WM_recall"]},
            "tissue_recall":float(matrix[1:,1:].sum()/matrix[1:,:].sum())}


def assess(candidate, baseline, tolerance):
    drops = {field:baseline[field]-candidate[field] for field in
             ("CSF_recall","GM_recall","WM_recall","tissue_recall")}
    violations = [field for field,drop in drops.items() if drop>tolerance+1e-12]
    if candidate["macro_f1"]<=baseline["macro_f1"]+1e-12:
        violations.append("no strictly positive inner Macro-F1 gain")
    return drops,violations

