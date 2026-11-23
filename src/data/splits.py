import numpy as np
from sklearn.model_selection import KFold

def make_folds(ids,n_splits=5,seed=4043):
    ids=np.array(sorted(ids))
    if len(set(ids))!=len(ids): raise ValueError('Duplicate subject IDs')
    out=[]
    for fold,(train,test) in enumerate(KFold(n_splits=n_splits,shuffle=True,random_state=seed).split(ids)):
        a,b=ids[train].tolist(),ids[test].tolist()
        assert not set(a)&set(b)
        out.append(dict(fold=fold,train=a,test=b))
    return out

def inner_split(train,seed=4043):
    ids=np.array(sorted(train)); rng=np.random.default_rng(seed); rng.shuffle(ids)
    n=max(1,len(ids)//4)
    a,b=ids[n:].tolist(),ids[:n].tolist()
    if not a or set(a)&set(b): raise ValueError('Invalid inner subject split')
    return a,b
