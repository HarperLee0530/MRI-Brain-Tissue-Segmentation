"""Rows are truth, columns prediction; background truth excluded, missed tissues penalized."""
from contextlib import contextmanager
from time import perf_counter
import numpy as np
import pandas as pd
NAMES=('CSF','GM','WM')

def evaluate(truth,prediction):
    y,p=np.asarray(truth).ravel(),np.asarray(prediction).ravel()
    if y.shape!=p.shape or not np.isin(y,[0,1,2,3]).all() or not np.isin(p,[0,1,2,3]).all():
        raise ValueError('Invalid labels/shapes')
    v=y>0; y,p=y[v],p[v]
    if not len(y): raise ValueError('No annotated tissue to evaluate')
    full=np.zeros((3,4),dtype=np.int64)
    np.add.at(full,(y-1,p),1)
    cm=full[:,1:]; support=full.sum(axis=1)
    tp=np.diag(cm).astype(float)
    precision=np.divide(tp,cm.sum(axis=0),out=np.zeros(3),where=cm.sum(axis=0)>0)
    recall=np.divide(tp,support,out=np.zeros(3),where=support>0)
    f1=np.divide(2*precision*recall,precision+recall,out=np.zeros(3),where=precision+recall>0)
    norm=np.divide(cm,support[:,None],out=np.zeros((3,3)),where=support[:,None]>0)
    result={'macro_f1':float(f1.mean()),'confusion_matrix':cm.tolist(),'normalized_confusion_matrix':norm.tolist(),'missed_tissue':full[:,0].tolist(),'support':support.tolist()}
    for i,name in enumerate(NAMES):
        result.update({f'{name}_precision':float(precision[i]),f'{name}_recall':float(recall[i]),f'{name}_f1':float(f1[i])})
    return result

def f1_drop(clean,noisy): return float(clean)-float(noisy)

def summarize(frame,groups):
    columns=['macro_f1']+[f'{n}_{m}' for n in NAMES for m in ('precision','recall','f1')]
    return frame.groupby(groups,dropna=False)[columns].agg(['mean','std','count'])

@contextmanager
def timed(destination,key):
    start=perf_counter()
    try: yield
    finally: destination[key]=perf_counter()-start
