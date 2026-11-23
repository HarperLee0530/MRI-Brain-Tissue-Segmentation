import numpy as np
from sklearn.neighbors import KNeighborsClassifier

class TissueKNN:
    def __init__(self,k=5):
        self.model=KNeighborsClassifier(n_neighbors=k,algorithm='kd_tree',weights='uniform',n_jobs=2)
    def fit(self,x,y):
        valid=np.isin(y,[1,2,3])
        if set(np.unique(y[valid]))!={1,2,3}: raise ValueError('Training lacks a tissue')
        self.model.fit(x[valid],y[valid]); return self
    def predict(self,x,batch_size=20000):
        return np.concatenate([self.model.predict(x[i:i+batch_size]) for i in range(0,len(x),batch_size)]).astype(np.uint8) if len(x) else np.zeros(0,dtype=np.uint8)
