import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

class TissueKMeans:
    def __init__(self,seed=4043): self.model=KMeans(n_clusters=3,n_init=10,random_state=seed)
    def fit(self,x,y):
        clusters=self.model.fit_predict(x)
        table=np.zeros((3,3),dtype=np.int64)
        valid=np.isin(y,[1,2,3])
        np.add.at(table,(clusters[valid],y[valid]-1),1)
        if np.any(table.sum(axis=0)==0): raise ValueError('Training mapping lacks a tissue')
        r,c=linear_sum_assignment(-table)
        self.mapping=np.zeros(3,dtype=np.uint8); self.mapping[r]=c+1
        self.mapping_counts=table
        return self
    def predict(self,x,batch_size=20000):
        return np.concatenate([self.mapping[self.model.predict(x[i:i+batch_size])] for i in range(0,len(x),batch_size)]) if len(x) else np.zeros(0,dtype=np.uint8)
