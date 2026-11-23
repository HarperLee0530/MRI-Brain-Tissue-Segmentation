import numpy as np
from sklearn.preprocessing import StandardScaler

def fit_scaler(train_features):
    x=np.asarray(train_features,dtype=np.float32)
    if x.ndim!=2 or not np.isfinite(x).all(): raise ValueError('Invalid training features')
    return StandardScaler().fit(x)
