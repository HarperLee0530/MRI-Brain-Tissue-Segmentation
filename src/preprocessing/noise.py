import hashlib
import numpy as np

def noise_seed(seed,subject):
    return int.from_bytes(hashlib.sha256(f'{seed}:{subject}'.encode()).digest()[:4],'little')

def reference_intensity(image,mask):
    a=np.asarray(image)[mask]
    if not len(a): raise ValueError('Empty reference region')
    lo,hi=np.percentile(a,[1,99]); return max(float(hi-lo),1e-6)

def add_noise(image,level,seed,reference):
    if level<0 or reference<=0: raise ValueError('Invalid noise settings')
    x=np.asarray(image,dtype=np.float32)
    if level==0: return x.copy()
    # Same standardized field for every algorithm/configuration/level for a subject.
    field=np.random.default_rng(seed).standard_normal(x.shape,dtype=np.float32)
    return x+field*np.float32(level*reference)
