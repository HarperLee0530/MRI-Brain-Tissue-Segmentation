import numpy as np
from scipy.ndimage import uniform_filter
from .smoothing import smooth

def local_std(image):
    x=np.asarray(image,dtype=np.float32)
    mean=uniform_filter(x,size=3,mode='reflect')
    second=uniform_filter(x*x,size=3,mode='reflect')
    return np.sqrt(np.maximum(second-mean*mean,0),dtype=np.float32)

def construct(image,group,sigma_mm,spacing):
    if group not in 'ABCD' or len(group)!=1: raise ValueError('Unknown processing group')
    x=smooth(image,sigma_mm if group in 'BD' else 0,spacing)
    return np.stack([x,local_std(x)],axis=-1) if group in 'CD' else x[...,None]
