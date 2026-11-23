import numpy as np
from scipy.ndimage import gaussian_filter

def smooth(image,sigma_mm,spacing):
    spacing=np.asarray(spacing,float)
    if sigma_mm<0 or spacing.shape!=(3,) or np.any(spacing<=0): raise ValueError('Invalid physical sigma/spacing')
    return gaussian_filter(np.asarray(image,dtype=np.float32),sigma=sigma_mm/spacing,mode='reflect') if sigma_mm else np.asarray(image,dtype=np.float32).copy()
