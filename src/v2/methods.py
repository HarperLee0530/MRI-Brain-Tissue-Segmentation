"""Independent hypotheses; original A/B/C/D remain explicitly available."""
import numpy as np
from scipy import ndimage
from src.data.load_data import foreground_mask
from src.preprocessing.smoothing import smooth
from src.preprocessing.features import local_std
from src.preprocessing.noise import noise_seed
BASE=dict(normalization='none',weights='uniform',features='gray',sampling='original',other=False,mask_radius=4.,radius_mm=1.5,group='A')
METHODS={
 'baseline':{},'normalization':dict(normalization='zscore'),'robust_normalization':dict(normalization='robust'),
 'weighted':dict(weights='distance'),'spatial':dict(features='spatial'),
 'local_mean':dict(features='mean'),'gradient':dict(features='gradient'),
 'std_voxel':dict(features='std_voxel'),'std_small':dict(features='std_physical',radius_mm=1.5),
 'std_large':dict(features='std_physical',radius_mm=3.),
 'mean_std':dict(features='mean_std'),'mean_std_gradient':dict(features='mean_std_gradient'),
 'stratified':dict(sampling='stratified'),'balanced':dict(sampling='balanced'),
 'other_class':dict(other=True,sampling='other'),
 'mask_variant':dict(mask_radius=5.),
 'A':{},'B':dict(group='B'),'C':dict(group='C',features='std_voxel'),'D':dict(group='D',features='std_voxel')}
SINGLES=['baseline','normalization','robust_normalization','weighted','spatial','local_mean','gradient','std_voxel','std_small','std_large','mean_std','mean_std_gradient','stratified','balanced','other_class','mask_variant']

def specification(name): return dict(BASE,**METHODS[name])

def candidate(image,spacing,radius=4):
    if radius==4: return foreground_mask(image,spacing)
    # Independent fixed stricter erosion of baseline mask, not a hand-tuned test mask.
    extent=np.ceil(1./np.asarray(spacing)).astype(int)
    grid=np.ogrid[tuple(slice(-v,v+1) for v in extent)]
    structure=sum((g*sp)**2 for g,sp in zip(grid,spacing))<=1
    return ndimage.binary_erosion(foreground_mask(image,spacing),structure=structure)

def normalize(image,mask,method):
    x=np.asarray(image,dtype=np.float32)
    if method=='none': return x.copy()
    a=x[mask]
    if not len(a): raise ValueError('Empty normalization region')
    if method=='zscore': center,scale=float(a.mean()),float(a.std())
    elif method=='robust':
        lo,hi=np.percentile(a,[1,99]); center,scale=float(lo),float(hi-lo)
    else: raise ValueError(method)
    return (x-center)/max(scale,1e-6)

def physical_window(radius,spacing):
    if radius<=0 or np.any(np.asarray(spacing)<=0): raise ValueError('Invalid neighborhood')
    return tuple((2*np.ceil(radius/np.asarray(spacing)).astype(int)+1).tolist())

def coordinates(shape,mask,spacing):
    points=np.where(mask)
    lo=np.array([a.min() for a in points]); hi=np.array([a.max() for a in points]); center=(lo+hi)/2
    scale=max(float(np.max((hi-lo)*spacing/2)),1e-6)
    result=[]
    for axis in range(3):
        sh=[1,1,1]; sh[axis]=shape[axis]
        v=((np.arange(shape[axis])-center[axis])*spacing[axis]/scale).astype(np.float32).reshape(sh)
        result.append(np.broadcast_to(v,shape))
    return result

def features(image,mask,spacing,spec,sigma=0):
    x=normalize(image,mask,spec['normalization'])
    x=smooth(x,sigma if spec['group'] in 'BD' else 0,spacing)
    kind=spec['features']; channels=[x]
    if kind=='spatial': channels+=coordinates(x.shape,mask,np.asarray(spacing))
    window=physical_window(spec['radius_mm'],spacing)
    if kind in ['mean','mean_std','mean_std_gradient']: channels.append(ndimage.uniform_filter(x,size=window,mode='reflect'))
    if kind=='std_voxel': channels.append(local_std(x))
    if kind in ['std_physical','mean_std','mean_std_gradient']:
        mean=ndimage.uniform_filter(x,size=window,mode='reflect'); second=ndimage.uniform_filter(x*x,size=window,mode='reflect')
        channels.append(np.sqrt(np.maximum(second-mean*mean,0)))
    if kind in ['gradient','mean_std_gradient']:
        gradients=np.gradient(x,*spacing,edge_order=1); channels.append(np.sqrt(sum(g*g for g in gradients)))
    return np.stack(channels,axis=-1).astype(np.float32)

def sample(mask,y,budget,policy,seed,other_fraction=.25):
    rng=np.random.default_rng(seed); pool=np.flatnonzero(mask.ravel()); flat=y.ravel()
    if policy=='original': return np.sort(rng.choice(pool,min(budget,len(pool)),replace=False))
    classes=[0,1,2,3] if policy=='other' else [1,2,3]
    counts=np.array([np.count_nonzero(flat[pool]==c) for c in classes])
    if not counts.sum(): raise ValueError('No training samples')
    if policy=='balanced': weights=np.ones(len(classes))/len(classes)
    elif policy=='other': weights=np.array([other_fraction]+[(1-other_fraction)/3]*3)
    else: weights=counts/counts.sum()
    chosen=[]
    for c,count,weight in zip(classes,counts,weights):
        indices=pool[flat[pool]==c]; n=min(count,max(1,int(round(budget*weight))))
        if n: chosen.extend(rng.choice(indices,n,replace=False).tolist())
    return np.array(sorted(chosen[:budget]),dtype=np.int64)
