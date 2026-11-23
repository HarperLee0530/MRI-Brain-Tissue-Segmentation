"""IBSR loader. Fail closed until alignment evidence is available."""
from pathlib import Path
import json
import hashlib
_MASK_CACHE={}
import numpy as np
import nibabel as nib
from scipy import ndimage
ROOT=Path(__file__).resolve().parents[2]
RAW=ROOT/'data/raw/20Normals_T1_analyze'
CODES=np.array([0,128,192,254],dtype=np.float32)

def decode_labels(scaled):
    a=np.asarray(scaled,dtype=np.float32)
    rounded=np.rint(a).astype(np.int16)
    if not np.all(np.isin(rounded,CODES)) or not np.allclose(a,rounded,atol=.01):
        raise ValueError('Unexpected tissue codes: consult official README')
    out=np.zeros(a.shape,dtype=np.uint8)
    for cls,code in enumerate(CODES[1:],1): out[rounded==code]=cls
    return out

def subjects():
    ids=sorted(p.stem for p in (RAW/'20Normals_T1_8bit').glob('*.hdr'))
    labs=sorted(p.stem for p in (RAW/'20Normals_T1_seg').glob('*.hdr'))
    if len(ids)!=20 or ids!=labs: raise ValueError('Need all 20 paired IBSR subjects')
    return ids


def foreground_mask(image,spacing=(1,1,1)):
    """Fixed MRI-only Otsu + physical opening + largest component brain candidate."""
    a=np.asarray(image,dtype=np.float32)
    if a.ndim!=3 or not np.all(np.isfinite(a)): raise ValueError('Invalid MRI')
    spacing=np.asarray(spacing,float)
    if spacing.shape!=(3,) or np.any(spacing<=0): raise ValueError('Invalid spacing')
    if not np.any(a>0): raise ValueError('Empty MRI foreground')
    key=(a.shape,tuple(spacing),hashlib.blake2b(a.tobytes(order='A'),digest_size=16).digest())
    if key in _MASK_CACHE: return _MASK_CACHE[key]
    if min(a.shape)<10: return ndimage.binary_fill_holes(a>0)
    # Otsu histogram uses only MRI; no fitted tissue labels or dataset-specific test tuning.
    hist,edges=np.histogram(a,bins=256)
    centers=(edges[:-1]+edges[1:])/2
    w=np.cumsum(hist).astype(float); total=np.cumsum(hist*centers)
    denom=w*(w[-1]-w)
    variance=np.divide((total[-1]*w-total*w[-1])**2,denom,out=np.zeros_like(w),where=denom>0)
    threshold=float(centers[int(np.argmax(variance))])
    tissue=a>threshold
    radius=4.0
    extent=np.ceil(radius/spacing).astype(int)
    grid=np.ogrid[tuple(slice(-v,v+1) for v in extent)]
    structure=sum((g*sp/radius)**2 for g,sp in zip(grid,spacing))<=1
    opened=ndimage.binary_erosion(tissue,structure=structure)
    components,n=ndimage.label(opened)
    if n==0: raise ValueError('MRI-only brain seed empty; inspect dataset QC')
    counts=np.bincount(components.ravel()); counts[0]=0
    seed=components==int(np.argmax(counts))
    mask=ndimage.binary_dilation(seed,structure=structure)
    mask=ndimage.binary_closing(mask,structure=structure)
    for i in range(mask.shape[1]): mask[:,i,:]=ndimage.binary_fill_holes(mask[:,i,:])
    mask=ndimage.binary_fill_holes(mask)
    mask.setflags(write=False)
    if len(_MASK_CACHE)>=20: _MASK_CACHE.pop(next(iter(_MASK_CACHE)))
    _MASK_CACHE[key]=mask
    return mask

def load_subject(subject,require_verified=True):
    if subject not in subjects(): raise ValueError('Unknown subject')
    verification=ROOT/'data/metadata/alignment_verified.json'
    if require_verified:
        if not verification.exists(): raise RuntimeError('Alignment not verified; run main.py validate')
        evidence=json.loads(verification.read_text(encoding='utf-8-sig'))
        if evidence.get('status')!='verified': raise RuntimeError('Alignment blocked')
    image=nib.load(RAW/'20Normals_T1_8bit'/f'{subject}.hdr')
    label=nib.load(RAW/'20Normals_T1_seg'/f'{subject}.hdr')
    x=np.asarray(image.dataobj,dtype=np.float32).squeeze()
    y=decode_labels(np.asarray(label.dataobj).squeeze())
    if x.shape!=y.shape or x.ndim!=3: raise ValueError('Image/label shape mismatch')
    # Deliberate native array pairing, only after original buchar verification.
    spacing=np.array(image.header.get_zooms()[:3],dtype=float)
    if require_verified:
        spacing=np.array(next(item['spacing_array_mm'] for item in evidence['subjects'] if item['subject']==subject))
    return x,y,spacing
