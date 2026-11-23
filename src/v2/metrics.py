"""V2 primary: three tissue F1 scores computed on the full 4-class volume."""
import numpy as np
NAMES=('Other','CSF','GM','WM')
VERSION='full4_tissue_macro_v2'

def from_confusion(cm):
    cm=np.asarray(cm,dtype=np.int64)
    if cm.shape!=(4,4) or np.any(cm<0) or cm.sum()==0: raise ValueError('Invalid confusion matrix')
    tp=np.diag(cm); fp=cm.sum(0)-tp; fn=cm.sum(1)-tp
    def divide(a,b): return np.divide(a,b,out=np.zeros(4,dtype=float),where=b!=0)
    precision=divide(tp,tp+fp); recall=divide(tp,tp+fn); f1=divide(2*tp,2*tp+fp+fn)
    tissue=cm.copy(); tissue[0,:]=0
    ttp=np.diag(tissue); tfp=tissue.sum(0)-ttp; tfn=tissue.sum(1)-ttp
    secondary=np.divide(2*ttp,2*ttp+tfp+tfn,out=np.zeros(4),where=(2*ttp+tfp+tfn)!=0)
    bg=int(cm[0].sum()); bgfp=int(cm[0,1:].sum())
    result=dict(metric_version=VERSION,macro_f1=float(f1[1:].mean()),tissue_only_macro_f1=float(secondary[1:].mean()),
                confusion_matrix_4=cm.tolist(),tissue_confusion_matrix=cm[1:,1:].tolist(),
                background_false_positives=bgfp,background_voxels=bg,
                background_false_positive_rate=bgfp/bg if bg else 0.,
                predicted_tissue_contamination=bgfp/int(cm[:,1:].sum()) if cm[:,1:].sum() else 0.,
                tissue_missed_detections=cm[1:,0].tolist(),valid_volume_voxels=int(cm.sum()),
                voxel_accuracy=float(tp.sum()/cm.sum()),balanced_accuracy=float(recall[cm.sum(1)>0].mean()))
    for i,name in enumerate(NAMES):
        result.update({name+'_tp':int(tp[i]),name+'_fp':int(fp[i]),name+'_fn':int(fn[i]),
                       name+'_precision':float(precision[i]),name+'_recall':float(recall[i]),name+'_f1':float(f1[i]),
                       name+'_background_fp':int(cm[0,i]) if i else 0})
    return result

def confusion(truth,prediction):
    y,p=np.asarray(truth),np.asarray(prediction)
    if y.shape!=p.shape or not np.isin(y,[0,1,2,3]).all() or not np.isin(p,[0,1,2,3]).all(): raise ValueError('Invalid shapes or labels')
    return np.bincount(y.ravel().astype(np.int64)*4+p.ravel(),minlength=16).reshape(4,4)

def evaluate(truth,prediction): return from_confusion(confusion(truth,prediction))
