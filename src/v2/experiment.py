import hashlib,json,time,os,argparse,itertools
from pathlib import Path
import numpy as np
import pandas as pd
import yaml,joblib
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from src.data.load_data import ROOT,load_subject,subjects,foreground_mask
from src.data.splits import inner_split
from src.models.kmeans_model import TissueKMeans
from src.preprocessing.noise import noise_seed,reference_intensity,add_noise
from src.v2.methods import specification,SINGLES,sample,features,candidate
from src.v2.metrics import confusion,from_confusion,VERSION
from src.experiments.runner import save_json


def fingerprint(config):
 h=hashlib.sha256(json.dumps(config,sort_keys=True).encode())
 for folder in ['src','configs']:
  for p in sorted((ROOT/folder).rglob('*')):
   if p.is_file() and p.suffix in ['.py','.yaml']: h.update(p.read_bytes())
 h.update((ROOT/'data/metadata/alignment_verified.json').read_bytes())
 from src.data.load_data import RAW
 for p in sorted(RAW.rglob('*')):
  if p.is_file() and p.suffix in ['.hdr','.img']:
   with p.open('rb') as stream: h.update(hashlib.file_digest(stream,'sha256').digest())
 return h.hexdigest()[:12]


def training(ids,spec,budget,seed,sigma):
 xx=[]; yy=[]; counts=np.zeros(4,int)
 for sid in ids:
  image,y,spacing=load_subject(sid); mask=candidate(image,spacing,spec['mask_radius'])
  idx=sample(mask,y,budget,spec['sampling'],noise_seed(seed,sid))
  f=features(image,mask,spacing,spec,sigma).reshape(-1,features_dim(spec))
  if not spec['other'] and spec.get('algorithm')=='KNN': idx=idx[y.ravel()[idx]>0]
  xx.append(f[idx]); yy.append(y.ravel()[idx]); counts+=np.bincount(y.ravel()[idx],minlength=4)
 return np.concatenate(xx),np.concatenate(yy),counts.tolist()


def features_dim(spec):
 return {'gray':1,'spatial':4,'mean':2,'gradient':2,'std_voxel':2,'std_physical':2,'mean_std':3,'mean_std_gradient':4}[spec['features']]


def fit(ids,spec,budget,seed,sigma,k=11):
 start=time.perf_counter(); x,y,counts=training(ids,spec,budget,seed,sigma)
 scaler=StandardScaler().fit(x); z=scaler.transform(x)
 if spec['algorithm']=='KMeans': model=TissueKMeans(seed).fit(z,y)
 else: model=KNeighborsClassifier(n_neighbors=min(k,len(y)),weights=spec['weights'],algorithm='kd_tree',n_jobs=2).fit(z,y)
 return scaler,model,dict(train_subjects=ids,sample_counts=counts,train_seconds=time.perf_counter()-start,
                         scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist(),
                         scaled_variance=np.var(z,axis=0).tolist(),features=features_dim(spec))


def score_subject(sid,spec,sigma,scaler,model,ks,batch,level=0,keep=False):
 image,y,spacing=load_subject(sid); clean_mask=foreground_mask(image,spacing)
 mask=candidate(image,spacing,spec['mask_radius'])
 image=add_noise(image,level,noise_seed(4043,sid),reference_intensity(image,clean_mask))
 start=time.perf_counter(); f=features(image,mask,spacing,spec,sigma).reshape(-1,features_dim(spec)); prep=time.perf_counter()-start
 idx=np.flatnonzero(mask.ravel()); flat=y.ravel(); outside=np.bincount(flat[~mask.ravel()],minlength=4)
 matrices={k:np.zeros((4,4),np.int64) for k in ks}
 for cm in matrices.values(): cm[:,0]=outside
 predictions={k:np.zeros(y.size,np.uint8) for k in ks} if keep else None
 start=time.perf_counter()
 for pos in range(0,len(idx),batch):
  chunk=idx[pos:pos+batch]; z=scaler.transform(f[chunk])
  if spec['algorithm']=='KMeans':
   outputs={0:model.predict(z,batch)}
  else:
   distance,neighbors=model.kneighbors(z,n_neighbors=max(ks)); labels=model._y[neighbors]
   outputs={}
   for k in ks:
    d=distance[:,:k]; labels_k=labels[:,:k]
    if spec['weights']=='uniform': weights=np.ones_like(d)
    else:
     zero=d==0; any_zero=zero.any(axis=1)
     weights=np.divide(1.,d,out=np.zeros_like(d),where=d!=0)
     weights[any_zero]=zero[any_zero]
    votes=np.stack([(weights*(labels_k==c)).sum(1) for c in range(len(model.classes_))],axis=1)
    outputs[k]=model.classes_[votes.argmax(1)]
  for k,p in outputs.items():
   matrices[k]+=confusion(flat[chunk],p)
   if keep: predictions[k][chunk]=p
 elapsed=time.perf_counter()-start
 return {k:dict(**from_confusion(cm),preprocess_seconds=prep,predict_seconds=elapsed) for k,cm in matrices.items()},predictions,y,image


def tune(train,spec,settings,config,fold):
 inner,val=inner_split(train,config['seed']+fold)
 if settings['validation_subjects']<len(val): val=val[:settings['validation_subjects']]
 ks=config['knn_neighbors'] if spec['algorithm']=='KNN' else [0]
 sigmas=config['sigma_mm'] if spec['group'] in 'BD' else [0.]
 trials=[]; start=time.perf_counter()
 for sigma in sigmas:
  scaler,model,_=fit(inner,spec,settings['train_voxels_per_subject'],config['seed']+fold,sigma,max(ks))
  scores={k:[] for k in ks}
  for sid in val:
   values,_,_,_=score_subject(sid,spec,sigma,scaler,model,ks,config['batch_size'])
   for k in ks: scores[k].append(values[k]['macro_f1'])
  for k in ks: trials.append(dict(k=k,sigma=float(sigma),validation_macro_f1=float(np.mean(scores[k]))))
 best=max(trials,key=lambda t:t['validation_macro_f1'])
 return best,dict(inner_train=inner,validation_subjects=val,trials=trials,tuning_seconds=time.perf_counter()-start)


def run(mode='smoke',phase='singles',methods=None):
 config=yaml.safe_load((ROOT/'configs/v2_experiment_config.yaml').read_text()); settings=config[mode]
 original=json.loads((ROOT/'results/full/db7ef88cac23/manifest.json').read_text())
 folds=original['folds']
 if mode=='smoke':
  from src.data.splits import make_folds
  folds=make_folds(subjects()[:4],2,config['seed'])
 out=ROOT/'results/v2/experiments'/mode/fingerprint(config)
 for name in ['models','checkpoints','predictions','figures','tables']: (out/name).mkdir(parents=True,exist_ok=True)
 save_json(out/'manifest.json',dict(run_id=out.name,mode=mode,metric_version=VERSION,config=config,folds=folds,source_v1='db7ef88cac23',
   evaluation='All voxels, full four-class confusion',noise='Shared fixed clean V1 mask/reference; normalization computed from observed image',
   coordinates='Relative MRI-mask bounding box, physical center and common largest half-extent; no guaranteed anatomical registration',
   sample_budget='Equal nominal per-subject budget within V2; differs from original V1 12000 and is disclosed'))
 names=methods or (SINGLES if phase=='singles' else ['A','B','C','D'])
 with threadpool_limits(limits=config['threads']):
  for fold in folds:
   f=fold['fold']; specs=[]
   for name in names:
    for alg in ['KNN','KMeans']:
     if alg=='KMeans' and (name not in ['baseline','normalization','std_voxel','std_small','std_large','A','B','C','D']): continue
     specs.append((name,alg,specification(name)))
   if phase=='selected':
    specs=[]
    for alg in ['KNN','KMeans']:
     candidates=[]
     for name in SINGLES:
      p=out/f'models/f{f}_{alg}_{name}.json'
      if p.exists(): candidates.append(json.loads(p.read_text()))
     base=next(m for m in candidates if m['method']=='baseline')
     # All selection is from each outer fold's training-only validation evidence.
     allowed=['normalization','weighted','spatial','local_mean','gradient','std_small','std_large','balanced','other_class']
     viable=sorted([m for m in candidates if m['method'] in allowed and m['selection']['validation_macro_f1']>base['selection']['validation_macro_f1']],key=lambda m:m['selection']['validation_macro_f1'],reverse=True)
     finalists=[('baseline',specification('baseline'))]+[(m['method'],m['spec']) for m in viable[:2]]
     if len(viable)>=2 and alg=='KNN':
      combined=specification('baseline'); changed=set(); factors=[]
      for m in viable:
       delta={k:v for k,v in m['spec'].items() if k in combined and v!=specification('baseline')[k]}
       if set(delta)&changed: continue
       combined.update(delta); changed|=set(delta); factors.append(m['method'])
       if len(factors)==2: break
      if len(factors)==2: finalists.append(('combination_'+'_'.join(factors),combined))
     tested=[]
     for name,spec in finalists:
      spec=dict(spec,algorithm=alg); best,tuning=tune(fold['train'],spec,settings,config,f)
      tested.append((best['validation_macro_f1'],name,spec,best,tuning))
     _,chosen,spec,best,tuning=max(tested,key=lambda a:a[0])
     save_json(out/f'models/f{f}_{alg}_selection_evidence.json',dict(finalists=[dict(method=m,score=s) for s,m,*_ in tested],selected=chosen))
     specs.append(('nested_selected',alg,spec))
   for name,alg,spec in specs:
    spec=dict(spec,algorithm=alg)
    levels=config['noise_levels'] if phase in ['selected','layers'] else [0.]
    pending=[(sid,lev) for sid in fold['test'] for lev in levels if not (out/f'checkpoints/{phase}_f{f}_{alg}_{name}_{sid}_{lev:.2f}.json').exists()]
    if not pending: continue
    model_path=out/f'models/f{f}_{alg}_{name}.joblib'
    if model_path.exists(): scaler,model,meta=joblib.load(model_path)
    else:
     best,tuning=tune(fold['train'],spec,settings,config,f)
     scaler,model,meta=fit(fold['train'],spec,settings['train_voxels_per_subject'],config['seed']+f,best['sigma'],max(best['k'],1))
     meta.update(spec=spec,method=name,algorithm=alg,fold=f,selection=best,tuning=tuning,test_subjects=fold['test'])
     temporary=model_path.with_suffix('.joblib.tmp'); joblib.dump((scaler,model,meta),temporary); os.replace(temporary,model_path); save_json(model_path.with_suffix('.json'),meta)
    k=meta['selection']['k']; sigma=meta['selection']['sigma']
    for sid,level in pending:
     values,predictions,y,image=score_subject(sid,spec,sigma,scaler,model,[k],config['batch_size'],level,True)
     pred=predictions[k].reshape(y.shape); stem=f'{phase}_f{f}_{alg}_{name}_{sid}_{level:.2f}'
     np.save(out/f'predictions/{stem}.npy',pred)
     i=image.shape[1]//2
     np.savez_compressed(out/f'predictions/{stem}_preview.npz',mri=image[:,i,:],truth=y[:,i,:],prediction=pred[:,i,:],slice_id=i)
     save_json(out/f'checkpoints/{stem}.json',dict(mode=mode,phase=phase,fold=f,subject=sid,method=name,algorithm=alg,noise=level,k=k,sigma=sigma,train_seconds=meta['train_seconds'],**values[k]))
     print(mode,phase,'fold',f,alg,name,sid,level,round(values[k]['macro_f1'],4),flush=True)
 rows=[json.loads(p.read_text()) for p in sorted((out/'checkpoints').glob('*.json'))]
 pd.DataFrame(rows).to_csv(out/'tables/per_subject.csv',index=False)
 (ROOT/f'results/v2/LATEST_{mode.upper()}.txt').write_text(str(out.relative_to(ROOT)),encoding='utf-8')
 print('V2 output:',out,flush=True)
 return out

if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('--mode',choices=['smoke','full'],default='smoke'); p.add_argument('--phase',choices=['singles','layers','selected'],default='singles'); p.add_argument('--methods',nargs='+'); a=p.parse_args(); run(a.mode,a.phase,a.methods)
