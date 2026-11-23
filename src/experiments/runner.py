"""Subject-held-out tuning, bounded sampling, model and subject-level checkpoints."""
import hashlib
import json
import logging
import os
from pathlib import Path
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits
from src.data.load_data import ROOT,load_subject,subjects,foreground_mask
from src.data.splits import make_folds,inner_split
from src.preprocessing.features import construct
from src.preprocessing.normalize import fit_scaler
from src.preprocessing.noise import add_noise,noise_seed,reference_intensity
from src.models.kmeans_model import TissueKMeans
from src.models.knn_model import TissueKNN
from src.evaluation.metrics import evaluate,f1_drop,summarize


def save_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')
    os.replace(temp,path)


def select_indices(mask,cap,seed):
    idx=np.flatnonzero(np.asarray(mask).ravel())
    if cap and len(idx)>cap: idx=np.sort(np.random.default_rng(seed).choice(idx,cap,replace=False))
    return idx


def training_data(ids,group,sigma,settings,seed):
    features=[]; targets=[]
    for subject in ids:
        x,y,spacing=load_subject(subject)
        idx=select_indices(foreground_mask(x,spacing),settings['train_voxels_per_subject'],noise_seed(seed,subject))
        f=construct(x,group,sigma,spacing).reshape(-1,2 if group in 'CD' else 1)
        features.append(f[idx]); targets.append(y.ravel()[idx])
    return np.concatenate(features),np.concatenate(targets)


def fit_model(ids,algorithm,group,sigma,k,settings,seed):
    start=perf_counter()
    x,y=training_data(ids,group,sigma,settings,seed)
    scaler=fit_scaler(x)
    model=TissueKMeans(seed) if algorithm=='KMeans' else TissueKNN(k)
    model.fit(scaler.transform(x),y)
    meta=dict(train_subjects=ids,algorithm=algorithm,group=group,sigma_mm=sigma,k=k,
              sampled_voxels=len(x),labeled_sampled_voxels=int((y>0).sum()),train_seconds=perf_counter()-start,
              scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist())
    if algorithm=='KMeans':
        meta.update(cluster_centers_scaled=model.model.cluster_centers_.tolist(),
                    cluster_centers_features=scaler.inverse_transform(model.model.cluster_centers_).tolist(),
                    cluster_to_tissue=model.mapping.tolist(),mapping_counts=model.mapping_counts.tolist())
    return scaler,model,meta


def tune(train_ids,algorithm,group,settings,seed):
    inner_train,val=inner_split(train_ids,seed)
    candidates=[]
    sigmas=settings['sigma_mm'] if group in 'BD' else [0.0]
    ks=settings['knn_neighbors'] if algorithm=='KNN' else [None]
    for sigma in sigmas:
        for k in ks:
            scaler,model,_=fit_model(inner_train,algorithm,group,sigma,k,settings,seed)
            scores=[]
            for subject in val:
                x,y,spacing=load_subject(subject)
                # Labels define scoring points only; model/foreground never uses them.
                idx=select_indices(y>0,settings['validation_voxels_per_subject'],noise_seed(seed+1,subject))
                f=construct(x,group,sigma,spacing).reshape(-1,2 if group in 'CD' else 1)
                p=model.predict(scaler.transform(f[idx]))
                mask=foreground_mask(x,spacing).ravel()[idx]
                p[~mask]=0
                scores.append(evaluate(y.ravel()[idx],p)['macro_f1'])
            candidates.append(dict(sigma_mm=float(sigma),k=k,validation_macro_f1=float(np.mean(scores))))
    best=max(candidates,key=lambda c:c['validation_macro_f1'])
    return best,dict(inner_train=inner_train,validation_subjects=val,candidates=candidates)


def source_fingerprint():
    digest=hashlib.sha256()
    for p in sorted((ROOT/'src').rglob('*.py')):
        digest.update(p.relative_to(ROOT).as_posix().encode()); digest.update(p.read_bytes())
    for p in sorted((ROOT/'data/raw/20Normals_T1_analyze').rglob('*')):
        if p.is_file() and p.suffix in ('.hdr','.img'):
            with p.open('rb') as stream: digest.update(hashlib.file_digest(stream,'sha256').digest())
    evidence=ROOT/'data/metadata/alignment_verified.json'
    if evidence.exists(): digest.update(evidence.read_bytes())
    return digest.hexdigest()


def run(experiment='all',mode='smoke',config_path=None):
    config_path=Path(config_path or ROOT/'configs/experiment_config.yaml')
    config=yaml.safe_load(config_path.read_text(encoding='utf-8-sig'))
    settings=config[mode]; seed=config['seed']
    ids=subjects()[:settings['max_subjects']]
    # Never create experiment outputs while the dataset gate is closed.
    load_subject(ids[0])
    signature=hashlib.sha256(json.dumps(dict(config=config,source=source_fingerprint(),mode=mode),sort_keys=True).encode()).hexdigest()[:12]
    out=ROOT/'results'/mode/signature
    for folder in ['tables','figures','predictions','checkpoints','models','logs']: (out/folder).mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',handlers=[logging.FileHandler(out/'logs/run.log',encoding='utf-8'),logging.StreamHandler()],force=True)
    folds=make_folds(ids,settings['n_splits'],seed)
    manifest=dict(mode=mode,run_id=signature,config=config,folds=folds,source_fingerprint=source_fingerprint(),
                  smoke_warning='SMOKE TEST: not formal five-fold results' if mode=='smoke' else '',
                  foreground='MRI-only Otsu, fixed 4mm opening, largest component, dilation, closing and hole filling; no test labels',
                  evaluation='Annotated tissue only; background predictions are false negatives; smoke uses capped scoring points',
                  noise='Additive Gaussian, SD=level*(P99-P1) of clean MRI foreground; no clipping; fixed mask and reference',
                  sampling='Uniform MRI foreground sampling per training subject; KNN retains annotated samples; KMeans fits all sampled candidates',
                  thread_limit=config['n_threads'])
    save_json(out/'manifest.json',manifest)
    todo=[1,2,3] if experiment=='all' else [int(experiment)]
    groups='A' if todo==[1] else 'ABCD'
    levels=config['noise_levels'] if 3 in todo else [0.0]
    with threadpool_limits(limits=config['n_threads']):
        for fold in folds:
            fnum=fold['fold']
            for algorithm in ['KMeans','KNN']:
                for group in groups:
                    model_path=out/f'models/f{fnum}_{algorithm}_{group}.joblib'
                    if model_path.exists():
                        scaler,model,meta=joblib.load(model_path)
                    else:
                        best,tuning=tune(fold['train'],algorithm,group,settings,seed+fnum)
                        scaler,model,meta=fit_model(fold['train'],algorithm,group,best['sigma_mm'],best['k'],settings,seed+fnum)
                        meta.update(tuning=tuning,test_subjects=fold['test'])
                        temp=model_path.with_suffix('.tmp'); joblib.dump((scaler,model,meta),temp); os.replace(temp,model_path)
                        save_json(model_path.with_suffix('.json'),meta)
                    for subject in fold['test']:
                        pending=[lev for lev in levels if not (out/f'checkpoints/f{fnum}_{subject}_{algorithm}_{group}_{lev:.2f}.json').exists()]
                        if not pending: continue
                        x,y,spacing=load_subject(subject)
                        mask=foreground_mask(x,spacing); idx=select_indices(mask,None,seed)
                        scoring=select_indices(y>0,settings['test_voxel_cap'],noise_seed(seed+2,subject))
                        ref=reference_intensity(x,mask)
                        for level in pending:
                            start=perf_counter()
                            noisy=add_noise(x,level,noise_seed(seed,subject),ref)
                            features=construct(noisy,group,meta['sigma_mm'],spacing).reshape(-1,2 if group in 'CD' else 1)
                            prep_seconds=perf_counter()-start
                            start=perf_counter(); pred=np.zeros(x.size,dtype=np.uint8)
                            # Smoke predicts all annotated scoring points and fixed MRI-only display slice.
                            slice_id=x.shape[1]//2
                            if mode=='smoke':
                                display=np.zeros(x.shape,bool); display[:,slice_id,:]=True
                                predict_idx=np.union1d(scoring,np.flatnonzero(display.ravel()))
                                predict_idx=predict_idx[mask.ravel()[predict_idx]]
                            else: predict_idx=idx
                            for pos in range(0,len(predict_idx),config['batch_size']):
                                chunk=predict_idx[pos:pos+config['batch_size']]
                                pred[chunk]=model.predict(scaler.transform(features[chunk]),config['batch_size'])
                            prediction_seconds=perf_counter()-start
                            metric=evaluate(y.ravel()[scoring],pred[scoring])
                            record=dict(mode=mode,run_id=signature,fold=fnum,subject=subject,algorithm=algorithm,group=group,
                                        noise=float(level),sigma_mm=meta['sigma_mm'],k=meta['k'],noise_seed=noise_seed(seed,subject),
                                        reference_intensity=ref,train_seconds=meta['train_seconds'],preprocess_seconds=prep_seconds,
                                        predict_seconds=prediction_seconds,evaluated_voxels=len(scoring),**metric)
                            stem=f'f{fnum}_{subject}_{algorithm}_{group}_{level:.2f}'
                            preview=pred.reshape(x.shape)[:,slice_id,:]
                            np.savez_compressed(out/f'predictions/{stem}_preview.npz',mri=noisy[:,slice_id,:],truth=y[:,slice_id,:],prediction=preview,slice_id=slice_id)
                            if mode=='full': np.save(out/f'predictions/{stem}.npy',pred.reshape(x.shape))
                            save_json(out/f'checkpoints/{stem}.json',record)
                            logging.info('done fold=%s subject=%s %s/%s noise=%s macro_f1=%.4f',fnum,subject,algorithm,group,level,metric['macro_f1'])
    from src.evaluation.visualization import export_results
    for exp in todo: export_results(out,exp)
    print(f'Artifacts: {out}')
    return out
