import json,hashlib,time
from pathlib import Path
import numpy as np
import pandas as pd
from src.data.load_data import ROOT,load_subject
from src.v2.metrics import evaluate,VERSION
from src.experiments.runner import save_json

def run():
    source=ROOT/'results/full/db7ef88cac23'
    fingerprint=hashlib.sha256((Path(__file__).with_name('metrics.py')).read_bytes()).hexdigest()
    out=ROOT/'results/v2/rescored_v1'/fingerprint[:12]
    (out/'checkpoints').mkdir(parents=True,exist_ok=True)
    manifest=dict(status='rescored_not_retrained',metric_version=VERSION,metric_sha256=fingerprint,source_run=str(source.relative_to(ROOT)),
                  evaluation='Every voxel in the valid published MRI volume',
                  background_fpr_denominator='All voxels whose true class is Other',
                  contamination_denominator='All voxels predicted as any tissue',
                  source_manifest=json.loads((source/'manifest.json').read_text()))
    save_json(out/'manifest.json',manifest)
    rows=[]; start=time.perf_counter(); current=None
    for checkpoint in sorted((source/'checkpoints').glob('*.json')):
        old=json.loads(checkpoint.read_text()); target=out/'checkpoints'/checkpoint.name
        if target.exists(): rows.append(json.loads(target.read_text())); continue
        if current!=old['subject']:
            x,y,spacing=load_subject(old['subject']); current=old['subject']
        pred_path=source/'predictions'/(checkpoint.stem+'.npy')
        pred=np.load(pred_path,mmap_mode='r')
        result=evaluate(y,pred)
        if not np.isclose(result['tissue_only_macro_f1'],old['macro_f1'],atol=1e-12): raise ValueError('Historical score mismatch')
        with pred_path.open('rb') as stream: digest=hashlib.file_digest(stream,'sha256').hexdigest()
        row={k:old[k] for k in ['fold','subject','algorithm','group','noise']}
        row.update(status='rescored_not_retrained',historical_macro_f1=old['macro_f1'],prediction_sha256=digest,**result)
        save_json(target,row); rows.append(row)
        if len(rows)%24==0: print('Rescored',len(rows),'/480',flush=True)
    df=pd.DataFrame(rows); df['metric_correction_delta']=df.macro_f1-df.historical_macro_f1
    df.to_csv(out/'per_subject.csv',index=False)
    cols=['historical_macro_f1','macro_f1','tissue_only_macro_f1','metric_correction_delta','CSF_f1','GM_f1','WM_f1','background_false_positives','background_false_positive_rate']
    df.groupby(['algorithm','group','noise'])[cols].agg(['mean','std','count']).to_csv(out/'summary.csv')
    baseline=df[(df.group=='A')&(df.noise==0)]
    baseline.groupby('algorithm')[cols].mean().to_csv(out/'v1_corrected_baseline.csv')
    assert len(df)==480 and df.valid_volume_voxels.min()>3000000
    save_json(out/'acceptance.json',dict(rows=len(df),historical_scores_reproduced=True,elapsed_seconds=time.perf_counter()-start))
    print(baseline.groupby('algorithm')[['historical_macro_f1','macro_f1','CSF_f1','GM_f1','WM_f1','background_false_positive_rate']].mean().to_string(),flush=True)
    (ROOT/'results/v2/LATEST_RESCORE.txt').write_text(str(out.relative_to(ROOT)),encoding='utf-8')
    print('Rescored output:',out,flush=True)
    return out

if __name__=='__main__': run()
