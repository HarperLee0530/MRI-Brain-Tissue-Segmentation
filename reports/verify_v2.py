"""Validate V2 outputs without choosing methods from outer-test performance."""
import argparse,json,sys
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.v2.metrics import evaluate,from_confusion,VERSION
from src.v2.methods import SINGLES
from src.data.load_data import load_subject,ROOT


def run(out,phase='singles',methods=None):
 out=Path(out); manifest=json.loads((out/'manifest.json').read_text()); folds=manifest['folds']
 names=methods or (SINGLES if phase=='singles' else ['A','B','C','D'] if phase=='layers' else ['nested_selected'])
 km=[n for n in names if n in ['baseline','normalization','std_voxel','std_small','std_large','A','B','C','D','nested_selected']]
 n=sum(len(f['test']) for f in folds); levels=1 if phase=='singles' else 3
 paths=sorted((out/'checkpoints').glob(phase+'_*.json'))
 expected=n*(len(names)+len(km))*levels
 assert len(paths)==expected,(len(paths),expected)
 seen=set(); raw=[]; truth={}; noise_images={}
 for path in paths:
  r=json.loads(path.read_text()); key=tuple(r[k] for k in ['fold','subject','algorithm','method','noise'])
  assert key not in seen; seen.add(key)
  assert r['metric_version']==VERSION
  cm=np.array(r['confusion_matrix_4']); m=from_confusion(cm)
  assert np.isclose(m['macro_f1'],r['macro_f1'])
  if r['subject'] not in truth: truth[r['subject']]=load_subject(r['subject'])[1]
  y=truth[r['subject']]; assert cm.sum()==y.size
  prediction=np.load(out/'predictions'/(path.stem+'.npy'),mmap_mode='r')
  assert prediction.shape==y.shape
  assert np.isclose(evaluate(y,prediction)['macro_f1'],r['macro_f1'])
  with np.load(out/'predictions'/(path.stem+'_preview.npz')) as z:
   nk=(r['subject'],r['noise'])
   digest=__import__('hashlib').sha256(z['mri'].tobytes()).hexdigest()
   if nk in noise_images: assert noise_images[nk]==digest
   noise_images[nk]=digest
  raw.append(r)
 for path in (out/'models').glob('*.json'):
  meta=json.loads(path.read_text())
  if 'tuning' not in meta: continue
  tr,te=set(meta['train_subjects']),set(meta['test_subjects']); inner=set(meta['tuning']['inner_train']); val=set(meta['tuning']['validation_subjects'])
  assert not tr&te and not inner&val and inner|val<=tr
  assert not (inner|val)&te
 record=dict(phase=phase,rows=len(paths),subjects=n,mode=manifest['mode'],complete_volume_metrics='passed',
             stored_prediction_rescoring='passed',noise_image_consistency='passed',nested_subject_isolation='passed')
 (out/f'acceptance_{phase}.json').write_text(json.dumps(record,indent=2))
 print(json.dumps(record,indent=2)); return record

if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('directory'); p.add_argument('--phase',default='singles'); p.add_argument('--methods',nargs='+'); a=p.parse_args(); run(a.directory,a.phase,a.methods)
