"""Reuse only mathematically identical A/baseline and C/std_voxel artifacts within V2."""
from pathlib import Path
import json,shutil,hashlib
import numpy as np,joblib
from src.data.load_data import ROOT,load_subject,foreground_mask
from src.v2.methods import specification,features
from src.experiments.runner import save_json

def run(out):
 out=Path(out).resolve(); image,y,spacing=load_subject('100_23'); mask=foreground_mask(image,spacing)
 prior=out/'equivalent_artifact_reuse.json'
 records=json.loads(prior.read_text()).get('models',[]) if prior.exists() else []
 for target,source in [('A','baseline'),('C','std_voxel')]:
  assert np.array_equal(features(image,mask,spacing,specification(target)),features(image,mask,spacing,specification(source)))
  for path in (out/'models').glob(f'f*_*_{source}.joblib'):
   dest=path.with_name(path.name.replace('_'+source+'.joblib','_'+target+'.joblib'))
   if dest.exists(): continue
   scaler,model,meta=joblib.load(path); meta=dict(meta,method=target,spec=dict(specification(target),algorithm=meta['algorithm']),reused_equivalent_model=str(path.relative_to(ROOT)))
   joblib.dump((scaler,model,meta),dest); save_json(dest.with_suffix('.json'),meta)
   records.append(dict(source=str(path.relative_to(ROOT)),target=str(dest.relative_to(ROOT))))
  for path in (out/'checkpoints').glob(f'singles_*_{source}_*_0.00.json'):
   row=json.loads(path.read_text()); stem=path.stem.replace('singles_','layers_',1).replace('_'+source+'_','_'+target+'_')
   dest=out/'checkpoints'/(stem+'.json')
   if dest.exists(): continue
   for suffix in ['.npy','_preview.npz']:
    sourcefile=out/'predictions'/(path.stem+suffix); targetfile=out/'predictions'/(stem+suffix)
    if not targetfile.exists(): shutil.copyfile(sourcefile,targetfile)
   row.update(phase='layers',method=target,reused_prediction_from=str(path.relative_to(ROOT)))
   save_json(dest,row)
 save_json(out/'equivalent_artifact_reuse.json',dict(scope='Within identical V2 run/config/folds only',feature_equivalence='Checked on actual MRI; A matches baseline exactly, C matches raw voxel-SD exactly',models=records,helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
 print('Reused equivalent models:',len(records))

if __name__=='__main__':
 import sys; run(sys.argv[1])
