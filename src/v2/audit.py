import json
from pathlib import Path
import numpy as np,pandas as pd,nibabel as nib
from scipy import ndimage
from src.data.load_data import ROOT,RAW,load_subject,subjects,foreground_mask
from src.v2.metrics import confusion

def run():
 out=ROOT/'results/v2/audit'; out.mkdir(parents=True,exist_ok=True); rows=[]; errors=[]; orientations=[]
 source=ROOT/'results/full/db7ef88cac23'
 checkpoints=[json.loads(p.read_text()) for p in (source/'checkpoints').glob('*.json')]
 for sid in subjects():
  x,y,spacing=load_subject(sid); mask=foreground_mask(x,spacing)
  t=y>0; tissue=int(t.sum()); candidate=int(mask.sum())
  rows.append(dict(subject=sid,candidate_voxels=candidate,true_tissue_voxels=tissue,
                   tissue_coverage=float((mask&t).sum()/tissue),tissue_omission_rate=float((~mask&t).sum()/tissue),
                   other_contamination=float((mask&~t).sum()/candidate),csf_frequency_in_tissue=float((y==1).sum()/tissue),
                   csf_candidate_frequency=float((mask&(y==1)).sum()/candidate)))
  # Audit only; this label-derived boundary never feeds masking/features/selection.
  csf=y==1; interior=ndimage.binary_erosion(csf); boundary=csf&~interior
  for alg in ['KNN','KMeans']:
   cp=next(c for c in checkpoints if c['subject']==sid and c['algorithm']==alg and c['group']=='A' and c['noise']==0)
   stem=f"f{cp['fold']}_{sid}_{alg}_A_0.00"
   pred=np.load(source/f'predictions/{stem}.npy',mmap_mode='r')
   err=dict(subject=sid,algorithm=alg,csf_voxels=int(csf.sum()),csf_false_negatives=int((csf&(pred!=1)).sum()),
            boundary_csf_voxels=int(boundary.sum()),boundary_csf_errors=int((boundary&(pred!=1)).sum()),
            interior_csf_voxels=int(interior.sum()),interior_csf_errors=int((interior&(pred!=1)).sum()))
   for c in range(4): err['csf_predicted_'+str(c)]=int((csf&(pred==c)).sum())
   errors.append(err)
  image=nib.load(RAW/'20Normals_T1_8bit'/f'{sid}.hdr')
  orientations.append(dict(subject=sid,axis_codes=list(nib.aff2axcodes(image.affine)),shape=list(x.shape),spacing=spacing.tolist()))
 pd.DataFrame(rows).to_csv(out/'mask_and_sampling.csv',index=False)
 pd.DataFrame(errors).to_csv(out/'csf_errors.csv',index=False)
 assert len({tuple(a['axis_codes']) for a in orientations})==1
 (out/'orientation.json').write_text(json.dumps(dict(subjects=orientations,coordinate_policy='Relative image-mask center and physical extent; no assumption of voxelwise anatomical registration'),indent=2))
 print('Mask, CSF and orientation audits saved:',out,flush=True)

if __name__=='__main__': run()
