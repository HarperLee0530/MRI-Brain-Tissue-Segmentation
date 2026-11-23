import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.data.load_data import load_subject,foreground_mask,subjects,ROOT
rows=[]
for subject in subjects():
    x,y,spacing=load_subject(subject)
    mask=foreground_mask(x,spacing)
    row=dict(subject=subject,candidate_voxels=int(mask.sum()),annotated_voxels=int((y>0).sum()),
             covered_annotated_voxels=int(np.count_nonzero(mask&(y>0))))
    for cls,name in enumerate(['CSF','GM','WM'],1):
        truth=y==cls
        row[name+'_mask_coverage']=float(np.count_nonzero(mask&truth)/np.count_nonzero(truth))
    rows.append(row)
pd.DataFrame(rows).to_csv(ROOT/'data/metadata/mri_mask_coverage_audit.csv',index=False)
print('Fixed MRI-only mask coverage recorded for all 20 subjects; no parameters changed.')
print(pd.DataFrame(rows)[['CSF_mask_coverage','GM_mask_coverage','WM_mask_coverage']].agg(['min','mean']).to_string())
