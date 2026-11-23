"""Supplemental diagnostics from frozen V2 artifacts; no model selection."""
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd,joblib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.data.load_data import load_subject
from reports.v2_reporting import paired,LABELS

def run(out):
 out=Path(out); table=out/'tables'; table.mkdir(exist_ok=True)
 df=pd.DataFrame([json.loads(p.read_text()) for p in sorted((out/'checkpoints').glob('*.json'))])
 channels={'gray':['gray'],'spatial':['gray','x','y','z'],'mean':['gray','mean'],'gradient':['gray','gradient'],'std_voxel':['gray','std'],'std_physical':['gray','std'],'mean_std':['gray','mean','std'],'mean_std_gradient':['gray','mean','std','gradient']}
 feature_rows=[]; clusters=[]
 for p in sorted((out/'models').glob('*.json')):
  m=json.loads(p.read_text())
  if 'selection' not in m: continue
  for i,name in enumerate(channels[m['spec']['features']]):
   variance=np.asarray(m['scaled_variance'])
   feature_rows.append(dict(fold=m['fold'],algorithm=m['algorithm'],method=m['method'],channel=name,dimension=m['features'],training_raw_variance=m['scaler_scale'][i]**2,training_scaled_variance=variance[i],expected_squared_distance_share=variance[i]/variance.sum(),note='Trace-based expectation for independent draws from training distribution; not causal feature importance'))
  if m['algorithm']=='KMeans':
   scaler,model,_=joblib.load(p.with_suffix('.joblib'))
   for c,center in enumerate(model.model.cluster_centers_):
    clusters.append(dict(fold=m['fold'],method=m['method'],cluster=c,mapped_tissue=LABELS[int(model.mapping[c])],scaled_center=center.tolist(),original_feature_center=scaler.inverse_transform([center])[0].tolist(),training_tissue_mapping_counts=model.mapping_counts[c].tolist()))
 pd.DataFrame(feature_rows).to_csv(table/'feature_distance_diagnostics.csv',index=False)
 pd.DataFrame(clusters).to_csv(table/'kmeans_cluster_mapping.csv',index=False)
 supports=[]
 for sid in sorted(df.subject.unique()):
  _,_,spacing=load_subject(sid)
  for radius in [1.5,3.0]:
   box=2*np.ceil(radius/spacing).astype(int)+1
   supports.append(dict(subject=sid,nominal_radius_mm=radius,spacing_array_mm=spacing.tolist(),window_voxels=box.tolist(),actual_center_to_edge_mm=(((box-1)/2)*spacing).tolist()))
 pd.DataFrame(supports).to_csv(table/'physical_neighborhood_support.csv',index=False)
 stats=['macro_f1','tissue_only_macro_f1','background_false_positive_rate','background_false_positives','predicted_tissue_contamination','voxel_accuracy','balanced_accuracy']
 stats=[m for m in stats if m in df]
 stats += [t+'_'+m for t in ['CSF','GM','WM'] for m in ['precision','recall','f1','tp','fp','fn'] if t+'_'+m in df]
 df.groupby(['phase','algorithm','method','noise'])[stats].agg(['mean','std','count']).to_csv(table/'all_metric_summary.csv')
 for (phase,alg,method,noise),part in df.groupby(['phase','algorithm','method','noise']):
  cm=np.sum([np.asarray(c) for c in part.confusion_matrix_4],axis=0)
  normalized=np.divide(cm,cm.sum(1)[:,None],out=np.zeros((4,4)),where=cm.sum(1)[:,None]>0)
  pd.DataFrame(normalized,index=LABELS,columns=LABELS).to_csv(table/f'{phase}_{alg}_{method}_{noise:.2f}_confusion4_row_normalized.csv')
 baselines=df[(df.phase=='singles')&(df.method=='baseline')&(df.noise==0)].copy()
 baselines['method']=baselines['algorithm']; baselines['algorithm']='KMeans_vs_KNN'
 paired(baselines,'KMeans').to_csv(table/'baseline_algorithm_paired_ci.csv',index=False)
 csf=pd.read_csv(ROOT/'results/v2/audit/csf_errors.csv'); rows=[]
 for alg,part in csf.groupby('algorithm'):
  csf_total=part.csf_voxels.sum(); errors=part.csf_false_negatives.sum()
  rows.append(dict(algorithm=alg,csf_voxels=int(csf_total),false_negatives=int(errors),false_negative_rate=errors/csf_total,to_other_fraction=part.csf_predicted_0.sum()/csf_total,to_GM_fraction=part.csf_predicted_2.sum()/csf_total,to_WM_fraction=part.csf_predicted_3.sum()/csf_total,boundary_error_rate=part.boundary_csf_errors.sum()/part.boundary_csf_voxels.sum(),interior_error_rate=part.interior_csf_errors.sum()/part.interior_csf_voxels.sum(),boundary_share_of_errors=part.boundary_csf_errors.sum()/errors,note='V1 raw-baseline diagnostic, pooled counts, not subject-mean performance or optimization input'))
 pd.DataFrame(rows).to_csv(table/'v1_csf_error_diagnostics.csv',index=False)
 (out/'diagnostics_manifest.json').write_text(json.dumps(dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),selection_usage='none'),indent=2))
 print('Supplemental diagnostics:',len(feature_rows),'feature rows;',len(clusters),'cluster rows')

if __name__=='__main__': run(sys.argv[1])
