"""V2 postprocessing only: never changes predictions or selects trained methods."""
import json,hashlib,argparse
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib.patches import Patch
ROOT=Path(__file__).resolve().parents[1]
COLORS=['#000000','#4FC3F7','#F5B7B1','#F7DC6F']; LABELS=['Other','CSF','GM','WM']
CMAP=ListedColormap(COLORS); NORM=BoundaryNorm([-.5,.5,1.5,2.5,3.5],4)
plt.rcParams.update({'font.size':9,'savefig.dpi':300,'axes.spines.top':False,'axes.spines.right':False})

def panel(ax,a,title):
 ax.imshow(a.T,cmap=CMAP,norm=NORM,origin='lower',interpolation='nearest'); ax.set_title(title); ax.axis('off'); ax.set_facecolor('black')

def segmentation(out,previews,titles,name):
 cols=min(5,len(previews)); rows=int(np.ceil(len(previews)/cols))
 fig,axes=plt.subplots(rows,cols,figsize=(3*cols,3*rows+.6),squeeze=False)
 for ax,a,title in zip(axes.flat,previews,titles): panel(ax,a,title)
 for ax in list(axes.flat)[len(previews):]: ax.axis('off')
 fig.legend(handles=[Patch(color=c,label=n) for c,n in zip(COLORS,LABELS)],loc='lower center',ncol=4,frameon=False)
 fig.subplots_adjust(bottom=.14 if rows==1 else .07,wspace=.03,hspace=.15); fig.savefig(out/name,bbox_inches='tight'); plt.close(fig)

def paired(frame,base='baseline'):
 rows=[]; rng=np.random.default_rng(4043)
 for alg,part in frame.groupby('algorithm'):
  pivot=part.pivot(index='subject',columns='method',values='macro_f1')
  if base not in pivot: continue
  for method in pivot:
   if method==base: continue
   d=(pivot[method]-pivot[base]).dropna().to_numpy()
   if len(d)<2: continue
   samples=d[rng.integers(0,len(d),(10000,len(d)))].mean(1)
   rows.append(dict(algorithm=alg,method=method,reference=base,n_subjects=len(d),paired_mean_delta=d.mean(),ci95_low=np.quantile(samples,.025),ci95_high=np.quantile(samples,.975),interpretation='descriptive subject bootstrap; exploratory, not multiplicity-adjusted significance'))
 return pd.DataFrame(rows)

def run(out):
 out=Path(out); figdir=out/'figures'; table=out/'tables'; figdir.mkdir(exist_ok=True); table.mkdir(exist_ok=True)
 df=pd.DataFrame([json.loads(p.read_text()) for p in sorted((out/'checkpoints').glob('*.json'))])
 if df.empty: raise ValueError('No completed predictions')
 full='mode' in df and set(df['mode'])=={'full'}
 if 'method' not in df: df['method']=df['group']
 if 'phase' not in df: df['phase']='rescored_v1'

 keys=['phase','fold','subject','algorithm','method']
 references=df[df.noise==0][keys+['macro_f1','CSF_f1','GM_f1','WM_f1']]
 references=references.rename(columns={m:m+'_clean' for m in ['macro_f1','CSF_f1','GM_f1','WM_f1']})
 df=df.merge(references,on=keys,validate='many_to_one')
 for metric in ['macro_f1','CSF_f1','GM_f1','WM_f1']: df[metric+'_drop']=df[metric+'_clean']-df[metric]
 df.to_csv(table/'per_subject_corrected.csv',index=False)
 df.groupby(['phase','algorithm','method','noise'])[[m+'_drop' for m in ['macro_f1','CSF_f1','GM_f1','WM_f1']]].agg(['mean','std','count']).to_csv(table/'noise_f1_drops.csv')
 runtimes=[]
 for path in (out/'models').glob('*.json') if (out/'models').exists() else []:
  meta=json.loads(path.read_text())
  if 'selection' not in meta: continue
  runtimes.append(dict(fold=meta['fold'],algorithm=meta['algorithm'],method=meta['method'],train_seconds=meta['train_seconds'],tuning_seconds=meta['tuning']['tuning_seconds'],sample_counts=meta['sample_counts'],reused_model=meta.get('reused_equivalent_model','')))
 if runtimes: pd.DataFrame(runtimes).to_csv(table/'model_runtime.csv',index=False)

 prefix='' if full or (out/'acceptance.json').exists() else 'SMOKE TEST: '
 numeric=['macro_f1','CSF_f1','GM_f1','WM_f1','background_false_positive_rate']
 df.groupby(['phase','algorithm','method','noise'])[numeric].agg(['mean','std','count']).to_csv(table/'summary.csv')
 df.groupby(['phase','fold','algorithm','method','noise'])[numeric].mean().to_csv(table/'per_fold.csv')
 clean=df[df.noise==0]
 for phase,part in clean.groupby('phase'):
  reference='A' if phase=='layers' else 'baseline'
  comparison=part
  if phase=='selected':
   comparison=pd.concat([part,clean[(clean.phase=='singles')&(clean.method=='baseline')]],ignore_index=True)
  paired(comparison,reference).to_csv(table/f'{phase}_paired_comparisons.csv',index=False)
 for (phase,alg,method,noise),part in df.groupby(['phase','algorithm','method','noise']):
  cm=np.sum([np.asarray(c) for c in part.confusion_matrix_4],axis=0)
  stem=f'{phase}_{alg}_{method}_{noise:.2f}'
  pd.DataFrame(cm,index=LABELS,columns=LABELS).to_csv(table/f'{stem}_confusion4.csv')
  pd.DataFrame(cm[1:,1:],index=LABELS[1:],columns=LABELS[1:]).to_csv(table/f'{stem}_tissue_confusion.csv')

 for phase,part in clean.groupby('phase'):
  groups=list(part.groupby(['algorithm','method']))
  fig,ax=plt.subplots(figsize=(max(7,len(groups)*.45),4))
  ax.bar(np.arange(len(groups)),[g.macro_f1.mean() for _,g in groups],yerr=[g.macro_f1.std() for _,g in groups],color='#8197a5',capsize=2)
  ax.set_xticks(range(len(groups)),labels=[a+'/'+b for (a,b),_ in groups],rotation=70,ha='right')
  ax.set(ylim=(0,1),ylabel='Corrected Macro-F1 (mean +/- SD)',title=prefix+phase)
  fig.tight_layout(); fig.savefig(figdir/f'{phase}_macro_f1.png'); plt.close(fig)
 for phase,part in df.groupby('phase'):
  entries=list(part.groupby(['algorithm','method','noise'])); cols=min(4,len(entries)); rows=int(np.ceil(len(entries)/cols))
  fig,axes=plt.subplots(rows,cols,figsize=(3*cols,3*rows),squeeze=False)
  for ax,((alg,method,noise),group) in zip(axes.flat,entries):
   cm=np.sum([np.asarray(c) for c in group.confusion_matrix_4],axis=0)
   norm=np.divide(cm,cm.sum(1)[:,None],out=np.zeros((4,4)),where=cm.sum(1)[:,None]>0)
   ax.imshow(norm,vmin=0,vmax=1,cmap='Blues')
   for i in range(4):
    for j in range(4): ax.text(j,i,f'{norm[i,j]:.2f}',ha='center',va='center',fontsize=7,color='white' if norm[i,j]>.5 else 'black')
   ax.set(xticks=range(4),yticks=range(4),xticklabels=LABELS,yticklabels=LABELS,xlabel='Prediction',ylabel='Ground truth',title=f'{alg}/{method}/{noise:.0%}')
  for ax in list(axes.flat)[len(entries):]: ax.axis('off')
  fig.tight_layout(); fig.savefig(figdir/f'{phase}_confusion4.png'); plt.close(fig)
 # Main rescore comparison: original predictions, new palette, same fixed subject/slice.
 if 'status' in df:
  source=ROOT/'results/full/db7ef88cac23'; sid=sorted(df.subject.unique())[0]
  previews=[]
  for alg in ['KMeans','KNN']:
   row=df[(df.subject==sid)&(df.algorithm==alg)&(df.method=='A')&(df.noise==0)].iloc[0]
   p=source/f'predictions/f{row.fold}_{sid}_{alg}_A_0.00_preview.npz'
   with np.load(p) as z:
    if not previews: previews.append(z['truth'])
    previews.append(z['prediction'])
  segmentation(figdir,previews,['Ground Truth','K-Means (V1 rescored)','KNN (V1 rescored)'],'v1_corrected_segmentation.png')
 else:
  def preview(row):
   name=f'{row.phase}_f{row.fold}_{row.algorithm}_{row.method}_{row.subject}_{row.noise:.2f}_preview.npz'
   with np.load(out/'predictions'/name) as z: return {k:z[k] for k in ['truth','prediction']}

  baseline=clean[(clean.phase=='singles')&(clean.method=='baseline')]
  common=set(baseline[baseline.algorithm=='KNN'].subject)&set(baseline[baseline.algorithm=='KMeans'].subject)
  if common:
   sid=sorted(common)[0]
   km=baseline[(baseline.subject==sid)&(baseline.algorithm=='KMeans')].iloc[0]
   knn=baseline[(baseline.subject==sid)&(baseline.algorithm=='KNN')].iloc[0]
   a,b=preview(km),preview(knn)
   segmentation(figdir,[a['truth'],a['prediction'],b['prediction']],['Ground Truth','K-Means baseline','KNN baseline'],'v2_baseline_comparison.png')

  # Predeclared primary sample: lexicographically first subject; QC also median and worst.
  for phase,part in clean.groupby('phase'):
   for alg,group in part.groupby('algorithm'):
    sid=sorted(group.subject.unique())[0]; example=group[group.subject==sid].sort_values('method')
    rows=list(example.itertuples()); items=[preview(rows[0])['truth']]+[preview(r)['prediction'] for r in rows]
    segmentation(figdir,items,['Ground Truth']+[r.method for r in rows],f'{phase}_{alg}_all_methods.png')
  base=clean[(clean.phase=='singles')&(clean.algorithm=='KNN')&(clean.method=='baseline')].sort_values('macro_f1')
  if len(base):
   cases=[base.iloc[0],base.iloc[len(base)//2],base.iloc[-1]]
   chosen=[]
   for label,row in zip(['Lowest baseline F1','Median baseline F1','Highest baseline F1'],cases):
    p=preview(row); segmentation(figdir,[p['truth'],p['prediction']],['Ground Truth',label+' / '+row.subject],f'qc_{label.split()[0].lower()}.png')
    chosen.append(dict(subject=row.subject,criterion=label,score=row.macro_f1))
   (out/'display_case_selection.json').write_text(json.dumps(chosen,indent=2))
  nested=clean[(clean.phase=='selected')&(clean.algorithm=='KNN')]
  if len(nested) and len(base):
   sid=sorted(set(base.subject)&set(nested.subject))[0]; b=base[base.subject==sid].iloc[0]; n=nested[nested.subject==sid].iloc[0]
   bp,np_=preview(b),preview(n); segmentation(figdir,[bp['truth'],bp['prediction'],np_['prediction']],['Ground Truth','Corrected KNN baseline','Nested-CV selected KNN'],'baseline_vs_nested_selected.png')
 for phase,part in clean.groupby('phase'):
  means=part.groupby(['algorithm','method'])[numeric[:4]].mean()
  fig,ax=plt.subplots(figsize=(max(7,len(means)*.45),4))
  x=np.arange(len(means))
  for i,tissue in enumerate(LABELS[1:]): ax.bar(x+(i-1)*.25,means[tissue+'_f1'],.25,label=tissue,color=COLORS[i+1])
  ax.set_xticks(x,labels=[a+'/'+b for a,b in means.index],rotation=70,ha='right'); ax.set_ylim(0,1); ax.set_ylabel('Corrected tissue F1'); ax.set_title(prefix+phase); ax.legend(); fig.tight_layout(); fig.savefig(figdir/f'{phase}_tissue_f1.png'); plt.close(fig)
 for phase,part in df.groupby('phase'):
  if part.noise.nunique()<2: continue
  fig,ax=plt.subplots(figsize=(9,5))
  for (alg,method),group in part.groupby(['algorithm','method']):
   stats=group.groupby('noise').macro_f1.agg(['mean','std'])
   ax.errorbar(stats.index*100,stats['mean'],yerr=stats['std'],marker='o',label=alg+'/'+method,capsize=2)
  ax.set(xlabel='Gaussian noise (% robust intensity range)',ylabel='Corrected Macro-F1 (subject mean +/- SD)',ylim=(0,1),title=prefix+'Noise robustness'); ax.legend(fontsize=7,ncol=2); fig.tight_layout(); fig.savefig(figdir/f'{phase}_noise.png'); plt.close(fig)
 (out/'visualization_manifest.json').write_text(json.dumps(dict(palette=COLORS,interpolation='nearest',metric='full4_tissue_macro_v2',postprocessor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
 print('Reported:',out)

if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('directory'); a=p.parse_args(); run(a.directory)
