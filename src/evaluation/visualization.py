import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from .metrics import NAMES,summarize,f1_drop
COLORS=['#111111','#7fa6b5','#bd9f91','#e2d5a9']
CMAP=ListedColormap(COLORS)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':120,'savefig.dpi':300})

def save(fig,path):
    fig.tight_layout(); fig.savefig(path,bbox_inches='tight'); plt.close(fig)

def segmentation(ax,a,title):
    ax.imshow(a.T,cmap=CMAP,vmin=0,vmax=3,origin='lower',interpolation='nearest')
    ax.set_title(title); ax.axis('off')

def preview(out,row):
    return np.load(out/f"predictions/f{int(row.fold)}_{row.subject}_{row.algorithm}_{row.group}_{row.noise:.2f}_preview.npz")

def matrices(out,frame,name):
    keys=list(frame.groupby(['algorithm','group','noise'],sort=True))
    cols=4 if len(keys)>2 else 2; rows=int(np.ceil(len(keys)/cols))
    fig,axes=plt.subplots(rows,cols,figsize=(3.1*cols,2.8*rows),squeeze=False)
    for ax,((algorithm,group,noise),part) in zip(axes.flat,keys):
        cm=np.sum(np.array(part.confusion_matrix.tolist()),axis=0)
        missed=np.sum(np.array(part.missed_tissue.tolist()),axis=0)
        denominator=cm.sum(axis=1)+missed
        normalized=np.divide(cm,denominator[:,None],out=np.zeros((3,3)),where=denominator[:,None]>0)
        ax.imshow(normalized,vmin=0,vmax=1,cmap='Blues')
        for i in range(3):
            for j in range(3): ax.text(j,i,f'{normalized[i,j]:.2f}',ha='center',va='center',color='white' if normalized[i,j]>.55 else '#333333',fontsize=8)
        ax.set(xticks=range(3),yticks=range(3),xticklabels=NAMES,yticklabels=NAMES,xlabel='Prediction',ylabel='Ground Truth',title=f'{algorithm} / {group} / {noise:.0%}')
        pd.DataFrame(cm,index=NAMES,columns=NAMES).to_csv(out/f'tables/{name}_{algorithm}_{group}_{noise:.2f}_counts.csv')
        pd.DataFrame(normalized,index=NAMES,columns=NAMES).to_csv(out/f'tables/{name}_{algorithm}_{group}_{noise:.2f}_normalized.csv')
    for ax in list(axes.flat)[len(keys):]: ax.axis('off')
    fig.suptitle('Tissue confusion matrices (rows: truth; columns: prediction)',y=1.01)
    save(fig,out/f'figures/{name}.png')

def export_results(out,experiment):
    out=Path(out); data=[json.loads(p.read_text(encoding='utf-8')) for p in sorted((out/'checkpoints').glob('*.json'))]
    if not data: raise ValueError('No completed checkpoints')
    df=pd.DataFrame(data)
    if experiment==1: df=df[(df.noise==0)&(df.group=='A')].copy()
    if experiment==2: df=df[df.noise==0].copy()
    if experiment==3:
        clean=df[df.noise==0][['fold','subject','algorithm','group','macro_f1']].rename(columns={'macro_f1':'clean_macro_f1'})
        df=df.merge(clean,on=['fold','subject','algorithm','group'],validate='many_to_one')
        df['f1_drop']=df.clean_macro_f1-df.macro_f1
        for tissue in NAMES:
            lookup={(r.fold,r.subject,r.algorithm,r.group):getattr(r,tissue+'_f1') for r in df[df.noise==0].itertuples()}
            df[tissue+'_f1_drop']=[lookup[(r.fold,r.subject,r.algorithm,r.group)]-getattr(r,tissue+'_f1') for r in df.itertuples()]
    manifest=json.loads((out/'manifest.json').read_text(encoding='utf-8'))
    n_subjects=sum(len(f['test']) for f in manifest['folds'])
    expected=n_subjects*(2 if experiment==1 else 8 if experiment==2 else 8*len(manifest['config']['noise_levels']))
    if len(df)!=expected: raise ValueError(f'Incomplete experiment {experiment}: {len(df)}/{expected} subject conditions')
    table=df.copy()
    for c in ['confusion_matrix','normalized_confusion_matrix','missed_tissue','support']: table[c]=table[c].apply(json.dumps)
    table.to_csv(out/f'tables/experiment{experiment}_results.csv',index=False)
    summary=summarize(df,['algorithm','group','noise'])
    summary.to_csv(out/f'tables/experiment{experiment}_summary.csv')
    matrices(out,df,f'experiment{experiment}_confusion_matrices')
    label='SMOKE TEST - ' if manifest['mode']=='smoke' else ''
    if experiment in (1,2):
        groups=['A'] if experiment==1 else list('ABCD')
        fig,ax=plt.subplots(figsize=(7,4))
        for j,alg in enumerate(['KMeans','KNN']):
            means=[]; std=[]
            for group in groups:
                scores=df[(df.algorithm==alg)&(df.group==group)].macro_f1
                means.append(scores.mean()); std.append(scores.std(ddof=1))
            ax.bar(np.arange(len(groups))+(j-.5)*.34,means,.34,yerr=std,capsize=3,label=alg,color=['#7897aa','#b29a86'][j])
        ax.set(xticks=range(len(groups)),xticklabels=groups,ylim=(0,1),xlabel='Processing configuration',ylabel='Subject Macro-F1 (mean +/- SD)',title=label+('Original intensity comparison' if experiment==1 else 'Preprocessing and local-feature ablation'))
        ax.legend(); save(fig,out/f"figures/experiment{experiment}_{'comparison' if experiment==1 else 'ablation'}.png")
        subject=sorted(df.subject.unique())[0]
        example=df[df.subject==subject]
        fig,axes=plt.subplots(2,len(groups)+2,figsize=(3*(len(groups)+2),6),squeeze=False)
        for i,alg in enumerate(['KMeans','KNN']):
            first=preview(out,example[example.algorithm==alg].iloc[0])
            axes[i,0].imshow(first['mri'].T,cmap='gray',origin='lower'); axes[i,0].set_title(f'{subject}: MRI'); axes[i,0].axis('off')
            segmentation(axes[i,1],first['truth'],'Ground Truth')
            for j,group in enumerate(groups):
                r=example[(example.algorithm==alg)&(example.group==group)].iloc[0]
                segmentation(axes[i,j+2],preview(out,r)['prediction'],f'{alg} / {group}')
        fig.legend(handles=[Patch(color=COLORS[i],label=name) for i,name in enumerate(NAMES,1)],loc='lower center',ncol=3,bbox_to_anchor=(.5,-.02))
        save(fig,out/f'figures/experiment{experiment}_segmentation_comparison.png')
    else:
        fig,ax=plt.subplots(figsize=(8,5))
        palette=['#6e8fa0','#b49b86','#8d9d86','#a094aa']
        for j,group in enumerate('ABCD'):
            for algorithm in ['KMeans','KNN']:
                part=df[(df.group==group)&(df.algorithm==algorithm)].groupby('noise').macro_f1.agg(['mean','std'])
                ax.errorbar(part.index*100,part['mean'],yerr=part['std'],color=palette[j],linestyle='-' if algorithm=='KNN' else '--',marker='o',capsize=2,label=f'{algorithm}/{group}')
        ax.set(xlabel='Simulated Gaussian noise (% of robust MRI range)',ylabel='Subject Macro-F1 (mean +/- SD)',ylim=(0,1),title=label+'Noise robustness'); ax.legend(ncol=2,fontsize=8)
        save(fig,out/'figures/experiment3_robustness_curves.png')
        subject=sorted(df.subject.unique())[0]; examples=df[(df.subject==subject)&(df.algorithm=='KMeans')&(df.group=='A')].sort_values('noise')
        fig,axes=plt.subplots(1,len(examples),figsize=(10,3),squeeze=False)
        for ax,(_,r) in zip(axes.flat,examples.iterrows()):
            ax.imshow(preview(out,r)['mri'].T,cmap='gray',origin='lower'); ax.set_title(f'Noise {r.noise:.0%}'); ax.axis('off')
        save(fig,out/'figures/experiment3_noise_examples.png')
        df.groupby(['algorithm','group','noise'])[['f1_drop']+[n+'_f1_drop' for n in NAMES]].agg(['mean','std']).to_csv(out/'tables/experiment3_f1_drop.csv')
    lines=[f'# Experiment {experiment} - {manifest["mode"]}', '',manifest['smoke_warning'], '',f'Completed subject-condition rows: {len(df)}.', 'Scoring excludes background truth. Missed tissue predictions count as false negatives; see missed_tissue in CSV.', 'Runtime: train_seconds is the fitted model cost repeated for each test subject; do not sum it across subject rows.', 'KMeans uses training labels only for permutation mapping; KNN uses them for fitting. This compares different supervision regimes.','']
    aggregate=df.groupby(['algorithm','group','noise']).macro_f1.agg(['mean','std'])
    lines.append(aggregate.to_string())
    if experiment==1:
        tissue=df[[n+'_f1' for n in NAMES]].mean(); lines.append('\nLowest mean tissue F1: '+tissue.idxmin())
        for algorithm,part in df.groupby('algorithm'):
            cm=np.sum(np.array(part.confusion_matrix.tolist()),axis=0)
            lines.append(f'{algorithm}: GM->WM={cm[1,2]} / total annotated GM={int(sum(np.array(part.support.tolist())[:,1]))}.')
    if experiment==2:
        pivot=df.pivot(index=['subject','algorithm'],columns='group',values='macro_f1')
        interaction=pivot.D-pivot.B-pivot.C+pivot.A
        for algorithm,part in interaction.groupby(level='algorithm'):
            lines.append(f'Descriptive interaction (D-B-C+A), {algorithm}: mean={part.mean():.6f}, SD={part.std():.6f}; no causal/significance claim.')
        for left,right in [('A','B'),('A','C'),('B','D'),('C','D')]:
            d=pivot[right]-pivot[left]
            lines.append(f'{right}-{left} paired subject mean change: {d.groupby(level="algorithm").mean().to_dict()}')
    if experiment==3:
        for (algorithm,noise),part in df.groupby(['algorithm','noise']):
            best=part.groupby('group').macro_f1.mean().idxmax()
            lines.append(f'{algorithm}, noise={noise:.0%}: highest absolute mean F1 configuration={best}; descriptive result only.')
        for algorithm,part in df[df.noise==df.noise.max()].groupby('algorithm'):
            lines.append(f'{algorithm}: highest-noise mean Macro-F1 drop={part.f1_drop.mean():.6f}; most affected tissue='+part[[n+'_f1_drop' for n in NAMES]].mean().idxmax())
    (out/f'experiment{experiment}_analysis.md').write_text('\n'.join(lines),encoding='utf-8')
