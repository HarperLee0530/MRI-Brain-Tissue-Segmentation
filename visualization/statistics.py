"""Archive-driven statistical figures with explicit subject/voxel weighting."""
import json
import subprocess

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import PathPatch
from matplotlib.path import Path
import numpy as np
import pandas as pd

from visualization.brain import COLORS, grid, palette
from visualization.prediction_provider import V2, V41, digest
from v3.run import write
from v4_reproduce import FORMAL

SERIES = ["#8094AF","#55B8A5","#a993c4","#ca9e6c"]
METRICS = ["macro_f1","CSF_recall","GM_recall","WM_recall","background_false_positive_rate"]
SHORT = ["Macro-F1","CSF recall","GM recall","WM recall","Other FP"]


def render(root, theme):
    palette(theme)
    light=theme=="paper"
    plt.rcParams.update({"axes.facecolor":"white" if light else "#15181D",
                         "axes.spines.top":False,"axes.spines.right":False,
                         "grid.alpha":.2,"axes.edgecolor":"#8094AF"})
    path4=FORMAL/"per_subject.csv"; path41=V41/"per_subject.csv"
    a,b,c=map(pd.read_csv,(path4,path41,V2))
    sets={"V3":a[a.group.eq("G0")],"V4 G3":a[a.group.eq("G3")],"V4.1":b[b.group.eq("R2")]}
    clean={n:d[d.noise.eq(0)].set_index("subject").sort_index() for n,d in sets.items()}
    dest=root/theme
    dest.mkdir(parents=True,exist_ok=True)
    rev=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()

    def save(fig,name,title,paths,method):
        fig.suptitle(title,fontsize=15,fontweight="bold")
        fig.savefig(dest/f"{name}.png",dpi=300)
        fig.savefig(dest/f"{name}.pdf")
        plt.close(fig)
        write(dest/f"{name}.json",dict(title=title,source_commit=rev,method=method,
                                      run_ids=[FORMAL.name,V41.name,"36f4c55febf9"],
                                      sources=[dict(path=p.relative_to(FORMAL.parents[3]).as_posix(),
                                                    sha256=digest(p)) for p in paths]))

    fig,axes=grid(1,1,(13,4)); ax=axes[0,0]
    ax.axis("off")
    labels=["Dataset\npreparation","V1\nAlgorithm\ncomparison","V2\nFeature\nengineering","V3\nSampling &\nspatial scaling",
            "Bottleneck\ndiagnosis","V4\nBinary tissue\ngate","Full-volume\nevaluation"]
    for i,label in enumerate(labels):
        x=.07+i*.143
        ax.text(x,.64,label,ha="center",va="center",fontsize=10,transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=.55",facecolor="#294f50" if not light else "#e8f3f1",
                          edgecolor=SERIES[1] if i in (4,5) else SERIES[0]))
        if i: ax.annotate("",xy=(x-.057,.64),xytext=(x-.092,.64),xycoords="axes fraction",
                          arrowprops=dict(arrowstyle="->",color=SERIES[0]))
    ax.annotate("V4.1 recall protection  ·  V5 mask ablation  ·  V5.1 mask refinement",
                xy=(.78,.47),xytext=(.52,.24),xycoords="axes fraction",ha="center",
                arrowprops=dict(arrowstyle="-",linestyle="dashed",color=SERIES[2]),fontsize=10)
    save(fig,"01_framework","Error-driven MRI segmentation research",[FORMAL/"manifest.json"],"Research stages and supplementary branches")

    fig,axes=grid(1,2,(12,5))
    for ax,(name,d) in zip(axes.flat, list(clean.items())[:2]):
        counts=np.sum([np.asarray(json.loads(x)) for x in d.confusion_matrix_4],axis=0)
        total=counts.sum(); heights=counts/total*.74
        left=np.r_[.11,.11+np.cumsum(heights.sum(axis=1)[:-1])+np.arange(1,4)*.023]
        right=np.r_[.11,.11+np.cumsum(heights.sum(axis=0)[:-1])+np.arange(1,4)*.023]
        l,r=left.copy(),right.copy()
        ax.set(xlim=(0,1),ylim=(0,1),title=name); ax.axis("off")
        for i in range(4):
            for j in range(4):
                h=heights[i,j]; y,z=l[i],r[j]
                points=[(.21,y),(.45,y),(.55,z),(.79,z),(.79,z+h),(.55,z+h),(.45,y+h),(.21,y+h),(.21,y)]
                codes=[1,4,4,4,2,4,4,4,79]
                ax.add_patch(PathPatch(Path(points,codes),facecolor=SERIES[i],edgecolor="none",
                                       alpha=.30 if i==j else .85))
                l[i]+=h; r[j]+=h
        for i,n in enumerate(("Other","CSF","GM","WM")):
            y = (.35,.79,.85,.91)[i]
            props=dict(arrowstyle="-",color=SERIES[0],lw=.55)
            ax.annotate(n, (.21,left[i]+heights.sum(axis=1)[i]/2),xytext=(.15,y),
                        ha="right",va="center",fontsize=9,arrowprops=props)
            ax.annotate(n, (.79,right[i]+heights.sum(axis=0)[i]/2),xytext=(.85,y),
                        va="center",fontsize=9,arrowprops=props)
        ax.text(.20,.96,"True",ha="right");ax.text(.80,.96,"Predicted")
        ax.text(.5,.055,f"Other → GM: {counts[0,2]:,}   ·   Tissue → Other: {counts[1:,0].sum():,}\n"
                f"Other → CSF: {counts[0,1]:,}   ·   CSF → GM: {counts[1,2]:,}",
                ha="center",va="center",fontsize=8)
    save(fig,"11_sankey","Confusion flow | pooled voxel counts",[path4],"Ribbon width equals fraction of pooled voxels")

    limit=max(.35, max(float((d[METRICS]-clean["V3"][METRICS]).abs().max().max())
                       for d in clean.values()))
    for delta in (False,True):
        fig,axes=grid(1,5,(13,7))
        for ax,k,label in zip(axes.flat,METRICS,SHORT):
            data=pd.DataFrame({n:d[k] for n,d in clean.items()})
            if delta: data=data.sub(data.V3,axis=0)
            im=ax.imshow(data,cmap="RdBu" if delta else "viridis",aspect="auto",
                         norm=TwoSlopeNorm(0,-limit,limit) if delta else None,
                         **({} if delta else dict(vmin=0,vmax=1)))
            ax.set_title(label,fontsize=9);ax.set_xticks(range(3),data.columns,rotation=35,ha="right")
            ax.set_yticks(range(len(data)),data.index if k==METRICS[0] else [])
        fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.5)
        save(fig,"12_delta" if delta else "12_heatmap","Subject metric deltas vs V3" if delta else "Subject performance matrix",
             [path4,path41],"Rows are subjects; across models use shared limits")

    fig,axes=grid(1,2,(12,7))
    for ax,(n1,n2) in zip(axes.flat,[("V3","V4 G3"),("V4 G3","V4.1")]):
        x,y=clean[n1].macro_f1,clean[n2].macro_f1
        diff=(y-x).sort_values(); x,y=x[diff.index],y[diff.index]
        pos=np.arange(len(diff)); colors=np.where(diff>0,"#55B8A5",np.where(diff<0,"#DD7777","#a4aab5"))
        ax.hlines(pos,x,y,color=colors,lw=2);ax.scatter(x,pos,facecolors="none",edgecolors=SERIES[0])
        ax.scatter(y,pos,c=colors,s=23)
        ax.set(yticks=pos,yticklabels=diff.index,xlabel="Full-volume Macro-F1",
               title=f"{n1} → {n2} · +{(diff>0).sum()} / −{(diff<0).sum()} / ={(diff==0).sum()} · Δ {diff.mean():+.4f}")
        ax.grid(axis="x")
    save(fig,"13_paired","Paired model changes",[path4,path41],"Sorted within-subject differences; hollow=before")

    keys=["macro_f1","CSF_precision","CSF_recall","GM_f1","WM_f1","tissue_recall","background_false_positive_rate"]
    fig,axes=grid(3,1,(10,9))
    for ax,(name,d) in zip(axes.flat,clean.items()):
        for sid,row in d[keys].iterrows():
            hit=sid in ("4_8","8_4")
            ax.plot(row.values,color=SERIES[["4_8","8_4"].index(sid)+1] if hit else "#a5aab4",
                    alpha=1 if hit else .28,lw=2 if hit else .8,label=sid if hit else None)
        ax.set(ylim=(0,1),xticks=range(7),xticklabels=["Macro-F1","CSF P","CSF R","GM F1","WM F1","Tissue recall","Other FP ↓"],title=name)
        ax.legend(frameon=False,loc="lower center",ncol=2)
    save(fig,"14_parallel","Subject profiles across seven metrics",[path4,path41],"Raw fractions, 0–1; highlighted recall-diagnostic cases")

    fig,axes=grid(2,2,(10,8))
    for ax,(x,y,title) in zip(axes.flat,[(METRICS[-1],"tissue_recall","Overall detection"),
                                       *[(f"{t}_precision",f"{t}_recall",t) for t in ("CSF","GM","WM")]]):
        for i,(name,d) in enumerate(clean.items()):
            ax.scatter(d[x],d[y],c=SERIES[i],alpha=.35,s=13)
            ax.scatter(d[x].mean(),d[y].mean(),c=SERIES[i],s=70,marker="D",label=name)
        ax.set(title=title,xlabel="Other FP rate ↓" if title=="Overall detection" else "Precision",
               ylabel="Recall",xlim=(0,.25 if title=="Overall detection" else 1),ylim=(0,1))
    axes[0,0].legend(frameon=False,fontsize=8)
    save(fig,"15_tradeoff","Observed precision and recall trade-offs",[path4,path41],"Points are subjects; diamonds are subject-weighted means")

    sets={"V2 KNN":c[(c.algorithm=="KNN")&(c.phase=="selected")],**sets}
    fig,axes=grid(1,3,(13,4.5))
    for ax,k,label in zip(axes.flat,[METRICS[0],METRICS[1],METRICS[-1]],[SHORT[0],SHORT[1],SHORT[-1]]):
        for i,(n,d) in enumerate(sets.items()):
            if k not in d: continue
            q=d.groupby("noise")[k].agg(["mean","std"])
            ax.errorbar(q.index*100,q["mean"],yerr=q["std"],color=SERIES[i],marker="o",capsize=3,label=n)
        ax.set(xlabel="Gaussian noise (%)",ylabel=label,xticks=[0,3,5]);ax.grid(axis="y")
    axes[0,0].legend(frameon=False,fontsize=8)
    save(fig,"16_noise","Noise robustness | subject means ± SD",[path4,path41,V2],"Archived synthetic perturbations; SD is descriptive")
