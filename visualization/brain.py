"""Anatomically paired static figures. All spatial artifacts stay local."""
from pathlib import Path
import subprocess

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

from src.data import load_data
from visualization.prediction_provider import NAMES, digest
from v3.run import write

COLORS = ["#000000", "#4FC3F7", "#F5B7B1", "#F7DC6F"]
TISSUE = ListedColormap(COLORS)
ERROR_COLORS = ["#000000", "#55B8A5", "#DD7777", "#bb597b", "#E6C36A", "#8094AF"]
ERROR = ListedColormap(ERROR_COLORS)


def error_map(gt, before, after):
    if np.any((after > 0) & (after != before)):
        raise ValueError("Gate changed a tissue label")
    result = np.zeros(gt.shape, np.uint8)
    removed = (before > 0) & (after == 0)
    result[removed & (gt == 0)] = 1
    result[removed & (gt != 0) & (gt == before)] = 2
    result[removed & (gt != 0) & (gt != before)] = 3
    result[(gt == 0) & (after > 0)] = 4
    result[(gt > 0) & (after > 0) & (gt != after)] = 5
    return result


def tissue_channel(labels, cls):
    return np.where(labels == cls, cls, 0)


def split_labels(left, right):
    mid = left.shape[1] // 2
    return np.concatenate((left[:, :mid], right[:, mid:]), axis=1)


class Case:
    def __init__(self, provider, subject, noise=0., models=NAMES):
        self.subject, self.noise = subject, noise
        self.image, self.truth, self.spacing, self.mask, self.pred = provider.fetch(subject, noise, models)
        _, _, _, clean_mask, _ = provider.fetch(subject, 0., ())
        clean = self.image if not noise else load_data.load_subject(subject)[0]
        self.window = np.percentile(clean[clean_mask], [1, 99.5])
        region = np.nonzero(self.mask | (self.truth > 0))
        self.bounds = [(max(0, int(a.min())-5), min(n, int(a.max())+6))
                       for a, n in zip(region, self.truth.shape)]
        self.center = [(a+b)//2 for a,b in self.bounds]
        self.evidence = [v for (sid, dose, name), v in provider.evidence.items()
                         if sid == subject and dose == noise and name in models]
        self.used = set()

    def raster(self, data, axis, index):
        remaining = [a for a in range(3) if a != axis]
        slices = tuple(slice(*self.bounds[a]) for a in remaining)
        return np.take(data, index, axis=axis)[slices].T

    def panel(self, ax, array, axis, index, title=None, kind="label", overlay=None, contour=None):
        self.used.add((axis, index))
        ax.set_facecolor("black")
        ax.set_xticks([])
        ax.set_yticks([])
        remaining = [a for a in range(3) if a != axis]
        aspect = self.spacing[remaining[1]] / self.spacing[remaining[0]]
        if array is None:
            ax.text(.5, .5, "Evidence unavailable", color="white", ha="center", transform=ax.transAxes)
        else:
            cmap = {"label":TISSUE, "gray":"gray", "mask":"gray", "error":ERROR}[kind]
            lo, hi = self.window if kind == "gray" else (0, {"label":3,"mask":1,"error":5}[kind])
            ax.imshow(self.raster(array, axis, index), cmap=cmap, vmin=lo, vmax=hi,
                      interpolation="nearest", aspect=aspect, origin="lower")
            if overlay is not None:
                cmap, max_label, labels = overlay
                ax.imshow(np.ma.masked_equal(labels, 0), cmap=cmap, vmin=0, vmax=max_label,
                          interpolation="nearest", aspect=aspect, origin="lower", alpha=.65)
            if contour is not None:
                raster = self.raster(contour, axis, index)
                for n in (1, 2, 3):
                    part = raster == n
                    if part.any() and not part.all():
                        ax.contour(part, levels=[.5], colors=[COLORS[n]], linewidths=.55)
        if title:
            ax.set_title(title, fontsize=9, pad=3)

    def metadata(self):
        paths = {}
        for tag, folder in [("MRI","20Normals_T1_8bit"), ("ground_truth","20Normals_T1_seg")]:
            paths[tag] = [{"path":str(p), "sha256":digest(p)} for p in
                          sorted((load_data.RAW / folder).glob(f"{self.subject}.*"))]
        return dict(subject=self.subject, noise=self.noise, spacing_mm=self.spacing.tolist(),
                    crop_native=self.bounds, percentile_window=self.window.tolist(),
                    slices=sorted(self.used), sources=paths, predictions=self.evidence,
                    orientation="native axes; no anatomical direction labels")


def save(fig, root, folder, name, title, theme, cases, note="", legend=True):
    dest = root / folder / theme
    dest.mkdir(parents=True, exist_ok=True)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    if legend:
        fig.legend(handles=[Patch(color=c,label=t) for c,t in zip(COLORS[1:],("CSF","GM","WM"))],
                   loc="outside lower center", ncol=3, frameon=False)
    if note:
        fig.text(.015, .009, note, fontsize=6)
    fig.savefig(dest/f"{name}.png", dpi=300)
    if theme == "paper":
        fig.savefig(dest/f"{name}.pdf", dpi=300)
    plt.close(fig)
    commit = subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip()
    write(dest/f"{name}.json", dict(source_commit=commit,title=title,note=note,cases=[x.metadata() for x in cases]))
    for case in cases:
        case.used.clear()


def grid(rows, cols, size):
    return plt.subplots(rows, cols, figsize=size, squeeze=False, layout="constrained")


def palette(theme):
    dark = theme == "presentation"
    ink = "#eef2f8" if dark else "#202a34"
    plt.rcParams.update({"figure.facecolor":"#15181D" if dark else "white", "text.color":ink,
                         "axes.labelcolor":ink, "xtick.color":ink, "ytick.color":ink,
                         "axes.titlecolor":ink, "font.family":"DejaVu Sans"})


def render(provider, root, sid, subjects, theme, models=NAMES):
    palette(theme)
    c = Case(provider, sid, models=models)
    axis = 1
    valid = np.flatnonzero(c.mask.any(axis=(0,2)))
    ix = int(valid[len(valid)//2])
    mri, gt, p = c.image, c.truth, c.pred
    pred = [("MRI",mri,"gray"),("Ground truth",gt,"label")] + [(n,p.get(n),"label") for n in NAMES]
    fig, axes = grid(2,4,(12,7))
    for ax,(n,d,k) in zip(axes.flat,pred):
        c.panel(ax,d,axis,ix,n,k)
    save(fig,root,"evolution","02_evolution","Segmentation evolution",theme,[c],
         f"{sid} · native axis 1 · slice {ix}")
    for only in (False,True):
        names = ["V4 G3"] if only else ["Ground truth","V1 KNN","V3","V4 G3"]
        fig,axes=grid(len(names),6,(13,2.6*len(names)))
        for row,n in zip(axes,names):
            d = gt if n == "Ground truth" else p.get(n)
            for ax,(label,image,kind) in zip(row,[("MRI",mri,"gray"),("Candidate M0",c.mask,"mask"),
                                                 *[(label,tissue_channel(d,j) if d is not None else None,"label")
                                                   for j,label in enumerate(("CSF","GM","WM"),1)],
                                                 ("Combined",d,"label")]):
                c.panel(ax,image,axis,ix,label,kind)
            row[0].set_ylabel(n,fontsize=8)
        save(fig,root,"tissue_decomposition","03_g3" if only else "03_atlas","Tissue decomposition",theme,[c])
    positions = [.2,.35,.5,.65,.8] if theme=="paper" else [.2,.5,.8]
    fig,axes=grid(len(positions),7,(14,2*len(positions)))
    for r,pos in enumerate(positions):
        sl=int(valid[round(pos*(len(valid)-1))])
        for ax,(n,d,k) in zip(axes[r],pred[:7]):
            c.panel(ax,d,axis,sl,n if r==0 else None,k)
        axes[r,0].set_ylabel(f"Slice {sl}",fontsize=8)
    save(fig,root,"multi_slice","04_atlas","Multi-slice segmentation atlas",theme,[c])
    g3=p.get("V4 G3")
    if g3 is not None:
        zero=np.zeros_like(c.raster(gt,axis,ix))
        g=c.raster(g3,axis,ix); t=c.raster(gt,axis,ix)
        pairs=[("MRI | V4 G3",split_labels(zero,g)),("MRI | Ground truth",split_labels(zero,t)),
               ("Ground truth | V4 G3",split_labels(t,g)),("MRI + V4 G3",g)]
        fig,axes=grid(2,3,(12,8))
        for j,(ax,(n,d)) in enumerate(zip(axes.flat,pairs)):
            c.panel(ax,mri,axis,ix,n,"gray",overlay=(TISSUE,3,d))
            if j<3: ax.axvline(d.shape[1]//2-.5,color="#eef2f8",lw=.55)
        c.panel(axes.flat[4],gt,axis,ix,"Ground truth")
        c.panel(axes.flat[5],g3,axis,ix,"V4 G3")
        save(fig,root,"split_view","05_split_view","One slice, two representations",theme,[c],
             "Split halves are distinct regions on the same slice. Full label comparison is shown separately.")
        fig,ax=grid(1,1,(8,7))
        c.panel(ax[0,0],mri,axis,ix,kind="gray",overlay=(TISSUE,3,pairs[0][1]))
        ax[0,0].axvline(g.shape[1]//2-.5,color="#eef2f8",lw=.55)
        save(fig,root,"split_view","05_hero","MRI | V4 G3",theme,[c])
    fig,axes=grid(3,4,(12,9))
    for a,row in enumerate(axes):
        for ax,(n,d,k) in zip(row,[*pred[:2],("V3",p.get("V3"),"label"),("V4 G3",g3,"label")]):
            c.panel(ax,d,a,c.center[a],n if a==0 else None,k)
        row[0].set_ylabel(f"Native axis {a}\nSlice {c.center[a]}",fontsize=8)
    save(fig,root,"multi_planar","06_multiplanar","Orthogonal views on the native lattice",theme,[c])
    raster=c.raster(gt,axis,ix)
    csf=np.argwhere(raster==1)
    y,x=(np.median(csf,axis=0).astype(int) if len(csf) else np.array(raster.shape)//2)
    w=min(30,raster.shape[1]//4); h=min(25,raster.shape[0]//4)
    bounds=(max(0,x-w),min(raster.shape[1],x+w),max(0,y-h),min(raster.shape[0],y+h))
    fig,axes=grid(2,4,(13,7))
    for i,(n,d) in enumerate([("Ground truth",gt),("V3",p.get("V3")),("V4 G3",g3),("V4.1",p.get("V4.1"))]):
        for ax in axes[:,i]:
            c.panel(ax,mri,axis,ix,n if ax is axes[0,i] else "Shared ROI","gray",contour=d)
        x0,x1,y0,y1=bounds
        axes[0,i].add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor="white",lw=.65))
        axes[1,i].set(xlim=(x0,x1),ylim=(y0,y1))
    save(fig,root,"anatomical_detail","07_contours","Tissue contours around the CSF ROI",theme,[c],
         f"ROI: median reference CSF coordinate; displayed bounds {bounds}.")
    if g3 is not None and "V3" in p:
        fig,axes=grid(2,3,(12,7))
        for j,sl in enumerate([int(valid[round(r*(len(valid)-1))]) for r in (.25,.5,.75)]):
            for row,name in zip(axes,("V4 G3","V4.1")):
                if name in p:
                    err=error_map(gt,p["V3"],p[name])
                    r=c.raster(err,axis,sl)
                    c.panel(row[j],mri,axis,sl,f"{name} · slice {sl} · {np.count_nonzero(r):,} marked","gray",
                            overlay=(ERROR,5,r))
        explain="Teal: corrected Other | Red: rejected correct tissue | Mauve: rejected wrong tissue | Gold: remaining Other FP | Blue: wrong tissue."
        save(fig,root,"error_maps","09_gate_map","Spatial impact of binary tissue rejection",theme,[c],explain,False)
        verification={}
        volfig,volaxes=grid(1,2,(12,4))
        for ax,name in zip(volaxes.flat,("V4 G3","V4.1")):
            if name not in p: continue
            errors=error_map(gt,p["V3"],p[name])
            counts=np.bincount(errors.ravel(),minlength=6)
            ref=provider.row(name,sid,0.)
            expected=[ref.rejected_Other,sum(ref[f"rejected_{t}"] for t in ("CSF","GM","WM")),
                      ref.background_false_positives]
            actual=[counts[1],counts[2]+counts[3],counts[4]]
            np.testing.assert_array_equal(actual,expected)
            verification[name]=counts.tolist()
            for k,label in enumerate(("Rejected Other","Rejected correct tissue","Rejected wrong tissue",
                                      "Remaining Other FP","Wrong tissue"),1):
                ax.plot((errors==k).sum(axis=(0,2)),color=ERROR_COLORS[k],label=label,lw=1.4)
            ax.set(title=name,xlabel="Native axis 1 slice",ylabel="Voxel count per slice")
            ax.set_facecolor(plt.rcParams["figure.facecolor"])
        volaxes.flat[0].legend(frameon=False,fontsize=7)
        save(volfig,root,"error_maps","09_volume","Full-volume gate and error profile",theme,[c],
             "Every native axis 1 slice contributes; formal full-volume counts checked for both gates.",False)
        write(root/"error_maps"/"full_volume_counts.json",dict(subject=sid,label_counts=verification))
    fig,axes=grid(len(subjects),5,(12,2.25*len(subjects)))
    cases=[]
    for r,subject in enumerate(subjects):
        a=Case(provider,subject,models=models); cases.append(a); sl=a.center[1]
        b,d=a.pred.get("V3"),a.pred.get("V4 G3")
        panels=[("MRI",a.image,"gray"),("Ground truth",a.truth,"label"),("V3",b,"label"),
                ("V4 G3",d,"label"),("Gate/error map",error_map(a.truth,b,d) if b is not None and d is not None else None,"error")]
        for ax,(n,image,k) in zip(axes[r],panels): a.panel(ax,image,1,sl,n if r==0 else None,k)
        axes[r,0].set_ylabel(subject,fontsize=8)
    save(fig,root,"multi_subject","10_subjects","Retrospective subject atlas",theme,cases,
         "Nearest median V4; largest gain; largest decline; 4_8 and 8_4. Error palette as in Figure 09.")
    fig,axes=grid(3,4,(11,8)); cases=[]
    for r,level in enumerate((0.,.03,.05)):
        a=Case(provider,sid,level,models); cases.append(a)
        for ax,(n,d,k) in zip(axes[r],[("MRI",a.image,"gray"),("Ground truth",a.truth,"label"),
                                      ("V3",a.pred.get("V3"),"label"),("V4 G3",a.pred.get("V4 G3"),"label")]):
            a.panel(ax,d,axis,ix,n if r==0 else None,k)
        axes[r,0].set_ylabel(f"{level:.0%} noise")
    save(fig,root,"noise","16_visual_noise","Deterministic Gaussian noise comparison",theme,cases)
