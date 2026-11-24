"""Physical-space surfaces sampled from the verified native label lattice."""
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from visualization.brain import COLORS, Case, palette, save


def mesh(mask, spacing):
    from skimage.measure import marching_cubes
    if not np.any(mask):
        return None
    vertices, faces, _, _ = marching_cubes(np.pad(mask, 1), .5, spacing=spacing,
                                           step_size=2, allow_degenerate=False)
    return vertices - np.asarray(spacing), faces


def render(provider, root, subject, theme):
    palette(theme)
    c = Case(provider, subject, models=("V3","V4 G3"))
    labels = {"Reference":c.truth, **c.pred}
    meshes = {name:[mesh(volume==j,c.spacing) for j in (1,2,3)]
              for name,volume in labels.items()}
    views = [(8,0),(8,90),(24,43)]
    ext = np.asarray(c.bounds)*c.spacing[:,None]
    for separate in (False, True):
        if separate and "V4 G3" not in meshes: continue
        names = ["CSF","GM","WM"] if separate else list(meshes)
        fig,axes=plt.subplots(3,len(names),figsize=(10,10),squeeze=False,
                              subplot_kw={"projection":"3d"},layout="constrained")
        for r,(el,az) in enumerate(views):
            for i,name in enumerate(names):
                ax=axes[r,i]
                ax.set_facecolor("white")
                ax.view_init(el,az,vertical_axis="y")
                ax.set(xlim=ext[0],ylim=ext[1],zlim=ext[2])
                ax.set_box_aspect(np.diff(ext).ravel())
                ax.set_axis_off()
                parts=meshes["V4 G3"] if separate else meshes[name]
                # Draw every sampled face. Translucent GM reveals interior tissue.
                for j in ([i] if separate else [0,2,1]):
                    item=parts[j]
                    if item is None: continue
                    vertices,faces=item
                    ax.add_collection3d(Poly3DCollection(vertices[faces],facecolors=COLORS[j+1],
                                                       linewidths=0,alpha=.40 if j==1 and not separate else 1,
                                                       shade=True,rasterized=True))
                ax.set_title(f"{name} · native {r+1}",fontsize=9)
        save(fig,root,"reconstruction_3d","08_tissues" if separate else "08_surface",
             "V4 G3 tissue surfaces" if separate else "Native-lattice tissue reconstruction",
             theme,[c],"Shared cameras and physical scale. Marching Cubes display step: 2 voxels.")
