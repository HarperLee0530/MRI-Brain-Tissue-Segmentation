"""Render V5.1 aggregate figures and an optional local-only mask panel."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from src.data import load_data
from v3.run import ROOT, configure_data

COLORS = ("#7895B2", "#659A92", "#9185AD", "#C99A70", "#B9BEC6")
OUT = ROOT / "figures/v5_1"


def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(folder / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def aggregate(run):
    historical = pd.read_csv(ROOT / "results/v5/abe5cdc0a3b7/mask_quality_summary.csv", index_col="mask")
    summary = pd.read_csv(run / "mask_quality_summary.csv", index_col="mask")
    selections = json.loads((run / "mask_acceptance.json").read_text())["selection"]
    selected = set(selections.values())
    data = pd.concat([historical.drop("M0"), summary])
    fig, ax = plt.subplots(figsize=(8, 5.2), layout="constrained")
    for mask, row in data.iterrows():
        existing = mask in historical.index and mask != "M0"
        ax.scatter(100 * row.precision, 100 * row.coverage,
                   c=COLORS[0] if existing else COLORS[1], marker="D" if mask == "M0" else "o",
                   edgecolors=COLORS[2] if mask in selected else "none", linewidths=2, s=80)
    # Use a separate key for candidates clustered in the upper-right.
    ax.legend(handles=[Patch(color=COLORS[0], label="V5 historical candidates"),
                       Patch(color=COLORS[1], label="V5.1 candidates and M0"),
                       Patch(facecolor="white", edgecolor=COLORS[2], linewidth=2, label="Selected in ≥1 fold")],
              loc="lower left")
    offsets = {"M0": (-16, 11), "M5": (-16, -15), "M6": (0, 14), "M7": (-27, -26),
               "M8": (4, -26), "M9": (8, -9)}
    for mask, row in data.iterrows():
        ax.annotate(mask, (100 * row.precision, 100 * row.coverage), xytext=offsets.get(mask, (6, 5)),
                    textcoords="offset points", fontsize=10)
    ax.set(xlabel="Mask precision (%)", ylabel="Tissue coverage (%)",
           title="Mask precision and tissue coverage", ylim=(74, 103))
    save(fig, OUT / "mask_tradeoff", "mask_tradeoff")

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True, layout="constrained")
    for ax, tissue, color in zip(axes, ("CSF", "GM", "WM"), COLORS):
        ax.plot(summary.index, 100 * summary[f"{tissue.lower()}_coverage"], "o-", color=color)
        ax.set_title(tissue)
    axes[0].set_ylabel("Subject mean coverage (%)")
    fig.suptitle("Coverage by tissue class")
    save(fig, OUT / "class_coverage", "class_coverage")

    rows = pd.read_csv(run / "mask_operation_diagnostics.csv")
    steps = ("dilation", "closing", "slice_fill", "volume_fill")
    labels = ("Dilation", "Closing", "2D fill", "3D fill")
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharey=True, layout="constrained")
    for ax, mask in zip(axes.flat, summary.index):
        metrics = rows[rows["mask"].eq(mask)].groupby("operation").sum(numeric_only=True).loc[list(steps)]
        for sign, direction in ((1, "added"), (-1, "removed")):
            other = sign * metrics[f"{direction}_Other"] / 1e6
            tissue = sign * metrics[[f"{direction}_{c}" for c in ("CSF", "GM", "WM")]].sum(axis=1) / 1e6
            ax.bar(labels, other, color=COLORS[3])
            ax.bar(labels, tissue, bottom=other, color=COLORS[1])
        ax.axhline(0, color="#555555", lw=.8)
        ax.set_title(mask)
    for ax in axes[:, 0]:
        ax.set_ylabel("Million voxels")
    fig.legend(handles=[Patch(color=COLORS[1], label="Tissue"), Patch(color=COLORS[3], label="Other")],
               loc="outside lower center", ncol=2)
    fig.suptitle("Voxel additions and removals by operation")
    save(fig, OUT / "operation_diagnostics", "operation_diagnostics")


def local_panel(run, data_root):
    configure_data(data_root.resolve())
    decisions = [json.loads(p.read_text()) for p in sorted((run / "selection").glob("f*.json"))]
    decision = next((d for d in decisions if d["selected"] != "M0"), decisions[0])
    name = decision["selected"]
    sid = decision["outer"]["test"][0]
    image, truth, _ = load_data.load_subject(sid)
    mask0, candidate = [np.load(run / "cache" / f"{sid}_{m}.npz")["mask"] for m in ("M0", name)]
    tissue = truth > 0
    axis = 1
    center = tissue.sum(axis=(0, 2)).argmax()
    show = lambda volume: np.rot90(np.take(volume, center, axis=axis))
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), layout="constrained")
    for ax, item, title in zip(axes.flat, [image, tissue, mask0, candidate],
                               ["T1 MRI", "Reference tissue", "M0", f"Selected {name}"]):
        ax.imshow(show(item), cmap="gray")
        ax.set_title(title)
    for ax, mask, title in zip(axes.flat[4:], (mask0, candidate), ("M0 overlap", f"{name} overlap")):
        errors = np.where(mask & tissue, 1, np.where(mask, 2, np.where(tissue, 3, 0)))
        ax.imshow(show(image), cmap="gray")
        ax.imshow(np.ma.masked_equal(show(errors), 0), cmap=ListedColormap([COLORS[1], COLORS[3], COLORS[2]]),
                  alpha=.65, vmin=1, vmax=3)
        ax.set_title(title)
    for ax in axes.flat:
        ax.axis("off")
    fig.legend(handles=[Patch(color=COLORS[i], label=label) for i, label in
                        ((1, "True positive"), (3, "False positive"), (2, "False negative"))],
               loc="outside lower center", ncol=3)
    save(fig, OUT / "local", "mask_error")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--local-data-root", type=Path)
    args = parser.parse_args()
    font = "Times New Roman" if any(x.name == "Times New Roman" for x in font_manager.fontManager.ttflist) else "DejaVu Serif"
    plt.rcParams.update({"font.family": font, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    aggregate(args.run)
    if args.local_data_root:
        local_panel(args.run, args.local_data_root)
