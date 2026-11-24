"""MRI-only candidates and separate label-dependent diagnostics."""
import numpy as np
from scipy import ndimage as ndi


COVERAGE = ("coverage", "csf_coverage", "gm_coverage", "wm_coverage")


def operations(image, spacing, radius, dilate):
    histogram, edges = np.histogram(image, bins=256)
    weights = histogram.cumsum().astype(float)
    total = (histogram * ((edges[1:] + edges[:-1]) / 2)).cumsum()
    denominator = weights * (weights[-1] - weights)
    variance = np.divide((total[-1] * weights - total * weights[-1]) ** 2,
                         denominator, out=np.zeros_like(weights), where=denominator > 0)
    thresholded = image > ((edges[1:] + edges[:-1]) / 2)[variance.argmax()]
    yield "otsu", thresholded
    extent = np.ceil(radius / spacing).astype(int)
    grid = np.ogrid[tuple(slice(-v, v + 1) for v in extent)]
    structure = sum((g * sp / radius) ** 2 for g, sp in zip(grid, spacing)) <= 1
    eroded = ndi.binary_erosion(thresholded, structure=structure)
    yield "erosion", eroded
    labels, count = ndi.label(eroded)
    if not count:
        raise ValueError("Empty brain seed")
    seed = labels == (np.bincount(labels.ravel())[1:].argmax() + 1)
    yield "largest_component", seed
    expanded = ndi.binary_dilation(seed, structure=structure) if dilate else seed
    yield "dilation" if dilate else "dilation_omitted", expanded
    closed = ndi.binary_closing(expanded, structure=structure)
    yield "closing", closed
    filled = closed.copy()
    for i in range(filled.shape[1]):
        filled[:, i, :] = ndi.binary_fill_holes(filled[:, i, :])
    yield "slice_fill", filled
    yield "volume_fill", ndi.binary_fill_holes(filled)


def quality(mask, truth, spacing):
    counts = np.bincount(truth[mask], minlength=4)
    totals = np.bincount(truth.ravel(), minlength=4)
    tp, fp = int(counts[1:].sum()), int(counts[0])
    tissue, volume = int(totals[1:].sum()), int(counts.sum())
    distance = ndi.distance_transform_edt(mask, sampling=spacing)
    interior_fp = int(np.count_nonzero((distance > 5) & (truth == 0)))
    return dict(coverage=tp / tissue, precision=tp / volume,
                contamination=fp / volume, dice=2 * tp / (tissue + volume),
                **dict(zip(COVERAGE[1:], (counts[1:] / totals[1:]).tolist())),
                voxels=volume, volume_mm3=volume * float(np.prod(spacing)),
                fp=fp, fn=tissue - tp, interior_fp_gt5mm=interior_fp,
                boundary_fp_le5mm=fp - interior_fp)


def select(table, validation, config):
    baseline = table.loc["M0"].loc[validation]
    records = {}
    for name in ["M0", *config["tie_order"]]:
        rows = table.loc[name].loc[validation]
        drops = baseline[list(COVERAGE)] - rows[list(COVERAGE)]
        means = drops.mean()
        reasons = [f"{metric}: mean loss exceeds limit" for metric, loss in means.items()
                   if loss > config["mean_loss"] + 1e-12]
        worst = float(drops[list(COVERAGE[1:])].max().max())
        if worst > config["individual_loss"] + 1e-12:
            reasons.append("Individual tissue loss exceeds limit")
        if name != "M0" and rows.precision.mean() <= baseline.precision.mean():
            reasons.append("Precision does not improve")
        records[name] = dict(eligible=not reasons, reasons=reasons, worst_tissue_loss=worst,
                             mean_loss=means.to_dict(), mean=rows.mean(numeric_only=True).to_dict(),
                             subjects=rows.to_dict(orient="index"))
    eligible = [name for name in config["tie_order"] if records[name]["eligible"]]
    chosen = max(eligible, key=lambda name: (records[name]["mean"]["precision"],
                                           records[name]["mean"]["dice"]), default="M0")
    return dict(selected=chosen, validation=validation, candidates=records)
