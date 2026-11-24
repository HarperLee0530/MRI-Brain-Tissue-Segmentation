"""MRI-only morphology with independent physical radii."""
from dataclasses import dataclass
from itertools import islice

import numpy as np
from scipy import ndimage as ndi

from src.v5.masks import operations


@dataclass(frozen=True)
class Recipe:
    erosion_radius_mm: float = 4
    dilation_radius_mm: float = 4
    closing_radius_mm: float = 4
    enable_slice_fill: bool = True
    enable_volume_fill: bool = True


def ellipsoid(radius, spacing):
    spacing = np.asarray(spacing, dtype=float)
    extent = np.ceil(radius / spacing).astype(int)
    grid = np.ogrid[tuple(slice(-v, v + 1) for v in extent)]
    return sum((g * sp / radius) ** 2 for g, sp in zip(grid, spacing)) <= 1


def prefix(image, spacing, recipe):
    """Reuse V5 Otsu, erosion and connectivity without repeating its later stages."""
    stages = operations(image, spacing, recipe.erosion_radius_mm, False)
    yield from islice(stages, 3)
    _, seed = next(stages)
    radius = recipe.dilation_radius_mm
    yield "dilation", ndi.binary_dilation(seed, structure=ellipsoid(radius, spacing)) if radius else seed


def finish(dilated, spacing, recipe):
    radius = recipe.closing_radius_mm
    closed = ndi.binary_closing(dilated, structure=ellipsoid(radius, spacing)) if radius else dilated
    yield "closing", closed
    filled = closed
    if recipe.enable_slice_fill:
        filled = closed.copy()
        for i in range(filled.shape[1]):
            filled[:, i, :] = ndi.binary_fill_holes(filled[:, i, :])
    yield "slice_fill", filled
    yield "volume_fill", ndi.binary_fill_holes(filled) if recipe.enable_volume_fill else filled
