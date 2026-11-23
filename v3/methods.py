"""Training-only sampling, composable features and KNN decisions."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import uniform_filter
from sklearn.preprocessing import StandardScaler
from src.v2.methods import coordinates, normalize, physical_window, sample

TISSUES = (1, 2, 3)


@dataclass(frozen=True)
class Spec:
    local: tuple = ()
    normalization: str = "none"
    spatial: float = 1.0
    csf: float | None = None


def sample_indices(mask, truth, budget, seed, target=None):
    original = sample(mask, truth, budget, "original", seed)
    labels = truth.ravel()
    original = original[labels[original] > 0]
    if target is None:
        return original
    if not 0 <= target <= 1:
        raise ValueError("Invalid CSF target")
    active = np.flatnonzero(mask.ravel())
    pools = [active[labels[active] == label] for label in TISSUES]
    original_counts = np.bincount(labels[original], minlength=4)[1:]
    n = len(original)
    capacity = np.array([len(pool) for pool in pools])
    csf = int(np.clip(round(n * target), max(0, n - capacity[1:].sum()), capacity[0]))
    rest = n - csf
    gm_share = original_counts[1] / max(1, original_counts[1:].sum())
    gm = int(np.clip(round(rest * gm_share), max(0, rest - capacity[2]), min(rest, capacity[1])))
    quotas = (csf, gm, rest - gm)
    # Keep the original examples wherever the quota permits, to limit unrelated changes.
    rng = np.random.default_rng(seed)
    chosen = []
    for pool, label, quota in zip(pools, TISSUES, quotas):
        old = original[labels[original] == label]
        retained = old if len(old) <= quota else rng.choice(old, quota, replace=False)
        extra = quota - len(retained)
        chosen.append(retained)
        if extra:
            chosen.append(rng.choice(np.setdiff1d(pool, old, assume_unique=True), extra, replace=False))
    return np.sort(np.concatenate(chosen))


def build_features(image, mask, spacing, spec, radius):
    """Canonical channel order: gray, relative XYZ, then requested local channels."""
    if spec.local not in ((), ("mean",), ("std",), ("mean", "std")):
        raise ValueError("Unknown local feature block")
    x = normalize(image, mask, spec.normalization)
    blocks = [x[mask], *(coord[mask] for coord in coordinates(x.shape, mask, np.asarray(spacing)))]
    if spec.local:
        size = physical_window(radius, spacing)
        local_mean = uniform_filter(x, size=size, mode="reflect")
        if "mean" in spec.local:
            blocks.append(local_mean[mask])
        if "std" in spec.local:
            second = uniform_filter(x*x, size=size, mode="reflect")
            blocks.append(np.sqrt(np.maximum(second[mask] - local_mean[mask]**2, 0)))
    return np.column_stack(blocks).astype(np.float32, copy=False)


def scale_features(scaler, x, spatial):
    if x.ndim != 2 or x.shape[1] not in (4, 5, 6) or x.shape[1] != scaler.n_features_in_:
        raise ValueError("Feature layout mismatch")
    z = scaler.transform(x)
    z[:, 1:4] *= spatial
    return z


def fit_scale(x, spatial):
    scaler = StandardScaler().fit(x)
    return scaler, scale_features(scaler, x, spatial)


def decide(neighbors, distances, thresholds, weighted=False):
    """Smallest label wins ties; reject only below a threshold, not at equality."""
    weights = np.ones_like(distances)
    if weighted:
        zero = distances == 0
        weights = np.divide(1., distances, out=np.zeros_like(distances), where=~zero)
        has_zero = zero.any(axis=1)
        weights[has_zero] = zero[has_zero]
    votes = np.column_stack([(weights*(neighbors == c)).sum(axis=1) for c in TISSUES])
    winner = votes.argmax(axis=1)
    strength = votes.max(axis=1) / votes.sum(axis=1)
    labels = np.asarray(TISSUES, dtype=np.uint8)[winner]
    return {t: labels if t is None else np.where(strength < t, 0, labels) for t in thresholds}
