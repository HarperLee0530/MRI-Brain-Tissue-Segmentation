"""Audit the official Analyze release without silently fixing spatial metadata."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'data/raw/20Normals_T1_analyze'

def main():
    images = sorted((RAW / '20Normals_T1_8bit').glob('*.hdr'))
    labels = sorted((RAW / '20Normals_T1_seg').glob('*.hdr'))
    assert len(images) == len(labels) == 20
    assert {p.stem for p in images} == {p.stem for p in labels}
    rows = []
    fig, axes = plt.subplots(4, 5, figsize=(15, 12))
    colors = ListedColormap(['#111111', '#7fa6b5', '#bd9f91', '#e2d5a9'])
    for ax, path in zip(axes.flat, images):
        image = nib.load(path)
        label = nib.load(RAW / '20Normals_T1_seg' / path.name)
        x = np.asarray(image.dataobj, dtype=np.float32).squeeze()
        scaled = np.asarray(label.dataobj, dtype=np.float32).squeeze()
        expected = np.array([0, 128, 192, 254], dtype=np.float32)
        values = np.unique(scaled)
        assert len(values) == 4 and np.allclose(values, expected, atol=0.01)
        # Verify the observed scaled values before rounding to README codes.
        y = np.rint(scaled).astype(np.uint8)
        assert x.shape == y.shape
        shift = np.linalg.solve(image.affine, label.affine)
        counts = {name: int(np.count_nonzero(y == value)) for name, value in zip(['background','CSF','GM','WM'], expected)}
        rows.append(dict(subject=path.stem, shape=str(x.shape), total_voxels=x.size,
                         **counts, label_values=json.dumps(values.tolist()),
                         affine_equal=bool(np.allclose(image.affine, label.affine)),
                         label_to_image_voxel_transform=json.dumps(shift.tolist()),
                         header_spacing_mm=str(image.header.get_zooms()[:3]),
                         gt_on_zero_intensity=int(np.count_nonzero((y > 0) & (x == 0)))))
        # Native index overlay for QC only, not a claim of verified registration.
        sl = int(np.argmax(np.count_nonzero(y, axis=(0, 2))))
        ax.imshow(x[:, sl, :].T, cmap='gray', origin='lower')
        c = np.zeros_like(y[:, sl, :], dtype=np.uint8)
        for k, v in enumerate([128,192,254], 1):
            c[y[:, sl, :] == v] = k
        ax.imshow(np.ma.masked_where(c.T == 0, c.T), cmap=colors, vmin=0, vmax=3, alpha=0.4, origin='lower')
        ax.set_title(path.stem, fontsize=10)
        ax.axis('off')
        if path == images[0]:
            f, a = plt.subplots(1, 2, figsize=(8, 4))
            a[0].imshow(x[:, sl, :].T, cmap='gray', origin='lower')
            a[0].set_title('Original MRI')
            a[1].imshow(c.T, cmap=colors, vmin=0, vmax=3, origin='lower')
            a[1].set_title('Ground Truth (native indices)')
            for item in a: item.axis('off')
            f.tight_layout()
            f.savefig(ROOT/'results/figures/mri_ground_truth_native_qc.png', dpi=300)
            plt.close(f)
    fig.suptitle('IBSR native-index overlays: spatial metadata requires review')
    fig.tight_layout()
    fig.savefig(ROOT/'results/figures/dataset_native_overlay_qc.png', dpi=200)
    plt.close(fig)
    table = pd.DataFrame(rows)
    table.to_csv(ROOT/'data/metadata/subject_inventory.csv', index=False)
    archive = ROOT/'data/downloads/20Normals_T1_analyze.zip'
    with archive.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    summary = dict(subjects=len(rows), archive_bytes=archive.stat().st_size,
                   sha256=digest, label_mapping={'0':'background','128':'CSF','192':'GM','254':'WM'},
                   label_mapping_source='Bundled official README and observed scaled label values, tolerance 0.01',
                   affine_mismatches=int((~table.affine_equal).sum()),
                   spatial_validation='PENDING: native-index overlays and header origins must be reconciled before experiments',
                   experiments_run=False)
    (ROOT/'data/metadata/dataset_audit.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(table[['subject','shape','CSF','GM','WM','affine_equal']].to_string(index=False))
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
