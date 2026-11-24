# Figure index

Both themes use a white background. To find the brain figures, start with
`figures/local_qualitative/visualization_v1/00_brain_overview_presentation.png`.
The clean side-by-side comparison is
`split_view/presentation/05_comparison.png` under that same base.

Local base `figures/local_qualitative/visualization_v1/`. Aggregate base
`visualization/figures/`. Each listed stem is under
`paper/` and `presentation/` within its figure family. PNG is 300 DPI.
Paper also has PDF; aggregate has PDF in both themes. JSON beside the
figures records data sources and verification. See the [commands](VISUALIZATION_GUIDE.md).

| ID | Stem relative to its base | Purpose and DV technique | Evidence and mode |
|---|---|---|---|
| 01 | `01_framework` | Project reasoning and supplementary studies via sequential flow | Archive manifest, aggregate |
| 02 | `evolution/02_evolution` | Same-slice small multiples expose spatial changes over versions | IBSR and matched arrays, qualitative |
| 03 | `tissue_decomposition/03_atlas`, `03_g3` | One-hot channel faceting distinguishes class labels from candidate mask | Verified tissue labels, qualitative |
| 04 | `multi_slice/04_atlas` | Quantile-selected slice matrix examines depth variation | IBSR and matched arrays, qualitative |
| 05 | `split_view/05_split_view`, `05_hero` | Composition joins anatomical context and classification on one lattice | IBSR and matching G3, qualitative |
| 06 | `multi_planar/06_multiplanar` | Orthogonal small multiples show a common native coordinate | Verified spacing and matched arrays, qualitative |
| 07 | `anatomical_detail/07_contours` | Reference-centered focus and context at the CSF interface | Native labels, qualitative |
| 08 | `reconstruction_3d/08_surface`, `08_tissues` | Matched 3D cameras compare combined and isolated tissue surfaces | Reference and verified refits, reconstruction |
| 09 | `error_maps/09_gate_map`, `09_gate_map_colors`, `09_volume` | MRI overlay, color-only error classes, and per-slice profiles | Matched V3/V4/V4.1 and checked formal totals, qualitative |
| 10 | `multi_subject/10_subjects` | Retrospective facets show median, gain, decline and recall cases | V4 paired records and matched arrays, qualitative |
| 11 | `11_sankey` | Pooled count ribbons explain major confusion flows | V3/V4 full-volume archive, aggregate |
| 12 | `12_heatmap`, `12_delta` | Shared limits and zero-centered color show individual differences | V3/V4/V4.1 records, aggregate |
| 13 | `13_paired` | Ordered dumbbells preserve subject pairings and direction | Formal subject Macro-F1, aggregate |
| 14 | `14_parallel` | Parallel coordinates highlight two recall-diagnostic subjects | Formal seven-metric facets, aggregate |
| 15 | `15_tradeoff` | Subject scatter and mean diamonds communicate observed trade-offs | Formal detection and tissue metrics, aggregate |
| 16 | `noise/16_visual_noise` and `16_noise` | Matched noise slices plus subject means and descriptive SD | Verified noise refits and archives, qualitative and aggregate |

The MRI figures, including the volume error profile bundled with the local
case artifacts, have restricted local output paths. The aggregate branch
contains no MRI raster, prediction array or tissue mesh.
