# V2 changelog

Stage 0 — Audited the original data/preprocessing/models/evaluation/experiment architecture, original run db7ef88cac23 and configuration. Created reversible V1 source/configuration ZIP and SHA256 audit. Original 16 tests passed. No Git remote was required.

Stage 1 — Added isolated src/v2 metrics and rescoring. Full 4-class confusion includes Other FP and tissue-to-Other FN; historical tissue-only score is secondary. Seven new metric tests passed. All 480 original V1 predictions rescored with historical metric reproduction. V1 predictions/tables unchanged.

Stage 2 — Audited MRI-only mask, CSF frequency/errors/boundary and orientation on all 20 subjects. Added controlled sampling, four-class KNN option and conservative MRI-only erosion candidate. KMeans remains K=3. Existing native alignment and official spacing evidence preserved.

Stage 3 — Added observed-image normalization, inverse-distance votes, relative physical coordinates, mean/gradient and physical Std options. Training-only scaling. Added deterministic sampling, normalization, coordinates, physical gradient/window and zero-distance tests. Total 28 tests at this stage.

Stage 4 — Completed relevant smoke gates before formal phases. Formal independent ablations (420) were finished and reported before combination trials. Limited selection uses inner subject validation only, retains baseline as candidate and logs every fold's finalists. Completed A/B/C/D noise layer (480) and nested selection/noise (120). Final fingerprint: 36f4c55febf9. Nominal V2 budget 3000 per training subject, disclosed against V1 12000.

Stage 5 — Recreated segmentation figures with exact four-color discrete palette, nearest rendering and English legends. Added full confusion matrices, tissue bars, paired bootstrap intervals, noise curves and transparently selected QC cases. Added palette and full-volume engine tests: total 30.

Stage 6 — Current smoke 204 and formal 1020 stored predictions passed full-volume rescoring, shared-noise and subject-isolation acceptance. Exported per-subject/fold/class tables, runtime and physical support/feature-scale/CSF/cluster-map diagnostics. Updated measured report, methodology, README, configuration guide and one-command runner.

Engineering fixes — Initial newly created files were moved from the default unrelated working directory into the intended MRI project without overwriting existing files, before V2 execution. Atomic model writes and data-inclusive fingerprinting were added before the final run; an earlier smoke run is retained separately. Formal independent jobs used disjoint method groups to share CPU. Audited equivalent A/baseline and C/std_voxel artifacts were reused within V2 only, with explicit provenance. Reporting scripts are separately hashed and archived; scientific source/configuration is frozen for the final fingerprint.

Interpretation — Negative and mixed outcomes remain in V2_RESULTS.md. Full-volume scoring correction is not a performance gain. Four-class formulation/sample priors, controlled clean-mask noise oracle, coordinate alignment limits, small subject count and concurrent runtime measurements are explicitly disclosed.
