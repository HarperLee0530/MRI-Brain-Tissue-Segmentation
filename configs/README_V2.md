# V2 configuration guide

Use v2_experiment_config.yaml with main_v2.py; the original experiment_config.yaml and main.py retain V1 behavior.

- Seed 4043, original 20-subject five outer folds read from the frozen V1 manifest. No new random outer partition.
- Full: 3000 nominal samples per training subject, 4 inner validation subjects; smoke: first four subjects, 2 folds, 600 samples and 1 inner validation subject. Both score complete volumes.
- k candidates 3/5/11, physical Gaussian sigma 0.7/1.2/1.8 mm, noise 0/0.03/0.05, batch 20000, 2 numerical threads per job.
- Primary metric full4_tissue_macro_v2 is used for all inner validation. Parameters are not selected using outer scores.
- Independent method definitions and physical radii 1.5/3mm are explicit in src/v2/methods.py. They were frozen before formal evaluation. Actual box support is exported per subject.
- Same nominal sample budget is not identical realized class count: 3-class original KNN excludes Other; balanced/Other quotas may be capped by class scarcity. Every model records realized counts and scaling.
- The limited combination rule uses positive inner-validation deltas over baseline, tests at most two compatible factors together and may choose a single method or baseline. The eligible pool and model-specific limits are documented in V2_METHODOLOGY.md.
- Fingerprint hashes all src Python, configuration YAML, alignment evidence and raw Analyze image/header bytes. Any scientific changes create another output directory. Smoke and full directories are separate. Tests/reporting docs are archived with additional checksums.
- Resume skips completed outer predictions; selected candidate validation can still be recomputed. Do not delete checkpoints to force a partial rerun under the same fingerprint; use a new configuration for a new experiment.

From the project root: .\run_v2.ps1 -Mode smoke, then .\run_v2.ps1 -Mode full. Output paths are recorded in results/v2/LATEST_SMOKE.txt and LATEST_FULL.txt. The full command also regenerates measured reports and diagnostics. No execution-policy change, data download or dependency installation is part of this runner.
