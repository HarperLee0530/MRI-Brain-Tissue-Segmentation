"""Refresh measured user-facing V2 documentation after all full acceptances."""
import sys,json,zipfile
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def run(out):
 out=Path(out).resolve()
 for phase,count in [('singles',420),('layers',480),('selected',120)]:
  a=json.loads((out/f'acceptance_{phase}.json').read_text())
  assert a['mode']=='full' and a['rows']==count
 df=pd.DataFrame([json.loads(p.read_text()) for p in (out/'checkpoints').glob('*.json')])
 base=df[(df.phase=='singles')&(df.method=='baseline')&(df.noise==0)]
 selected=df[(df.phase=='selected')&(df.noise==0)]
 corrected=pd.read_csv(ROOT/'results/v2/rescored_v1/ded950afe508/v1_corrected_baseline.csv')
 history=ROOT/'reports/README_V1_before_V2.md'
 if not history.exists():
  with zipfile.ZipFile(ROOT/'reports/v2_checkpoint_20261123/v1_source.zip') as archive:
   name=next(n for n in archive.namelist() if n.replace('\\','/').split('/')[-1]=='README.md')
   history.write_bytes(archive.read(name))
 lines=['# MRI Brain Tissue Segmentation V2','',
 'COMP4043 Data Mining 项目，使用 IBSR 20Normals 的传统 K-Means / KNN，保留原始算法比较、A/B/C/D 预处理特征、0%/3%/5% 噪声三个研究层次。未使用深度学习。',
 '', '## 已完成的指标修正', '',
 '主指标为完整 MRI 发布体积的 4×4 混淆矩阵计算的 CSF、GM、WM 三组织 Macro-F1。真实 Other 被预测为组织时计入 FP；组织被预测为 Other 时计入 FN。旧 tissue-only 指标保留为次指标。',
 '', '| 算法 | V1 历史 tissue-only | 相同 V1 预测修正后 |','|---|---:|---:|']
 for r in corrected.itertuples(): lines.append(f'| {r.algorithm} | {r.historical_macro_f1:.6f} | {r.macro_f1:.6f} |')
 lines+=['', '以上是 480 份既有预测的重新评分，并未重新训练或提高预测质量。V1 结果目录保持原样。',
 '', '## 正式 V2 实测', '',
 '同一批 20 人、原有五折与种子 4043。每训练受试者名义预算 3000，与 V1 的 12000 不同，因此增强效果只相对新 V2 同预算基线解释。最终方法由各外折的训练内层验证选择，外层测试分数不参与方法选择。',
 '', '| 算法 | 新 V2 基线 Macro-F1 | 内层选择 Macro-F1 | 内层选择 CSF F1 |','|---|---:|---:|---:|']
 for alg in ['KMeans','KNN']:
  b=base[base.algorithm==alg]; s=selected[selected.algorithm==alg]
  lines.append(f'| {alg} | {b.macro_f1.mean():.4f} ± {b.macro_f1.std():.4f} | {s.macro_f1.mean():.4f} ± {s.macro_f1.std():.4f} | {s.CSF_f1.mean():.4f} |')
 lines+=['', '均值 ± 受试者样本 SD。独立消融、无效或负向结果、配对区间、逐折选择及噪声结果见 [V2_RESULTS](reports/V2_RESULTS.md)。不能把所有候选都称为改进，也不存在各折通用的“最佳组合”。',
 '', '## 验证与输出', '',
 '- 单元测试 30 项通过；MRI 与标签的原生数组配准、官方 spacing 轴序及 20 人 LAS 方向已核对。',
 '- 当前版本冒烟 204 条、正式 1020 条结果全部通过保存预测重算、全体积计数、共享噪声与受试者隔离验收。冒烟仅用于工程验收。',
 '- 正式 420 条独立消融、480 条 A/B/C/D 噪声实验、120 条内层选择实验，各有完整体积预测、检查点、模型与元数据。',
 '- V1 原始结果：[results/full/db7ef88cac23](results/full/db7ef88cac23/)。',
 '- V1 重新评分：[results/v2/rescored_v1/ded950afe508](results/v2/rescored_v1/ded950afe508/)。',
 '- 当前正式 V2：['+str(out.relative_to(ROOT)).replace('\\','/')+']('+str(out.relative_to(ROOT)).replace('\\','/')+'/)。',
 '- 图表位于对应结果目录的 figures，统计与诊断位于 tables。检查点为原始逐受试者 JSON。',
 '', '## 运行', '',
 '在本项目根目录打开 PowerShell，使用现有虚拟环境：', '', '```powershell',
 r'.\run_v2.ps1 -Mode smoke', r'.\run_v2.ps1 -Mode full', '```', '',
 '脚本依次执行测试、V1 重新评分、审计、冒烟、正式实验（full 模式）、验收和图表/报告。相同源码、数据和配置指纹下恢复已完成检查点。selected 阶段恢复时仍会重算训练内层候选，已完成外层预测不会重写。',
 '', '也可逐阶段运行：', '', '```powershell',
 r'.\.venv\Scripts\python.exe -m pytest -q',
 r'.\.venv\Scripts\python.exe main_v2.py rescore',
 r'.\.venv\Scripts\python.exe main_v2.py audit',
 r'.\.venv\Scripts\python.exe main_v2.py singles --mode smoke',
 r'.\.venv\Scripts\python.exe main_v2.py layers --mode smoke',
 r'.\.venv\Scripts\python.exe main_v2.py selected --mode smoke',
 r'.\.venv\Scripts\python.exe main_v2.py singles --mode full',
 r'.\.venv\Scripts\python.exe main_v2.py layers --mode full',
 r'.\.venv\Scripts\python.exe main_v2.py selected --mode full', '```', '',
 '相关冒烟验收通过后再执行正式阶段；单独 selected 需要先完成同模式 singles。配置见 [configs/README_V2.md](configs/README_V2.md)。main.py 和 src/evaluation 保留 V1 行为；新工作使用 main_v2.py 和 src/v2，不混用指标。',
 '', '## 方法及解释边界', '',
 'MRI-only 候选掩膜不使用测试真值；Other、采样、归一化、距离权重、相对坐标、局部均值/梯度、不同 Std 邻域分别消融。StandardScaler 只拟合训练数据；测试归一化使用实际观察图像的 MRI 区域。K-Means 保持 K=3，聚类到组织的映射仍使用训练标签。',
 '', '受控噪声保留原始干净 MRI 掩膜及强度参考，存在 clean-mask oracle 限制；相对坐标不能保证解剖配准。四分类和三分类方法的类别、先验及实际监督样本量不同。物理邻域是量化后的奇数盒状窗。小样本 bootstrap 区间只作描述，不宣称普适优越或统计显著。',
 '', '数据沿用已下载官方 IBSR；无需重新下载。1_24 原标签在发布 MRI 外的 1071 个组织体素无法纳入，原配准证据保留。',
 '', '## 文档和历史', '',
 '- [方法说明](reports/V2_METHODOLOGY.md)', '- [实测结果](reports/V2_RESULTS.md)', '- [变更记录](reports/V2_CHANGELOG.md)',
 '- [历史 V1 README](reports/README_V1_before_V2.md) 与 [历史结果](reports/FINAL_RESULTS.md)：其中旧 F1 为 tissue-only，不能当作当前主指标。',
 '- [V1 冻结快照](reports/v2_checkpoint_20261123/)；当前正式目录含源码快照与 SHA256 清单。',
 '- [原实验计划](EXPERIMENT_PLAN.md) 保留为历史设计记录。']
 (ROOT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 p=ROOT/'reports/V2_METHODOLOGY.md'; s=p.read_text(encoding='utf-8-sig')
 old='V1 rescoring and mask/CSF/orientation audits completed. Single-factor methods are implemented and under smoke validation. Formal enhancement outcomes and combination choices must be filled only after actual completed outputs; no optimization success has been claimed.'
 new='V1 rescoring and all 20-subject audits completed. Current fingerprint 36f4c55febf9 has 204 accepted full-volume smoke records and 1020 accepted formal records: 420 independent ablations, 480 A/B/C/D noise records, 120 nested-selected records. All 30 unit tests pass. The measured results, negative findings and fold-specific selections are in V2_RESULTS.md. They were reported in the order: corrected V1, independent formal ablations, then limited inner-selected combinations.'
 s=s.replace(old,new).replace('New independent metrics tests: 23 passed; method tests: 28 passed.','Intermediate suites reached 23 and 28 tests; final suite: 30 passed.')
 s+='\n\n## Final evidence and diagnostics\n\n'
 for alg,part in df[(df.phase=='singles')&(df.noise==0)].groupby('algorithm'):
  means=part.groupby('method').macro_f1.mean(); reference=means['baseline']
  s+=alg+' measured independent means (versus baseline '+f'{reference:.4f}'+'): '+', '.join(f'{m} {v:.4f} ({v-reference:+.4f})' for m,v in means.items() if m!='baseline')+r'.\n\n'
 s+='These outer-test comparisons describe effects and do not choose the final method. The eligible pool was predefined in src/v2/experiment.py: normalization, weighted, spatial, local_mean, gradient, std_small, std_large, balanced, other_class. Robust normalization, mask_variant and composed mean/std feature blocks remain exploratory. At most two compatible factors are combined. KMeans retains a smaller pool, K=3 and label-based mapping.\n\n'
 s+='Feature training variances and trace-based expected squared-distance shares are exported. Equal channel variances prevent numeric gray/SD magnitude domination on the training sample, but a three-coordinate block can contribute roughly three times a single standardized channel; this is not causal importance. Physical support CSV records nominal radius, voxel box and actual center-to-edge extent for every subject. Cluster centers and mapping counts are saved in kmeans_cluster_mapping.csv. Original CSF error diagnostics compare one-voxel erosion boundary and interior (not a uniform physical shell), and distinguish pooled-count rates from subject-average F1.\n\n'
 s+='Runtime files include tuning, refit, feature preparation and prediction costs. Jobs shared CPU resources; measured wall times are not isolated speed benchmarks. Identical V2 A/baseline and C/std_voxel models and clean predictions were explicitly audited and reused under the same scientific fingerprint; equivalent_artifact_reuse.json records this. No V1 model or prediction was repurposed as a freshly trained V2 output.\n'
 # Make repeat documentation updates idempotent.
 if s.count('## Final evidence and diagnostics')>1:
  first=s.index('## Final evidence and diagnostics'); last=s.rindex('## Final evidence and diagnostics')
  s=s[:first]+s[last:]
 p.write_text(s,encoding='utf-8')
 (ROOT/'reports/V2_CHANGELOG.md').write_text('''# V2 changelog

Stage 0 — Audited the original data/preprocessing/models/evaluation/experiment architecture, original run db7ef88cac23 and configuration. Created reversible V1 source/configuration ZIP and SHA256 audit. Original 16 tests passed. No Git remote was required.

Stage 1 — Added isolated src/v2 metrics and rescoring. Full 4-class confusion includes Other FP and tissue-to-Other FN; historical tissue-only score is secondary. Seven new metric tests passed. All 480 original V1 predictions rescored with historical metric reproduction. V1 predictions/tables unchanged.

Stage 2 — Audited MRI-only mask, CSF frequency/errors/boundary and orientation on all 20 subjects. Added controlled sampling, four-class KNN option and conservative MRI-only erosion candidate. KMeans remains K=3. Existing native alignment and official spacing evidence preserved.

Stage 3 — Added observed-image normalization, inverse-distance votes, relative physical coordinates, mean/gradient and physical Std options. Training-only scaling. Added deterministic sampling, normalization, coordinates, physical gradient/window and zero-distance tests. Total 28 tests at this stage.

Stage 4 — Completed relevant smoke gates before formal phases. Formal independent ablations (420) were finished and reported before combination trials. Limited selection uses inner subject validation only, retains baseline as candidate and logs every fold's finalists. Completed A/B/C/D noise layer (480) and nested selection/noise (120). Final fingerprint: 36f4c55febf9. Nominal V2 budget 3000 per training subject, disclosed against V1 12000.

Stage 5 — Recreated segmentation figures with exact four-color discrete palette, nearest rendering and English legends. Added full confusion matrices, tissue bars, paired bootstrap intervals, noise curves and transparently selected QC cases. Added palette and full-volume engine tests: total 30.

Stage 6 — Current smoke 204 and formal 1020 stored predictions passed full-volume rescoring, shared-noise and subject-isolation acceptance. Exported per-subject/fold/class tables, runtime and physical support/feature-scale/CSF/cluster-map diagnostics. Updated measured report, methodology, README, configuration guide and one-command runner.

Engineering fixes — Initial newly created files were moved from the default unrelated working directory into the intended MRI project without overwriting existing files, before V2 execution. Atomic model writes and data-inclusive fingerprinting were added before the final run; an earlier smoke run is retained separately. Formal independent jobs used disjoint method groups to share CPU. Audited equivalent A/baseline and C/std_voxel artifacts were reused within V2 only, with explicit provenance. Reporting scripts are separately hashed and archived; scientific source/configuration is frozen for the final fingerprint.

Interpretation — Negative and mixed outcomes remain in V2_RESULTS.md. Full-volume scoring correction is not a performance gain. Four-class formulation/sample priors, controlled clean-mask noise oracle, coordinate alignment limits, small subject count and concurrent runtime measurements are explicitly disclosed.
''',encoding='utf-8')
 (ROOT/'configs/README_V2.md').write_text('''# V2 configuration guide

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

From the project root: .\\run_v2.ps1 -Mode smoke, then .\\run_v2.ps1 -Mode full. Output paths are recorded in results/v2/LATEST_SMOKE.txt and LATEST_FULL.txt. The full command also regenerates measured reports and diagnostics. No execution-policy change, data download or dependency installation is part of this runner.
''',encoding='utf-8')
 print('Final measured documentation updated')

if __name__=='__main__': run(sys.argv[1])
