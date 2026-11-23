"""Write measured V2 results only after the relevant full phases pass acceptance."""
import json,sys
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from reports.v2_reporting import paired

def frame(out):
 return pd.DataFrame([json.loads(p.read_text()) for p in sorted((out/'checkpoints').glob('*.json'))])

def write(out,final=False):
 out=Path(out).resolve(); df=frame(out)
 required=['singles','layers','selected'] if final else ['singles']
 for phase in required:
  if not (out/f'acceptance_{phase}.json').exists(): raise RuntimeError('Missing full acceptance: '+phase)
  if set(df[df.phase==phase]['mode'])!={'full'}: raise RuntimeError('Not formal data')
 corrected=pd.read_csv(ROOT/'results/v2/rescored_v1/ded950afe508/v1_corrected_baseline.csv')
 singles=df[(df.phase=='singles')&(df.noise==0)]
 lines=['# V2 实测结果：指标修正、独立消融、内层选择','',
        '本报告按指定顺序呈现：先旧预测重评分，再正式独立消融，最后才呈现训练内层选择的组合。正式单因素采用20人、原受试者五折；所有分数均为完整体积四类矩阵算出的三组织Macro-F1。','',
        '## 1. V1预测重评分，未重新训练','',
        '| 算法 | 历史tissue-only | 完整体积修正Macro-F1 |','|---|---:|---:|']
 for r in corrected.itertuples(): lines.append(f'| {r.algorithm} | {r.historical_macro_f1:.6f} | {r.macro_f1:.6f} |')
 lines+=['','480份V1预测均已重评分，历史tissue-only分数全部复现；原结果未覆盖。Other假阳性包含在新Precision/F1中。','',
         '## 2. 正式独立消融','',
         '新V2统一名义预算3000/训练受试者，V1为12000；下表只能与同预算新基线配对，不能把其与V1之间的差异全部归因于单项增强。三类KNN原始抽样会过滤Other，因此实际监督样本数低于名义预算；四类方法改变类别集合与采样先验，不能解释为完全隔离的单一因果效应。','',
         '| 算法 | 方法 | Macro-F1均值±样本SD | CSF F1 | GM F1 | WM F1 | Other假阳性率 |','|---|---|---:|---:|---:|---:|---:|']
 for (alg,method),part in singles.groupby(['algorithm','method']):
  lines.append(f'| {alg} | {method} | {part.macro_f1.mean():.4f} ± {part.macro_f1.std():.4f} | {part.CSF_f1.mean():.4f} | {part.GM_f1.mean():.4f} | {part.WM_f1.mean():.4f} | {part.background_false_positive_rate.mean():.4%} |')
 comparisons=paired(singles)
 comparisons.to_csv(out/'tables/independent_paired_ci.csv',index=False)
 lines+=['','### 配对证据及有效/无效方向','',
         '以受试者为配对单位，10000次固定种子bootstrap给出描述性95%区间；未做多重比较校正，不宣称统计显著性。正负方向只是本次固定设计的实测平均差，不用于反向选择外层测试上的最佳组合。','',
         '| 算法 | 单项/预定义特征块 | 对新基线平均差 | 描述性95%区间 |','|---|---|---:|---|']
 for r in comparisons.itertuples(): lines.append(f'| {r.algorithm} | {r.method} | {r.paired_mean_delta:+.4f} | [{r.ci95_low:+.4f}, {r.ci95_high:+.4f}] |')
 for alg,part in singles.groupby('algorithm'):
  means=part.groupby('method').macro_f1.mean(); baseline=means['baseline']
  above=[m for m,v in means.items() if m!='baseline' and v>baseline]
  below=[m for m,v in means.items() if m!='baseline' and v<=baseline]
  lines.append(f'\n{alg}：本次平均分增加的方法/预定义块：{", ".join(above) or "无"}。未增加：{", ".join(below) or "无"}。这些是探索性外层描述，不是组合选择规则。')
 if final:
  layers=df[df.phase=='layers']; clean=layers[layers.noise==0]
  lines+=['','## 3. 保留A/B/C/D及噪声三层结构','',
          'A原灰度、B物理Gaussian、C原灰度+3×3×3 Std、D平滑灰度+平滑图像Std，定义未改。k和B/D的sigma只用修正内层指标选择。相同定义的V2基线/A及Std/C允许复用模型和0%预测，来源另存审计；这些缓存不冒称重新训练。','',
          '| 算法 | 配置 | 0% | 3% | 5% | 清洁到5%下降 |','|---|---|---:|---:|---:|---:|']
  for (alg,method),part in layers.groupby(['algorithm','method']):
   m=part.groupby('noise').macro_f1.mean(); lines.append(f'| {alg} | {method} | {m[0]:.4f} | {m[.03]:.4f} | {m[.05]:.4f} | {m[0]-m[.05]:+.4f} |')
  for alg,part in clean.groupby('algorithm'):
   p=part.pivot(index='subject',columns='method',values='macro_f1')
   lines.append(f'\n{alg} 配对平均变化：B-A={(p.B-p.A).mean():+.4f}；C-A={(p.C-p.A).mean():+.4f}；D-B={(p.D-p.B).mean():+.4f}；D-C={(p.D-p.C).mean():+.4f}；描述性交互D-B-C+A={(p.D-p.B-p.C+p.A).mean():+.4f}。')
  selected=df[df.phase=='selected']; selected_clean=selected[selected.noise==0]
  lines+=['','## 4. 最后：仅凭训练内层证据选择','',
          '每外层折从基线、内层改善最大的有限单项、最多两项兼容因子的组合中选择。外层分数不参与组合生成或最终选择。预定义最终候选池为normalization、weighted、spatial、local_mean、gradient、std_small、std_large、balanced、other_class；可选的robust、mask_variant及已复合特征块是独立探索，不扩大最终组合搜索。K-Means候选池较小，仍K=3，不自动增设Other簇。','',
          '| 算法 | 阶段 | Macro-F1均值±SD | CSF F1 | Other假阳性率 |','|---|---|---:|---:|---:|']
  for alg in ['KMeans','KNN']:
   base=singles[(singles.algorithm==alg)&(singles.method=='baseline')]; chosen=selected_clean[selected_clean.algorithm==alg]
   for name,part in [('新基线',base),('内层选择',chosen)]:
    lines.append(f'| {alg} | {name} | {part.macro_f1.mean():.4f} ± {part.macro_f1.std():.4f} | {part.CSF_f1.mean():.4f} | {part.background_false_positive_rate.mean():.4%} |')
  pp=paired(pd.concat([singles[singles.method=='baseline'],selected_clean],ignore_index=True)); pp.to_csv(out/'tables/selected_paired_ci.csv',index=False)
  for r in pp.itertuples(): lines.append(f'\n{r.algorithm} 内层选择对基线平均差{r.paired_mean_delta:+.4f}，描述性95%区间[{r.ci95_low:+.4f}, {r.ci95_high:+.4f}]。')
  for path in sorted((out/'models').glob('*_selection_evidence.json')):
   evidence=json.loads(path.read_text()); lines.append(f'- {path.stem}：选择 {evidence["selected"]}；候选与内层得分见原JSON。')
  lines+=['','### 内层选择方法的噪声表现','', '| 算法 | 0% | 3% | 5% | 5%下降 |','|---|---:|---:|---:|---:|']
  for alg,part in selected.groupby('algorithm'):
   m=part.groupby('noise').macro_f1.mean(); lines.append(f'| {alg} | {m[0]:.4f} | {m[.03]:.4f} | {m[.05]:.4f} | {m[0]-m[.05]:+.4f} |')
 else:
  lines+=['','## 后续状态','', '正式独立消融已完成。组合、原层噪声或最终验收尚未全部结束，因此此处没有最终组合收益结论。']
 lines+=['','## 解释边界与复现','',
         '- K-Means核心无监督，但映射和sigma验证使用训练标签；KNN直接监督，候选池也不同，不能证明普遍算法优越。',
         '- Other=原标签0，包含非目标/未标注结构，不应一概解释为生理背景。',
         '- 原MRI-only掩膜平均组织覆盖98.03%，平均Other污染30.15%；审计只描述，不使用外层真值调掩膜。mask_variant为原掩膜额外物理1mm腐蚀，离散体素间距可能使部分受试者无变化。',
         '- 坐标是MRI候选区域的相对物理位置，LAS方向一致已核对，但不保证解剖配准。',
         '- 物理Std是量化的奇数盒窗口，不是精确球；窗口为2*ceil(radius/spacing)+1。均值/Std用reflect边界，梯度按各轴mm间距计算。',
         '- 特征训练方差及各类采样数量保存于模型JSON；坐标含3个通道，即使每通道标准化，整体距离份额也可能大于灰度单通道。',
         '- 噪声延续固定干净候选掩膜/参考范围的受控协议，存在真实部署oracle限制；逐受试者归一化统计则来自实际观测噪声图像。',
         '- 仅一个预设外层划分种子、20人；bootstrap区间是条件性描述，训练折共享样本，不当作独立重复训练的置信保证。',
         '- 1_24原标签有1071体素在发布Analyze MRI外，保持原对齐及原覆盖，不造出缺失数据。',
         '- 重评分不是重训；smoke不是正式结果；所有原V1完成结果保持不变。',
         '- 单命令入口run_v2.ps1，独立命令main_v2.py，详见V2_METHODOLOGY.md。',
         '', '正式输入目录：'+str(out.relative_to(ROOT))]
 if final:
  diagnostics=pd.read_csv(out/'tables/v1_csf_error_diagnostics.csv')
  lines+=['','## CSF error audit (V1 predictions, diagnostic only)','',
          '| Algorithm | CSF FN rate | CSF to Other | CSF to GM | CSF to WM | Boundary error rate | Interior error rate |',
          '|---|---:|---:|---:|---:|---:|---:|']
  for r in diagnostics.itertuples():
   lines.append(f'| {r.algorithm} | {r.false_negative_rate:.2%} | {r.to_other_fraction:.2%} | {r.to_GM_fraction:.2%} | {r.to_WM_fraction:.2%} | {r.boundary_error_rate:.2%} | {r.interior_error_rate:.2%} |')
  lines+=['','These are pooled voxel-count diagnostics, not subject-mean F1 or a source for outer-test tuning. Boundary means one binary erosion layer in each CSF component; anisotropic voxel spacing limits its physical interpretation. Full subject variation is retained in results/v2/audit/csf_errors.csv.',
          '', 'Feature-scale diagnostics, actual physical support, cluster-to-tissue maps and KNN vs KMeans paired intervals are in tables/feature_distance_diagnostics.csv, physical_neighborhood_support.csv, kmeans_cluster_mapping.csv and baseline_algorithm_paired_ci.csv.',
          '', 'Training/prediction wall times were measured while disjoint jobs shared the CPU; use them as observed resource costs, not an isolated algorithm-speed benchmark.']
 target=ROOT/'reports/V2_RESULTS.md'; backup=ROOT/'reports/V2_RESULTS_stage1.md'
 if target.exists() and not backup.exists(): backup.write_bytes(target.read_bytes())
 target.write_text('\n'.join(lines),encoding='utf-8'); print('Updated measured report:',target)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(); p.add_argument('directory'); p.add_argument('--final',action='store_true'); a=p.parse_args(); write(a.directory,a.final)
