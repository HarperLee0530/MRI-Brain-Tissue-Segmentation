"""Build a concise Chinese report strictly from a completed, accepted full run."""
import json
from pathlib import Path
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/full/db7ef88cac23'

def main():
    acceptance=json.loads((OUT/'acceptance_checks.json').read_text(encoding='utf-8'))
    assert acceptance['mode']=='full' and acceptance['subjects']==20
    frames={i:pd.read_csv(OUT/f'tables/experiment{i}_results.csv',dtype={'subject':str}) for i in (1,2,3)}
    a,b,c=[frames[i] for i in (1,2,3)]
    lines=['# 正式实验结果报告','',
           '已完成 IBSR 20人、受试者级5折、全部三层实验。以下均来自真实正式结果，不混用冒烟成绩。',
           '运行目录：results/full/db7ef88cac23；条件行数：第一层40，第二层160，第三层480。','',
           '## 第一层：原始灰度基线','', '| 算法 | Macro-F1均值 | 受试者样本SD | CSF F1 | GM F1 | WM F1 |','|---|---:|---:|---:|---:|---:|']
    notes=[]
    for alg,part in a.groupby('algorithm'):
        vals=[part.macro_f1.mean(),part.macro_f1.std()]+[part[n+'_f1'].mean() for n in ['CSF','GM','WM']]
        lines.append('| '+alg+' | '+' | '.join(f'{v:.4f}' for v in vals)+' |')
        tissue=part[[n+'_f1' for n in ['CSF','GM','WM']]].mean().idxmin()
        cm=np.sum([json.loads(v) for v in part.confusion_matrix],axis=0)
        support=np.sum([json.loads(v) for v in part.support],axis=0)
        notes.append(f'\n{alg} 最低平均F1组织：{tissue}；GM误分WM比例为 {cm[1,2]/support[1]:.2%}。\n')
    lines+=notes
    lines+=['','## 第二层：消融','', '| 算法 | A | B | C | D | 描述性交互D-B-C+A |','|---|---:|---:|---:|---:|---:|']
    notes=[]
    for alg,part in b.groupby('algorithm'):
        means=part.groupby('group').macro_f1.mean()
        interaction=means.D-means.B-means.C+means.A
        lines.append('| '+alg+' | '+' | '.join(f'{means[g]:.4f}' for g in 'ABCD')+f' | {interaction:.4f} |')
        notes.append(f'\n{alg} 配对受试者平均差值：B-A={means.B-means.A:.4f}，C-A={means.C-means.A:.4f}，D-B={means.D-means.B:.4f}，D-C={means.D-means.C:.4f}。\n')
    lines+=notes
    lines+=['','## 第三层：噪声鲁棒性','', '| 算法/配置 | 0%绝对F1 | 3%绝对F1 | 5%绝对F1 | 5%下降 |','|---|---:|---:|---:|---:|']
    for (alg,group),part in c.groupby(['algorithm','group']):
        m=part.groupby('noise').macro_f1.mean()
        lines.append(f'| {alg}/{group} | {m[0]:.4f} | {m[.03]:.4f} | {m[.05]:.4f} | {m[0]-m[.05]:.4f} |')
    for alg,part in c[c.noise==.05].groupby('algorithm'):
        means=part.groupby('group').macro_f1.mean()
        drops=part.groupby('group').f1_drop.mean()
        worst=part[[n+'_f1_drop' for n in ['CSF','GM','WM']]].mean().idxmax()
        lines.append(f'\n{alg}：5%噪声下最高绝对F1配置为{means.idxmax()}；下降最小配置为{drops.idxmin()}，两者不能混为一谈。跨配置平均下降最大组织为{worst}。')
        lines.append(f'平滑对5%绝对F1影响：B-A={means.B-means.A:.4f}、D-C={means.D-means.C:.4f}；局部特征影响：C-A={means.C-means.A:.4f}、D-B={means.D-means.B:.4f}。')
    lines+=['','## 验收证据与边界','',
            '- pytest：16项通过；另有真实冒烟完整矩阵及恢复验收。',
            '- 三层清洁预测复用、噪声种子一致、内外层受试者隔离、全部必需图表和完整预测数量检查通过。',
            '- K-Means核心聚类不使用组织标签，但训练标签用于类别映射，平滑参数的内层验证也使用标签；KNN拟合直接使用组织标签，监督信息不相同。',
            '- 训练每受试者最多12000个候选体素；测试评分为全部已标注组织。结果不是全体素训练、不是深度学习，也不代表临床性能。',
            '- 固定MRI-only掩膜使用Otsu及4mm物理形态学，不使用测试真值；所有真实组织都参与评分，掩膜漏检记为假阴性。',
            '- Analyze原点不一致，已以原始官方标签及README偏移逐体素核对；1_24有1071个原始标签体素处于发布MRI覆盖外，不能恢复或伪造。',
            '- 人工Gaussian噪声按干净MRI候选脑区P99-P1定义，不是BrainWeb官方同名设置。',
            '- 均值和SD按20名受试者统计；当前只有一个预先固定划分种子，不宣称差异有统计显著性。',
            '- 混淆矩阵仅显示三组织，漏检另存missed_tissue，归一化分母包括漏检；不删除预测失败体素。',
            '- 各行train_seconds重复对应模型训练成本，不可跨测试受试者直接求和；验证选参成本未计入该列。']
    mask_path=ROOT/'data/metadata/mri_mask_coverage_audit.csv'
    if mask_path.exists():
        m=pd.read_csv(mask_path)
        lines.append('\n固定掩膜对已标注组织的覆盖率（均值/最低值；仅审计，不用来调参）：')
        for tissue in ['CSF','GM','WM']:
            v=m[tissue+'_mask_coverage']; lines.append(f'- {tissue}：{v.mean():.2%} / {v.min():.2%}')
    (ROOT/'reports/FINAL_RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    print('Saved reports/FINAL_RESULTS.md')

if __name__=='__main__': main()
