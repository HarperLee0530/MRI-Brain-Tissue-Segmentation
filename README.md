# Brain MRI Tissue Segmentation

COMP4043 Data Mining and Knowledge Discovery 双人课程项目。比较传统K-Means和KNN进行脑脊液CSF、灰质GM、白质WM分割，依次研究原始灰度、Gaussian平滑×局部标准差、模拟噪声鲁棒性。不使用深度学习。

## 已完成的真实执行

已完成IBSR 20人、受试者级5折全部三层正式实验；训练抽样有上限，正式测试评分使用全部已标注组织。16项pytest通过；真实冒烟、恢复验收、正式产物验收及源码/数据指纹核对通过。正式输出位于：

`results/full/db7ef88cac23/`

- 第一层40行、第二层160行、第三层480行逐受试者条件结果。
- 40个外层拟合模型、480份完整体积预测、480个检查点、9张图。
- 原始灰度Macro-F1（20人均值±样本SD）：K-Means 0.4697±0.2243，KNN 0.6020±0.1184。
- 完整中文结果和比较边界：[reports/FINAL_RESULTS.md](reports/FINAL_RESULTS.md)。

## 数据来源与检查

官方文件列表：https://www.nitrc.org/frs/?group_id=48 。已下载20Normals_T1_analyze.zip和原始20Normals_T1_seg.tgz，保存在data/downloads/，Analyze包解压至data/raw/。NITRC要求登录并接受许可，程序不绕过验证；新设备需经官方页面下载后放入同一路径。

官方README保存在data/metadata/20Normals.README.txt。真实标签经文件缩放后约为0/128/192/254，按README确认背景/CSF/GM/WM，再映射内部0/1/2/3；存储int16值不可直接当组织编号。

Analyze导出原点有误，不能据此直接重采样。src/data/verify_alignment.py使用原始标签和README的T1切片偏移逐体素核对，20人全部通过。1_24前两层原始标签不在发布MRI范围，共1071个组织体素不纳入可用数据范围。证据见data/metadata/alignment_verified.json。物理spacing使用更新版README的逐受试者值，数组顺序为列/切片/行。

## 文件结构

- data/：downloads原始压缩包，raw原始解压，processed衍生数据预留，metadata官方说明/组织统计/对齐和掩膜审计。
- src/data/：下载包检查、MRI加载、标签映射、空间验证、受试者划分。
- src/preprocessing/：训练缩放、Gaussian、局部标准差、噪声。
- src/models/：K-Means和KNN；src/evaluation/：指标与图表。
- src/experiments/：三个独立实验入口及共享runner.py。
- configs/experiment_config.yaml：种子、资源限制、内层候选参数。
- tests/：16项数据、泄漏、模型、指标、预处理与噪声测试。
- results/full/db7ef88cac23/：正式结果；results/smoke/dc03fa5ca1a7/：最终冒烟。
- reports/FINAL_RESULTS.md：真实结果分析；EXPERIMENT_PLAN.md：三层设计。

## 环境和测试

Windows PowerShell：

```powershell
cd "$env:USERPROFILE\Desktop\MRI_Brain_Tissue_Segmentation"
# 已建立独立.venv，不改动已有Conda；全新电脑才需 python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe main.py validate
```

requirements.lock.txt记录实装版本。数据审计audit_data.py提供原始头信息检查，最终空间结论以verify_alignment.py和alignment_verified.json为准。

## 三层运行和恢复

```powershell
.\.venv\Scripts\python.exe main.py 1 --mode smoke
.\.venv\Scripts\python.exe main.py 2 --mode smoke
.\.venv\Scripts\python.exe main.py 3 --mode smoke
.\.venv\Scripts\python.exe main.py all --mode smoke
.\.venv\Scripts\python.exe main.py all --mode full
```

1/2/3分别为基线、消融、鲁棒性；也支持单层--mode full。可用--config指定YAML。

正式模式20人5折，每折16训练/4测试；每训练受试者最多12000候选体素，记录实际数量。冒烟4人2折，每人训练最多1500、评分最多5000点，不可当作正式成绩；冒烟仅预测评分点和展示切片，正式保存全体积。CPU线程2、批次最多20000，观测峰值内存约640MB。

相同src源码、原始Analyze数据、对齐证据、配置和模式得到同一run_id。重复同一命令复用模型与已完成检查点，完成标记原子写入；不混合不同指纹的结果。已实际验证冒烟重跑后96个检查点修改时间不变。

```powershell
.\.venv\Scripts\python.exe reports/verify_run.py results/full/db7ef88cac23
.\.venv\Scripts\python.exe reports/make_final_report.py
```

前者验收全部三层产物，后者从此正式run的真实CSV再生中文报告。make_final_report.py固定当前正式目录；新run需修改报告目录。

## 控制变量与防泄漏

外层训练再按受试者划分内层训练/验证。KNN候选k=3/5/11，B/D候选Gaussian sigma=0.7/1.2/1.8毫米，只用内层验证选择，之后用完整外层训练集重拟合。StandardScaler仅在对应训练集拟合。

K-Means固定3类、10次初始化；核心聚类不使用组织标签，但训练标签用于Hungarian一对一映射，平滑参数的验证也用标签。KNN直接用训练标签分类，监督信息不同，不能宣称同等监督下的普遍排名。

候选脑区仅由干净MRI的Otsu、固定4mm物理形态学、最大连通分量和填洞得到；不使用测试真值。该掩膜仍有遗漏，所有已标注组织均参与评分，遗漏计入假阴性。data/metadata/mri_mask_coverage_audit.csv记录覆盖审计，仅作局限说明，不据此调整测试参数。

A原始强度；B平滑强度；C原始强度+3×3×3局部SD；D平滑强度+该平滑图像的局部SD。物理sigma除以spacing后执行，reflect边界。比较A/B、A/C、B/D、C/D，描述交互D-B-C+A，不宣称统计显著性。

噪声为零均值加性Gaussian，SD=level×干净MRI候选脑区(P99-P1)，level=0/.03/.05，不截断。每人固定SHA256派生随机场，八个算法/配置完全共享同噪声图像；掩膜、标签、评分范围固定，噪声后再平滑/构造特征。模型只用干净训练MRI；0%结果复用第二层。这不是BrainWeb官方噪声。

## 输出文件含义

正式run中：manifest.json保存划分/配置/指纹；models保存模型及训练ID、内层候选得分、中心、映射；checkpoints逐条件原始结果；logs运行日志；predictions完整.npy和切片预览.npz；tables/figures分别为表和图。

- experiment1_results.csv、experiment1_comparison.png、experiment1_confusion_matrices.png：基线成绩/柱图/矩阵；另有分割对照。
- experiment2_results.csv、experiment2_ablation.png、experiment2_segmentation_comparison.png：8个清洁条件及对照。
- experiment3_results.csv、experiment3_robustness_curves.png、experiment3_noise_examples.png、experiment3_confusion_matrices.png：24个噪声条件及曲线、样例、矩阵。
- experiment*_summary.csv：受试者均值、样本SD和数量；*_counts.csv及*_normalized.csv：矩阵计数和归一化值；experiment3_f1_drop.csv：各组织及Macro-F1下降。
- experiment*_analysis.md及reports/FINAL_RESULTS.md：真实结果驱动的描述分析。
- acceptance_checks.json：产物、隔离、相同噪声图像及复用的验收证据。

指标为三组织Precision/Recall/F1、Macro-F1。3×3矩阵行真实列预测，顺序CSF/GM/WM；missed_tissue另存预测为背景的漏检，归一化分母包括漏检，因此行和可小于1。背景真值不主导评分。

train_seconds是模型训练成本，在测试受试者行中重复，不应直接跨行相加；未包括内层选参时间。preprocess_seconds和predict_seconds分别记录测试特征构建及分批预测耗时。

旧的MRI>0掩膜调试run d350a7b23c65仅作历史记录，不用于正式结论。早期阶段状态和编码修复副本保存在reports/。许可署名、研究用途和发表限制见官方README；本项目未公开原始医学图像。

## 便捷结果副本
当前正式run的CSV和PNG已按最初目录约定复制到results/tables/和results/figures/，逐文件SHA256核对一致，未覆盖已有不同内容。results/LATEST_FULL_RUN.txt指向本次完整正式run。便捷副本是本次结果快照；未来新run仍以其独立run目录和manifest为准。
