# COMP4043 三层实验计划

题目：Brain MRI Tissue Segmentation: A Comparative Study of K-Means and KNN with Preprocessing, Feature Construction, and Noise Robustness。

## 统一规则

IBSR同20人、受试者级5折、seed=4043，每折16训练/4测试，两算法同折。外层训练内再留出约25%受试者验证，不使用外层测试标签选择k、sigma、映射、标准化或预测候选区域。源码、数据、配置和对齐证据参与运行指纹。

正式训练每人均匀抽样最多12000个MRI候选体素。K-Means拟合全部候选样本，KNN仅使用其中有组织标注者。正式测试评分包括所有已标注组织；预测为背景算漏检。候选区域来自MRI本身，保守地包含颅骨是方法局限。监督信息不同需在结论注明。

## 第一层 Algorithm Comparison

问题：仅原始灰度时，两算法的各组织F1、Macro-F1、时间和错误分布如何？
E1原始灰度+K-Means；E2原始灰度+KNN。不平滑、不加局部特征。单维标准缩放不改变距离排序，训练拟合。K-Means固定3类、n_init=10，Hungarian映射只用训练标签；KNN通过内层验证选择k=3/5/11。报告各组织Precision/Recall/F1、Macro-F1、混淆矩阵、漏检和GM误分WM。
代码：src/experiments/experiment1_baseline.py，models与evaluation。

## 第二层 Preprocessing × Feature Construction

A原始强度；B Gaussian强度；C原始强度+局部SD；D Gaussian强度+平滑图像的局部SD。每算法4条件，共8条件。局部SD为3×3×3，Gaussian候选0.7/1.2/1.8毫米，按spacing转换各轴sigma，reflect边界。候选参数只在内层验证选择，外层测试固定。所有特征使用训练拟合StandardScaler。

同受试者配对比较A/B、A/C、B/D、C/D。描述交互量D-B-C+A，不据此宣称因果或统计显著。输出逐组织F1、Macro-F1、表格、统一颜色分割图、柱图和混淆矩阵。
代码：experiment2_ablation.py、preprocessing/smoothing.py、features.py。

## 第三层 Noise Robustness

8个算法/处理条件乘0/3/5%共24条件。只用干净训练MRI拟合，复用第二层模型和0%结果。测试图像及噪声实现在全部算法/配置相同。零均值Gaussian噪声sigma=level×干净MRI候选前景(P99-P1)，不裁剪、固定掩膜和参考值、固定SHA256派生种子；不是BrainWeb官方噪声。

同时比较加噪绝对Macro-F1、逐组织F1、F1_clean-F1_noisy、混淆矩阵。不能仅凭下降小称最佳；不假设Combined一定最好。
代码：experiment3_robustness.py、preprocessing/noise.py。

## 阶段验收

Stage 1：ZIP CRC、20对ID/形状/真实标签、空间对齐和真实MRI质检图。当前空间确认仍阻挡模型运行。
Stage 2：划分隔离、训练聚类映射、公式手算、分批等价、训练缩放测试。
Stage 3：物理sigma、局部SD显式邻域对照、D定义测试。
Stage 4：确定性随机场、等级线性缩放、干净恒等、下降公式测试。
Stage 5：pytest通过后运行真实MRI冒烟，核对CSV/图表/中断恢复，再执行正式20人5折。冒烟4人2折不得当作正式结果。所有结论依据真实完成的实验。

## 固定候选脑区更新
端到端训练图像质检发现MRI>0前景过宽，最终协议改为仅依赖MRI的Otsu+4mm物理形态学+最大连通分量+填洞。根据100_23和110_3的MRI图像质检确定，不以外层测试标签或F1调参。外层测试全部已标注组织仍参与评分，预测掩膜遗漏记为假阴性；所有条件共用同一干净MRI候选掩膜。旧掩膜冒烟run仅保留为调试记录，不混合最终结果。
