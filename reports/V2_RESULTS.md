# V2 实测结果：指标修正、独立消融、内层选择

本报告按指定顺序呈现：先旧预测重评分，再正式独立消融，最后才呈现训练内层选择的组合。正式单因素采用20人、原受试者五折；所有分数均为完整体积四类矩阵算出的三组织Macro-F1。

## 1. V1预测重评分，未重新训练

| 算法 | 历史tissue-only | 完整体积修正Macro-F1 |
|---|---:|---:|
| KMeans | 0.469652 | 0.384091 |
| KNN | 0.602016 | 0.462496 |

480份V1预测均已重评分，历史tissue-only分数全部复现；原结果未覆盖。Other假阳性包含在新Precision/F1中。

## 2. 正式独立消融

新V2统一名义预算3000/训练受试者，V1为12000；下表只能与同预算新基线配对，不能把其与V1之间的差异全部归因于单项增强。三类KNN原始抽样会过滤Other，因此实际监督样本数低于名义预算；四类方法改变类别集合与采样先验，不能解释为完全隔离的单一因果效应。

| 算法 | 方法 | Macro-F1均值±样本SD | CSF F1 | GM F1 | WM F1 | Other假阳性率 |
|---|---|---:|---:|---:|---:|---:|
| KMeans | baseline | 0.3856 ± 0.1868 | 0.0803 | 0.5096 | 0.5671 | 5.8686% |
| KMeans | normalization | 0.4390 ± 0.1183 | 0.0746 | 0.5998 | 0.6427 | 5.8686% |
| KMeans | std_large | 0.2878 ± 0.0754 | 0.0477 | 0.3046 | 0.5110 | 5.8686% |
| KMeans | std_small | 0.2889 ± 0.0776 | 0.0510 | 0.3111 | 0.5045 | 5.8686% |
| KMeans | std_voxel | 0.2891 ± 0.0788 | 0.0494 | 0.3198 | 0.4982 | 5.8686% |
| KNN | balanced | 0.4143 ± 0.1072 | 0.0932 | 0.5458 | 0.6040 | 5.8686% |
| KNN | baseline | 0.4519 ± 0.1128 | 0.1545 | 0.6051 | 0.5962 | 5.8686% |
| KNN | gradient | 0.4501 ± 0.0799 | 0.0995 | 0.6345 | 0.6163 | 5.8686% |
| KNN | local_mean | 0.4555 ± 0.0957 | 0.1555 | 0.6287 | 0.5823 | 5.8686% |
| KNN | mask_variant | 0.4579 ± 0.1066 | 0.1494 | 0.6150 | 0.6092 | 5.6994% |
| KNN | mean_std | 0.5016 ± 0.1108 | 0.2058 | 0.6504 | 0.6488 | 5.8686% |
| KNN | mean_std_gradient | 0.4992 ± 0.1077 | 0.2041 | 0.6455 | 0.6479 | 5.8686% |
| KNN | normalization | 0.4317 ± 0.1407 | 0.1300 | 0.6025 | 0.5626 | 5.8686% |
| KNN | other_class | 0.4031 ± 0.1088 | 0.0890 | 0.5105 | 0.6098 | 3.5821% |
| KNN | robust_normalization | 0.4268 ± 0.1453 | 0.1761 | 0.5900 | 0.5141 | 5.8686% |
| KNN | spatial | 0.5369 ± 0.0935 | 0.3261 | 0.6344 | 0.6503 | 5.8686% |
| KNN | std_large | 0.4856 ± 0.1013 | 0.1730 | 0.6433 | 0.6405 | 5.8686% |
| KNN | std_small | 0.4766 ± 0.0968 | 0.1559 | 0.6423 | 0.6317 | 5.8686% |
| KNN | std_voxel | 0.4590 ± 0.0861 | 0.1188 | 0.6387 | 0.6195 | 5.8686% |
| KNN | stratified | 0.4545 ± 0.1113 | 0.1574 | 0.6105 | 0.5955 | 5.8686% |
| KNN | weighted | 0.4545 ± 0.1145 | 0.1598 | 0.6019 | 0.6018 | 5.8686% |

### 配对证据及有效/无效方向

以受试者为配对单位，10000次固定种子bootstrap给出描述性95%区间；未做多重比较校正，不宣称统计显著性。正负方向只是本次固定设计的实测平均差，不用于反向选择外层测试上的最佳组合。

| 算法 | 单项/预定义特征块 | 对新基线平均差 | 描述性95%区间 |
|---|---|---:|---|
| KMeans | normalization | +0.0534 | [+0.0113, +0.1016] |
| KMeans | std_large | -0.0979 | [-0.1689, -0.0217] |
| KMeans | std_small | -0.0968 | [-0.1667, -0.0203] |
| KMeans | std_voxel | -0.0965 | [-0.1686, -0.0191] |
| KNN | balanced | -0.0376 | [-0.0652, -0.0135] |
| KNN | gradient | -0.0018 | [-0.0323, +0.0254] |
| KNN | local_mean | +0.0036 | [-0.0246, +0.0303] |
| KNN | mask_variant | +0.0059 | [-0.0016, +0.0135] |
| KNN | mean_std | +0.0497 | [+0.0243, +0.0781] |
| KNN | mean_std_gradient | +0.0472 | [+0.0216, +0.0746] |
| KNN | normalization | -0.0203 | [-0.0620, +0.0235] |
| KNN | other_class | -0.0488 | [-0.0768, -0.0215] |
| KNN | robust_normalization | -0.0252 | [-0.0622, +0.0123] |
| KNN | spatial | +0.0850 | [+0.0590, +0.1074] |
| KNN | std_large | +0.0337 | [+0.0096, +0.0588] |
| KNN | std_small | +0.0247 | [-0.0016, +0.0508] |
| KNN | std_voxel | +0.0071 | [-0.0218, +0.0334] |
| KNN | stratified | +0.0026 | [-0.0052, +0.0098] |
| KNN | weighted | +0.0026 | [-0.0010, +0.0078] |

KMeans：本次平均分增加的方法/预定义块：normalization。未增加：std_large, std_small, std_voxel。这些是探索性外层描述，不是组合选择规则。

KNN：本次平均分增加的方法/预定义块：local_mean, mask_variant, mean_std, mean_std_gradient, spatial, std_large, std_small, std_voxel, stratified, weighted。未增加：balanced, gradient, normalization, other_class, robust_normalization。这些是探索性外层描述，不是组合选择规则。

## 3. 保留A/B/C/D及噪声三层结构

A原灰度、B物理Gaussian、C原灰度+3×3×3 Std、D平滑灰度+平滑图像Std，定义未改。k和B/D的sigma只用修正内层指标选择。相同定义的V2基线/A及Std/C允许复用模型和0%预测，来源另存审计；这些缓存不冒称重新训练。

| 算法 | 配置 | 0% | 3% | 5% | 清洁到5%下降 |
|---|---|---:|---:|---:|---:|
| KMeans | A | 0.3856 | 0.3828 | 0.3781 | +0.0075 |
| KMeans | B | 0.3840 | 0.3834 | 0.3824 | +0.0016 |
| KMeans | C | 0.2891 | 0.2904 | 0.2923 | -0.0032 |
| KMeans | D | 0.2849 | 0.2851 | 0.2854 | -0.0004 |
| KNN | A | 0.4519 | 0.3771 | 0.3731 | +0.0789 |
| KNN | B | 0.4231 | 0.4223 | 0.4209 | +0.0022 |
| KNN | C | 0.4590 | 0.4510 | 0.4395 | +0.0195 |
| KNN | D | 0.4477 | 0.4452 | 0.4424 | +0.0053 |

KMeans 配对平均变化：B-A=-0.0017；C-A=-0.0965；D-B=-0.0990；D-C=-0.0042；描述性交互D-B-C+A=-0.0025。

KNN 配对平均变化：B-A=-0.0288；C-A=+0.0071；D-B=+0.0246；D-C=-0.0113；描述性交互D-B-C+A=+0.0175。

## 4. 最后：仅凭训练内层证据选择

每外层折从基线、内层改善最大的有限单项、最多两项兼容因子的组合中选择。外层分数不参与组合生成或最终选择。预定义最终候选池为normalization、weighted、spatial、local_mean、gradient、std_small、std_large、balanced、other_class；可选的robust、mask_variant及已复合特征块是独立探索，不扩大最终组合搜索。K-Means候选池较小，仍K=3，不自动增设Other簇。

| 算法 | 阶段 | Macro-F1均值±SD | CSF F1 | Other假阳性率 |
|---|---|---:|---:|---:|
| KMeans | 新基线 | 0.3856 ± 0.1868 | 0.0803 | 5.8686% |
| KMeans | 内层选择 | 0.4390 ± 0.1183 | 0.0746 | 5.8686% |
| KNN | 新基线 | 0.4519 ± 0.1128 | 0.1545 | 5.8686% |
| KNN | 内层选择 | 0.5784 ± 0.1202 | 0.4478 | 5.8686% |

KMeans 内层选择对基线平均差+0.0534，描述性95%区间[+0.0113, +0.1016]。

KNN 内层选择对基线平均差+0.1264，描述性95%区间[+0.0956, +0.1599]。
- f0_KMeans_selection_evidence：选择 normalization；候选与内层得分见原JSON。
- f0_KNN_selection_evidence：选择 combination_spatial_normalization；候选与内层得分见原JSON。
- f1_KMeans_selection_evidence：选择 normalization；候选与内层得分见原JSON。
- f1_KNN_selection_evidence：选择 combination_spatial_normalization；候选与内层得分见原JSON。
- f2_KMeans_selection_evidence：选择 normalization；候选与内层得分见原JSON。
- f2_KNN_selection_evidence：选择 combination_spatial_normalization；候选与内层得分见原JSON。
- f3_KMeans_selection_evidence：选择 normalization；候选与内层得分见原JSON。
- f3_KNN_selection_evidence：选择 spatial；候选与内层得分见原JSON。
- f4_KMeans_selection_evidence：选择 normalization；候选与内层得分见原JSON。
- f4_KNN_selection_evidence：选择 combination_spatial_normalization；候选与内层得分见原JSON。

### 内层选择方法的噪声表现

| 算法 | 0% | 3% | 5% | 5%下降 |
|---|---:|---:|---:|---:|
| KMeans | 0.4390 | 0.4348 | 0.4276 | +0.0115 |
| KNN | 0.5784 | 0.5737 | 0.5667 | +0.0117 |

## 解释边界与复现

- K-Means核心无监督，但映射和sigma验证使用训练标签；KNN直接监督，候选池也不同，不能证明普遍算法优越。
- Other=原标签0，包含非目标/未标注结构，不应一概解释为生理背景。
- 原MRI-only掩膜平均组织覆盖98.03%，平均Other污染30.15%；审计只描述，不使用外层真值调掩膜。mask_variant为原掩膜额外物理1mm腐蚀，离散体素间距可能使部分受试者无变化。
- 坐标是MRI候选区域的相对物理位置，LAS方向一致已核对，但不保证解剖配准。
- 物理Std是量化的奇数盒窗口，不是精确球；窗口为2*ceil(radius/spacing)+1。均值/Std用reflect边界，梯度按各轴mm间距计算。
- 特征训练方差及各类采样数量保存于模型JSON；坐标含3个通道，即使每通道标准化，整体距离份额也可能大于灰度单通道。
- 噪声延续固定干净候选掩膜/参考范围的受控协议，存在真实部署oracle限制；逐受试者归一化统计则来自实际观测噪声图像。
- 仅一个预设外层划分种子、20人；bootstrap区间是条件性描述，训练折共享样本，不当作独立重复训练的置信保证。
- 1_24原标签有1071体素在发布Analyze MRI外，保持原对齐及原覆盖，不造出缺失数据。
- 重评分不是重训；smoke不是正式结果；所有原V1完成结果保持不变。
- 单命令入口run_v2.ps1，独立命令main_v2.py，详见V2_METHODOLOGY.md。

正式输入目录：results\v2\experiments\full\36f4c55febf9

## CSF error audit (V1 predictions, diagnostic only)

| Algorithm | CSF FN rate | CSF to Other | CSF to GM | CSF to WM | Boundary error rate | Interior error rate |
|---|---:|---:|---:|---:|---:|---:|
| KMeans | 25.51% | 0.08% | 22.71% | 2.72% | 36.85% | 6.57% |
| KNN | 66.07% | 0.08% | 63.18% | 2.81% | 81.64% | 40.06% |

These are pooled voxel-count diagnostics, not subject-mean F1 or a source for outer-test tuning. Boundary means one binary erosion layer in each CSF component; anisotropic voxel spacing limits its physical interpretation. Full subject variation is retained in results/v2/audit/csf_errors.csv.

Feature-scale diagnostics, actual physical support, cluster-to-tissue maps and KNN vs KMeans paired intervals are in tables/feature_distance_diagnostics.csv, physical_neighborhood_support.csv, kmeans_cluster_mapping.csv and baseline_algorithm_paired_ci.csv.

Training/prediction wall times were measured while disjoint jobs shared the CPU; use them as observed resource costs, not an isolated algorithm-speed benchmark.

## 正式运行产物复核

正式 run_id 为 **36f4c55febf9**。同一批 20 名受试者按原外层五折评估。逐项核对保存的逐受试者 CSV 和 JSON 检查点，确认三阶段分别为独立消融 420 条、A/B/C/D 噪声实验 480 条、内层选择 120 条。每条记录均能从保存的全体积 4×4 计数重算三组织 F1，且其完整预测文件存在。保存的验收记录还包含预测复算、噪声一致性和嵌套划分隔离。此次复核未训练模型或重跑测试，历史 pytest 日志记录 30 passed。

[正式 manifest](../results/v2/experiments/full/36f4c55febf9/manifest.json) · [验收记录](../results/v2/experiments/full/36f4c55febf9/final_acceptance.json) · [测试日志](../results/v2/experiments/full/36f4c55febf9/final_pytest.log) · [逐受试者 CSV](../results/v2/experiments/full/36f4c55febf9/tables/per_subject.csv)

[FINAL_RESULTS.md](FINAL_RESULTS.md) 由 V1 报告脚本读取运行 db7ef88cac23 生成，保留历史组织内口径。当前 V2 报告是本文件。V1 重评分保存在独立目录，其标识 ded950afe508 对应旧预测重新计分。

### 零噪声逐组织对照

下表为受试者等权平均。V1 历史值来自原始基线 CSV，V1 同一预测重评分来自 A 组零噪声记录。V2 的增益应相对同一评分口径、同一抽样预算的新 V2 基线解释。

| 算法 | 版本与评分口径 | CSF F1 | GM F1 | WM F1 | Macro-F1 |
|---|---|---:|---:|---:|---:|
| KMeans | V1 历史组织内评分 | 0.2066 | 0.5923 | 0.6100 | 0.4697 |
| KMeans | V1 同一预测全体积重评分 | 0.0798 | 0.5061 | 0.5664 | 0.3841 |
| KMeans | V2 新基线 | 0.0803 | 0.5096 | 0.5671 | 0.3856 |
| KMeans | V2 内层选择 | 0.0746 | 0.5998 | 0.6427 | 0.4390 |
| KNN | V1 历史组织内评分 | 0.3679 | 0.7813 | 0.6569 | 0.6020 |
| KNN | V1 同一预测全体积重评分 | 0.1851 | 0.6111 | 0.5913 | 0.4625 |
| KNN | V2 新基线 | 0.1545 | 0.6051 | 0.5962 | 0.4519 |
| KNN | V2 内层选择 | 0.4478 | 0.6422 | 0.6450 | 0.5784 |

### 九项改动的实现、验证和正式运行

| 项目 | 实现及测试证据 | 正式证据 |
|---|---|---|
| 方法学 1 · 全体积 4×4 指标 | 手算矩阵、零除和全体积评分单测 | 480 条 V1 重评分及全部 V2 条件。Other→组织计入 FP，组织→Other 计入 FN。三组织平均为主指标，Other 不进入平均。 |
| 方法学 2 · 掩膜与 Other | MRI 候选掩膜、Other 抽样测试和全体积验收 | 20 人掩膜审计及 mask_variant、other_class。四分类降低背景误报，但 Macro-F1 下降。 |
| 方法学 3 · CSF 与抽样 | 均衡和确定性抽样单测、CSF 误差审计 | 原始、比例分层、均衡及四分类抽样均有正式结果。 |
| 方法学 4 · 物理邻域 Std | 物理窗口尺寸单测 | 两算法均完成体素窗及两种物理窗的正式比较。 |
| 方法学 5 · 统计、报告与配色 | 离散配色单测及正式输出验收 | 逐受试者、逐折、配对区间、噪声图、混淆矩阵及分割图。 |
| 增强 1 · Normalization | Z-score 区域和常量边界单测 | 双算法 Z-score，KNN 另有稳健归一化。 |
| 增强 2 · Weighted KNN | sklearn 零距离单测及 V2 输出验收 | KNN weighted 正式消融。 |
| 增强 3 · Spatial Coordinates | 相对物理坐标单测及 LAS 方向审计 | KNN spatial 正式消融及逐折内层选择。 |
| 增强 4 · Local Mean 与 Gradient | 物理梯度单测，局部均值经冒烟和正式管线验证 | local_mean、gradient 与两个预设特征块均有正式结果。 |

### 正式条件逐组织总表

| 阶段 | 算法 | 方法 | 噪声 | CSF F1 | GM F1 | WM F1 | Macro-F1 | 样本 SD |
|---|---|---|---:|---:|---:|---:|---:|---:|
| singles | KMeans | baseline | 0% | 0.0803 | 0.5096 | 0.5671 | 0.3856 | 0.1868 |
| singles | KMeans | normalization | 0% | 0.0746 | 0.5998 | 0.6427 | 0.4390 | 0.1183 |
| singles | KMeans | std_large | 0% | 0.0477 | 0.3046 | 0.5110 | 0.2878 | 0.0754 |
| singles | KMeans | std_small | 0% | 0.0510 | 0.3111 | 0.5045 | 0.2889 | 0.0776 |
| singles | KMeans | std_voxel | 0% | 0.0494 | 0.3198 | 0.4982 | 0.2891 | 0.0788 |
| singles | KNN | balanced | 0% | 0.0932 | 0.5458 | 0.6040 | 0.4143 | 0.1072 |
| singles | KNN | baseline | 0% | 0.1545 | 0.6051 | 0.5962 | 0.4519 | 0.1128 |
| singles | KNN | gradient | 0% | 0.0995 | 0.6345 | 0.6163 | 0.4501 | 0.0799 |
| singles | KNN | local_mean | 0% | 0.1555 | 0.6287 | 0.5823 | 0.4555 | 0.0957 |
| singles | KNN | mask_variant | 0% | 0.1494 | 0.6150 | 0.6092 | 0.4579 | 0.1066 |
| singles | KNN | mean_std | 0% | 0.2058 | 0.6504 | 0.6488 | 0.5016 | 0.1108 |
| singles | KNN | mean_std_gradient | 0% | 0.2041 | 0.6455 | 0.6479 | 0.4992 | 0.1077 |
| singles | KNN | normalization | 0% | 0.1300 | 0.6025 | 0.5626 | 0.4317 | 0.1407 |
| singles | KNN | other_class | 0% | 0.0890 | 0.5105 | 0.6098 | 0.4031 | 0.1088 |
| singles | KNN | robust_normalization | 0% | 0.1761 | 0.5900 | 0.5141 | 0.4268 | 0.1453 |
| singles | KNN | spatial | 0% | 0.3261 | 0.6344 | 0.6503 | 0.5369 | 0.0935 |
| singles | KNN | std_large | 0% | 0.1730 | 0.6433 | 0.6405 | 0.4856 | 0.1013 |
| singles | KNN | std_small | 0% | 0.1559 | 0.6423 | 0.6317 | 0.4766 | 0.0968 |
| singles | KNN | std_voxel | 0% | 0.1188 | 0.6387 | 0.6195 | 0.4590 | 0.0861 |
| singles | KNN | stratified | 0% | 0.1574 | 0.6105 | 0.5955 | 0.4545 | 0.1113 |
| singles | KNN | weighted | 0% | 0.1598 | 0.6019 | 0.6018 | 0.4545 | 0.1145 |
| layers | KMeans | A | 0% | 0.0803 | 0.5096 | 0.5671 | 0.3856 | 0.1868 |
| layers | KMeans | A | 3% | 0.0796 | 0.5063 | 0.5625 | 0.3828 | 0.1838 |
| layers | KMeans | A | 5% | 0.0787 | 0.5015 | 0.5541 | 0.3781 | 0.1788 |
| layers | KMeans | B | 0% | 0.0757 | 0.5072 | 0.5690 | 0.3840 | 0.1867 |
| layers | KMeans | B | 3% | 0.0757 | 0.5065 | 0.5680 | 0.3834 | 0.1861 |
| layers | KMeans | B | 5% | 0.0756 | 0.5054 | 0.5664 | 0.3824 | 0.1850 |
| layers | KMeans | C | 0% | 0.0494 | 0.3198 | 0.4982 | 0.2891 | 0.0788 |
| layers | KMeans | C | 3% | 0.0492 | 0.3222 | 0.4997 | 0.2904 | 0.0778 |
| layers | KMeans | C | 5% | 0.0485 | 0.3255 | 0.5030 | 0.2923 | 0.0756 |
| layers | KMeans | D | 0% | 0.0479 | 0.3132 | 0.4937 | 0.2849 | 0.0773 |
| layers | KMeans | D | 3% | 0.0478 | 0.3135 | 0.4939 | 0.2851 | 0.0771 |
| layers | KMeans | D | 5% | 0.0476 | 0.3141 | 0.4944 | 0.2854 | 0.0767 |
| layers | KNN | A | 0% | 0.1545 | 0.6051 | 0.5962 | 0.4519 | 0.1128 |
| layers | KNN | A | 3% | 0.1003 | 0.5489 | 0.4822 | 0.3771 | 0.0773 |
| layers | KNN | A | 5% | 0.0981 | 0.5433 | 0.4778 | 0.3731 | 0.0774 |
| layers | KNN | B | 0% | 0.0921 | 0.6263 | 0.5509 | 0.4231 | 0.0904 |
| layers | KNN | B | 3% | 0.0920 | 0.6255 | 0.5494 | 0.4223 | 0.0906 |
| layers | KNN | B | 5% | 0.0915 | 0.6244 | 0.5468 | 0.4209 | 0.0913 |
| layers | KNN | C | 0% | 0.1188 | 0.6387 | 0.6195 | 0.4590 | 0.0861 |
| layers | KNN | C | 3% | 0.1189 | 0.6338 | 0.6003 | 0.4510 | 0.0893 |
| layers | KNN | C | 5% | 0.1186 | 0.6266 | 0.5733 | 0.4395 | 0.0983 |
| layers | KNN | D | 0% | 0.0994 | 0.6366 | 0.6071 | 0.4477 | 0.0825 |
| layers | KNN | D | 3% | 0.0995 | 0.6351 | 0.6012 | 0.4452 | 0.0833 |
| layers | KNN | D | 5% | 0.1000 | 0.6330 | 0.5940 | 0.4424 | 0.0840 |
| selected | KMeans | nested_selected | 0% | 0.0746 | 0.5998 | 0.6427 | 0.4390 | 0.1183 |
| selected | KMeans | nested_selected | 3% | 0.0742 | 0.5937 | 0.6366 | 0.4348 | 0.1149 |
| selected | KMeans | nested_selected | 5% | 0.0731 | 0.5840 | 0.6256 | 0.4276 | 0.1102 |
| selected | KNN | nested_selected | 0% | 0.4478 | 0.6422 | 0.6450 | 0.5784 | 0.1202 |
| selected | KNN | nested_selected | 3% | 0.4431 | 0.6390 | 0.6389 | 0.5737 | 0.1201 |
| selected | KNN | nested_selected | 5% | 0.4365 | 0.6340 | 0.6295 | 0.5667 | 0.1193 |
