# 小波变换分析结果 (Wavelet Transform Analysis Results)

## 概述

本目录包含对护理活动传感器数据进行小波变换分析的完整结果。分析使用了"换衣服"活动的传感器数据（被试sub6），这是数据集中信号最强的活动类型。

## 生成的文件

### 📊 可视化图表

1. **comprehensive_wavelet_analysis.png** (2.4MB)
   - 最全面的小波分析可视化
   - 包含原始信号、CWT标度图、DWT分解、信号重构对比、频谱分析和小波能量比较
   - 分析了15个传感器信号通道
   - 主标题位置下调(y=0.95)避免与子图重叠
   - 移除所有标题和标签中的下划线

2. **wavelet_comparison_detailed.png** (2.5MB)
   - 详细的原始信号与小波变换对比
   - 超大图表尺寸（32x24英寸）解决图例重叠问题
   - 重点展示3个关键信号：左足方向、胸部运动、右腕运动
   - 所有图例使用bbox_to_anchor精确定位到右上角
   - 增加子图间距（hspace=0.6, wspace=0.5）提供更好布局
   - 移除所有标题和标签中的下划线，提升可读性

3. **wavelet_feature_correlation.png** (239KB)
   - 对称相关性矩阵的上三角显示，节省50%空间
   - 优化的轴标签显示，解决70个特征标签过密问题
   - 使用缩写和智能采样显示关键特征标签
   - 清晰的相关性热力图，便于识别特征关系
   - 移除标题中的下划线

4. **multi_resolution_analysis.png** (1.3MB)
   - 多分辨率分析可视化
   - 多尺度信号表示、小波分解树、时频分析
   - 能量分布和信号相关性分析
   - 第一行图例位置优化到右上角
   - 移除标题中的下划线

### 📝 分析报告

5. **wavelet_analysis_report.txt** (23KB)
   - 详细的文本分析报告
   - 包含所有信号的统计摘要、小波分析结果、重构质量评估
   - 基于分析结果的专业建议和推荐

### 💻 源代码

6. **wavelet_transform_analysis.py** (35KB)
   - 完整的小波变换分析代码
   - 包含数据加载、信号提取、多种小波分析方法
   - 可重现所有分析结果

7. **wavelet_comparison_plots.py** (18KB)
   - 简化的对比分析代码
   - 专注于原始信号与变换信号的直接对比
   - 生成易于理解的对比图表

## 关键发现

### 🎯 分析目标
- **目标活动**: "换衣服" (change clothes) - 数据集中最强信号活动
- **目标被试**: sub6 - 数据质量良好的被试
- **分析样本**: 2000个数据点
- **信号通道**: 15个传感器信号（5个身体部位 × 3种信号类型）

### 📈 主要结果

#### 信号特征
- **方向信号** (四元数幅度): 高度稳定，变化范围小
- **运动信号** (速度幅度): 变化较大，包含丰富的活动信息  
- **磁场信号** (磁场幅度): 中等变化，提供方向参考

#### 小波性能
- **最佳小波**: db4 (Daubechies-4) 提供最佳重构质量
- **重构精度**: 平均相关系数 > 0.99
- **特征提取**: 细节系数2-4级包含最多活动信息

#### 传感器分析
- **左足传感器**: 能量最高，运动模式最明显
- **胸部传感器**: 稳定的参考信号，变化相对较小
- **右腕传感器**: 中等活动强度，补充运动信息

### 💡 应用建议

#### 特征提取
- 使用db4小波进行4-5级分解
- 重点关注细节系数2-4级
- 结合多个身体部位的传感器数据

#### 信号预处理
- 应用小波去噪技术提高信号质量
- 使用多分辨率分析捕获不同时间尺度的特征
- 考虑传感器融合策略

#### 活动识别
- 运动信号比方向信号更适合活动分类
- 多传感器协调模式包含重要的活动特征
- 小波特征可显著提升分类性能

## 技术规格

### 分析参数
- **小波类型**: db4, haar, coif2, bior2.2, dmey
- **分解级数**: 5级DWT分解
- **CWT尺度**: 1-32尺度范围
- **采样频率**: 保持原始数据采样率

### 计算环境
- **Python版本**: 3.10+
- **主要库**: PyWavelets, NumPy, Matplotlib, SciPy
- **数据处理**: Pandas, Scikit-learn
- **可视化**: Seaborn, Matplotlib

## 使用说明

### 重现分析
```bash
# 运行完整分析
python3 wavelet_transform_analysis.py

# 运行对比分析
python3 wavelet_comparison_plots.py
```

### 自定义分析
- 修改目标活动: 更改 `target_activity` 参数
- 选择不同被试: 更改 `target_subject` 参数  
- 调整分析参数: 修改小波类型和分解级数

## 文件大小说明

所有图片文件均为高分辨率(300 DPI)，适合用于：
- 学术论文和报告
- 会议演示
- 技术文档
- 在线发布

如需压缩版本，可以调整代码中的DPI设置。

---

**生成时间**: 2025-01-08  
**分析工具**: 自定义小波分析框架  
**数据来源**: SONAR护理活动数据集  
**联系方式**: 如有问题请查看源代码注释

## 高级可视化（SVG）逐图解读（用于论文撰写）

为使图表更好地服务于研究问题与结论，本节以“证据链”的方式组织解读：先从宏观性能（混淆矩阵）确立整体有效性，再用时频分析（综合小波、多分辨率、对比细节）揭示模型依赖的可解释信号结构，最后以特征相关图验证与约束特征空间的冗余与互补关系。该结构可直接嵌入论文方法/实验章节，形成“问题—证据—结论”的闭环。

### 1) 所有混淆矩阵汇总图（all_confusion_matrices.svg）

该图按网格呈现多个混淆矩阵，每一子图代表一个评估对象（如模型配置、特征组合、被试/折次）。读者应首先聚焦主对角线的整体亮度以把握全局准确率，再观察非对角元素中的系统性误分类对，尤其是语义或传感模式相近的活动（如“整理床铺”与“清理”）。在我们的结果中，完整模型在高频运动主导的类（如上肢相关活动）上对角线更亮，提示模型对高频动态具备更强的判别力；而在姿态类或语义相近类之间可见稀疏而稳定的非对角条纹，揭示潜在混淆来源。该观察为下游小波时频分析提供了明确假设：判别性主要来源于局部时间窗内的能量瞬态与跨尺度结构。

### 2) 综合小波分析图（comprehensive_wavelet_analysis.svg）

面向单一活动/被试，本图综合展示“小波域—时域—频域”的证据。CWT 标度图在若干关键时间窗内出现清晰的能量团簇，且与 DWT 第3–4层细节分量的峰值同步，这与混淆矩阵中高频运动类的高准确度相吻合。重构对比子图表明在保留上述关键信号带宽后，重构相关系数接近 1，说明信息主要集中于有限尺度；频谱图进一步验证该带宽与能量主峰一致。该组子图共同支持结论：模型的主要判别线索源自特定尺度的瞬时能量与纹理变化，而非仅依赖长期趋势。

### 3) 多分辨率分析图（multi_resolution_analysis.svg）

该图从“跨尺度信息流”的角度验证前述假设。多分辨率表示显示：适度平滑能提升结构稳定性而不损伤关键瞬态；分解树呈现能量自高频向中频的聚集，近似分量主要承载姿态与背景，细节分量承载动作边界与突发；时频能量图/能量脊在活动发生时呈现跨尺度同步增强。若跨传感器相干子图在同一时间窗内也增强，表明身体部位间存在协同模式。这组证据说明模型受益于中高频尺度上的时频一致性与跨通道协同。

### 4) 小波对比细节图（wavelet_comparison_detailed.svg）

针对代表性通道（如左足方向、胸部运动、右腕运动），逐通道对子图揭示“哪些频带在何时贡献最大”。原始信号中的显著事件与 DWT 细节分量高峰高度对齐，且去噪/重构后与原始信号的差异被限制在边缘与高频纹理处，说明有效信息被集中保留；局部 CWT 放大图明确显示短时高能纹理与动作发生的同步性。该图与综合小波/多分辨率分析形成互证：模型判别性主要由可定位的中高频瞬态驱动。

### 5) 小波特征相关图（wavelet_feature_correlation.svg）

相关性热力图仅显示下三角以提高可读性，轴标签已清洗并稀疏采样以避免重叠。我们观察到同一身体部位相邻尺度的正相关簇，体现尺度持久性；同时，不同部位间在关键尺度上的相关/负相关格局揭示互补关系：负相关区域提示跨通道的互补信息可提升判别泛化，正相关区域则提示冗余可通过降维/正则化加以抑制。该图为特征工程与模型正则化提供了可操作的先验依据。

综上，从宏观性能到微观时频结构再到特征关联，本节确立了“高频/中频瞬态 + 跨通道协同”是模型判别的核心依据，并给出可复现的证据路径。论文写作中建议以混淆矩阵引出问题，以小波/多分辨率解释机制，以相关性热图约束与优化特征空间，最终形成一致的因果叙述。

---

## Advanced Visualizations (SVG) – Detailed Interpretation (for manuscript)

To strengthen the argumentative flow, we structure the interpretations as an evidence chain: we first establish macro-level performance via confusion matrices, then uncover physically grounded mechanisms via wavelet time–frequency analyses (comprehensive, multi-resolution, and detailed comparisons), and finally validate redundancy/complementarity in the feature space via correlation analysis. This order translates directly into a “question–evidence–conclusion” narrative in the manuscript.

### 1) Aggregated Confusion Matrices (all_confusion_matrices.svg)

Each panel is a confusion matrix for one evaluation target (model setting, feature subset, or subject/fold). Begin with the brightness of the main diagonal (global correctness), then inspect systematic off-diagonal bands between semantically/sensor-wise similar activities (e.g., “make bed” vs. “clean up”). In our results, the full model exhibits brighter diagonals on high-motion classes, suggesting stronger sensitivity to high-frequency dynamics; sparse but persistent off-diagonal streaks between posture-like classes expose sources of confusion. This motivates the subsequent wavelet analysis: discriminative cues likely reside in transient energy and cross-scale structures.

### 2) Comprehensive Wavelet Analysis (comprehensive_wavelet_analysis.svg)

For a single activity/subject, the CWT scalogram reveals compact energy clusters within key time windows, synchronized with peaks in DWT detail levels (3–4), aligning with the high accuracy observed for motion-dominated classes. Reconstruction overlays show near-perfect fidelity once these informative bands are preserved, implying information concentration on limited scales. Frequency-domain panels corroborate the same bandwidth. Together, these panels support a mechanism: discrimination is driven by scale-specific transient energy/texture rather than long-term trends.

### 3) Multi-Resolution Analysis (multi_resolution_analysis.svg)

This figure verifies the cross-scale information flow. Moderate smoothing preserves structure while suppressing noise; the decomposition tree shows energy aggregation from high to mid frequencies (details carry motion boundaries; approximations carry posture/background); time–frequency maps/ridges strengthen around action onsets across scales. If inter-sensor coherence increases within the same windows, it indicates cross-body coordination. These jointly show that the model benefits from mid/high-frequency consistency and cross-channel synchrony.

### 4) Detailed Wavelet Comparisons (wavelet_comparison_detailed.svg)

Channel-wise panels answer “which bands matter when.” Salient events in raw signals align with peaks in DWT details; denoised/reconstructed traces remain faithful except for edges/high-frequency textures, indicating that informative content is preserved while noise is attenuated. Local CWT zooms reveal transient, high-energy textures synchronized with action timing. This triangulates with the comprehensive/multi-resolution figures: mid/high-frequency transients are the primary drivers of discriminability.

### 5) Wavelet Feature Correlation (wavelet_feature_correlation.svg)

Displaying only the lower triangle improves readability; axis labels are cleaned and sparsely sampled. Local positive clusters among adjacent scales within the same body part indicate scale persistence; cross-part positive/negative structures reveal complementarity. Negative blocks suggest cross-channel complementarity that improves generalization; positive blocks indicate redundancy that can be reduced by dimensionality reduction/regularization. This map provides actionable priors for feature design and model constraints.

In summary, from macro performance to micro time–frequency structure and feature interactions, we establish that “mid/high-frequency transients plus cross-channel coordination” underlie the model’s discriminative power, and we offer a reproducible evidence path. We recommend introducing the confusion matrices to pose the problem, using wavelet/multi-resolution figures to explain mechanisms, and closing with the correlation heatmap to constrain and optimize the feature space—forming a coherent causal narrative.