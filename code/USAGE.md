# TransformerGNN-CareNet 使用说明

## 🚀 运行方式

### 1. 交互式选择（默认）
```bash
python advanced_experiment.py
```
运行后会显示所有可用配置，您可以选择要运行的配置。

### 2. 命令行指定配置
```bash
# 运行单个配置
python advanced_experiment.py --config transformer_only
python advanced_experiment.py --config gnn_only
python advanced_experiment.py --config full_model

# 运行所有配置
python advanced_experiment.py --config all
```

### 3. 批量模式
```bash
python advanced_experiment.py --batch
```

### 4. **快速测试模式（2 epochs）**
```bash
# 快速测试所有配置（每个只训练2个epoch）
python advanced_experiment.py --quick --config all

# 快速测试单个配置
python advanced_experiment.py --quick --config transformer_only

# ⚡ 数据采样快速测试 (极速模式)
python advanced_experiment.py --config full_model --quick --sample-ratio 0.1  # 只用10%数据
python advanced_experiment.py --config transformer_only --sample-ratio 0.05   # 只用5%数据
```

### 5. **自定义epoch数量**
```bash
# 所有配置都训练5个epoch
python advanced_experiment.py --epochs 5 --config all

# transformer_only训练10个epoch
python advanced_experiment.py --epochs 10 --config transformer_only
```

## 📊 可用配置

🌊 **注意：除了 `full_model_no_wavelet` 外，所有配置都使用小波变换进行数据预处理**

| 配置名称 | 组件 | 小波变换 | Epochs |
|---------|------|---------|---------|
| `transformer_only` | Transformer | ✅ | 100 |
| `gnn_only` | GNN | ✅ | 100 |
| `transformer_gnn` | Transformer + GNN | ✅ | 100 |
| `transformer_feature` | Transformer + Feature Selection | ✅ | 100 |
| `gnn_feature` | GNN + Feature Selection | ✅ | 100 |
| `transformer_correlation` | Transformer + Correlation | ✅ | 100 |
| `gnn_correlation` | GNN + Correlation | ✅ | 100 |
| `full_model` | All Components | ✅ | **400** |
| `full_model_no_wavelet` | All Components | ❌ | **400** |
| `minimal_baseline` | Feature Selection Only | ✅ | 100 |

### 🌊 小波变换特征

**新增功能**: 使用Daubechies-4小波对时序数据进行变换，提取：
- **时频特征**: 近似系数和细节系数
- **统计特征**: 均值、标准差、最大值、最小值、中位数
- **能量特征**: 各频率带的能量分布
- **重构误差**: 信号质量评估

## ⚙️ 配置说明

- **full_model**: 训练400个epoch，其他配置训练100个epoch
- **patience**: 所有配置的early stopping patience为500
- **数据处理**: 自动清理NaN值，标准化特征
- **输出**: 模型文件、训练日志、可视化图表
- **默认batch size**: 512（可通过`--train-batch-size`参数调整）

## 📁 输出文件

### 基本输出位置
- **日志**: `../logs/advanced_experiment_log_YYYYMMDD_HHMMSS.txt`
- **模型**: `../saved_models/advanced_models/`
- **图表**: `../results/advanced_plots/`

### 📋 实验结果组织结构（新功能）

每个实验现在都有独立的时间戳文件夹，包含完整的实验记录：

```
../results/advanced_experiment/
├── transformer_only_20250803_130411/           # 单一配置实验
│   ├── transformer_only_20250803_130411_results.json        # 详细结果JSON
│   ├── transformer_only_20250803_130411_summary.csv         # 详细指标CSV（32列）
│   └── transformer_only_20250803_130411_training_curves.png # 训练曲线图
└── ablation_study_10configs_20250803_130826/   # 完整消融研究
    ├── ablation_study_10configs_20250803_130826_results.json
    ├── ablation_study_10configs_20250803_130826_summary.csv
    ├── transformer_only_20250803_130826_training_curves.png
    ├── gnn_only_20250803_130826_training_curves.png
    ├── full_model_20250803_130826_training_curves.png
    └── ... (每个模型一个训练曲线图)
```

#### 文件内容说明
- **JSON结果文件**: 包含完整的训练历史、配置信息和详细指标
- **CSV摘要文件**: 32列详细指标，包括测试集、验证集、训练集的所有性能指标
- **训练曲线图**: 高质量PNG图表（300 DPI），包含4个子图展示完整训练过程

#### 指标包含内容
CSV文件包含以下32类指标：
- **基本信息**: 配置名称、训练时间、最佳验证准确率、总轮数
- **测试集指标**: Accuracy, F1 (Weighted/Macro), Precision, Recall, Balanced Accuracy, Matthews Correlation Coefficient, Cohen's Kappa, Cross-Entropy, AUC (OvR/OvO), Top-k Accuracy
- **验证集和训练集指标**: 最终轮次的详细性能指标
- **配置信息**: 各组件启用状态（Transformer, GNN, Feature Selection, Correlation）

## 🔧 参数说明

### 基本参数
- `--config`: 指定要运行的配置名称
- `--interactive`: 交互式选择（默认开启）
- `--batch`: 批量运行所有配置
- `--epochs`: 设置所有配置的epoch数量（覆盖默认设置）
- `--quick`: 快速测试模式，每个配置训练2个epoch
- `--sample-ratio`: 数据采样比例（0.1=10%，1.0=100%），用于快速测试
- `--generate-wavelet-analysis`: 仅生成小波变换分析图表（用于科研论文）
- `--train-batch-size`: 设置训练时的batch size（默认：512）
- `--enable-visualization`: 启用可视化训练（训练完整模型用于生成可视化图表）

### 模型保存/加载参数
- `--save-models`: 保存训练后的模型（默认开启）
- `--no-save`: 不保存模型
- `--load-model`: 加载预训练模型进行评估
- `--resume`: 从检查点恢复训练（提供模型文件路径）
- `--list-models`: 列出所有已保存的模型

### 📦 数据预处理参数 (新功能)
- `--preprocess-only`: 仅预处理数据并保存，不运行模型训练
- `--use-cached-data`: 使用已缓存的预处理数据（默认开启）
- `--force-reprocess`: 强制重新处理数据，忽略已存在的缓存
- `--list-cached-data`: 列出所有已缓存的预处理数据

## ⚡ 快速测试示例

```bash
# 测试整个流程（每个模型2个epoch）
python advanced_experiment.py --quick --config all

# 只测试transformer模型（2个epoch）
python advanced_experiment.py --quick --config transformer_only

# 自定义epoch数量测试
python advanced_experiment.py --epochs 3 --config all

# 🚀 极速测试（减少数据量 + 减少epochs）
python advanced_experiment.py --quick --config transformer_only --sample-ratio 0.1  # 用10%数据
python advanced_experiment.py --config full_model --sample-ratio 0.05 --epochs 5   # 用5%数据训练5轮

# ⚙️ 自定义训练batch size
python advanced_experiment.py --config transformer_only --train-batch-size 256      # 使用batch size 256
python advanced_experiment.py --config all --train-batch-size 128                   # 所有模型使用batch size 128
python advanced_experiment.py --quick --config full_model --train-batch-size 64     # 快速测试，小batch size

# 🔬 生成科研级别的小波变换分析图表
python advanced_experiment.py --generate-wavelet-analysis                    # 用10%数据生成图表
python advanced_experiment.py --generate-wavelet-analysis --sample-ratio 0.2  # 用20%数据生成图表

# 📊 启用可视化训练（生成高级可视化图表）
python advanced_experiment.py --config all --enable-visualization             # 训练完成后生成可视化
python advanced_experiment.py --config full_model --enable-visualization      # 完整模型 + 可视化训练
```

## 📦 数据预处理与缓存 (新功能)

### 预处理数据并保存
```bash
# 预处理完整数据集并保存（包含小波变换和原始数据两个版本）
python advanced_experiment.py --preprocess-only

# 预处理部分数据并保存（节省时间和存储空间）
python advanced_experiment.py --preprocess-only --sample-ratio 0.1  # 只处理10%数据

# 强制重新处理数据（忽略已存在的缓存）
python advanced_experiment.py --preprocess-only --force-reprocess

# 查看已保存的预处理数据
python advanced_experiment.py --list-cached-data
```

### 使用预处理数据训练
```bash
# 自动使用缓存数据（如果存在）- 默认行为
python advanced_experiment.py --config transformer_only

# 强制不使用缓存，重新处理数据
python advanced_experiment.py --config transformer_only --use-cached-data=false

# 使用缓存数据进行快速测试
python advanced_experiment.py --quick --config all  # 自动加载对应的缓存数据
```

### 💡 推荐工作流程
```bash
# 步骤1: 预处理小数据集测试
python advanced_experiment.py --preprocess-only --sample-ratio 0.05

# 步骤2: 使用预处理数据快速测试模型
python advanced_experiment.py --quick --config transformer_only --sample-ratio 0.05

# 步骤3: 处理更大数据集
python advanced_experiment.py --preprocess-only --sample-ratio 0.2

# 步骤4: 正式训练
python advanced_experiment.py --config full_model --sample-ratio 0.2
```

## ⚙️ 训练参数优化

### 训练Batch Size设置

训练batch size控制每个训练批次包含的样本数量，影响训练性能、内存使用和收敛稳定性。

#### 基本用法
```bash
# 使用默认batch size (512)
python advanced_experiment.py --config transformer_only

# 自定义batch size
python advanced_experiment.py --config transformer_only --train-batch-size 256
python advanced_experiment.py --config all --train-batch-size 128
python advanced_experiment.py --config full_model --train-batch-size 1024
```

#### 推荐的Batch Size值

| 数据集大小 | 推荐Batch Size | 适用场景 |
|-----------|---------------|----------|
| < 1,000样本 | 32-128 | 小数据集，快速实验 |
| 1,000-10,000样本 | 128-512 | 中等数据集，标准训练 |
| > 10,000样本 | 512-1024+ | 大数据集，稳定训练 |

#### 内存和性能考虑
```bash
# 内存受限时使用较小batch size
python advanced_experiment.py --config full_model --train-batch-size 64

# 大内存环境使用较大batch size提高训练稳定性
python advanced_experiment.py --config all --train-batch-size 1024

# 快速测试时使用中等batch size
python advanced_experiment.py --quick --config transformer_only --train-batch-size 256
```

#### 与数据预处理batch size的区别
- `--batch-size`：控制数据预处理时的主体分批数量（默认：3）
- `--train-batch-size`：控制模型训练时的样本批次大小（默认：512）

```bash
# 同时使用两个batch size参数
python advanced_experiment.py --preprocess-only --batch-processing --batch-size 2 --train-batch-size 256
```

## 💾 模型保存和加载

### 模型保存（默认开启）
```bash
# 训练并保存模型（默认行为）
python advanced_experiment.py --config transformer_only

# 训练但不保存模型
python advanced_experiment.py --config transformer_only --no-save
```

### 查看已保存的模型
```bash
# 列出所有已保存的模型
python advanced_experiment.py --list-models
```

### 加载预训练模型
```bash
# 加载模型进行评估
python advanced_experiment.py --load-model ../saved_models/advanced_models/transformer_only_20250731_120000.pth
```

### 继续训练已保存的模型
```bash
# 从检查点继续训练（自动计算剩余epoch数）
python advanced_experiment.py --resume ../saved_models/advanced_models/transformer_only_20250731_120000.pth

# 继续训练指定数量的epoch
python advanced_experiment.py --resume ../saved_models/advanced_models/transformer_only_20250731_120000.pth --epochs 50

# 继续训练但不保存新模型
python advanced_experiment.py --resume ../saved_models/advanced_models/transformer_only_20250731_120000.pth --no-save
```

### 模型文件格式
保存的模型包含以下信息：
- 模型状态字典
- 配置信息
- 训练历史
- 性能指标
- 训练时间戳
- 恢复训练支持（completed_epochs, best_val_acc等）

### 继续训练原理
当使用`--resume`时，系统会：
1. 加载保存的模型和训练状态
2. 检查已完成的epoch数
3. 计算还需要训练的epoch数（默认：full_model=400, 其他=100）
4. 从最佳验证准确率开始继续训练
5. 合并新旧训练历史
6. 保存更新后的模型（文件名加上`_resumed`后缀）

## 🗂️ 分批处理模式（内存优化）

### 概述
分批处理模式是为了解决处理大型数据集时的内存溢出问题而设计的。它将数据按主体分批处理，显著减少内存使用，避免程序被系统杀死。

### 功能特点
- **内存友好**：将14个主体的数据分成小批次处理，避免内存溢出
- **自动垃圾回收**：每批处理完后自动清理内存
- **可配置批次大小**：默认每批处理3个主体，可自定义
- **完全兼容**：与所有现有功能兼容，包括小波变换、数据缓存等

### 使用方法

#### 基本用法
```bash
# 启用分批处理模式（默认每批3个主体）
python advanced_experiment.py --preprocess-only --batch-processing

# 指定批次大小（推荐1-5个主体）
python advanced_experiment.py --preprocess-only --batch-processing --batch-size 2

# 分批处理全量数据（高内存消耗任务）
python advanced_experiment.py --preprocess-only --batch-processing --sample-ratio 1.0
```

#### 推荐使用场景
```bash
# 小内存环境处理全量数据
python advanced_experiment.py --preprocess-only --batch-processing --batch-size 1 --sample-ratio 1.0

# 中等内存环境
python advanced_experiment.py --preprocess-only --batch-processing --batch-size 3 --sample-ratio 0.5

# 快速测试（小数据量，不需要分批）
python advanced_experiment.py --preprocess-only --sample-ratio 0.02
```

### 内存使用对比

| 模式 | 内存峰值 | 推荐场景 |
|------|----------|----------|
| 标准模式 + 全量数据 | ~15GB | 高性能服务器 |
| 标准模式 + 10%采样 | ~1.5GB | 一般服务器 |
| 分批模式 + 全量数据 | ~3-5GB | 中等内存环境 |
| 分批模式 + 50%采样 | ~1.5-2.5GB | 低内存环境 |

## 🔬 科研级别小波变换分析

### 概述
新增的小波变换分析功能专门为科研论文撰写设计，生成高质量的可视化图表来展示小波变换如何从时间序列数据中提取隐藏信息。

### 功能特点
- **专业级别图表**：300 DPI高分辨率，适合学术发表
- **多尺度分析**：展示低频近似和高频细节系数
- **特征提取可视化**：显示小波变换提取的统计特征
- **信号重构对比**：展示原始信号与重构信号的对比
- **批量分析**：同时分析多个样本和特征的小波变换效果

### 使用方法

#### 基本用法
```bash
# 生成小波变换分析图表（默认使用10%数据）
python advanced_experiment.py --generate-wavelet-analysis
```

#### 高级用法
```bash
# 使用更多数据生成更准确的分析
python advanced_experiment.py --generate-wavelet-analysis --sample-ratio 0.2

# 快速预览（使用5%数据）
python advanced_experiment.py --generate-wavelet-analysis --sample-ratio 0.05
```

### 生成的图表

#### 1. 主要小波变换分析图 (`research_wavelet_transform_analysis.png`)
- **4列布局**：原始信号、近似系数、细节系数、重构信号
- **3行样本**：展示不同样本的小波分解效果
- **多尺度分析**：显示小波变换的多分辨率特性
- **信号重构验证**：验证小波变换的无损性

#### 2. 特征提取分析图 (`research_wavelet_features_extraction.png`)
- **特征对比**：原始信号 vs 提取的统计特征
- **定量分析**：Mean、Std、Range、Energy_D1、Energy_D2
- **可视化特征值**：条形图显示特征数值
- **多特征展示**：同时分析4个不同的传感器特征

### 图表保存位置
- 保存目录：`../figures/`
- 主要分析图：`research_wavelet_transform_analysis.png`
- 特征分析图：`research_wavelet_features_extraction.png`

### 科研应用
这些图表可直接用于：
- **学术论文**：展示数据预处理方法
- **技术报告**：说明特征工程流程
- **会议展示**：可视化信号处理技术
- **方法验证**：证明小波变换的有效性

### 参数说明
- `--sample-ratio`：控制分析的数据量，推荐值：
  - `0.05`：快速预览（约1-2分钟）
  - `0.1`：标准分析（约3-5分钟）
  - `0.2`：详细分析（约5-10分钟）

### 注意事项
- 图表生成不会进行模型训练，只加载和分析数据
- 生成过程中会显示详细的进度信息
- 出现错误时会继续尝试生成其他图表
- 图表文件会自动覆盖同名的旧文件