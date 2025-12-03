# TransformerGNN-CareNet Usage Guide

## Running Methods

### 1. Interactive Mode (Default)
```bash
python advanced_experiment.py
```
After running, all available configurations will be displayed, and you can select which one to run.

### 2. Command Line Configuration
```bash
# Run a single configuration
python advanced_experiment.py --config transformer_only
python advanced_experiment.py --config full_model

# Run all configurations
python advanced_experiment.py --config all
```

### 3. Batch Mode
```bash
python advanced_experiment.py --batch
```

### 4. Quick Test Mode (2 epochs)
```bash
# Quick test all configurations (2 epochs each)
python advanced_experiment.py --quick --config all

# Quick test single configuration
python advanced_experiment.py --quick --config transformer_only

# Data sampling quick test (fast mode)
python advanced_experiment.py --config full_model --quick --sample-ratio 0.1  # Use 10% data
python advanced_experiment.py --config transformer_only --sample-ratio 0.05   # Use 5% data
```

### 5. Custom Epoch Count
```bash
# Train all configurations for 5 epochs
python advanced_experiment.py --config all --epochs 5

# Train transformer_only for 10 epochs
python advanced_experiment.py --config transformer_only --epochs 10
```

## Available Configurations

**Note: All configurations except `full_model_no_wavelet` use wavelet transform for data preprocessing**

| Configuration | Components | Wavelet | Epochs |
|---------------|------------|---------|--------|
| `transformer_only` | Transformer | Yes | 100 |
| `gnn_only` | GNN | Yes | 100 |
| `transformer_gnn` | Transformer + GNN | Yes | 100 |
| `transformer_feature` | Transformer + Feature Selection | Yes | 100 |
| `gnn_feature` | GNN + Feature Selection | Yes | 100 |
| `transformer_correlation` | Transformer + Correlation | Yes | 100 |
| `gnn_correlation` | GNN + Correlation | Yes | 100 |
| `full_model` | All Components | Yes | **400** |
| `full_model_no_wavelet` | All Components | No | **400** |
| `minimal_baseline` | Feature Selection Only | Yes | 100 |

### Wavelet Transform Features

**New Feature**: Uses Daubechies-4 wavelet to transform time series data, extracting:
- **Time-frequency features**: Approximation and detail coefficients
- **Statistical features**: Mean, standard deviation, max, min, median
- **Energy features**: Energy distribution across frequency bands
- **Reconstruction error**: Signal quality assessment

## Configuration Details

- **full_model**: Trains for 400 epochs, other configurations train for 100 epochs
- **patience**: Early stopping patience is 500 for all configurations
- **Data processing**: Automatically cleans NaN values, normalizes features
- **Output**: Model files, training logs, visualization charts
- **Default batch size**: 512 (adjustable via `--train-batch-size` parameter)

## Output Files

### Basic Output Locations
- **Logs**: `../logs/advanced_experiment_log_YYYYMMDD_HHMMSS.txt`
- **Models**: `../saved_models/advanced_models/`
- **Charts**: `../results/advanced_plots/`

### Experiment Results Structure

Each experiment has its own timestamped folder with complete records:

```
results/advanced_experiment/
├── transformer_only_20250803_130411/           # Single config experiment
│   ├── transformer_only_20250803_130411_results.json        # Detailed JSON results
│   ├── transformer_only_20250803_130411_summary.csv         # Detailed metrics CSV (32 columns)
│   └── transformer_only_20250803_130411_training_curves.png # Training curves
└── ablation_study_10configs_20250803_130826/   # Complete ablation study
    ├── ablation_study_10configs_20250803_130826_results.json
    ├── ablation_study_10configs_20250803_130826_summary.csv
    ├── transformer_only_20250803_130826_training_curves.png
    ├── gnn_only_20250803_130826_training_curves.png
    ├── full_model_20250803_130826_training_curves.png
    └── ... (one training curve per model)
```

#### File Contents
- **JSON results**: Complete training history, configuration info, and detailed metrics
- **CSV summary**: 32 columns of detailed metrics including test, validation, and training set performance
- **Training curves**: High-quality PNG charts (300 DPI) with 4 subplots showing complete training process

#### Included Metrics
CSV files contain 32 types of metrics:
- **Basic info**: Config name, training time, best validation accuracy, total epochs
- **Test set metrics**: Accuracy, F1 (Weighted/Macro), Precision, Recall, Balanced Accuracy, Matthews Correlation Coefficient, Cohen's Kappa, Cross-Entropy, AUC (OvR/OvO), Top-k Accuracy
- **Validation and training set metrics**: Detailed performance metrics for final epoch
- **Configuration info**: Component enable status (Transformer, GNN, Feature Selection, Correlation)

## Parameters

### Basic Parameters
- `--config`: Specify configuration name to run
- `--interactive`: Interactive selection (enabled by default)
- `--batch`: Run all configurations in batch mode
- `--epochs`: Set epoch count for all configurations (overrides defaults)
- `--quick`: Quick test mode, train each configuration for 2 epochs
- `--sample-ratio`: Data sampling ratio (0.1=10%, 1.0=100%), for quick testing
- `--generate-wavelet-analysis`: Generate wavelet transform analysis charts only (for research papers)
- `--train-batch-size`: Set training batch size (default: 512)
- `--enable-visualization`: Enable visualization training (train full model for generating visualizations)

### Model Save/Load Parameters
- `--save-models`: Save trained models (enabled by default)
- `--no-save`: Don't save models
- `--load-model`: Load pretrained model for evaluation
- `--resume`: Resume training from checkpoint (provide model file path)
- `--list-models`: List all saved models

### Data Preprocessing Parameters
- `--preprocess-only`: Only preprocess data and save, don't run model training
- `--use-cached-data`: Use cached preprocessed data (enabled by default)
- `--force-reprocess`: Force reprocessing data, ignore existing cache
- `--list-cached-data`: List all cached preprocessed data

## Quick Test Examples

```bash
# Test entire pipeline (2 epochs per model)
python advanced_experiment.py --quick --config all

# Test only transformer model (2 epochs)
python advanced_experiment.py --quick --config transformer_only

# Custom epoch count test
python advanced_experiment.py --config all --epochs 5

# Fast test (reduced data + reduced epochs)
python advanced_experiment.py --quick --config transformer_only --sample-ratio 0.1  # Use 10% data
python advanced_experiment.py --config full_model --sample-ratio 0.05 --epochs 5   # Use 5% data, 5 epochs

# Custom training batch size
python advanced_experiment.py --config transformer_only --train-batch-size 256      # Use batch size 256
python advanced_experiment.py --config all --train-batch-size 128                   # All models use batch size 128
python advanced_experiment.py --quick --config full_model --train-batch-size 64     # Quick test, small batch size

# Generate research-grade wavelet transform analysis charts
python advanced_experiment.py --generate-wavelet-analysis                    # Use 10% data to generate charts
python advanced_experiment.py --generate-wavelet-analysis --sample-ratio 0.2  # Use 20% data to generate charts

# Enable visualization training (generate advanced visualization charts)
python advanced_experiment.py --config all --enable-visualization             # Generate visualizations after training
python advanced_experiment.py --config full_model --enable-visualization      # Full model + visualization training
```

## Data Preprocessing and Caching

### Preprocess and Save Data
```bash
# Preprocess complete dataset and save (includes wavelet transform and raw data versions)
python advanced_experiment.py --preprocess-only

# Preprocess partial data and save (saves time and storage)
python advanced_experiment.py --preprocess-only --sample-ratio 0.1  # Only process 10% data

# Force reprocess data (ignore existing cache)
python advanced_experiment.py --preprocess-only --force-reprocess

# View saved preprocessed data
python advanced_experiment.py --list-cached-data
```

### Train Using Preprocessed Data
```bash
# Automatically use cached data if exists - default behavior
python advanced_experiment.py --config all

# Force not using cache, reprocess data
python advanced_experiment.py --config all --force-reprocess

# Use cached data for quick testing
python advanced_experiment.py --quick --config all  # Automatically load corresponding cached data
```

### Recommended Workflow
```bash
# Step 1: Preprocess small dataset for testing
python advanced_experiment.py --preprocess-only --sample-ratio 0.1

# Step 2: Quick test models using preprocessed data
python advanced_experiment.py --quick --config all

# Step 3: Process larger dataset
python advanced_experiment.py --preprocess-only --sample-ratio 0.5

# Step 4: Formal training
python advanced_experiment.py --config all
```

## Training Parameter Optimization

### Training Batch Size Settings

Training batch size controls the number of samples per training batch, affecting training performance, memory usage, and convergence stability.

#### Basic Usage
```bash
# Use default batch size (512)
python advanced_experiment.py --config full_model

# Custom batch size
python advanced_experiment.py --config full_model --train-batch-size 256
python advanced_experiment.py --config all --train-batch-size 1024
```

#### Recommended Batch Size Values

| Dataset Size | Recommended Batch Size | Use Case |
|--------------|------------------------|----------|
| < 1,000 samples | 32-128 | Small dataset, quick experiments |
| 1,000-10,000 samples | 128-512 | Medium dataset, standard training |
| > 10,000 samples | 512-1024+ | Large dataset, stable training |

#### Memory and Performance Considerations
```bash
# Memory-constrained: use smaller batch size
python advanced_experiment.py --config full_model --train-batch-size 128

# High-memory environment: use larger batch size for stable training
python advanced_experiment.py --config full_model --train-batch-size 1024

# Quick test: use medium batch size
python advanced_experiment.py --quick --config all --train-batch-size 256
```

#### Difference Between Data Preprocessing and Training Batch Size
- `--batch-size`: Controls the number of subject batches during data preprocessing (default: 3)
- `--train-batch-size`: Controls the sample batch size during model training (default: 512)

```bash
# Using both batch size parameters
python advanced_experiment.py --preprocess-only --batch-size 2 --train-batch-size 512
```

## Model Saving and Loading

### Model Saving (Enabled by Default)
```bash
# Train and save model (default behavior)
python advanced_experiment.py --config full_model

# Train but don't save model
python advanced_experiment.py --config full_model --no-save
```

### View Saved Models
```bash
# List all saved models
python advanced_experiment.py --list-models
```

### Load Pretrained Models
```bash
# Load model for evaluation
python advanced_experiment.py --load-model saved_models/advanced_models/full_model_20250803_130411.pth
```

### Resume Training from Checkpoint
```bash
# Resume training from checkpoint (automatically calculates remaining epochs)
python advanced_experiment.py --resume saved_models/advanced_models/full_model_20250803_130411.pth

# Resume training with specified epochs
python advanced_experiment.py --resume saved_models/advanced_models/full_model_20250803_130411.pth --epochs 50

# Resume training but don't save new model
python advanced_experiment.py --resume saved_models/advanced_models/full_model_20250803_130411.pth --no-save
```

### Model File Format
Saved models contain:
- Model state dictionary
- Configuration information
- Training history
- Performance metrics
- Training timestamp
- Resume training support (completed_epochs, best_val_acc, etc.)

### Resume Training Mechanism
When using `--resume`, the system will:
1. Load saved model and training state
2. Check completed epoch count
3. Calculate remaining epochs needed (default: full_model=400, others=100)
4. Continue training from best validation accuracy
5. Merge old and new training history
6. Save updated model (filename with `_resumed` suffix)

## Batch Processing Mode (Memory Optimization)

### Overview
Batch processing mode is designed to solve memory overflow issues when processing large datasets. It processes data by subject batches, significantly reducing memory usage and preventing system kills.

### Features
- **Memory-friendly**: Divides 14 subjects' data into small batches, avoiding memory overflow
- **Automatic garbage collection**: Automatically cleans memory after each batch
- **Configurable batch size**: Default processes 3 subjects per batch, customizable
- **Fully compatible**: Compatible with all existing features including wavelet transform, data caching, etc.

### Usage

#### Basic Usage
```bash
# Enable batch processing mode (default 3 subjects per batch)
python advanced_experiment.py --batch-processing

# Specify batch size (recommended 1-5 subjects)
python advanced_experiment.py --batch-processing --batch-size 2

# Batch process full data (high memory consumption task)
python advanced_experiment.py --batch-processing --batch-size 1
```

#### Recommended Use Cases
```bash
# Low-memory environment processing full data
python advanced_experiment.py --batch-processing --batch-size 1

# Medium-memory environment
python advanced_experiment.py --batch-processing --batch-size 3

# Quick test (small data, no batching needed)
python advanced_experiment.py --quick --sample-ratio 0.1
```

### Memory Usage Comparison

| Mode | Peak Memory | Recommended Scenario |
|------|-------------|----------------------|
| Standard mode + full data | ~15GB | High-performance server |
| Standard mode + 10% sampling | ~1.5GB | General server |
| Batch mode + full data | ~3-5GB | Medium-memory environment |
| Batch mode + 50% sampling | ~1.5-2.5GB | Low-memory environment |

## Research-Grade Wavelet Transform Analysis

### Overview
The wavelet transform analysis feature is specifically designed for research paper writing, generating high-quality visualization charts showing how wavelet transform extracts hidden information from time series data.

### Features
- **Professional-grade charts**: 300 DPI high resolution, suitable for academic publication
- **Multi-scale analysis**: Shows low-frequency approximation and high-frequency detail coefficients
- **Feature extraction visualization**: Displays statistical features extracted by wavelet transform
- **Signal reconstruction comparison**: Shows comparison between original and reconstructed signals
- **Batch analysis**: Simultaneously analyzes wavelet transform effects across multiple samples and features

### Usage

#### Basic Usage
```bash
# Generate wavelet transform analysis charts (default uses 10% data)
python advanced_experiment.py --generate-wavelet-analysis
```

#### Advanced Usage
```bash
# Use more data for more accurate analysis
python advanced_experiment.py --generate-wavelet-analysis --sample-ratio 0.2

# Quick preview (use 5% data)
python advanced_experiment.py --generate-wavelet-analysis --sample-ratio 0.05
```

### Generated Charts

#### 1. Main Wavelet Transform Analysis (`research_wavelet_transform_analysis.png`)
- **4-column layout**: Original signal, approximation coefficients, detail coefficients, reconstructed signal
- **3 sample rows**: Shows wavelet decomposition effects across different samples
- **Multi-scale analysis**: Displays multi-resolution properties of wavelet transform
- **Signal reconstruction validation**: Verifies lossless nature of wavelet transform

#### 2. Feature Extraction Analysis (`research_wavelet_features_extraction.png`)
- **Feature comparison**: Original signal vs extracted statistical features
- **Quantitative analysis**: Mean, Std, Range, Energy_D1, Energy_D2
- **Visualized feature values**: Bar charts showing feature values
- **Multiple features**: Simultaneously analyzes 4 different sensor features

### Chart Save Location
- Save directory: `../figures/`
- Main analysis chart: `research_wavelet_transform_analysis.png`
- Feature analysis chart: `research_wavelet_features_extraction.png`

### Research Applications
These charts can be directly used for:
- **Academic papers**: Demonstrate data preprocessing methods
- **Technical reports**: Explain feature engineering pipeline
- **Conference presentations**: Visualize signal processing techniques
- **Method validation**: Prove effectiveness of wavelet transform

### Parameter Notes
- `--sample-ratio`: Controls data amount for analysis, recommended values:
  - `0.05`: Quick preview (about 1-2 minutes)
  - `0.1`: Standard analysis (about 3-5 minutes)
  - `0.2`: Detailed analysis (about 5-10 minutes)

### Notes
- Chart generation does not perform model training, only loads and analyzes data
- Detailed progress information is displayed during generation
- If errors occur, the system continues trying to generate other charts
- Chart files automatically overwrite old files with the same name
