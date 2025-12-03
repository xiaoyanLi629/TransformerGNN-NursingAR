# Wavelet Transform Analysis Results

## Overview

This directory contains comprehensive results from wavelet transform analysis on nursing activity sensor data. The analysis uses sensor data from the "change clothes" activity (subject sub6), which exhibits the strongest signal characteristics in the dataset.

## Generated Files

### Visualization Charts

1. **comprehensive_wavelet_analysis.png** (2.4MB)
   - Most comprehensive wavelet analysis visualization
   - Contains original signals, CWT scalograms, DWT decomposition, signal reconstruction comparison, spectral analysis, and wavelet energy comparison
   - Analyzes 15 sensor signal channels
   - Main title position adjusted (y=0.95) to avoid subplot overlap
   - Removed underscores from all titles and labels

2. **wavelet_comparison_detailed.png** (2.5MB)
   - Detailed original signal vs wavelet transform comparison
   - Extra large chart size (32x24 inches) to resolve legend overlap issues
   - Focuses on 3 key signals: left foot orientation, chest motion, right wrist motion
   - All legends positioned precisely at upper right using bbox_to_anchor
   - Increased subplot spacing (hspace=0.6, wspace=0.5) for better layout
   - Removed underscores from all titles and labels for improved readability

3. **wavelet_feature_correlation.png** (239KB)
   - Upper triangle display of symmetric correlation matrix, saving 50% space
   - Optimized axis label display to solve 70-feature label density issues
   - Uses abbreviations and smart sampling to display key feature labels
   - Clear correlation heatmap for easy feature relationship identification
   - Removed underscores from titles

4. **multi_resolution_analysis.png** (1.3MB)
   - Multi-resolution analysis visualization
   - Multi-scale signal representation, wavelet decomposition tree, time-frequency analysis
   - Energy distribution and signal correlation analysis
   - First row legend positions optimized to upper right
   - Removed underscores from titles

### Analysis Reports

5. **wavelet_analysis_report.txt** (23KB)
   - Detailed text analysis report
   - Contains statistical summaries, wavelet analysis results, and reconstruction quality assessment for all signals
   - Professional recommendations based on analysis results

### Source Code

6. **wavelet_transform_analysis.py** (35KB)
   - Complete wavelet transform analysis code
   - Includes data loading, signal extraction, and various wavelet analysis methods
   - All analysis results are reproducible

7. **wavelet_comparison_plots.py** (18KB)
   - Simplified comparison analysis code
   - Focuses on direct comparison between original and transformed signals
   - Generates easy-to-understand comparison charts

## Key Findings

### Analysis Objectives
- **Target Activity**: "change clothes" - strongest signal activity in the dataset
- **Target Subject**: sub6 - subject with good data quality
- **Analysis Samples**: 2000 data points
- **Signal Channels**: 15 sensor signals (5 body parts × 3 signal types)

### Main Results

#### Signal Characteristics
- **Orientation Signals** (quaternion magnitude): Highly stable with small variation range
- **Motion Signals** (velocity magnitude): Large variations containing rich activity information
- **Magnetic Field Signals** (magnetic field magnitude): Medium variation providing directional reference

#### Wavelet Performance
- **Best Wavelet**: db4 (Daubechies-4) provides optimal reconstruction quality
- **Reconstruction Accuracy**: Average correlation coefficient > 0.99
- **Feature Extraction**: Detail coefficients at levels 2-4 contain the most activity information

#### Sensor Analysis
- **Left Foot Sensor**: Highest energy with most obvious motion patterns
- **Chest Sensor**: Stable reference signal with relatively small variations
- **Right Wrist Sensor**: Medium activity intensity, supplementary motion information

### Application Recommendations

#### Feature Extraction
- Use db4 wavelet for 4-5 level decomposition
- Focus on detail coefficients at levels 2-4
- Combine sensor data from multiple body parts

#### Signal Preprocessing
- Apply wavelet denoising techniques to improve signal quality
- Use multi-resolution analysis to capture features at different time scales
- Consider sensor fusion strategies

#### Activity Recognition
- Motion signals are more suitable for activity classification than orientation signals
- Multi-sensor coordination patterns contain important activity features
- Wavelet features can significantly improve classification performance

## Technical Specifications

### Analysis Parameters
- **Wavelet Types**: db4, haar, coif2, bior2.2, dmey
- **Decomposition Levels**: 5-level DWT decomposition
- **CWT Scales**: 1-32 scale range
- **Sampling Frequency**: Original data sampling rate preserved

### Computing Environment
- **Python Version**: 3.10+
- **Main Libraries**: PyWavelets, NumPy, Matplotlib, SciPy
- **Data Processing**: Pandas, Scikit-learn
- **Visualization**: Seaborn, Matplotlib

## Usage Instructions

### Reproduce Analysis
```bash
# Run complete analysis
python3 wavelet_transform_analysis.py

# Run comparison analysis
python3 wavelet_comparison_plots.py
```

### Custom Analysis
- Modify target activity: Change `target_activity` parameter
- Select different subject: Change `target_subject` parameter
- Adjust analysis parameters: Modify wavelet type and decomposition levels

## File Size Notes

All image files are high resolution (300 DPI), suitable for:
- Academic papers and reports
- Conference presentations
- Technical documentation
- Online publishing

For compressed versions, adjust the DPI settings in the code.

---

**Generation Date**: 2025-01-08  
**Analysis Tool**: Custom wavelet analysis framework  
**Data Source**: SONAR nursing activity dataset  
**Contact**: See source code comments for questions

## Advanced Visualizations (SVG) - Detailed Interpretation (for manuscript)

To strengthen the argumentative flow, we structure the interpretations as an evidence chain: we first establish macro-level performance via confusion matrices, then uncover physically grounded mechanisms via wavelet time-frequency analyses (comprehensive, multi-resolution, and detailed comparisons), and finally validate redundancy/complementarity in the feature space via correlation analysis. This order translates directly into a "question-evidence-conclusion" narrative in the manuscript.

### 1) Aggregated Confusion Matrices (all_confusion_matrices.svg)

Each panel is a confusion matrix for one evaluation target (model setting, feature subset, or subject/fold). Begin with the brightness of the main diagonal (global correctness), then inspect systematic off-diagonal bands between semantically/sensor-wise similar activities (e.g., "make bed" vs. "clean up"). In our results, the full model exhibits brighter diagonals on high-motion classes, suggesting stronger sensitivity to high-frequency dynamics; sparse but persistent off-diagonal streaks between posture-like classes expose sources of confusion. This motivates the subsequent wavelet analysis: discriminative cues likely reside in transient energy and cross-scale structures.

### 2) Comprehensive Wavelet Analysis (comprehensive_wavelet_analysis.svg)

For a single activity/subject, the CWT scalogram reveals compact energy clusters within key time windows, synchronized with peaks in DWT detail levels (3-4), aligning with the high accuracy observed for motion-dominated classes. Reconstruction overlays show near-perfect fidelity once these informative bands are preserved, implying information concentration on limited scales. Frequency-domain panels corroborate the same bandwidth. Together, these panels support a mechanism: discrimination is driven by scale-specific transient energy/texture rather than long-term trends.

### 3) Multi-Resolution Analysis (multi_resolution_analysis.svg)

This figure verifies the cross-scale information flow. Moderate smoothing preserves structure while suppressing noise; the decomposition tree shows energy aggregation from high to mid frequencies (details carry motion boundaries; approximations carry posture/background); time-frequency maps/ridges strengthen around action onsets across scales. If inter-sensor coherence increases within the same windows, it indicates cross-body coordination. These jointly show that the model benefits from mid/high-frequency consistency and cross-channel synchrony.

### 4) Detailed Wavelet Comparisons (wavelet_comparison_detailed.svg)

Channel-wise panels answer "which bands matter when." Salient events in raw signals align with peaks in DWT details; denoised/reconstructed traces remain faithful except for edges/high-frequency textures, indicating that informative content is preserved while noise is attenuated. Local CWT zooms reveal transient, high-energy textures synchronized with action timing. This triangulates with the comprehensive/multi-resolution figures: mid/high-frequency transients are the primary drivers of discriminability.

### 5) Wavelet Feature Correlation (wavelet_feature_correlation.svg)

Displaying only the lower triangle improves readability; axis labels are cleaned and sparsely sampled. Local positive clusters among adjacent scales within the same body part indicate scale persistence; cross-part positive/negative structures reveal complementarity. Negative blocks suggest cross-channel complementarity that improves generalization; positive blocks indicate redundancy that can be reduced by dimensionality reduction/regularization. This map provides actionable priors for feature design and model constraints.

In summary, from macro performance to micro time-frequency structure and feature interactions, we establish that "mid/high-frequency transients plus cross-channel coordination" underlie the model's discriminative power, and we offer a reproducible evidence path. We recommend introducing the confusion matrices to pose the problem, using wavelet/multi-resolution figures to explain mechanisms, and closing with the correlation heatmap to constrain and optimize the feature space—forming a coherent causal narrative.
