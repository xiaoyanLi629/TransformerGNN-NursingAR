#!/usr/bin/env python3
"""
Unified Wavelet Transform Analysis for Nursing Activity Data
Combines comprehensive analysis and comparison functionalities
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import pywt
from scipy import signal
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')
from typing import Dict, List, Tuple, Optional
import os
import glob

def clean_text_for_display(text):
 """Remove underscores from text for better display"""
 return text.replace('_', ' ')

class UnifiedWaveletAnalyzer:
 """Unified class for wavelet transform analysis and visualization"""
 
 def __init__(self, data_dir: str = "../../SONAR_ML", output_dir: str = "."):
 self.data_dir = Path(data_dir)
 self.output_dir = Path(output_dir)
 self.output_dir.mkdir(exist_ok=True)
 
 def load_and_select_data(self, activity: str = 'change clothes', 
 subject: str = 'sub6', 
 max_samples: int = 2000) -> Tuple[np.ndarray, List[str]]:
 """Load and select sensor data for analysis"""
 print(f"🔍 Loading data for activity: '{activity}', subject: '{subject}'")
 
 # Find matching CSV files
 pattern = f"*_{subject}.csv"
 files = list(self.data_dir.glob(pattern))
 
 if not files:
 raise ValueError(f"No data files found for subject {subject}")
 
 print(f"📁 Found {len(files)} files for analysis")
 
 # Load and combine data
 all_data = []
 for file in files[:20]: # Limit to 20 files
 try:
 df = pd.read_csv(file)
 if activity.lower() in df['Activity'].str.lower().values:
 activity_data = df[df['Activity'].str.lower().str.contains(activity.lower())]
 if len(activity_data) > 0:
 all_data.append(activity_data)
 print(f" ✓ {file.name}: {len(activity_data)} samples")
 except Exception as e:
 print(f" ✗ {file.name}: {e}")
 continue
 
 if not all_data:
 # Use any available data as fallback
 df = pd.read_csv(files[0])
 all_data = [df]
 print(f" ⚠️ Using fallback data from {files[0].name}")
 
 # Combine and select samples
 combined_data = pd.concat(all_data, ignore_index=True)
 
 # Select numeric columns (sensor data)
 numeric_cols = combined_data.select_dtypes(include=[np.number]).columns.tolist()
 
 # Sample data
 n_samples = min(max_samples, len(combined_data))
 sampled_data = combined_data[numeric_cols].iloc[:n_samples].values
 
 print(f"📊 Selected {n_samples} samples for wavelet analysis")
 print(f"🎯 Target activity: '{activity}'")
 print(f"📡 Extracted {len(numeric_cols)} signal channels for analysis")
 
 return sampled_data, numeric_cols
 
 def continuous_wavelet_transform(self, signal_data: np.ndarray, 
 wavelet: str = 'cmor') -> Tuple[np.ndarray, np.ndarray]:
 """Perform Continuous Wavelet Transform"""
 scales = np.arange(1, min(128, len(signal_data)//4))
 coefficients, frequencies = pywt.cwt(signal_data, scales, wavelet)
 return coefficients, frequencies
 
 def discrete_wavelet_transform(self, signal_data: np.ndarray, 
 wavelet: str = 'db4', 
 level: int = 4) -> Dict:
 """Perform Discrete Wavelet Transform"""
 coeffs = pywt.wavedec(signal_data, wavelet, level=level)
 reconstructed = pywt.waverec(coeffs, wavelet)
 
 # Align lengths
 if len(reconstructed) > len(signal_data):
 reconstructed = reconstructed[:len(signal_data)]
 
 return {
 'coefficients': coeffs,
 'reconstructed': reconstructed,
 'wavelet': wavelet,
 'level': level
 }
 
 def extract_wavelet_features(self, coefficients: List[np.ndarray]) -> Dict[str, float]:
 """Extract statistical features from wavelet coefficients"""
 features = {}
 
 # Approximation coefficients features
 approx = coefficients[0]
 features['approx_mean'] = np.mean(approx)
 features['approx_std'] = np.std(approx)
 features['approx_energy'] = np.sum(approx**2)
 features['approx_entropy'] = -np.sum(approx**2 * np.log(approx**2 + 1e-10))
 
 # Detail coefficients features
 for i, detail in enumerate(coefficients[1:], 1):
 features[f'detail_{i}_mean'] = np.mean(detail)
 features[f'detail_{i}_std'] = np.std(detail)
 features[f'detail_{i}_energy'] = np.sum(detail**2)
 features[f'detail_{i}_entropy'] = -np.sum(detail**2 * np.log(detail**2 + 1e-10))
 
 return features
 
 def create_comprehensive_visualization(self, signals: Dict[str, np.ndarray]) -> None:
 """Create comprehensive wavelet analysis visualization (main analysis)"""
 print("🎨 Creating comprehensive wavelet visualization...")
 
 # Select top 3 signals
 signal_names = list(signals.keys())[:3]
 
 # Create large figure with subplots
 fig = plt.figure(figsize=(26, 24))
 gs = gridspec.GridSpec(6, 3, hspace=0.3, wspace=0.4)
 
 for idx, signal_name in enumerate(signal_names):
 signal_data = signals[signal_name]
 
 # 1. Original signal
 ax1 = fig.add_subplot(gs[0, idx])
 time_axis = np.arange(len(signal_data))
 ax1.plot(time_axis, signal_data, 'b-', linewidth=1.5)
 ax1.set_title(f'Original Signal: {clean_text_for_display(signal_name)}', 
 fontsize=12, fontweight='bold')
 ax1.set_xlabel('Time Steps')
 ax1.set_ylabel('Amplitude')
 ax1.grid(True, alpha=0.3)
 
 # 2. CWT Scalogram
 ax2 = fig.add_subplot(gs[1, idx])
 coefficients, frequencies = self.continuous_wavelet_transform(signal_data, 'cmor')
 
 scales_plot = np.arange(1, len(coefficients) + 1)
 im = ax2.imshow(np.abs(coefficients), aspect='auto', cmap='jet', 
 extent=[0, len(signal_data), scales_plot[-1], scales_plot[0]])
 ax2.set_title(f'CWT Scalogram', fontsize=12, fontweight='bold')
 ax2.set_xlabel('Time Steps')
 ax2.set_ylabel('Scale')
 plt.colorbar(im, ax=ax2, label='Coefficient Magnitude')
 
 # 3. DWT Decomposition
 ax3 = fig.add_subplot(gs[2, idx])
 dwt_result = self.discrete_wavelet_transform(signal_data, 'db4')
 coeffs = dwt_result['coefficients']
 
 colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown']
 for i, coeff in enumerate(coeffs):
 label = 'Approximation' if i == 0 else f'Detail {i}'
 color = colors[i % len(colors)]
 coeff_norm = coeff / np.max(np.abs(coeff)) * 0.8 + i
 ax3.plot(coeff_norm, color=color, label=label, alpha=0.7, linewidth=1)
 
 ax3.set_title(f'DWT Decomposition', fontsize=12, fontweight='bold')
 ax3.set_xlabel('Coefficient Index')
 ax3.set_ylabel('Normalized Amplitude + Offset')
 ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
 ax3.grid(True, alpha=0.3)
 
 # 4. Signal Reconstruction Comparison
 ax4 = fig.add_subplot(gs[3, idx])
 reconstructed = dwt_result['reconstructed']
 
 min_len = min(len(signal_data), len(reconstructed))
 time_axis_comp = np.arange(min_len)
 
 ax4.plot(time_axis_comp, signal_data[:min_len], 'b-', 
 label='Original', linewidth=2, alpha=0.7)
 ax4.plot(time_axis_comp, reconstructed[:min_len], 'r--', 
 label='Reconstructed', linewidth=2, alpha=0.7)
 
 error = np.mean((signal_data[:min_len] - reconstructed[:min_len])**2)
 ax4.set_title(f'Reconstruction (MSE: {error:.6f})', fontsize=12, fontweight='bold')
 ax4.set_xlabel('Time Steps')
 ax4.set_ylabel('Amplitude')
 ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
 ax4.grid(True, alpha=0.3)
 
 # 5. Frequency Analysis
 ax5 = fig.add_subplot(gs[4, idx])
 
 fft_orig = np.fft.fft(signal_data)
 freqs = np.fft.fftfreq(len(signal_data))
 
 ax5.semilogy(freqs[:len(freqs)//2], np.abs(fft_orig[:len(freqs)//2])**2, 
 'b-', label='Original', alpha=0.8)
 
 if len(reconstructed) == len(signal_data):
 fft_recon = np.fft.fft(reconstructed)
 ax5.semilogy(freqs[:len(freqs)//2], np.abs(fft_recon[:len(freqs)//2])**2, 
 'r--', label='Reconstructed', alpha=0.8)
 
 ax5.set_title(f'Power Spectrum', fontsize=12, fontweight='bold')
 ax5.set_xlabel('Normalized Frequency')
 ax5.set_ylabel('Power (log scale)')
 ax5.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
 ax5.grid(True, alpha=0.3)
 
 # 6. Wavelet Feature Comparison
 ax6 = fig.add_subplot(gs[5, idx])
 
 wavelet_comparison = {}
 for wavelet in ['db4', 'haar', 'coif2']:
 dwt_temp = self.discrete_wavelet_transform(signal_data, wavelet)
 features = self.extract_wavelet_features(dwt_temp['coefficients'])
 wavelet_comparison[wavelet] = features['approx_energy'] + sum(
 [v for k, v in features.items() if 'detail' in k and 'energy' in k]
 )
 
 wavelets = list(wavelet_comparison.keys())
 energies = list(wavelet_comparison.values())
 
 bars = ax6.bar(wavelets, energies, color=['skyblue', 'lightcoral', 'lightgreen'])
 ax6.set_title(f'Wavelet Energy Comparison', fontsize=12, fontweight='bold')
 ax6.set_xlabel('Wavelet Type')
 ax6.set_ylabel('Total Energy')
 
 for bar, energy in zip(bars, energies):
 ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
 f'{energy:.2f}', ha='center', va='bottom', fontsize=10)
 
 plt.suptitle('Comprehensive Wavelet Transform Analysis for Nursing Activity Data', 
 fontsize=16, fontweight='bold', y=0.92)
 
 # Save in multiple formats
 base_name = 'comprehensive_wavelet_analysis'
 for fmt in ['png', 'pdf', 'svg']:
 output_file = self.output_dir / f'{base_name}.{fmt}'
 plt.savefig(output_file, format=fmt, dpi=300 if fmt=='png' else None, 
 bbox_inches='tight', facecolor='white')
 
 plt.close()
 print(f"💾 Comprehensive visualization saved (PNG, PDF, SVG)")
 
 def create_comparison_plots(self, signals: Dict[str, np.ndarray]) -> None:
 """Create detailed wavelet comparison plots"""
 print("🎨 Creating wavelet comparison plots...")
 
 # Select signals for comparison
 signal_names = list(signals.keys())[:6]
 
 # Create figure with GridSpec
 fig = plt.figure(figsize=(32, 24))
 gs = gridspec.GridSpec(5, len(signal_names), hspace=0.6, wspace=0.5)
 
 plt.suptitle('Wavelet Transform Analysis: Original vs Transformed Signals\n' + 
 'Nursing Activity Data', fontsize=16, fontweight='bold', y=0.94)
 
 for idx, signal_name in enumerate(signal_names):
 signal_data = signals[signal_name]
 
 # Row 1: Original Signal
 ax1 = fig.add_subplot(gs[0, idx])
 ax1.plot(signal_data, 'b-', linewidth=1.5)
 ax1.set_title(f'{clean_text_for_display(signal_name)}', fontsize=12, fontweight='bold')
 ax1.set_xlabel('Time Steps')
 ax1.set_ylabel('Amplitude')
 ax1.grid(True, alpha=0.3)
 
 stats_text = f'Mean: {np.mean(signal_data):.4f}\nStd: {np.std(signal_data):.4f}'
 ax1.text(0.02, 0.98, stats_text, transform=ax1.transAxes, 
 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
 
 # Row 2: Wavelet Decomposition (DWT)
 ax2 = fig.add_subplot(gs[1, idx])
 coeffs = pywt.wavedec(signal_data, 'db4', level=4)
 
 colors = ['red', 'blue', 'green', 'orange', 'purple']
 y_offset = 0
 
 for i, coeff in enumerate(coeffs):
 label = 'Approximation' if i == 0 else f'Detail {i}'
 color = colors[i % len(colors)]
 coeff_norm = coeff / np.max(np.abs(coeff)) * 0.8
 x_coeff = np.linspace(0, len(signal_data), len(coeff))
 ax2.plot(x_coeff, coeff_norm + y_offset, color=color, 
 label=label, alpha=0.8, linewidth=1.5)
 y_offset += 1
 
 ax2.set_title(f'Wavelet Coefficients (db4)', fontsize=12, fontweight='bold')
 ax2.set_xlabel('Time Steps')
 ax2.set_ylabel('Coefficient Level')
 ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
 ax2.grid(True, alpha=0.3)
 
 # Row 3: Signal Reconstruction Comparison
 ax3 = fig.add_subplot(gs[2, idx])
 reconstructed = pywt.waverec(coeffs, 'db4')
 
 min_len = min(len(signal_data), len(reconstructed))
 time_comp = np.arange(min_len)
 
 ax3.plot(time_comp, signal_data[:min_len], 'b-', 
 label='Original', linewidth=2, alpha=0.8)
 ax3.plot(time_comp, reconstructed[:min_len], 'r--', 
 label='Reconstructed', linewidth=2, alpha=0.8)
 
 mse = np.mean((signal_data[:min_len] - reconstructed[:min_len])**2)
 correlation = np.corrcoef(signal_data[:min_len], reconstructed[:min_len])[0,1]
 
 ax3.set_title(f'Reconstruction Quality\nMSE: {mse:.6f}, Corr: {correlation:.4f}', 
 fontsize=12, fontweight='bold')
 ax3.set_xlabel('Time Steps')
 ax3.set_ylabel('Amplitude')
 ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
 ax3.grid(True, alpha=0.3)
 
 # Row 4: Frequency Analysis
 ax4 = fig.add_subplot(gs[3, idx])
 
 fft_orig = np.fft.fft(signal_data)
 freqs = np.fft.fftfreq(len(signal_data))
 power_orig = np.abs(fft_orig)**2
 
 pos_freqs = freqs[:len(freqs)//2]
 pos_power = power_orig[:len(power_orig)//2]
 
 ax4.semilogy(pos_freqs, pos_power, 'b-', label='Original', alpha=0.8, linewidth=2)
 
 if len(reconstructed) == len(signal_data):
 fft_recon = np.fft.fft(reconstructed)
 power_recon = np.abs(fft_recon)**2
 ax4.semilogy(pos_freqs, power_recon[:len(pos_freqs)], 'r--', 
 label='Reconstructed', alpha=0.8, linewidth=2)
 
 ax4.set_title(f'Power Spectrum Comparison', fontsize=12, fontweight='bold')
 ax4.set_xlabel('Normalized Frequency')
 ax4.set_ylabel('Power (log scale)')
 ax4.legend(loc='upper right', bbox_to_anchor=(0.98, 0.98))
 ax4.grid(True, alpha=0.3)
 
 # Row 5: Multi-Wavelet Comparison
 ax5 = fig.add_subplot(gs[4, idx])
 
 wavelets_to_test = ['db4', 'haar', 'sym4', 'coif2', 'bior2.2']
 reconstruction_errors = {}
 correlations = {}
 
 for wavelet in wavelets_to_test:
 try:
 coeffs_test = pywt.wavedec(signal_data, wavelet, level=4)
 recon_test = pywt.waverec(coeffs_test, wavelet)
 
 min_len_test = min(len(signal_data), len(recon_test))
 mse_test = np.mean((signal_data[:min_len_test] - recon_test[:min_len_test])**2)
 corr_test = np.corrcoef(signal_data[:min_len_test], recon_test[:min_len_test])[0,1]
 
 reconstruction_errors[wavelet] = mse_test
 correlations[wavelet] = corr_test
 
 except Exception as e:
 reconstruction_errors[wavelet] = np.nan
 correlations[wavelet] = np.nan
 
 wavelets = list(reconstruction_errors.keys())
 errors = list(reconstruction_errors.values())
 corrs = list(correlations.values())
 
 x_pos = np.arange(len(wavelets))
 width = 0.35
 
 errors_norm = [1/e if e > 0 else 0 for e in errors]
 
 bars1 = ax5.bar(x_pos - width/2, errors_norm, width, 
 label='Quality (1/MSE)', alpha=0.7, color='skyblue')
 bars2 = ax5.bar(x_pos + width/2, corrs, width, 
 label='Correlation', alpha=0.7, color='lightcoral')
 
 ax5.set_xlabel('Wavelet Type')
 ax5.set_ylabel('Quality Metrics')
 ax5.set_title('Wavelet Performance Comparison')
 ax5.set_xticks(x_pos)
 ax5.set_xticklabels(wavelets)
 ax5.legend(loc='upper right', bbox_to_anchor=(0.98, 0.98))
 ax5.grid(True, alpha=0.3)
 
 for bar, val in zip(bars2, corrs):
 if not np.isnan(val):
 ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
 f'{val:.3f}', ha='center', va='bottom', fontsize=9)
 
 # Save in multiple formats
 base_name = 'wavelet_comparison_detailed'
 for fmt in ['png', 'pdf', 'svg']:
 output_file = self.output_dir / f'{base_name}.{fmt}'
 plt.savefig(output_file, format=fmt, dpi=300 if fmt=='png' else None, 
 bbox_inches='tight', facecolor='white')
 
 plt.close()
 print(f"💾 Detailed comparison saved (PNG, PDF, SVG)")
 
 def run_complete_analysis(self):
 """Run complete wavelet analysis pipeline"""
 print("🌊 UNIFIED WAVELET TRANSFORM ANALYSIS FOR NURSING ACTIVITY DATA")
 print("=" * 60)
 print("🚀 Starting complete wavelet transform analysis...")
 print("=" * 60)
 
 # Load data
 data, signal_names = self.load_and_select_data()
 
 # Prepare signals dictionary
 signals = {}
 for i, name in enumerate(signal_names[:15]): # Top 15 signals
 signals[name] = data[:, i]
 
 # Create all visualizations
 self.create_comprehensive_visualization(signals)
 self.create_comparison_plots(signals)
 
 print("=" * 60)
 print("✅ Complete wavelet analysis finished successfully!")
 print(f"📁 Results saved in: {self.output_dir}")
 print("📊 Generated files:")
 print(" - comprehensive_wavelet_analysis.[png|pdf|svg]")
 print(" - wavelet_comparison_detailed.[png|pdf|svg]")
 print("\n🎉 Analysis complete! Check the generated visualizations.")

def main():
 """Main function"""
 analyzer = UnifiedWaveletAnalyzer()
 analyzer.run_complete_analysis()

if __name__ == "__main__":
 main()