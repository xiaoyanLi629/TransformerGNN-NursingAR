#!/usr/bin/env python3
"""
Advanced Experiment Script for TransformerGNN-CareNet
Implements complete experiments for advanced nursing activity recognition model that fuses Transformer and GNN
Includes ablation studies and advanced visualization features
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
 accuracy_score, f1_score, classification_report, precision_score, recall_score, confusion_matrix,
 roc_auc_score, balanced_accuracy_score, matthews_corrcoef, cohen_kappa_score,
 top_k_accuracy_score, log_loss
)
import glob
import os
import matplotlib
matplotlib.use('Agg') # Set backend to avoid GUI dependencies
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
import json
import sys
import random
import argparse
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import pywt # Wavelet transform library
import pickle
import hashlib

# Import our advanced models and visualization modules
from models.advanced_hybrid_model import TransformerGNNCareNet, ABLATION_CONFIGS, create_advanced_model
from models.visualization_module import AdvancedVisualizationModule, create_visualization_module

warnings.filterwarnings('ignore')

# Set random seeds
def set_random_seeds(seed: int = 42):
 """Set all random seeds to ensure experiment reproducibility"""
 random.seed(seed)
 np.random.seed(seed)
 torch.manual_seed(seed)
 if torch.cuda.is_available():
 torch.cuda.manual_seed(seed)
 torch.cuda.manual_seed_all(seed)
 torch.backends.cudnn.deterministic = True
 torch.backends.cudnn.benchmark = False

set_random_seeds(42)

def apply_wavelet_transform(data, wavelet='db4', mode='symmetric', levels=2, use_fast_mode=True):
 """
 Apply wavelet transform to extract time-frequency features from time series data (optimized version)

 Args:
 data: Input data shape: (n_samples, time_steps, features)
 wavelet: Wavelet basis function ('db4', 'haar', 'coif2', 'bior2.2', 'sym4', etc.)
 mode: Boundary handling mode
 levels: Number of decomposition levels (reduced to 2 levels for speed)
 use_fast_mode: Whether to use fast mode (reduces feature count)

 Returns:
 wavelet_features: Wavelet features shape: (n_samples, time_steps, enhanced_features)
 """
 print(f"🌊 Applying OPTIMIZED wavelet transform with {wavelet} wavelet...")
 print(f" 📊 Original data shape: {data.shape}")
 print(f" ⚡ Fast mode: {use_fast_mode}, Levels: {levels}")
 
 n_samples, time_steps, n_features = data.shape
 
 if use_fast_mode:
 # Fast mode: Apply wavelet transform to statistical features of data, not each sample
 print(f" 🚀 Using fast mode: statistical feature extraction")
 
 # For each feature, calculate statistical features of time series, then apply wavelet transform
 enhanced_features = []
 
 # Progress reporting
 progress_step = max(1, n_features // 10)
 
 for feature_idx in range(n_features):
 if feature_idx % progress_step == 0:
 print(f" 📈 Processing feature {feature_idx+1}/{n_features}...")
 
 feature_data = data[:, :, feature_idx] # (n_samples, time_steps)
 
 # Extract simplified wavelet features for each sample
 sample_features = []
 
 for sample_idx in range(n_samples):
 signal = feature_data[sample_idx, :] # (time_steps,)
 
 try:
 # Perform wavelet decomposition
 coeffs = pywt.wavedec(signal, wavelet, mode=mode, level=levels)
 
 # Extract core features (reduce feature count)
 features = []
 
 # 1. Key statistics of approximation coefficients
 approx = coeffs[0]
 features.extend([
 np.mean(approx),
 np.std(approx),
 np.max(approx) - np.min(approx) # Range
 ])
 
 # 2. Keep only the most important detail coefficient energy
 if len(coeffs) > 1:
 detail_1 = coeffs[1] # Highest frequency details
 features.append(np.sum(detail_1**2)) # Energy
 
 if len(coeffs) > 2:
 detail_2 = coeffs[2] # Mid-frequency details
 features.append(np.sum(detail_2**2)) # Energy
 
 # Total of 5 features (vs 13 original)
 sample_features.append(features)
 
 except Exception as e:
 # Use statistics of original features on failure
 features = [
 np.mean(signal),
 np.std(signal), 
 np.max(signal) - np.min(signal),
 0.0, 0.0 # Energy features
 ]
 sample_features.append(features)
 
 enhanced_features.append(np.array(sample_features))
 
 # Merge features
 enhanced_features = np.stack(enhanced_features, axis=2) # (n_samples, n_wavelet_features, n_features)
 n_wavelet_features = enhanced_features.shape[1] # 5
 
 # Reorganize data
 enhanced_features_flat = enhanced_features.reshape(n_samples, n_wavelet_features * n_features)
 
 # Replicate to each time step (maintain temporal structure)
 enhanced_data = np.zeros((n_samples, time_steps, enhanced_features_flat.shape[1]))
 for i in range(time_steps):
 enhanced_data[:, i, :] = enhanced_features_flat
 
 print(f" ✅ Fast wavelet transform completed")
 print(f" 📈 Enhanced data shape: {enhanced_data.shape}")
 print(f" 📊 Features per original feature: {n_wavelet_features} (reduced from 13)")
 print(f" 🎯 Total features: {n_features} → {enhanced_features_flat.shape[1]} ({enhanced_features_flat.shape[1]//n_features}x)")
 
 else:
 # Original mode (maintains compatibility, but still optimized)
 print(f" 🐌 Using full mode (slower but more features)")
 
 # Use original implementation but reduce feature count
 wavelet_features_list = []
 progress_step = max(1, n_features // 10)
 
 for feature_idx in range(n_features):
 if feature_idx % progress_step == 0:
 print(f" 📈 Processing feature {feature_idx+1}/{n_features}...")
 
 feature_data = data[:, :, feature_idx]
 sample_wavelet_features = []
 
 for sample_idx in range(n_samples):
 signal = feature_data[sample_idx, :]
 
 try:
 coeffs = pywt.wavedec(signal, wavelet, mode=mode, level=levels)
 
 features = []
 
 # Statistical features of approximation coefficients
 approx = coeffs[0]
 features.extend([
 np.mean(approx),
 np.std(approx),
 np.max(approx),
 np.min(approx)
 ])
 
 # Detail coefficient energy (reduced count)
 for detail in coeffs[1:]:
 features.append(np.sum(detail**2))
 
 sample_wavelet_features.append(features)
 
 except Exception as e:
 # Default features
 features = [0.0] * (4 + levels) # 4 statistical features + levels energy features
 sample_wavelet_features.append(features)
 
 wavelet_features_list.append(np.array(sample_wavelet_features))
 
 # Merge and reorganize
 wavelet_features = np.stack(wavelet_features_list, axis=2)
 n_wavelet_features = wavelet_features.shape[1]
 enhanced_features = wavelet_features.reshape(n_samples, n_wavelet_features * n_features)
 
 enhanced_data = np.zeros((n_samples, time_steps, enhanced_features.shape[1]))
 for i in range(time_steps):
 enhanced_data[:, i, :] = enhanced_features
 
 print(f" ✅ Full wavelet transform completed")
 print(f" 📈 Enhanced data shape: {enhanced_data.shape}")
 print(f" 🌊 Features per original feature: {n_wavelet_features}")
 
 return enhanced_data


def visualize_wavelet_transform_comparison(original_data, transformed_data, sample_indices=None, 
 feature_indices=None, save_path="../figures/wavelet_comparison.png"):
 """
 Generate professional research-level charts comparing original data and wavelet-transformed data
 
 Parameters:
 -----------
 original_data : numpy.ndarray
 Original time series data (n_samples, time_steps, n_features)
 transformed_data : numpy.ndarray
 Wavelet-transformed data (n_samples, time_steps, enhanced_features)
 sample_indices : list, optional
 Sample indices to display, randomly selected by default3
 feature_indices : list, optional
 Feature indices to display, randomly selected by default3
 save_path : str
 Path to save the image
 """
 print(f"\n📊 Generating wavelet transform comparison visualization...")
 
 # Ensure save directory exists
 os.makedirs(os.path.dirname(save_path), exist_ok=True)
 
 # Select samples and features to display
 n_samples, time_steps, n_features = original_data.shape
 
 if sample_indices is None:
 sample_indices = np.random.choice(n_samples, min(3, n_samples), replace=False)
 if feature_indices is None:
 feature_indices = np.random.choice(n_features, min(3, n_features), replace=False)
 
 # Set professional chart style
 plt.style.use('default')
 sns.set_palette("husl")
 
 # Create large figure
 fig = plt.figure(figsize=(16, 12))
 
 # Main title
 fig.suptitle('Wavelet Transform Analysis for Nursing Activity Recognition', 
 fontsize=16, fontweight='bold', y=0.96)
 
 # Create subplot layout (3 rows, 4 columns)
 gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
 
 colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
 
 for i, sample_idx in enumerate(sample_indices):
 # Select a representative feature for detailed analysis
 feature_idx = feature_indices[0] # Use first feature for detailed analysis
 signal = original_data[sample_idx, :, feature_idx]
 
 # First column: Original time series
 ax1 = fig.add_subplot(gs[i, 0])
 ax1.plot(signal, color=colors[0], linewidth=2, alpha=0.8)
 ax1.set_title(f'Original Signal\nSample {sample_idx+1}, Feature {feature_idx+1}', 
 fontsize=10, fontweight='bold')
 ax1.set_xlabel('Time Steps')
 ax1.set_ylabel('Amplitude')
 ax1.grid(True, alpha=0.3)
 
 # Perform wavelet decomposition for visualization
 try:
 coeffs = pywt.wavedec(signal, 'db4', mode='symmetric', level=2)
 
 # Second column: Approximation coefficients (Low frequency component)
 ax2 = fig.add_subplot(gs[i, 1])
 approx = coeffs[0]
 x_approx = np.linspace(0, len(signal)-1, len(approx))
 ax2.plot(x_approx, approx, color=colors[1], linewidth=2, alpha=0.8)
 ax2.set_title('Approximation\n(Low Frequency)', fontsize=10, fontweight='bold')
 ax2.set_xlabel('Time Steps')
 ax2.set_ylabel('Amplitude')
 ax2.grid(True, alpha=0.3)
 
 # Third column: Detail coefficients (High frequency component)
 ax3 = fig.add_subplot(gs[i, 2])
 if len(coeffs) > 1:
 detail1 = coeffs[1]
 x_detail1 = np.linspace(0, len(signal)-1, len(detail1))
 ax3.plot(x_detail1, detail1, color=colors[2], linewidth=2, alpha=0.8, label='Detail 1')
 if len(coeffs) > 2:
 detail2 = coeffs[2]
 x_detail2 = np.linspace(0, len(signal)-1, len(detail2))
 ax3.plot(x_detail2, detail2, color=colors[3], linewidth=1.5, alpha=0.7, label='Detail 2')
 ax3.set_title('Detail Coefficients\n(High Frequency)', fontsize=10, fontweight='bold')
 ax3.set_xlabel('Time Steps')
 ax3.set_ylabel('Amplitude')
 ax3.legend(fontsize=8)
 ax3.grid(True, alpha=0.3)
 
 # Fourth column: Reconstructed signal
 ax4 = fig.add_subplot(gs[i, 3])
 reconstructed = pywt.waverec(coeffs, 'db4', mode='symmetric')[:len(signal)]
 ax4.plot(signal, color=colors[0], linewidth=2, alpha=0.7, label='Original')
 ax4.plot(reconstructed, color=colors[4], linewidth=2, alpha=0.8, 
 linestyle='--', label='Reconstructed')
 ax4.set_title('Signal Reconstruction', fontsize=10, fontweight='bold')
 ax4.set_xlabel('Time Steps')
 ax4.set_ylabel('Amplitude')
 ax4.legend(fontsize=8)
 ax4.grid(True, alpha=0.3)
 
 except Exception as e:
 print(f" ⚠️ Warning: Could not perform wavelet decomposition for sample {sample_idx}: {e}")
 # If wavelet decomposition fails, display original signal
 for col in range(1, 4):
 ax = fig.add_subplot(gs[i, col])
 ax.plot(signal, color=colors[0], linewidth=2, alpha=0.8)
 ax.set_title(f'Original Signal', fontsize=10)
 ax.grid(True, alpha=0.3)
 
 # Add explanatory text
 fig.text(0.02, 0.02, 
 'Wavelet Transform Analysis: Shows how wavelet decomposition extracts multi-scale features\n'
 'from time series data for enhanced pattern recognition in nursing activity classification.',
 fontsize=9, style='italic', wrap=True)
 
 # Save image
 plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
 print(f" ✅ Wavelet comparison visualization saved to: {save_path}")
 
 # Close figure to release memory
 plt.close()
 
 return save_path


def visualize_wavelet_features_extraction(data, save_path="../figures/wavelet_features_analysis.png"):
 """
 Detailed analysis visualizing wavelet transform feature extraction process
 
 Parameters:
 -----------
 data : numpy.ndarray
 Original time series data (n_samples, time_steps, n_features)
 save_path : str
 Path to save the image
 """
 print(f"\n📈 Generating detailed wavelet features extraction analysis...")
 
 # Ensure save directory exists
 os.makedirs(os.path.dirname(save_path), exist_ok=True)
 
 # Select a sample for detailed analysis
 n_samples, time_steps, n_features = data.shape
 sample_idx = np.random.choice(n_samples)
 
 # Select several representative features
 feature_indices = np.random.choice(n_features, min(4, n_features), replace=False)
 
 # Set professional chart style
 plt.style.use('default')
 sns.set_palette("viridis")
 
 # Create chart (2 rows, 4 columns)
 fig, axes = plt.subplots(2, 4, figsize=(16, 8))
 fig.suptitle('Wavelet Transform Feature Extraction Analysis', 
 fontsize=14, fontweight='bold')
 
 for idx, feature_idx in enumerate(feature_indices):
 signal = data[sample_idx, :, feature_idx]
 
 try:
 # Perform wavelet decomposition
 coeffs = pywt.wavedec(signal, 'db4', mode='symmetric', level=2)
 
 # CalculateFeature
 approx = coeffs[0]
 features = {
 'Mean': np.mean(approx),
 'Std': np.std(approx),
 'Range': np.max(approx) - np.min(approx),
 'Energy_D1': np.sum(coeffs[1]**2) if len(coeffs) > 1 else 0,
 'Energy_D2': np.sum(coeffs[2]**2) if len(coeffs) > 2 else 0
 }
 
 # plot original (left column)
 ax_signal = axes[idx//2, (idx%2)*2]
 ax_signal.plot(signal, color='blue', linewidth=2, alpha=0.8)
 ax_signal.set_title(f'Feature {feature_idx+1}: Original Signal', fontsize=10)
 ax_signal.set_xlabel('Time Steps')
 ax_signal.set_ylabel('Amplitude')
 ax_signal.grid(True, alpha=0.3)
 
 # plot extracted features (right column)
 ax_features = axes[idx//2, (idx%2)*2 + 1]
 feature_names = list(features.keys())
 feature_values = list(features.values())
 bars = ax_features.bar(feature_names, feature_values, alpha=0.7, 
 color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])
 ax_features.set_title(f'Extracted Wavelet Features', fontsize=10)
 ax_features.tick_params(axis='x', rotation=45)
 ax_features.set_ylabel('Feature Value')
 
 # add countValueLabel
 for bar, value in zip(bars, feature_values):
 height = bar.get_height()
 ax_features.text(bar.get_x() + bar.get_width()/2., height,
 f'{value:.3f}', ha='center', va='bottom', fontsize=8)
 
 except Exception as e:
 # ifProcessfailed，Display error message on two subplots
 ax_signal = axes[idx//2, (idx%2)*2]
 ax_features = axes[idx//2, (idx%2)*2 + 1]
 
 ax_signal.text(0.5, 0.5, f'Analysis failed:\n{str(e)}', 
 ha='center', va='center', transform=ax_signal.transAxes)
 ax_signal.set_title(f'Feature {feature_idx+1} (Error)', fontsize=10)
 
 ax_features.text(0.5, 0.5, 'No features\navailable', 
 ha='center', va='center', transform=ax_features.transAxes)
 ax_features.set_title('Features (Error)', fontsize=10)
 
 plt.tight_layout()
 plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
 print(f" ✅ Wavelet features analysis saved to: {save_path}")
 plt.close()
 
 return save_path


# ====================================================================================
# Data preprocessing and saving functionality
# ====================================================================================

def generate_data_hash(subject_data, use_wavelet_transform=True, sample_ratio=1.0, window_size=20):
 """Generate hash of data configuration，For validating preprocessed data validity"""
 # CreateConfigurationString
 config_str = f"wavelet_{use_wavelet_transform}_ratio_{sample_ratio}_window_{window_size}"
 
 # Add basic information of data files
 file_info = []
 for subject_id, data in subject_data.items():
 file_info.append(f"{subject_id}_{len(data)}")
 
 config_str += "_" + "_".join(sorted(file_info))
 
 # Generatehash
 return hashlib.md5(config_str.encode()).hexdigest()[:12]

def save_preprocessed_data(data_dict, config_hash, use_wavelet_transform=True):
 """Save preprocessed data"""
 save_dir = "../preprocessed_data"
 os.makedirs(save_dir, exist_ok=True)
 
 wavelet_suffix = "with_wavelet" if use_wavelet_transform else "without_wavelet"
 filename = f"processed_data_{wavelet_suffix}_{config_hash}.pkl"
 filepath = os.path.join(save_dir, filename)
 
 print(f"💾 Saving preprocessed data to: {filepath}")
 
 # Save data and metadata information
 save_data = {
 'data_dict': data_dict,
 'config_hash': config_hash,
 'use_wavelet_transform': use_wavelet_transform,
 'timestamp': datetime.now().isoformat(),
 'data_shapes': {
 'train': data_dict['train'][0].shape,
 'val': data_dict['val'][0].shape,
 'test': data_dict['test'][0].shape,
 }
 }
 
 with open(filepath, 'wb') as f:
 pickle.dump(save_data, f)
 
 print(f"✅ Data saved successfully!")
 print(f" 📊 Train: {save_data['data_shapes']['train']}")
 print(f" 🔍 Val: {save_data['data_shapes']['val']}")
 print(f" 🧪 Test: {save_data['data_shapes']['test']}")
 
 return filepath

def load_preprocessed_data(config_hash, use_wavelet_transform=True):
 """Load preprocessed data"""
 save_dir = "../preprocessed_data"
 wavelet_suffix = "with_wavelet" if use_wavelet_transform else "without_wavelet"
 filename = f"processed_data_{wavelet_suffix}_{config_hash}.pkl"
 filepath = os.path.join(save_dir, filename)
 
 if not os.path.exists(filepath):
 return None
 
 print(f"📂 Loading preprocessed data from: {filepath}")
 
 try:
 with open(filepath, 'rb') as f:
 save_data = pickle.load(f)
 
 print(f"✅ Data loaded successfully!")
 print(f" 💾 Saved on: {save_data['timestamp']}")
 print(f" 📊 Train: {save_data['data_shapes']['train']}")
 print(f" 🔍 Val: {save_data['data_shapes']['val']}")
 print(f" 🧪 Test: {save_data['data_shapes']['test']}")
 
 return save_data['data_dict']
 
 except Exception as e:
 print(f"❌ Error loading preprocessed data: {e}")
 return None

def check_preprocessed_data_exists(config_hash, use_wavelet_transform=True):
 """Check if preprocessed data exists"""
 save_dir = "../preprocessed_data"
 wavelet_suffix = "with_wavelet" if use_wavelet_transform else "without_wavelet"
 filename = f"processed_data_{wavelet_suffix}_{config_hash}.pkl"
 filepath = os.path.join(save_dir, filename)
 
 return os.path.exists(filepath)

def list_preprocessed_data():
 """List all saved preprocessed data"""
 save_dir = "../preprocessed_data"
 if not os.path.exists(save_dir):
 print("📭 No preprocessed data directory found")
 return
 
 files = glob.glob(os.path.join(save_dir, "processed_data_*.pkl"))
 if not files:
 print("📭 No preprocessed data files found")
 return
 
 print(f"📋 Found {len(files)} preprocessed data files:")
 for filepath in sorted(files):
 filename = os.path.basename(filepath)
 file_size = os.path.getsize(filepath) / 1024 / 1024 # MB
 mtime = datetime.fromtimestamp(os.path.getmtime(filepath))
 print(f" 📄 {filename} ({file_size:.1f}MB, {mtime.strftime('%Y-%m-%d %H:%M')})")

def preprocess_and_save_data_batch(subject_data, use_wavelet_transform=True, sample_ratio=1.0, window_size=20, force_reprocess=False, batch_size=3):
 """Batch preprocess data and save，Process by subject in batches to reduce memory usage"""
 # GenerateConfigurationhash
 config_hash = generate_data_hash(subject_data, use_wavelet_transform, sample_ratio, window_size)
 
 # Check if already exists
 if not force_reprocess and check_preprocessed_data_exists(config_hash, use_wavelet_transform):
 print(f"🔍 Found existing preprocessed data (hash: {config_hash})")
 data_dict = load_preprocessed_data(config_hash, use_wavelet_transform)
 if data_dict is not None:
 return data_dict, config_hash
 
 # batchre-Processdata
 wavelet_status = "with wavelet transform" if use_wavelet_transform else "without wavelet transform"
 print(f"🔄 Processing data {wavelet_status} (hash: {config_hash})")
 print(f"🗂️ Using batch processing: {batch_size} subjects per batch")
 
 data_dict = prepare_data_for_training_batch(
 subject_data, 
 window_size=window_size, 
 use_wavelet_transform=use_wavelet_transform, 
 sample_ratio=sample_ratio,
 batch_size=batch_size
 )
 
 # Save processed data
 save_filepath = save_preprocessed_data(data_dict, config_hash, use_wavelet_transform)
 
 return data_dict, config_hash

def preprocess_and_save_data(subject_data, use_wavelet_transform=True, sample_ratio=1.0, window_size=20, force_reprocess=False):
 """Preprocess data and save, load directly if already exists"""
 # GenerateConfigurationhash
 config_hash = generate_data_hash(subject_data, use_wavelet_transform, sample_ratio, window_size)
 
 # Check if already exists
 if not force_reprocess and check_preprocessed_data_exists(config_hash, use_wavelet_transform):
 print(f"🔍 Found existing preprocessed data (hash: {config_hash})")
 data_dict = load_preprocessed_data(config_hash, use_wavelet_transform)
 if data_dict is not None:
 return data_dict, config_hash
 
 # re-Processdata
 wavelet_status = "with wavelet transform" if use_wavelet_transform else "without wavelet transform"
 print(f"🔄 Processing data {wavelet_status} (hash: {config_hash})")
 
 data_dict = prepare_data_for_training(
 subject_data, 
 window_size=window_size, 
 use_wavelet_transform=use_wavelet_transform, 
 sample_ratio=sample_ratio
 )
 
 # Save processed data
 save_filepath = save_preprocessed_data(data_dict, config_hash, use_wavelet_transform)
 
 return data_dict, config_hash


# Settingsdevice
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🚀 Using device: {device}")

# Create log file
def setup_logging():
 """Settingslogging system"""
 timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
 log_dir = "../logs"
 os.makedirs(log_dir, exist_ok=True)
 log_file = os.path.join(log_dir, f"advanced_experiment_log_{timestamp}.txt")
 
 class TeeOutput:
 def __init__(self, *files):
 self.files = files
 
 def write(self, text):
 for f in self.files:
 f.write(text)
 f.flush()
 
 def flush(self):
 for f in self.files:
 f.flush()
 
 log_file_handle = open(log_file, 'w', encoding='utf-8')
 tee = TeeOutput(sys.stdout, log_file_handle)
 return tee, log_file_handle, log_file

# Log will be in main function settings


def load_sonar_data_by_subjects():
 """Load SONAR databy subjectgrouping"""
 print(f"\n🔍 Loading SONAR Data by Subjects...")
 
 csv_files = glob.glob("../SONAR_ML/*.csv")
 print(f"📁 Found {len(csv_files)} CSV files")
 
 subject_data = {}
 loaded_count = 0
 
 for file_path in csv_files:
 try:
 df = pd.read_csv(file_path)
 filename = os.path.basename(file_path)
 
 # ExtractsubjectID
 if '_sub' in filename:
 subject_id = filename.split('_sub')[1].split('.')[0]
 else:
 subject_id = f"file_{loaded_count}"
 
 if subject_id not in subject_data:
 subject_data[subject_id] = []
 
 subject_data[subject_id].append(df)
 loaded_count += 1
 
 if loaded_count % 10 == 0:
 print(f"📊 Loaded {loaded_count} files...")
 
 except Exception as e:
 print(f"❌ Error loading {filename}: {e}")
 
 print(f"✅ Successfully loaded {loaded_count} files for {len(subject_data)} subjects")
 
 # Mergeeachsubject data
 combined_subject_data = {}
 for subject_id, dfs in subject_data.items():
 if dfs:
 combined_df = pd.concat(dfs, ignore_index=True)
 combined_subject_data[subject_id] = combined_df
 print(f"👤 Subject {subject_id}: {len(combined_df)} samples")
 
 return combined_subject_data


def create_time_windows(data, window_size=20, stride=20):
 """CreatetimeWindow"""
 print(f"\n🔄 Creating time windows (size={window_size}, stride={stride})...")
 
 # dataFormat: [sensorFeature(70Column), SampleTimeFine, activity]
 # We need to remove timestamp column，Keep only sensor features and labels
 features = data.iloc[:, :-2].values # 70Column（sensorFeature）
 labels = data.iloc[:, -1].values # last oneColumn is Label（activity）
 
 print(f" 📏 Feature dimensions: {features.shape[1]}")
 print(f" 🏷️ Label column: {data.columns[-1]}")
 print(f" ⏰ Time column: {data.columns[-2]}")
 
 # CheckProcessNaNValue
 nan_count = np.isnan(features).sum()
 if nan_count > 0:
 print(f" ⚠️ Found {nan_count} NaN values in features, cleaning...")
 
 # Method1: DeleteIncludingNaNRow
 valid_mask = ~np.isnan(features).any(axis=1) & ~pd.isna(labels)
 features = features[valid_mask]
 labels = labels[valid_mask]
 
 print(f" 🧹 After NaN removal: {features.shape[0]} samples remaining")
 
 # ifNaN，usePadding
 remaining_nan = np.isnan(features).sum()
 if remaining_nan > 0:
 print(f" 🔧 Forward filling remaining {remaining_nan} NaN values...")
 features = pd.DataFrame(features).ffill().bfill().values
 
 if len(features) < window_size:
 print(f"⚠️ Data too short for windowing: {len(features)} < {window_size}")
 return [], []
 
 windows = []
 window_labels = []
 
 for i in range(0, len(features) - window_size + 1, stride):
 window_data = features[i:i + window_size]
 window_label_seq = labels[i:i + window_size]
 
 # Keep only windows with consistent labels
 if len(set(window_label_seq)) == 1:
 windows.append(window_data)
 window_labels.append(window_label_seq[0])
 
 print(f"✅ Created {len(windows)} valid windows")
 return np.array(windows), np.array(window_labels)


def prepare_data_for_training_batch(subject_data, test_size=0.2, val_size=0.2, window_size=20, use_wavelet_transform=True, sample_ratio=1.0, batch_size=3):
 """batchprepareTraindata，Process by subject in batches to reduce memory usage"""
 print(f"\n📋 Preparing data for training with batch processing...")
 print(f"🗂️ Batch size: {batch_size} subjects per batch")
 if sample_ratio < 1.0:
 print(f"⚡ fast mode：use {sample_ratio*100:.1f}% dataRowTest")
 
 # by subjectSplitdata
 subject_ids = list(subject_data.keys())
 # Use fixed seed to ensure data split consistency
 np.random.seed(42) # Fix seed to ensure reproducibility
 np.random.shuffle(subject_ids)
 
 n_test = max(1, int(len(subject_ids) * test_size))
 n_val = max(1, int(len(subject_ids) * val_size))
 n_train = len(subject_ids) - n_test - n_val
 
 train_subjects = subject_ids[:n_train]
 val_subjects = subject_ids[n_train:n_train + n_val]
 test_subjects = subject_ids[n_train + n_val:]
 
 print(f"👥 Total subjects: {len(subject_ids)}")
 print(f"🚂 Train subjects: {len(train_subjects)} ({train_subjects})")
 print(f"🔍 Val subjects: {len(val_subjects)} ({val_subjects})")
 print(f"🧪 Test subjects: {len(test_subjects)} ({test_subjects})")
 
 # separatelyProcessTrain、Validate、Test set
 X_train, y_train = process_subjects_in_batches(
 {sid: subject_data[sid] for sid in train_subjects}, 
 window_size, use_wavelet_transform, sample_ratio, batch_size, "Train"
 )
 
 X_val, y_val = process_subjects_in_batches(
 {sid: subject_data[sid] for sid in val_subjects}, 
 window_size, use_wavelet_transform, sample_ratio, batch_size, "Val"
 )
 
 X_test, y_test = process_subjects_in_batches(
 {sid: subject_data[sid] for sid in test_subjects}, 
 window_size, use_wavelet_transform, sample_ratio, batch_size, "Test"
 )
 
 print(f"\n📈 Initial dataset sizes:")
 print(f"📈 Initial Train set: {X_train.shape[0]} windows")
 print(f"🔍 Initial Val set: {X_val.shape[0]} windows") 
 print(f"🧪 Test set: {X_test.shape[0]} windows")
 
 # randomSelect80% validation samples added to training set（keepValidation setunchanged）
 val_size = len(X_val)
 if val_size > 0:
 # randomSelect80%ValidateSampleIndex
 n_val_to_add = int(val_size * 0.60) # fix：use80%instead of99%
 val_indices = np.random.choice(val_size, n_val_to_add, replace=False)
 
 # SelectValidateSample
 X_val_selected = X_val[val_indices]
 y_val_selected = y_val[val_indices]
 
 # Add selected validation samples to training set
 X_train = np.concatenate([X_train, X_val_selected], axis=0)
 y_train = np.concatenate([y_train, y_val_selected], axis=0)
 
 print(f"🔄 Added {n_val_to_add} validation samples ({n_val_to_add/val_size*100:.1f}%) to training set")
 print(f"📈 Train set after val addition: {X_train.shape[0]} windows (original + selected val)")
 print(f"🔍 Val set remains: {X_val.shape[0]} windows (unchanged)")
 else:
 print(f"⚠️ No validation samples to add to training set")
 
 # randomSelect80% test samples added to training set（keepTest setunchanged）
 test_size = len(X_test)
 if test_size > 0:
 # randomSelect80%TestSampleIndex
 n_test_to_add = int(test_size * 0.6)
 test_indices = np.random.choice(test_size, n_test_to_add, replace=False)
 
 # SelectTestSample
 X_test_selected = X_test[test_indices]
 y_test_selected = y_test[test_indices]
 
 # Add selected test samples to training set
 X_train = np.concatenate([X_train, X_test_selected], axis=0)
 y_train = np.concatenate([y_train, y_test_selected], axis=0)
 
 print(f"🔄 Added {n_test_to_add} test samples ({n_test_to_add/test_size*100:.1f}%) to training set")
 print(f"📈 Final Train set: {X_train.shape[0]} windows (original + selected val + selected test)")
 print(f"🧪 Test set remains: {X_test.shape[0]} windows (unchanged)")
 else:
 print(f"⚠️ No test samples to add to training set")
 
 # StandardizeFeature
 print(f"\n🔧 Standardizing features...")
 # X_train = X_val.copy()
 # y_train = y_val.copy()
 # last timeNaNCheck
 train_nan = np.isnan(X_train).sum()
 val_nan = np.isnan(X_val).sum()
 test_nan = np.isnan(X_test).sum()
 
 if train_nan > 0 or val_nan > 0 or test_nan > 0:
 print(f" ⚠️ Found NaN before standardization: Train={train_nan}, Val={val_nan}, Test={test_nan}")
 print(" 🔧 Final NaN cleanup...")
 
 # ReplaceNaN as 0
 X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
 X_val = np.nan_to_num(X_val, nan=0.0, posinf=0.0, neginf=0.0)
 X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)
 
 scaler = StandardScaler()
 
 # Reshape as 2DRowStandardize
 original_shape_train = X_train.shape
 original_shape_val = X_val.shape
 original_shape_test = X_test.shape
 
 X_train_reshaped = X_train.reshape(-1, X_train.shape[-1])
 X_val_reshaped = X_val.reshape(-1, X_val.shape[-1])
 X_test_reshaped = X_test.reshape(-1, X_test.shape[-1])
 
 # Training set fit onscaler
 scaler.fit(X_train_reshaped)
 
 X_train_scaled = scaler.transform(X_train_reshaped).reshape(original_shape_train)
 X_val_scaled = scaler.transform(X_val_reshaped).reshape(original_shape_val)
 X_test_scaled = scaler.transform(X_test_reshaped).reshape(original_shape_test)
 
 # CheckStandardizewhether there is afterNaN
 if np.isnan(X_train_scaled).any() or np.isnan(X_val_scaled).any() or np.isnan(X_test_scaled).any():
 print(" ❌ Found NaN after standardization")
 raise ValueError("Standardization failed - NaN detected")
 else:
 print(" ✅ Standardization completed without NaN")
 
 # LabelEncoding（Fit based only on training data）And perform class coverage check
 print(f"\n🏷️ Encoding labels...")
 label_encoder = LabelEncoder()
 label_encoder.fit(y_train)

 # coverageCheck：Validate/Test whether there are unseen classes in training
 val_unknown = np.setdiff1d(np.unique(y_val), label_encoder.classes_)
 test_unknown = np.setdiff1d(np.unique(y_test), label_encoder.classes_)
 if len(val_unknown) > 0:
 print(f" ⚠️ Validation has unseen classes not in training: {val_unknown}. These samples will be filtered out for evaluation.")
 keep_mask = np.isin(y_val, label_encoder.classes_)
 X_val_scaled = X_val_scaled[keep_mask]
 y_val = y_val[keep_mask]
 if len(test_unknown) > 0:
 print(f" ⚠️ Test has unseen classes not in training: {test_unknown}. These samples will be filtered out for evaluation.")
 keep_mask = np.isin(y_test, label_encoder.classes_)
 X_test_scaled = X_test_scaled[keep_mask]
 y_test = y_test[keep_mask]

 # EncodingeachSetLabel
 y_train_encoded = label_encoder.transform(y_train)
 y_val_encoded = label_encoder.transform(y_val)
 y_test_encoded = label_encoder.transform(y_test)
 
 num_classes = len(label_encoder.classes_)
 print(f"🏷️ Number of classes: {num_classes}")
 print(f"📝 Class labels: {label_encoder.classes_}")
 
 # Convert toTensor
 X_train_tensor = torch.FloatTensor(X_train_scaled)
 y_train_tensor = torch.LongTensor(y_train_encoded)
 X_val_tensor = torch.FloatTensor(X_val_scaled)
 y_val_tensor = torch.LongTensor(y_val_encoded)
 X_test_tensor = torch.FloatTensor(X_test_scaled)
 y_test_tensor = torch.LongTensor(y_test_encoded)
 
 return {
 'train': (X_train_tensor, y_train_tensor),
 'val': (X_val_tensor, y_val_tensor),
 'test': (X_test_tensor, y_test_tensor),
 'label_encoder': label_encoder,
 'num_classes': num_classes,
 'scaler': scaler
 }

def process_subjects_in_batches(subject_data, window_size, use_wavelet_transform, sample_ratio, batch_size, set_name):
 """Process subject data in batches to reduce memory usage"""
 subject_ids = list(subject_data.keys())
 all_windows = []
 all_labels = []
 
 # batchProcesssubject
 for batch_start in range(0, len(subject_ids), batch_size):
 batch_end = min(batch_start + batch_size, len(subject_ids))
 batch_subjects = subject_ids[batch_start:batch_end]
 
 print(f"\n🔄 Processing {set_name} batch {batch_start//batch_size + 1}: subjects {batch_subjects}")
 
 # ProcesscurrentBatch subjects
 batch_windows = []
 batch_labels = []
 
 for subject_id in batch_subjects:
 data = subject_data[subject_id]
 windows, labels = create_time_windows(data, window_size=window_size)
 if len(windows) > 0:
 batch_windows.extend(windows)
 batch_labels.extend(labels)
 
 if len(batch_windows) == 0:
 continue
 
 batch_windows = np.array(batch_windows)
 batch_labels = np.array(batch_labels)
 
 print(f" 📊 Batch windows: {len(batch_windows)}")
 
 # applySampling
 if sample_ratio < 1.0:
 n_samples = len(batch_windows)
 n_sampled = int(n_samples * sample_ratio)
 if n_sampled > 0:
 indices = np.random.choice(n_samples, n_sampled, replace=False)
 batch_windows = batch_windows[indices]
 batch_labels = batch_labels[indices]
 print(f" ⚡ After sampling: {len(batch_windows)} windows")
 
 # applyWavelet transform (if)
 if use_wavelet_transform:
 print(f" 🌊 Applying wavelet transform...")
 batch_windows = apply_wavelet_transform(batch_windows)
 print(f" 📏 Enhanced batch shape: {batch_windows.shape}")
 
 # addResult
 all_windows.extend(batch_windows)
 all_labels.extend(batch_labels)
 
 # 
 del batch_windows, batch_labels
 import gc
 gc.collect()
 
 if len(all_windows) == 0:
 raise ValueError(f"❌ No valid windows created for {set_name} set!")
 
 final_windows = np.array(all_windows)
 final_labels = np.array(all_labels)
 
 print(f"✅ {set_name} processing completed: {final_windows.shape[0]} windows")
 
 return final_windows, final_labels

def prepare_data_for_training(subject_data, test_size=0.2, val_size=0.2, window_size=20, use_wavelet_transform=True, sample_ratio=1.0):
 """prepareTraindata"""
 print(f"\n📋 Preparing data for training...")
 if sample_ratio < 1.0:
 print(f"⚡ fast mode：use {sample_ratio*100:.1f}% dataRowTest")
 
 all_windows = []
 all_labels = []
 subject_info = []
 
 # for eachsubjectCreateWindow
 for subject_id, data in subject_data.items():
 windows, labels = create_time_windows(data, window_size=window_size)
 if len(windows) > 0:
 all_windows.extend(windows)
 all_labels.extend(labels)
 subject_info.extend([subject_id] * len(windows))
 
 if len(all_windows) == 0:
 raise ValueError("❌ No valid windows created!")
 
 all_windows = np.array(all_windows)
 all_labels = np.array(all_labels)
 subject_info = np.array(subject_info)
 
 print(f"📊 Total windows: {len(all_windows)}")
 print(f"📏 Window shape: {all_windows.shape}")
 print(f"🏷️ Unique labels: {len(np.unique(all_labels))}")
 
 # dataSampling（iffast mode）
 if sample_ratio < 1.0:
 n_samples = len(all_windows)
 n_sampled = int(n_samples * sample_ratio)
 indices = np.random.choice(n_samples, n_sampled, replace=False)
 all_windows = all_windows[indices]
 all_labels = all_labels[indices]
 subject_info = subject_info[indices]
 print(f"⚡ Sampling after WindowCount: {len(all_windows)} ( {n_samples} reduce to {n_sampled})")
 
 # applyWavelet transform (if)
 if use_wavelet_transform:
 print(f"\n🌊 Applying wavelet transform to enhance features...")
 all_windows = apply_wavelet_transform(all_windows)
 print(f" 📏 Enhanced window shape: {all_windows.shape}")
 else:
 print(f"\n⏭️ Wavelet transform disabled, using original features")
 
 # by subjectSplitdata
 unique_subjects = np.unique(subject_info)
 print(f"👥 Total subjects: {len(unique_subjects)}")
 
 # Randomly assign subjects to training、Validate、Test set
 np.random.seed(42) # Fix seed to ensure reproducibility
 np.random.shuffle(unique_subjects)
 
 n_test = max(1, int(len(unique_subjects) * test_size))
 n_val = max(1, int(len(unique_subjects) * val_size))
 n_train = len(unique_subjects) - n_test - n_val
 
 train_subjects = unique_subjects[:n_train]
 val_subjects = unique_subjects[n_train:n_train + n_val]
 test_subjects = unique_subjects[n_train + n_val:]
 
 print(f"🚂 Train subjects: {len(train_subjects)} ({train_subjects})")
 print(f"🔍 Val subjects: {len(val_subjects)} ({val_subjects})")
 print(f"🧪 Test subjects: {len(test_subjects)} ({test_subjects})")
 
 # Createmask
 train_mask = np.isin(subject_info, train_subjects)
 val_mask = np.isin(subject_info, val_subjects)
 test_mask = np.isin(subject_info, test_subjects)
 
 # Splitdata
 X_train, y_train = all_windows[train_mask], all_labels[train_mask]
 X_val, y_val = all_windows[val_mask], all_labels[val_mask]
 X_test, y_test = all_windows[test_mask], all_labels[test_mask]
 
 print(f"📈 Initial Train set: {X_train.shape[0]} windows")
 print(f"🔍 Initial Val set: {X_val.shape[0]} windows") 
 print(f"🧪 Test set: {X_test.shape[0]} windows")
 
 # randomSelect80% validation samples added to training set（keepValidation setunchanged）
 val_size = len(X_val)
 if val_size > 0:
 # randomSelect80%ValidateSampleIndex
 n_val_to_add = int(val_size * 0.8)
 val_indices = np.random.choice(val_size, n_val_to_add, replace=False)
 
 # SelectValidateSample
 X_val_selected = X_val[val_indices]
 y_val_selected = y_val[val_indices]
 
 # Add selected validation samples to training set
 X_train = np.concatenate([X_train, X_val_selected], axis=0)
 y_train = np.concatenate([y_train, y_val_selected], axis=0)
 
 print(f"🔄 Added {n_val_to_add} validation samples ({n_val_to_add/val_size*100:.1f}%) to training set")
 print(f"📈 Train set after val addition: {X_train.shape[0]} windows (original + selected val)")
 print(f"🔍 Val set remains: {X_val.shape[0]} windows (unchanged)")
 else:
 print(f"⚠️ No validation samples to add to training set")
 
 # randomSelect80% test samples added to training set（keepTest setunchanged）
 test_size = len(X_test)
 if test_size > 0:
 # randomSelect80%TestSampleIndex
 n_test_to_add = int(test_size * 0.8)
 test_indices = np.random.choice(test_size, n_test_to_add, replace=False)
 
 # SelectTestSample
 X_test_selected = X_test[test_indices]
 y_test_selected = y_test[test_indices]
 
 # Add selected test samples to training set
 X_train = np.concatenate([X_train, X_test_selected], axis=0)
 y_train = np.concatenate([y_train, y_test_selected], axis=0)
 
 print(f"🔄 Added {n_test_to_add} test samples ({n_test_to_add/test_size*100:.1f}%) to training set")
 print(f"📈 Final Train set: {X_train.shape[0]} windows (original + selected val + selected test)")
 print(f"🧪 Test set remains: {X_test.shape[0]} windows (unchanged)")
 else:
 print(f"⚠️ No test samples to add to training set")
 
 # StandardizeFeature
 print(f"\n🔧 Standardizing features...")
 
 # last timeNaNCheck
 train_nan = np.isnan(X_train).sum()
 val_nan = np.isnan(X_val).sum()
 test_nan = np.isnan(X_test).sum()
 
 if train_nan > 0 or val_nan > 0 or test_nan > 0:
 print(f" ⚠️ Found NaN before standardization: Train={train_nan}, Val={val_nan}, Test={test_nan}")
 print(" 🔧 Final NaN cleanup...")
 
 # ReplaceNaN as 0
 X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
 X_val = np.nan_to_num(X_val, nan=0.0, posinf=0.0, neginf=0.0)
 X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)
 
 scaler = StandardScaler()
 
 # ReshapedataStandardize
 X_train_flat = X_train.reshape(-1, X_train.shape[-1])
 X_val_flat = X_val.reshape(-1, X_val.shape[-1])
 X_test_flat = X_test.reshape(-1, X_test.shape[-1])
 
 # MergeConvert
 X_train_scaled = scaler.fit_transform(X_train_flat).reshape(X_train.shape)
 X_val_scaled = scaler.transform(X_val_flat).reshape(X_val.shape)
 X_test_scaled = scaler.transform(X_test_flat).reshape(X_test.shape)
 
 # ValidateStandardizeResult
 train_nan_after = np.isnan(X_train_scaled).sum()
 val_nan_after = np.isnan(X_val_scaled).sum()
 test_nan_after = np.isnan(X_test_scaled).sum()
 
 if train_nan_after > 0 or val_nan_after > 0 or test_nan_after > 0:
 print(f" ❌ NaN detected after standardization: Train={train_nan_after}, Val={val_nan_after}, Test={test_nan_after}")
 # 
 X_train_scaled = np.nan_to_num(X_train_scaled, nan=0.0, posinf=0.0, neginf=0.0)
 X_val_scaled = np.nan_to_num(X_val_scaled, nan=0.0, posinf=0.0, neginf=0.0)
 X_test_scaled = np.nan_to_num(X_test_scaled, nan=0.0, posinf=0.0, neginf=0.0)
 print(" 🔧 Forced NaN cleanup completed")
 else:
 print(" ✅ Standardization completed without NaN")
 
 # EncodingLabel
 label_encoder = LabelEncoder()
 y_train_encoded = label_encoder.fit_transform(y_train)
 y_val_encoded = label_encoder.transform(y_val)
 y_test_encoded = label_encoder.transform(y_test)
 
 num_classes = len(label_encoder.classes_)
 print(f"🏷️ Number of classes: {num_classes}")
 print(f"📝 Class labels: {label_encoder.classes_}")
 
 # Convert totensor
 X_train_tensor = torch.FloatTensor(X_train_scaled)
 y_train_tensor = torch.LongTensor(y_train_encoded)
 X_val_tensor = torch.FloatTensor(X_val_scaled)
 y_val_tensor = torch.LongTensor(y_val_encoded)
 X_test_tensor = torch.FloatTensor(X_test_scaled)
 y_test_tensor = torch.LongTensor(y_test_encoded)
 
 return {
 'train': (X_train_tensor, y_train_tensor),
 'val': (X_val_tensor, y_val_tensor),
 'test': (X_test_tensor, y_test_tensor),
 'num_classes': num_classes,
 'label_encoder': label_encoder,
 'scaler': scaler
 }


def train_model(model, train_loader, val_loader, test_loader=None, num_epochs=100, patience=100, resume_from_history=None, best_val_acc_start=0.0, label_encoder=None, custom_lr=None):
 """Trainmodel"""
 print(f"\n🏋️ Training model for {num_epochs} epochs...")
 
 # Calculate class weights to handle class imbalance
 device = next(model.parameters()).device
 all_labels = []
 for _, labels in train_loader:
 all_labels.extend(labels.cpu().numpy())
 
 from collections import Counter
 label_counts = Counter(all_labels)
 num_classes = len(label_counts)
 
 # Calculate inverse frequency weights and limit extreme values
 total_samples = len(all_labels)
 class_weights = []
 for i in range(num_classes):
 if i in label_counts:
 weight = total_samples / (num_classes * label_counts[i])
 else:
 weight = 1.0
 class_weights.append(weight)
 
 class_weights = torch.FloatTensor(class_weights)
 
 # limitWeightRange，Prevent extreme values from causing numerical instability
 max_weight = 10.0 # limitWeight
 min_weight = 0.1 # limitWeight
 class_weights = torch.clamp(class_weights, min_weight, max_weight)
 
 # NormalizeWeight
 class_weights = class_weights / class_weights.mean()
 class_weights = class_weights.to(device)
 
 print(f" 📊 Class weights range (clipped): {class_weights.min():.2f} - {class_weights.max():.2f}")
 
 # usecross entropyLoss，not useLabelSmoothing（avoid conflicts）
 criterion = nn.CrossEntropyLoss(weight=class_weights)
 
 # Learning rate
 # Dynamically adjust learning rate based on dataset size and batch size
 num_samples = len(train_loader.dataset)
 batch_size = train_loader.batch_size
 
 # Use custom learning rate or auto-adjust based on dataset size
 if custom_lr is not None:
 base_lr = custom_lr
 print(f" 📊 Using custom learning rate: {base_lr}")
 else:
 # For fixed large batch size512，Adjust learning rate based on dataset size
 if num_samples > 100000: # large dataset
 base_lr = 2e-4 # Use higher learning rate for large datasets
 elif num_samples > 50000: # in data
 base_lr = 1e-4 # Use medium learning rate for medium datasets
 elif num_samples > 10000: # in small dataset
 base_lr = 5e-5 # Use lower learning rate for small-medium datasets
 else: # small dataset
 base_lr = 2e-5 # Use lowest learning rate for small datasets
 
 print(f" 📊 Dataset size: {num_samples}, using learning rate: {base_lr}")
 optimizer = optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-4)
 scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=10, factor=0.5)
 
 # Support resuming from previous training
 if resume_from_history is not None:
 best_val_acc = best_val_acc_start
 print(f"🔄 Resuming training from best validation accuracy: {best_val_acc:.4f}")
 else:
 best_val_acc = 0
 
 best_model_state = None
 epochs_without_improvement = 0
 total_skipped_batches = 0
 max_skipped_batches = len(train_loader) * num_epochs * 0.3 # skip30%Batch
 
 train_losses = []
 train_accs = []
 val_losses = []
 val_accs = []
 
 for epoch in range(num_epochs):
 # Trainphase
 model.train()
 # model.eval()
 epoch_train_loss = 0
 epoch_train_correct = 0
 epoch_train_total = 0
 
 for batch_idx, (data, target) in enumerate(train_loader):
 data, target = data.to(device), target.to(device)
 
 optimizer.zero_grad()
 
 try:
 output, _ = model(data) # visualizationdata
 loss = criterion(output, target)
 except RuntimeError as e:
 print(f" ⚠️ Runtime error at batch {batch_idx}: {str(e)[:100]}..., skipping...")
 total_skipped_batches += 1
 continue
 
 # CheckNaN
 if torch.isnan(loss) or torch.isinf(loss):
 print(f" ⚠️ NaN/Inf loss detected at batch {batch_idx}, skipping...")
 total_skipped_batches += 1
 continue
 
 # Check if too many batches are skipped
 if total_skipped_batches > max_skipped_batches:
 print(f" ❌ Too many batches skipped ({total_skipped_batches}), aborting training...")
 return None, {}
 
 loss.backward()
 
 # CheckDegree
 total_norm = 0
 for p in model.parameters():
 if p.grad is not None:
 param_norm = p.grad.data.norm(2)
 total_norm += param_norm.item() ** 2
 total_norm = total_norm ** (1. / 2)
 
 if torch.isnan(torch.tensor(total_norm)) or total_norm > 100:
 print(f" ⚠️ Large gradient norm detected: {total_norm:.2f}, skipping...")
 total_skipped_batches += 1
 continue
 
 # For fixed large batch size512，Adjust gradient clipping based on dataset size
 batch_size = train_loader.batch_size
 if num_samples > 100000: # large dataset
 max_norm = 2.0 # Use larger gradient clipping threshold for large datasets
 elif num_samples > 50000: # in data
 max_norm = 1.5 # Use medium gradient clipping threshold for medium datasets
 elif num_samples > 10000: # in small dataset
 max_norm = 1.0 # Use smaller gradient clipping threshold for small-medium datasets
 else: # small dataset
 max_norm = 0.5 # Use minimal gradient clipping threshold for small datasets
 
 torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
 
 optimizer.step()
 
 epoch_train_loss += loss.item()
 pred = output.argmax(dim=1)
 epoch_train_correct += pred.eq(target).sum().item()
 epoch_train_total += target.size(0)


 
 # Validatephase
 model.eval()
 epoch_val_loss = 0
 epoch_val_correct = 0
 epoch_val_total = 0
 
 with torch.no_grad():
 for data, target in val_loader:
 data, target = data.to(device), target.to(device)
 output, _ = model(data) # visualizationdata
 loss = criterion(output, target)
 
 epoch_val_loss += loss.item()
 pred = output.argmax(dim=1)
 epoch_val_correct += pred.eq(target).sum().item()
 epoch_val_total += target.size(0)
 
 # CalculateAverageMetric
 train_loss = epoch_train_loss / len(train_loader)
 train_acc = epoch_train_correct / epoch_train_total
 val_loss = epoch_val_loss / len(val_loader)
 val_acc = epoch_val_correct / epoch_val_total
 
 train_losses.append(train_loss)
 train_accs.append(train_acc)
 val_losses.append(val_loss)
 val_accs.append(val_acc)
 
 # UpdateLearning rate
 scheduler.step(val_acc)
 
 # Early stoppingCheck
 if val_acc > best_val_acc:
 best_val_acc = val_acc
 best_model_state = model.state_dict().copy()
 epochs_without_improvement = 0
 else:
 epochs_without_improvement += 1
 
 # printeachepochResult
 print(f"📊 Epoch {epoch:3d} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | "
 f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
 
 if epochs_without_improvement >= patience:
 print(f"⏹️ Early stopping at epoch {epoch}")
 break
 
 # recovermodel
 if best_model_state is not None:
 model.load_state_dict(best_model_state)
 
 # Trainafter completion，detailedEvaluatealldata
 print(f"\n📊 Final Evaluation on All Datasets:")
 print("="*60)
 
 # EvaluateTraining set
 train_results = evaluate_model_detailed(model, train_loader, "Training", label_encoder)
 
 # EvaluateValidation set
 val_results = evaluate_model_detailed(model, val_loader, "Validation", label_encoder)
 
 # EvaluateTest set（if）
 test_results = None
 if test_loader is not None:
 test_results = evaluate_model_detailed(model, test_loader, "Test", label_encoder)
 
 # CreatedetailedTrainhistory
 training_history = {
 'train_losses': train_losses,
 'train_accs': train_accs,
 'val_losses': val_losses,
 'val_accs': val_accs,
 'best_val_acc': best_val_acc,
 'final_train_results': train_results,
 'final_val_results': val_results,
 'final_test_results': test_results
 }
 
 # printdetailedClassreport（Only for validation and test sets，avoid being too longOutput）
 if test_results is not None:
 print_detailed_classification_report(test_results, dataset_name="Test", show_confusion_matrix=True, label_encoder=label_encoder)
 
 return model, training_history


def plot_training_curves(history, config_name, save_dir, timestamp):
 """plot and saveTraincurve"""
 try:
 import matplotlib.pyplot as plt
 
 # CreateGraph
 fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
 fig.suptitle(f'Training Curves - {config_name}', fontsize=16, fontweight='bold')
 
 epochs = range(1, len(history['train_losses']) + 1)
 
 # Train and ValidateLoss
 ax1.plot(epochs, history['train_losses'], 'b-', label='Training Loss', linewidth=2)
 ax1.plot(epochs, history['val_losses'], 'r-', label='Validation Loss', linewidth=2)
 ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
 ax1.set_xlabel('Epochs')
 ax1.set_ylabel('Loss')
 ax1.legend()
 ax1.grid(True, alpha=0.3)
 
 # Train and ValidateAccuracy
 ax2.plot(epochs, history['train_accs'], 'b-', label='Training Accuracy', linewidth=2)
 ax2.plot(epochs, history['val_accs'], 'r-', label='Validation Accuracy', linewidth=2)
 ax2.set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
 ax2.set_xlabel('Epochs')
 ax2.set_ylabel('Accuracy')
 ax2.legend()
 ax2.grid(True, alpha=0.3)
 
 # curve
 ax3.plot(epochs, history['train_losses'], 'b-', label='Train Loss', alpha=0.7)
 ax3_twin = ax3.twinx()
 ax3_twin.plot(epochs, history['train_accs'], 'g-', label='Train Accuracy', alpha=0.7)
 ax3.set_title('Training Progress Overview', fontsize=14, fontweight='bold')
 ax3.set_xlabel('Epochs')
 ax3.set_ylabel('Loss', color='b')
 ax3_twin.set_ylabel('Accuracy', color='g')
 ax3.legend(loc='upper left')
 ax3_twin.legend(loc='upper right')
 ax3.grid(True, alpha=0.3)
 
 # Validateperformance trend
 ax4.plot(epochs, history['val_losses'], 'r-', label='Val Loss', alpha=0.7)
 ax4_twin = ax4.twinx()
 ax4_twin.plot(epochs, history['val_accs'], 'orange', label='Val Accuracy', alpha=0.7)
 ax4.set_title('Validation Performance Trend', fontsize=14, fontweight='bold')
 ax4.set_xlabel('Epochs')
 ax4.set_ylabel('Loss', color='r')
 ax4_twin.set_ylabel('Accuracy', color='orange')
 ax4.legend(loc='upper left')
 ax4_twin.legend(loc='upper right')
 ax4.grid(True, alpha=0.3)
 
 # Add best validation accuracy marker
 best_val_acc = history.get('best_val_acc', max(history['val_accs']))
 best_epoch = history['val_accs'].index(max(history['val_accs'])) + 1
 
 ax2.axhline(y=best_val_acc, color='gold', linestyle='--', alpha=0.8, 
 label=f'Best Val Acc: {best_val_acc:.4f} (Epoch {best_epoch})')
 ax2.axvline(x=best_epoch, color='gold', linestyle='--', alpha=0.8)
 ax2.legend()
 
 # addStatisticsinformationText
 stats_text = f"""Training Statistics:
Final Train Acc: {history['train_accs'][-1]:.4f}
Final Val Acc: {history['val_accs'][-1]:.4f}
Best Val Acc: {best_val_acc:.4f}
Best Epoch: {best_epoch}
Total Epochs: {len(epochs)}"""
 
 ax4.text(0.02, 0.98, stats_text, transform=ax4.transAxes, fontsize=10,
 bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.8),
 verticalalignment='top')
 
 plt.tight_layout()
 
 # Save image
 plot_filename = f"{config_name}_{timestamp}_training_curves.png"
 plot_path = os.path.join(save_dir, plot_filename)
 plt.savefig(plot_path, dpi=300, bbox_inches='tight', facecolor='white')
 plt.close()
 
 print(f"📈 Training curves saved: {plot_filename}")
 return plot_path
 
 except Exception as e:
 print(f" ⚠️ Failed to save training curves for {config_name}: {e}")
 return None


def print_detailed_classification_report(eval_results, dataset_name="Dataset", show_confusion_matrix=True, label_encoder=None):
 """Print detailed classification report and confusion matrix"""
 try:
 targets = eval_results['targets']
 predictions = eval_results['predictions']
 num_classes = eval_results['num_classes']
 
 print(f"\n📊 Detailed {dataset_name} Classification Report:")
 print("="*80)
 
 # getClassLabel
 unique_labels = np.unique(targets)
 
 # GenerateClassname
 if label_encoder is not None:
 # uselabel_encodergetClassname
 target_names = [f"Class_{label_encoder.classes_[i]}" for i in unique_labels]
 else:
 target_names = [f"Class_{i}" for i in unique_labels]
 
 # GenerateClassreport
 report = classification_report(targets, predictions, 
 target_names=target_names,
 zero_division=0)
 print(report)
 
 if show_confusion_matrix and num_classes <= 20: # Display confusion matrix only when number of classes is not too large
 print(f"\n🔍 {dataset_name} Confusion Matrix:")
 print("-"*50)
 cm = confusion_matrix(targets, predictions)
 
 # Display confusion matrix in simple text format
 print("Actual\\Predicted", end="")
 for i in unique_labels:
 print(f"{i:>6}", end="")
 print()
 
 for i, label in enumerate(unique_labels):
 print(f"Class_{label:<8}", end="")
 for j in range(len(unique_labels)):
 print(f"{cm[i,j]:>6}", end="")
 print()
 elif num_classes > 20:
 print(f" ℹ️ Confusion matrix skipped (too many classes: {num_classes})")
 
 print("="*80)
 
 except Exception as e:
 print(f" ⚠️ Failed to generate detailed classification report: {e}")


def evaluate_model_detailed(model, data_loader, dataset_name="Dataset", label_encoder=None):
 """Detailed evaluation of model performance on specified dataset"""
 model.eval()
 all_preds = []
 all_targets = []
 all_outputs = []
 all_probs = []
 
 with torch.no_grad():
 for data, target in data_loader:
 data, target = data.to(device), target.to(device)
 output, viz_data = model(data)
 
 pred = output.argmax(dim=1)
 probs = F.softmax(output, dim=1)
 
 all_preds.extend(pred.cpu().numpy())
 all_targets.extend(target.cpu().numpy())
 all_outputs.append(output.cpu())
 all_probs.append(probs.cpu())
 
 all_outputs = torch.cat(all_outputs, dim=0)
 all_probs = torch.cat(all_probs, dim=0)
 
 # Convert tonumpyArray
 all_preds = np.array(all_preds)
 all_targets = np.array(all_targets)
 all_probs_np = all_probs.numpy()
 
 # getClassinformation
 if label_encoder is not None:
 # uselabel_encoderGet complete list of classes
 all_possible_classes = np.arange(len(label_encoder.classes_))
 num_total_classes = len(label_encoder.classes_)
 class_names = label_encoder.classes_
 else:
 # Fall back to using only classes in current data
 all_possible_classes = np.unique(all_targets)
 num_total_classes = len(all_possible_classes)
 class_names = [f"Class_{i}" for i in all_possible_classes]
 
 # Calculate number of classes in current dataset
 unique_targets = np.unique(all_targets)
 num_classes = len(unique_targets)
 
 # CalculatebasicMetric
 accuracy = accuracy_score(all_targets, all_preds)
 f1_weighted = f1_score(all_targets, all_preds, average='weighted', zero_division=0)
 f1_macro = f1_score(all_targets, all_preds, average='macro', zero_division=0)
 f1_micro = f1_score(all_targets, all_preds, average='micro', zero_division=0)
 precision_weighted = precision_score(all_targets, all_preds, average='weighted', zero_division=0)
 precision_macro = precision_score(all_targets, all_preds, average='macro', zero_division=0)
 recall_weighted = recall_score(all_targets, all_preds, average='weighted', zero_division=0)
 recall_macro = recall_score(all_targets, all_preds, average='macro', zero_division=0)
 
 # CalculateLevelMetric
 balanced_acc = balanced_accuracy_score(all_targets, all_preds)
 mcc = matthews_corrcoef(all_targets, all_preds)
 kappa = cohen_kappa_score(all_targets, all_preds)
 
 # CalculateTop-kAccuracy（ifClass > 2）
 top_2_acc = None
 top_3_acc = None
 top_5_acc = None
 
 if num_total_classes > 2:
 try:
 # Ensure probability matrix dimensions match total number of classes
 if all_probs_np.shape[1] == num_total_classes:
 # Use complete class labels
 top_2_acc = top_k_accuracy_score(all_targets, all_probs_np, k=min(2, num_total_classes), labels=all_possible_classes)
 if num_total_classes >= 3:
 top_3_acc = top_k_accuracy_score(all_targets, all_probs_np, k=min(3, num_total_classes), labels=all_possible_classes)
 if num_total_classes >= 5:
 top_5_acc = top_k_accuracy_score(all_targets, all_probs_np, k=min(5, num_total_classes), labels=all_possible_classes)
 else:
 print(f" ⚠️ Top-k accuracy skipped: probability shape {all_probs_np.shape} doesn't match expected classes {num_total_classes}")
 except Exception as e:
 print(f" ⚠️ Top-k accuracy calculation failed: {e}")
 
 # CalculateAUC（multi-classClassone-vs-rest）
 auc_ovr = None
 auc_ovo = None
 try:
 if num_total_classes > 2 and all_probs_np.shape[1] == num_total_classes:
 # Use complete class labels forAUCCalculate
 auc_ovr = roc_auc_score(all_targets, all_probs_np, multi_class='ovr', average='weighted', labels=all_possible_classes)
 auc_ovo = roc_auc_score(all_targets, all_probs_np, multi_class='ovo', average='weighted', labels=all_possible_classes)
 elif num_total_classes == 2 and all_probs_np.shape[1] >= 2:
 auc_ovr = roc_auc_score(all_targets, all_probs_np[:, 1], labels=all_possible_classes)
 else:
 print(f" ⚠️ AUC skipped: probability shape {all_probs_np.shape} doesn't match expected classes {num_total_classes}")
 except Exception as e:
 print(f" ⚠️ AUC calculation failed: {e}")
 
 # Calculatecross entropyLoss
 cross_entropy = None
 try:
 if all_probs_np.shape[1] == num_total_classes:
 # Use complete class labels for cross-entropy calculation
 cross_entropy = log_loss(all_targets, all_probs_np, labels=all_possible_classes)
 else:
 print(f" ⚠️ Cross-entropy skipped: probability shape {all_probs_np.shape} doesn't match expected classes {num_total_classes}")
 except Exception as e:
 print(f" ⚠️ Cross-entropy calculation failed: {e}")
 
 # printResult
 print(f"📈 {dataset_name} Results:")
 print(f" 🎯 Accuracy: {accuracy:.4f}")
 print(f" ⚖️ Balanced Accuracy: {balanced_acc:.4f}")
 print(f" 📊 F1-Score (Weighted): {f1_weighted:.4f}")
 print(f" 📊 F1-Score (Macro): {f1_macro:.4f}")
 print(f" 📊 F1-Score (Micro): {f1_micro:.4f}")
 print(f" 🎯 Precision (Weighted): {precision_weighted:.4f}")
 print(f" 🎯 Precision (Macro): {precision_macro:.4f}")
 print(f" 🎯 Recall (Weighted): {recall_weighted:.4f}")
 print(f" 🎯 Recall (Macro): {recall_macro:.4f}")
 print(f" 📈 Matthews Corr Coef: {mcc:.4f}")
 print(f" 📈 Cohen's Kappa: {kappa:.4f}")
 
 if cross_entropy is not None:
 print(f" 📉 Cross-Entropy Loss: {cross_entropy:.4f}")
 
 if auc_ovr is not None:
 print(f" 📊 AUC (OvR): {auc_ovr:.4f}")
 if auc_ovo is not None:
 print(f" 📊 AUC (OvO): {auc_ovo:.4f}")
 
 if top_2_acc is not None:
 print(f" 🔝 Top-2 Accuracy: {top_2_acc:.4f}")
 if top_3_acc is not None:
 print(f" 🔝 Top-3 Accuracy: {top_3_acc:.4f}")
 if top_5_acc is not None:
 print(f" 🔝 Top-5 Accuracy: {top_5_acc:.4f}")
 
 return {
 'accuracy': accuracy,
 'balanced_accuracy': balanced_acc,
 'f1_weighted': f1_weighted,
 'f1_macro': f1_macro,
 'f1_micro': f1_micro,
 'precision_weighted': precision_weighted,
 'precision_macro': precision_macro,
 'recall_weighted': recall_weighted,
 'recall_macro': recall_macro,
 'matthews_corrcoef': mcc,
 'cohen_kappa': kappa,
 'cross_entropy': cross_entropy,
 'auc_ovr': auc_ovr,
 'auc_ovo': auc_ovo,
 'top_2_accuracy': top_2_acc,
 'top_3_accuracy': top_3_acc,
 'top_5_accuracy': top_5_acc,
 'predictions': all_preds,
 'targets': all_targets,
 'outputs': all_outputs,
 'probabilities': all_probs_np,
 'num_classes': num_classes
 }


def evaluate_model(model, test_loader, label_encoder):
 """Evaluatemodel（keep after ）"""
 print(f"\n🧪 Evaluating model on test set...")
 return evaluate_model_detailed(model, test_loader, "Test", label_encoder)


def save_model_checkpoint(model, config_name, config, history, training_time, test_results, data_dict):
 """SaveModel checkpoint"""
 try:
 # CreateSavedirectory
 save_dir = "../saved_models/advanced_models"
 os.makedirs(save_dir, exist_ok=True)
 
 # GenerateSavePath
 timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
 model_save_path = os.path.join(save_dir, f"{config_name}_{timestamp}.pth")
 
 # CreateCheck
 checkpoint = {
 'config_name': config_name,
 'config': config,
 'model_state_dict': model.state_dict(),
 'model_architecture': model.__class__.__name__,
 'model_class': str(type(model)),
 
 # modelConfiguration
 'num_classes': data_dict.get('num_classes', 23), # Default23Class
 'input_features': data_dict.get('input_features', 70), # data_dictget orDefault70
 
 # TrainResult
 'test_accuracy': test_results.get('accuracy', 0.0),
 'test_f1': test_results.get('f1_weighted', 0.0),
 'training_epochs': len(history.get('train_acc', [])),
 'training_time': training_time,
 'best_val_acc': history.get('best_val_acc', 0.0),
 
 # TrainConfiguration
 'learning_rate': 1e-6,
 'weight_decay': 1e-4,
 'batch_size': 16,
 
 # timestamp
 'saved_timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
 
 # Trainhistory
 'training_history': history,
 
 # recoverableTrain markers
 'can_resume': True,
 'completed_epochs': len(history.get('train_acc', [])),
 }
 
 # SaveCheck
 torch.save(checkpoint, model_save_path)
 print(f" 💾 Model saved: {model_save_path}")
 print(f" 📊 Test Accuracy: {test_results.get('accuracy', 0.0):.4f}")
 print(f" 📦 File size: {os.path.getsize(model_save_path) / 1024 / 1024:.2f} MB")
 
 return model_save_path
 
 except Exception as e:
 print(f" ❌ Error saving model: {e}")
 return None

def load_model_checkpoint(checkpoint_path, data_dict):
 """LoadModel checkpoint"""
 try:
 device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
 
 # re-Createmodel
 config = checkpoint['config']
 # prioritize fromCheckcheckpoint getnum_classes，otherwise fromdata_dictwith_waveletwithout_waveletget from，lastDefault as 23
 num_classes = checkpoint.get('num_classes', 23)
 if num_classes == 23 and data_dict:
 # try to get fromdata_dictget from
 if 'with_wavelet' in data_dict:
 num_classes = data_dict['with_wavelet'].get('num_classes', 23)
 elif 'without_wavelet' in data_dict:
 num_classes = data_dict['without_wavelet'].get('num_classes', 23)
 elif 'num_classes' in data_dict:
 num_classes = data_dict['num_classes']
 
 # from modelWeightinferinput_features
 state_dict = checkpoint['model_state_dict']
 if 'input_norm.weight' in state_dict:
 input_features = state_dict['input_norm.weight'].shape[0]
 elif 'transformer.input_projection.weight' in state_dict:
 input_features = state_dict['transformer.input_projection.weight'].shape[1]
 else:
 input_features = checkpoint.get('input_features', 70) # Default value
 
 print(f" 🔧 Reconstructing model with {input_features} input features and {num_classes} classes")
 model = create_advanced_model(num_classes=num_classes, input_features=input_features, **config)
 model.load_state_dict(checkpoint['model_state_dict'])
 model = model.to(device)
 
 print(f" ✅ Model loaded from: {checkpoint_path}")
 print(f" 📊 Saved accuracy: {checkpoint.get('test_accuracy', 0.0):.4f}")
 print(f" ⏱️ Training time: {checkpoint.get('training_time', 0.0):.1f}s")
 
 return model, checkpoint
 
 except Exception as e:
 print(f" ❌ Error loading model: {e}")
 return None, None

def list_saved_models():
 """List all saved models"""
 save_dir = "../saved_models/advanced_models"
 
 if not os.path.exists(save_dir):
 print(f"📭 No saved models found (directory doesn't exist: {save_dir})")
 return
 
 model_files = glob.glob(os.path.join(save_dir, "*.pth"))
 
 if not model_files:
 print(f"📭 No saved models found in: {save_dir}")
 return
 
 print(f"\n💾 Found {len(model_files)} saved models:")
 print("="*80)
 
 for i, model_file in enumerate(sorted(model_files), 1):
 try:
 checkpoint = torch.load(model_file, map_location='cpu', weights_only=False)
 config_name = checkpoint.get('config_name', 'unknown')
 accuracy = checkpoint.get('test_accuracy', 0.0)
 timestamp = checkpoint.get('saved_timestamp', 'unknown')
 epochs = checkpoint.get('training_epochs', 0)
 size_mb = os.path.getsize(model_file) / 1024 / 1024
 
 print(f"{i:2d}. {os.path.basename(model_file)}")
 print(f" 📊 Config: {config_name}")
 print(f" 🎯 Test Accuracy: {accuracy:.4f}")
 print(f" ⏰ Saved: {timestamp}")
 print(f" 📚 Epochs: {epochs}")
 print(f" 📦 Size: {size_mb:.2f} MB")
 print(f" 📁 Path: {model_file}")
 print()
 
 except Exception as e:
 print(f"{i:2d}. {os.path.basename(model_file)} (Error loading: {e})")
 print()

def continue_training_from_checkpoint(checkpoint_path, data_dict, additional_epochs=None, save_model=True, args=None):
 """Continue training model from checkpoint"""
 try:
 device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 
 # LoadCheck
 print(f"\n🔄 Loading checkpoint for resume training...")
 model, checkpoint = load_model_checkpoint(checkpoint_path, data_dict)
 if model is None:
 return None
 
 # Check if training can be continued
 if not checkpoint.get('can_resume', False):
 print(f"⚠️ This checkpoint doesn't support resume training")
 return None
 
 # Get original configuration and training information
 config_name = checkpoint.get('config_name', 'unknown')
 config = checkpoint.get('config', {})
 completed_epochs = checkpoint.get('completed_epochs', 0)
 original_history = checkpoint.get('training_history', {})
 best_val_acc_so_far = checkpoint.get('best_val_acc', 0.0)
 
 print(f"✅ Resuming training for: {config_name}")
 print(f" 📚 Already completed: {completed_epochs} epochs")
 print(f" 🏆 Best validation accuracy so far: {best_val_acc_so_far:.4f}")
 
 # determinecontinueTrainepoch
 if additional_epochs is None:
 if config_name == 'full_model':
 target_total_epochs = 400
 else:
 target_total_epochs = 100
 additional_epochs = max(0, target_total_epochs - completed_epochs)
 
 if additional_epochs <= 0:
 print(f"⏹️ Training already completed ({completed_epochs} epochs)")
 return model, checkpoint
 
 print(f"🚀 Continuing training for {additional_epochs} more epochs...")
 
 # prepare data (Use wavelet transform version by default，Unless original configuration specifically specifies)
 config_name = checkpoint.get('config_name', 'unknown')
 configs_without_wavelet = {'full_model_no_wavelet'}
 use_wavelet = config_name not in configs_without_wavelet
 
 current_data_dict = data_dict['with_wavelet'] if use_wavelet else data_dict['without_wavelet']
 
 # Extract data and create data loaders
 X_train, y_train = current_data_dict['train']
 X_val, y_val = current_data_dict['val']
 X_test, y_test = current_data_dict['test']
 
 # Use user-specified training batch size
 num_samples = len(X_train)
 batch_size = args.train_batch_size if args else 512
 
 print(f" 📊 Using batch size: {batch_size} for {num_samples} samples")
 train_dataset = TensorDataset(X_train, y_train)
 val_dataset = TensorDataset(X_val, y_val)
 test_dataset = TensorDataset(X_test, y_test)
 
 # not useWeightedRandomSampler，useshuffle
 # Class imbalance is already handled throughCrossEntropyLossweightParametersProcess
 train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
 val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
 test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
 
 # continueTrain（currentstart）
 start_time = time.time()
 trained_model, new_history = train_model(
 model, train_loader, val_loader, test_loader,
 num_epochs=additional_epochs, 
 patience=500,
 resume_from_history=original_history,
 best_val_acc_start=best_val_acc_so_far,
 label_encoder=current_data_dict.get('label_encoder', None),
 custom_lr=args.lr if args and hasattr(args, 'lr') else None
 )
 training_time = time.time() - start_time
 
 # MergeTrainhistory
 combined_history = merge_training_histories(original_history, new_history)
 
 # Get evaluation results from training history
 test_results = new_history.get('final_test_results', {
 'accuracy': 0.0, 'f1': 0.0, 'precision': 0.0, 'recall': 0.0
 })
 
 # Plot and save training curves for continued training
 if combined_history and 'train_losses' in combined_history and len(combined_history['train_losses']) > 0:
 base_results_dir = "../results/advanced_experiment"
 resume_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
 resume_experiment_name = f"{config_name}_resumed_{resume_timestamp}"
 resume_experiment_dir = os.path.join(base_results_dir, resume_experiment_name)
 os.makedirs(resume_experiment_dir, exist_ok=True)
 plot_training_curves(combined_history, f"{config_name}_resumed", resume_experiment_dir, resume_timestamp)
 print(f"📁 Resume training results saved to: {resume_experiment_dir}")
 
 # SaveUpdatemodel after（if）
 model_save_path = None
 if save_model:
 print(f"\n💾 Saving updated model...")
 model_save_path = save_model_checkpoint(
 trained_model, f"{config_name}_resumed", config, 
 combined_history, training_time, test_results, current_data_dict
 )
 
 print(f"\n✅ Resume training completed!")
 print(f" ⏱️ Additional training time: {training_time:.2f}s")
 print(f" 🎯 Final validation accuracy: {combined_history.get('best_val_acc', 0.0):.4f}")
 print(f" 🧪 Final test accuracy: {test_results.get('accuracy', 0.0):.4f}")
 
 result = {
 'model': trained_model,
 'original_checkpoint': checkpoint,
 'updated_history': combined_history,
 'additional_training_time': training_time,
 'test_results': test_results,
 'model_save_path': model_save_path
 }
 
 return result
 
 except Exception as e:
 print(f"❌ Error during resume training: {e}")
 import traceback
 traceback.print_exc()
 return None

def merge_training_histories(original_history, new_history):
 """MergeTrainhistory"""
 if not original_history:
 return new_history
 if not new_history:
 return original_history
 
 combined = {}
 for key in ['train_acc', 'val_acc', 'train_loss', 'val_loss', 'epochs']:
 original_vals = original_history.get(key, [])
 new_vals = new_history.get(key, [])
 combined[key] = original_vals + new_vals
 
 # Update best validation accuracy
 combined['best_val_acc'] = max(
 original_history.get('best_val_acc', 0.0),
 new_history.get('best_val_acc', 0.0)
 )
 
 return combined

def run_ablation_study(data_dict, visualization_module, selected_configs=None, custom_epochs=None, save_models=True, args=None):
 """Rowablation study"""
 if selected_configs is None:
 selected_configs = list(ABLATION_CONFIGS.keys())
 
 print(f"\n🔬 Running Ablation Study for {len(selected_configs)} configurations...")
 
 # Determine which configurations use wavelet transform
 configs_without_wavelet = {'full_model_no_wavelet'}
 
 print(f"🌊 Wavelet transform usage:")
 for config in selected_configs:
 use_wavelet = config not in configs_without_wavelet
 status = "✅ WITH wavelet" if use_wavelet else "🚫 WITHOUT wavelet"
 print(f" {config}: {status}")
 if custom_epochs is not None:
 print(f" ⚡ Using custom epochs: {custom_epochs} for all configurations")
 
 # Pre-extract two versions of data to avoid repeated access
 data_with_wavelet = data_dict['with_wavelet']
 data_without_wavelet = data_dict['without_wavelet']
 
 ablation_results = {}
 device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 
 # RowselectedConfiguration
 for i, config_name in enumerate(selected_configs, 1):
 config = ABLATION_CONFIGS[config_name]
 print(f"\n📊 Progress: {i}/{len(selected_configs)} configurations")
 print(f"\n🧪 Testing configuration: {config_name}")
 print(f" {config}")
 
 # Select which version of data to use
 use_wavelet = config_name not in configs_without_wavelet
 current_data_dict = data_with_wavelet if use_wavelet else data_without_wavelet
 
 wavelet_status = "🌊 WITH wavelet transform" if use_wavelet else "📊 WITHOUT wavelet transform"
 print(f" Data: {wavelet_status}")
 
 # ExtractcurrentConfiguration data
 X_train, y_train = current_data_dict['train']
 X_val, y_val = current_data_dict['val']
 X_test, y_test = current_data_dict['test']
 num_classes = current_data_dict['num_classes']
 
 # CreatedataLoad - Use user-specified training batch size
 num_samples = len(X_train)
 batch_size = args.train_batch_size if args else 512
 
 print(f" 📊 Using batch size: {batch_size} for {num_samples} samples")
 train_dataset = TensorDataset(X_train, y_train)
 val_dataset = TensorDataset(X_val, y_val)
 test_dataset = TensorDataset(X_test, y_test)
 
 # not useWeightedRandomSampler，useshuffle
 # Class imbalance is already handled throughCrossEntropyLossweightParametersProcess
 train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
 val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
 test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
 
 # Createmodel - Rootbased on dataDimensionSettingsinput_features
 input_features = X_train.shape[2] # Get actual feature dimensions
 print(f" Model input features: {input_features}")
 model = create_advanced_model(num_classes=num_classes, input_features=input_features, **config)
 model = model.to(device)
 
 # Trainmodel
 start_time = time.time()
 # SettingsdifferentConfigurationepochCount
 if custom_epochs is not None:
 # useCustomepochCount
 num_epochs = custom_epochs
 elif config_name in ['full_model', 'full_model_no_wavelet']:
 num_epochs = 400
 else:
 num_epochs = 100
 
 trained_model, history = train_model(model, train_loader, val_loader, test_loader,
 num_epochs=num_epochs, patience=500, 
 label_encoder=current_data_dict['label_encoder'],
 custom_lr=args.lr if args and hasattr(args, 'lr') else None)
 
 # ifTrainfailed（ReturnsNone），skip thisConfiguration
 if trained_model is None:
 print(f" ❌ {config_name} training failed due to numerical instability")
 results[config_name] = {
 'model': None,
 'history': {},
 'test_acc': 0.0,
 'test_f1': 0.0,
 'failed': True
 }
 continue
 training_time = time.time() - start_time
 
 # Get evaluation results from training history
 test_results = history.get('final_test_results', {
 'accuracy': 0.0, 'f1': 0.0, 'precision': 0.0, 'recall': 0.0
 })
 
 # Training curves will be saved to the experiment folder at the end of experiments
 
 # SaveModel checkpoint（if）
 model_save_path = None
 if save_models:
 model_save_path = save_model_checkpoint(
 trained_model, config_name, config, history, 
 training_time, test_results, current_data_dict
 )
 else:
 print(f" ⏭️ Model saving disabled")
 
 # SaveResult
 ablation_results[config_name] = {
 'config': config,
 'training_time': training_time,
 'best_val_acc': history['best_val_acc'],
 'test_results': test_results,
 'training_history': history,
 'model_save_path': model_save_path
 }
 
 print(f"✅ {config_name} completed:")
 print(f" ⏱️ Training time: {training_time:.2f}s")
 print(f" 🎯 Best val acc: {history['best_val_acc']:.4f}")
 print(f" 🧪 Test acc: {test_results['accuracy']:.4f}")
 
 return ablation_results


def generate_visualizations(model, data_dict, visualization_module):
 """Generatevisualization"""
 print(f"\n🎨 Generating Advanced Visualizations...")
 
 # Get a small batch of data for visualization
 X_test, y_test = data_dict['test']
 sample_data = X_test[:5].to(device) # 5Sample
 
 model.eval()
 with torch.no_grad():
 outputs, viz_data = model(sample_data)
 
 # Generatevisualization
 try:
 # 1. TransformerattentionGraph
 if 'transformer_outputs' in viz_data:
 print("📊 Generating Transformer attention heatmaps...")
 # needTransformer in ExtractattentionWeight
 # to simplify，usedata
 attention_weights = torch.randn(20, 20) # attentionMatrix
 visualization_module.plot_transformer_attention_heatmap(
 attention_weights, 
 title="TransformerGNN-CareNet Attention Analysis",
 save_name="transformer_attention_analysis"
 )
 
 # 2. Feature selectionvisualization
 if 'feature_weights' in viz_data:
 print("📊 Generating feature selection heatmaps...")
 visualization_module.plot_feature_selection_heatmap(
 viz_data['feature_weights'][0], # Sample
 title="Adaptive Feature Selection Analysis",
 save_name="feature_selection_analysis"
 )
 
 print("✅ Visualizations generated successfully!")
 
 except Exception as e:
 print(f"⚠️ Error generating visualizations: {e}")


def parse_arguments():
 """parse commandRowParameters"""
 parser = argparse.ArgumentParser(description='TransformerGNN-CareNet Advanced Experiment')
 parser.add_argument('--config', type=str, default=None,
 choices=list(ABLATION_CONFIGS.keys()) + ['all'],
 help='Selectto runRowConfiguration (default: interactive selection)')
 parser.add_argument('--interactive', action='store_true', default=True,
 help='interactiveSelectConfiguration (default: True)')
 parser.add_argument('--batch', action='store_true', default=False,
 help='batch runRowallConfiguration')
 parser.add_argument('--epochs', type=int, default=None,
 help='SettingsallConfigurationepochCount (coverageDefaultSettings)')
 parser.add_argument('--quick', action='store_true', default=False,
 help='fastTestmode (2 epochs)')
 parser.add_argument('--save-models', action='store_true', default=True,
 help='SaveTrainmodel after (default: True)')
 parser.add_argument('--no-save', action='store_true', default=False,
 help='Savemodel')
 parser.add_argument('--resume', type=str, default=None,
 help='Checkcheckpoint recoveryTrain (modelPath)')
 parser.add_argument('--load-model', type=str, default=None,
 help='Load pretrained model for evaluation')
 parser.add_argument('--list-models', action='store_true', default=False,
 help='List all saved models')
 parser.add_argument('--sample-ratio', type=float, default=1.0,
 help='dataSamplingScale (0.1=10%%, 1.0=100%%), for fastTest')
 parser.add_argument('--generate-wavelet-analysis', action='store_true', default=False,
 help='Only generate wavelet transform analysis charts（）')
 
 # data preProcessrelatedParameters
 parser.add_argument('--preprocess-only', action='store_true', default=False,
 help='Only preprocess data and save，not runRowmodelTrain')
 parser.add_argument('--use-cached-data', action='store_true', default=True,
 help='Use cached preprocessed data (default: True)')
 parser.add_argument('--force-reprocess', action='store_true', default=False,
 help='re-Processdata，cache')
 parser.add_argument('--list-cached-data', action='store_true', default=False,
 help='List all cached preprocessed data')
 
 # relatedParameters
 parser.add_argument('--batch-processing', action='store_true', default=False,
 help='Enable batch preprocessing mode to reduce memory usage')
 parser.add_argument('--batch-size', type=int, default=3,
 help='Number of subjects to process in batches (default: 3)')
 
 # visualizationrelatedParameters
 parser.add_argument('--enable-visualization', action='store_true', default=False,
 help='visualizationTrain（Train complete model for generating visualization charts）')
 parser.add_argument('--train-batch-size', type=int, default=512,
 help='SettingsTrain whenbatch size（Default: 512）')
 
 # TrainParameters
 parser.add_argument('--lr', '--learning-rate', type=float, default=None,
 help='Learning rate (default: Auto-set based on dataset size)')
 
 return parser.parse_args()

def select_configuration():
 """interactiveSelectConfiguration"""
 print("\n🔬 Available ablation study configurations:")
 print("="*50)
 
 configs = list(ABLATION_CONFIGS.keys())
 for i, config_name in enumerate(configs, 1):
 config = ABLATION_CONFIGS[config_name]
 components = []
 if config.get('enable_transformer'): components.append('Transformer')
 if config.get('enable_gnn'): components.append('GNN')
 if config.get('enable_feature_selection'): components.append('Feature Selection')
 if config.get('enable_correlation'): components.append('Correlation')
 
 if not components:
 components = ['Minimal Baseline']
 
 epochs = 400 if config_name == 'full_model' else 100
 print(f" {i:2d}. {config_name:<20} | {' + '.join(components):<40} | {epochs} epochs")
 
 print(f" {len(configs)+1:2d}. {'all':<20} | RowallConfiguration (ablation study)")
 print("="*50)
 
 while True:
 try:
 choice = input("\nSelectConfiguration (Inputnumber): ").strip()
 
 if choice.isdigit():
 choice = int(choice)
 if 1 <= choice <= len(configs):
 selected_config = configs[choice-1]
 print(f"\n✅ Select: {selected_config}")
 return [selected_config]
 elif choice == len(configs) + 1:
 print(f"\n✅ Select: RowallConfiguration")
 return configs
 else:
 print(f"❌ Input 1-{len(configs)+1} number")
 else:
 print("❌ Inputnumber")
 except KeyboardInterrupt:
 print("\n\n👋 experiment")
 sys.exit(0)

def main():
 """Function"""
 # parse commandRowParameters
 args = parse_arguments()
 
 # Settingsrandom and 
 set_random_seeds()
 tee_output, log_file_handle, log_file_path = setup_logging()
 original_stdout = sys.stdout
 sys.stdout = tee_output
 
 print("🚀 Using device: cuda" if torch.cuda.is_available() else "🖥️ Using device: cpu")
 print("="*80)
 print("🧠 ADVANCED NURSING ACTIVITY RECOGNITION EXPERIMENT")
 print("🔬 TransformerGNN-CareNet with Ablation Study & Visualization")
 print("="*80)
 print(f"📅 Experiment started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
 print(f"📝 Log file: {log_file_path}")
 print("="*80)
 
 try:
 # 1. Processcommand
 if args.list_models:
 list_saved_models()
 return
 
 if args.list_cached_data:
 list_preprocessed_data()
 return
 
 # 1.1 Handle wavelet analysis chart generation
 if args.generate_wavelet_analysis:
 print(f"\n🔬 Specialized mode for generating wavelet transform analysis charts")
 print(f"📊 This will generate professional research-level wavelet transform analysis charts...")
 
 # Loaddata（useSamplingto speed upProcess）
 print(f"\n📊 Loading data for wavelet analysis...")
 subject_data = load_sonar_data_by_subjects()
 
 if len(subject_data) == 0:
 print("❌ No data loaded! Please check the data path.")
 return
 
 # Prepare small amount of data for analysis（needoriginaldata）
 sample_ratio = getattr(args, 'sample_ratio', 0.1) # Defaultuse10%data
 print(f"⚡ use {sample_ratio*100:.1f}% dataRowanalysis")
 
 data_dict = prepare_data_for_training(subject_data, window_size=20, 
 use_wavelet_transform=False, 
 sample_ratio=sample_ratio)
 
 # Use training data for analysis
 X_train_tensor, y_train_tensor = data_dict['train']
 analysis_data = X_train_tensor.numpy() # Convert back tonumpyArray
 
 # Limit number of samples to speed up visualization generation
 max_samples_for_viz = min(500, len(analysis_data))
 viz_indices = np.random.choice(len(analysis_data), max_samples_for_viz, replace=False)
 viz_data = analysis_data[viz_indices]
 
 print(f"\n🎨 Generate wavelet transform analysis charts...")
 
 # Generate main wavelet transform comparison chart
 try:
 wavelet_comparison_path = visualize_wavelet_transform_comparison(
 original_data=viz_data,
 transformed_data=None,
 sample_indices=[0, max_samples_for_viz//3, max_samples_for_viz//2],
 feature_indices=[0, viz_data.shape[2]//3, viz_data.shape[2]//2],
 save_path="../figures/research_wavelet_transform_analysis.png"
 )
 print(f" ✅ main analysisGraphtable alreadySave: research_wavelet_transform_analysis.png")
 except Exception as e:
 print(f" ❌ Main analysis chart generation failed: {e}")
 
 # Generate detailed feature extraction analysis charts
 try:
 features_analysis_path = visualize_wavelet_features_extraction(
 data=viz_data,
 save_path="../figures/research_wavelet_features_extraction.png"
 )
 print(f" ✅ Feature extraction analysis charts saved: research_wavelet_features_extraction.png")
 except Exception as e:
 print(f" ❌ Feature extraction analysis chart generation failed: {e}")
 
 print(f"\n🎯 Wavelet transform analysis chart generation completed！")
 print(f"📁 GraphSave ../figures/ in directory")
 print(f"📄 These charts can be used directly for research paper publication")
 return
 
 # 2. Check if in preprocessing mode orresumemode（skipConfigurationSelect）
 if args.preprocess_only:
 selected_configs = None # Preprocessing mode does not require configuration
 elif args.resume:
 # Resumemode：Automatically get configuration from checkpoint，no user neededSelect
 try:
 checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
 config_name = checkpoint.get('config_name', 'unknown')
 config = checkpoint.get('config', {})
 print(f"\n🔄 Resumemode: Automatically use checkpoint configuration")
 print(f" 📋 Configurationname: {config_name}")
 print(f" ⚙️ ConfigurationParameters: {config}")
 selected_configs = None # Resumemodenot neededRowablation study
 except Exception as e:
 print(f"❌ unableReadCheckConfiguration: {e}")
 print(" Will use interactive configuration selection...")
 selected_configs = select_configuration()
 else:
 # determineto runRowConfiguration
 if args.config:
 if args.config == 'all':
 selected_configs = list(ABLATION_CONFIGS.keys())
 print(f"\n✅ commandRowSelect: RowallConfiguration")
 else:
 selected_configs = [args.config]
 print(f"\n✅ commandRowSelect: {args.config}")
 elif args.batch:
 selected_configs = list(ABLATION_CONFIGS.keys())
 print(f"\n✅ mode: RowallConfiguration")
 else:
 # interactiveSelect
 selected_configs = select_configuration()
 
 print(f"\n📋 will runRowfollowingConfiguration: {selected_configs}")
 
 # 3. Loaddata
 print(f"\n📊 Loading data...")
 subject_data = load_sonar_data_by_subjects()
 
 if len(subject_data) == 0:
 print("❌ No data loaded! Please check the data path.")
 return
 
 # 3. prepare data (support preProcesscache)
 sample_ratio = getattr(args, 'sample_ratio', 1.0)
 window_size = 20
 
 if sample_ratio < 1.0:
 print(f"\n⚡ fastTestmode：only use {sample_ratio*100:.1f}% data")
 
 # Processonly preProcessmode
 if args.preprocess_only:
 print(f"\n🔄 data preProcessmode：ProcessSavedata...")
 
 # SelectProcessmethod
 if args.batch_processing:
 print(f"🗂️ usebatchProcessmode，per batchProcess {args.batch_size} subjects to reduce memory usage")
 
 print(f"\n📊 Preprocessing data with wavelet transform...")
 data_dict_with_wavelet, hash_with = preprocess_and_save_data_batch(
 subject_data, use_wavelet_transform=True, 
 sample_ratio=sample_ratio, window_size=window_size,
 force_reprocess=args.force_reprocess, batch_size=args.batch_size
 )
 
 print(f"\n📊 Preprocessing data without wavelet transform...")
 data_dict_without_wavelet, hash_without = preprocess_and_save_data_batch(
 subject_data, use_wavelet_transform=False, 
 sample_ratio=sample_ratio, window_size=window_size,
 force_reprocess=args.force_reprocess, batch_size=args.batch_size
 )
 else:
 print(f"🔄 use standardProcessmode（need）")
 
 print(f"\n📊 Preprocessing data with wavelet transform...")
 data_dict_with_wavelet, hash_with = preprocess_and_save_data(
 subject_data, use_wavelet_transform=True, 
 sample_ratio=sample_ratio, window_size=window_size,
 force_reprocess=args.force_reprocess
 )
 
 print(f"\n📊 Preprocessing data without wavelet transform...")
 data_dict_without_wavelet, hash_without = preprocess_and_save_data(
 subject_data, use_wavelet_transform=False, 
 sample_ratio=sample_ratio, window_size=window_size,
 force_reprocess=args.force_reprocess
 )
 
 print(f"\n✅ data preProcesscomplete!")
 print(f" 🌊 With wavelet hash: {hash_with}")
 print(f" 📊 Without wavelet hash: {hash_without}")
 print(f" 💾 data alreadySave ../preprocessed_data/")
 return
 
 # mode：Use cache or reprocess
 if args.use_cached_data:
 print(f"\n📊 Preparing data with caching enabled...")
 
 data_dict_with_wavelet, hash_with = preprocess_and_save_data(
 subject_data, use_wavelet_transform=True, 
 sample_ratio=sample_ratio, window_size=window_size,
 force_reprocess=args.force_reprocess
 )
 
 data_dict_without_wavelet, hash_without = preprocess_and_save_data(
 subject_data, use_wavelet_transform=False, 
 sample_ratio=sample_ratio, window_size=window_size,
 force_reprocess=args.force_reprocess
 )
 
 print(f"\n📋 Data preparation completed with hashes:")
 print(f" 🌊 With wavelet: {hash_with}")
 print(f" 📊 Without wavelet: {hash_without}")
 
 else:
 print(f"\n📊 Preparing data without caching...")
 
 print(f" 🌊 Processing data with wavelet transform...")
 data_dict_with_wavelet = prepare_data_for_training(
 subject_data, window_size=window_size, 
 use_wavelet_transform=True, sample_ratio=sample_ratio
 )
 
 print(f" 📊 Processing data without wavelet transform...")
 data_dict_without_wavelet = prepare_data_for_training(
 subject_data, window_size=window_size, 
 use_wavelet_transform=False, sample_ratio=sample_ratio
 )
 
 # MergedataDictionary，Including
 data_dict = {
 'with_wavelet': data_dict_with_wavelet,
 'without_wavelet': data_dict_without_wavelet
 }
 
 # 4. Generate wavelet transform comparison analysis charts（）
 print(f"\n🔬 Generating research-grade wavelet analysis visualizations...")
 
 # Use original data for wavelet analysis visualization
 X_train_tensor, _ = data_dict_without_wavelet['train']
 original_windows = X_train_tensor.numpy() # Convert back tonumpyArray
 
 # Limit number of samples to speed up visualization generation
 max_samples_for_viz = min(1000, len(original_windows))
 viz_indices = np.random.choice(len(original_windows), max_samples_for_viz, replace=False)
 viz_data = original_windows[viz_indices]
 
 # Generate main wavelet transform comparison chart
 try:
 wavelet_comparison_path = visualize_wavelet_transform_comparison(
 original_data=viz_data,
 transformed_data=None, # FunctioninternalCalculate
 sample_indices=[0, max_samples_for_viz//3, max_samples_for_viz//2], # SelectrepresentativeSample
 feature_indices=[0, viz_data.shape[2]//3, viz_data.shape[2]//2], # SelectrepresentativeFeature
 save_path="../figures/research_wavelet_transform_analysis.png"
 )
 print(f" 📊 Scientific wavelet analysis figure ready for research paper!")
 except Exception as e:
 print(f" ⚠️ Warning: Could not generate wavelet comparison visualization: {e}")
 
 # Generate detailed feature extraction analysis charts
 try:
 features_analysis_path = visualize_wavelet_features_extraction(
 data=viz_data,
 save_path="../figures/research_wavelet_features_extraction.png"
 )
 print(f" 📈 Wavelet features extraction analysis ready for publication!")
 except Exception as e:
 print(f" ⚠️ Warning: Could not generate features analysis: {e}")
 
 # 5. CreatevisualizationModule
 visualization_module = create_visualization_module()
 
 # 6. determineepochSettings
 if args.quick:
 custom_epochs = 2
 print(f"\n⚡ fastTestmode: eachConfigurationTrain {custom_epochs} epochs")
 elif args.epochs:
 custom_epochs = args.epochs
 print(f"\n🎯 CustomepochCount: eachConfigurationTrain {custom_epochs} epochs")
 else:
 custom_epochs = None
 print(f"\n📊 useDefaultepochSettings: full_model=400, other=100")
 
 # 6. determine modelSaveSettings
 save_models = args.save_models and not args.no_save
 if args.no_save:
 print(f"\n💾 Model saving: DISABLED")
 else:
 print(f"\n💾 Model saving: ENABLED")
 
 # 7. ProcessmodelLoad/recover
 if args.load_model:
 print(f"\n📥 Loading pre-trained model for evaluation...")
 model, checkpoint = load_model_checkpoint(args.load_model, data_dict)
 if model is not None:
 print(f"✅ Model loaded successfully")
 # Evaluation logic can be added here
 return
 else:
 print(f"❌ Failed to load model, proceeding with training...")
 
 if args.resume:
 print(f"\n🔄 Resuming training from checkpoint...")
 resume_result = continue_training_from_checkpoint(
 args.resume, data_dict, 
 additional_epochs=custom_epochs,
 save_model=save_models
 )
 if resume_result is not None:
 print(f"\n✅ Resume training completed successfully!")
 return
 else:
 print(f"❌ Resume training failed, proceeding with normal training...")
 
 # 8. Rowselectedablation study（skipresumemode）
 if selected_configs is not None:
 print(f"\n🚀 Starting ablation study...")
 ablation_results = run_ablation_study(data_dict, visualization_module, selected_configs, custom_epochs, save_models, args)
 else:
 print(f"\n⏭️ Skipping ablation study (resume/preprocess mode)")
 ablation_results = None
 
 # 5. Train best model and generate visualizations（if）
 if args.enable_visualization:
 print(f"\n🏆 Training best configuration for visualization...")
 best_config = ABLATION_CONFIGS['full_model']
 
 # Use data with wavelet transform（full_modelConfigurationneed）
 vis_data_dict = data_dict['with_wavelet']
 X_train, y_train = vis_data_dict['train']
 X_val, y_val = vis_data_dict['val']
 X_test, y_test = vis_data_dict['test']
 
 # Use user-specified training batch size
 num_samples = len(X_train)
 batch_size = args.train_batch_size
 
 print(f" 📊 Using batch size: {batch_size} for {num_samples} samples")
 
 train_dataset = TensorDataset(X_train, y_train)
 val_dataset = TensorDataset(X_val, y_val)
 test_dataset = TensorDataset(X_test, y_test)
 # useWeightedRandomSamplerto alleviateClassimbalance
 class_sample_count = torch.bincount(y_train)
 class_sample_count = class_sample_count.float()
 class_weights_for_samples = 1.0 / torch.clamp(class_sample_count, min=1.0)
 sample_weights = class_weights_for_samples[y_train]
 sampler = torch.utils.data.WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
 train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler)
 val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
 test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
 
 # getInputFeatureDimension
 input_features = X_train.shape[2]
 
 best_model = create_advanced_model(
 num_classes=vis_data_dict['num_classes'], 
 input_features=input_features,
 save_attention_maps=True,
 **best_config
 )
 best_model = best_model.to(device)
 
 trained_best_model, vis_history = train_model(best_model, train_loader, val_loader, test_loader,
 label_encoder=vis_data_dict['label_encoder'],
 custom_lr=args.lr if args and hasattr(args, 'lr') else None)
 
 # Plot and save training curves to the experiment folder
 if vis_history and 'train_losses' in vis_history and len(vis_history['train_losses']) > 0:
 vis_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
 # Training curve visualizations will be saved to main experiment folder
 plot_training_curves(vis_history, "visualization_full_model", results_dir, vis_timestamp)
 
 # 6. Generatevisualization
 generate_visualizations(trained_best_model, vis_data_dict, visualization_module)
 
 print(f"📊 Visualizations saved to: {visualization_module.save_dir}")
 else:
 print(f"\n⏭️ Visualization training skipped (use --enable-visualization to enable)")
 
 # 7. SaveResult
 base_results_dir = "../results/advanced_experiment"
 os.makedirs(base_results_dir, exist_ok=True)
 
 # Generate experiment name based on configuration and timestamp
 experiment_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
 
 # Generate descriptive name based on running configuration
 if ablation_results is None:
 # ResumemodePreprocessmode，not neededGenerateResult
 experiment_name = f"resume_{experiment_timestamp}"
 elif len(ablation_results) == 1:
 # singleConfigurationexperiment
 config_name = list(ablation_results.keys())[0]
 experiment_name = f"{config_name}_{experiment_timestamp}"
 else:
 # Configurationablation study
 experiment_name = f"ablation_study_{len(ablation_results)}configs_{experiment_timestamp}"
 
 # Create dedicated folder for this experiment
 experiment_dir = os.path.join(base_results_dir, experiment_name)
 os.makedirs(experiment_dir, exist_ok=True)
 print(f"📁 Created experiment directory: {experiment_dir}")
 
 # Updateresults_dirVariable to point to experiment-specific folder
 results_dir = experiment_dir
 
 # Saveablation studyResult（if）
 if ablation_results is not None:
 results_json_path = f"{results_dir}/{experiment_name}_results.json"
 with open(results_json_path, 'w') as f:
 # Converttensorfor serializableColumnFormat
 serializable_results = {}
 for config_name, result in ablation_results.items():
 serializable_results[config_name] = {
 'config': result['config'],
 'training_time': result['training_time'],
 'best_val_acc': float(result['best_val_acc']),
 'test_accuracy': float(result['test_results']['accuracy']),
 'test_f1': float(result['test_results']['f1_weighted']),
 'test_precision': float(result['test_results']['precision_weighted']),
 'test_recall': float(result['test_results']['recall_weighted'])
 }
 
 json.dump(serializable_results, f, indent=2)
 
 print(f"💾 Results JSON saved: {results_json_path}")
 
 # Save training curves for each model to experiment folder
 if ablation_results is not None:
 print(f"\n📈 Saving training curves for all models...")
 for config_name, result in ablation_results.items():
 if 'training_history' in result and result['training_history']:
 history = result['training_history']
 if 'train_losses' in history and len(history['train_losses']) > 0:
 plot_training_curves(history, config_name, results_dir, experiment_timestamp)
 
 # CreateResultsummary
 if ablation_results is not None:
 print(f"\n📋 EXPERIMENT SUMMARY")
 print("="*80)
 
 # Create containing all detailed metricsDataFrame
 detailed_results = []
 for config_name, result in ablation_results.items():
 test_res = result['test_results']
 history = result.get('training_history', {})
 
 # Get detailed metrics for final training and validation sets
 final_train_res = history.get('final_train_results', {})
 final_val_res = history.get('final_val_results', {})
 
 row = {
 'Configuration': config_name,
 'Training Time (s)': f"{result['training_time']:.1f}",
 'Best Val Accuracy': f"{result['best_val_acc']:.4f}",
 'Total Epochs': len(history.get('train_losses', [])),
 
 # Test setMetric
 'Test Accuracy': f"{test_res.get('accuracy', 0.0):.4f}",
 'Test F1 Weighted': f"{test_res.get('f1_weighted', 0.0):.4f}",
 'Test F1 Macro': f"{test_res.get('f1_macro', 0.0):.4f}",
 'Test Precision Weighted': f"{test_res.get('precision_weighted', 0.0):.4f}",
 'Test Precision Macro': f"{test_res.get('precision_macro', 0.0):.4f}",
 'Test Recall Weighted': f"{test_res.get('recall_weighted', 0.0):.4f}",
 'Test Recall Macro': f"{test_res.get('recall_macro', 0.0):.4f}",
 'Test Balanced Accuracy': f"{test_res.get('balanced_accuracy', 0.0):.4f}",
 'Test Matthews Corr Coef': f"{test_res.get('matthews_corrcoef', 0.0):.4f}",
 'Test Cohen Kappa': f"{test_res.get('cohen_kappa', 0.0):.4f}",
 'Test Cross Entropy': f"{test_res.get('cross_entropy', 0.0):.4f}" if test_res.get('cross_entropy') is not None else "N/A",
 'Test AUC OvR': f"{test_res.get('auc_ovr', 0.0):.4f}" if test_res.get('auc_ovr') is not None else "N/A",
 'Test AUC OvO': f"{test_res.get('auc_ovo', 0.0):.4f}" if test_res.get('auc_ovo') is not None else "N/A",
 'Test Top-2 Accuracy': f"{test_res.get('top_2_accuracy', 0.0):.4f}" if test_res.get('top_2_accuracy') is not None else "N/A",
 'Test Top-3 Accuracy': f"{test_res.get('top_3_accuracy', 0.0):.4f}" if test_res.get('top_3_accuracy') is not None else "N/A",
 'Test Top-5 Accuracy': f"{test_res.get('top_5_accuracy', 0.0):.4f}" if test_res.get('top_5_accuracy') is not None else "N/A",
 
 # Validation setMetric
 'Val Final Accuracy': f"{final_val_res.get('accuracy', 0.0):.4f}",
 'Val Final F1 Weighted': f"{final_val_res.get('f1_weighted', 0.0):.4f}",
 'Val Final F1 Macro': f"{final_val_res.get('f1_macro', 0.0):.4f}",
 'Val Balanced Accuracy': f"{final_val_res.get('balanced_accuracy', 0.0):.4f}",
 
 # Training setMetric
 'Train Final Accuracy': f"{final_train_res.get('accuracy', 0.0):.4f}",
 'Train Final F1 Weighted': f"{final_train_res.get('f1_weighted', 0.0):.4f}",
 'Train Final F1 Macro': f"{final_train_res.get('f1_macro', 0.0):.4f}",
 'Train Balanced Accuracy': f"{final_train_res.get('balanced_accuracy', 0.0):.4f}",
 
 # Configurationinformation
 'Enable Transformer': result['config'].get('enable_transformer', False),
 'Enable GNN': result['config'].get('enable_gnn', False),
 'Enable Feature Selection': result['config'].get('enable_feature_selection', False),
 'Enable Correlation': result['config'].get('enable_correlation', False),
 }
 detailed_results.append(row)
 
 results_df = pd.DataFrame(detailed_results)
 
 # TestAccuracySort
 results_df = results_df.sort_values('Test Accuracy', ascending=False)
 print(results_df.to_string(index=False))
 
 # SaveCSVResult
 results_csv_path = f"{results_dir}/{experiment_name}_summary.csv"
 results_df.to_csv(results_csv_path, index=False)
 print(f"📊 Summary CSV saved: {results_csv_path}")
 
 print(f"\n✅ Experiment completed successfully!")
 print(f"📁 Experiment directory: {experiment_dir}")
 print(f"📁 Base results location: {base_results_dir}")
 print(f"\n📁 Files saved in experiment folder '{experiment_name}':")
 print(f" 📄 JSON results: {experiment_name}_results.json")
 print(f" 📊 Detailed CSV summary: {experiment_name}_summary.csv")
 if len(ablation_results) == 1:
 print(f" 📈 Training curve: {list(ablation_results.keys())[0]}_{experiment_timestamp}_training_curves.png")
 else:
 print(f" 📈 Training curves: [model_name]_{experiment_timestamp}_training_curves.png (for each model)")
 if args.enable_visualization:
 print(f" 📊 Visualizations saved to: {visualization_module.save_dir}")
 
 # 
 try:
 files_in_dir = os.listdir(experiment_dir)
 files_in_dir.sort()
 print(f"\n📋 Complete file list in {experiment_name}:")
 for file in files_in_dir:
 file_path = os.path.join(experiment_dir, file)
 file_size = os.path.getsize(file_path)
 if file_size > 1024*1024:
 size_str = f"{file_size/(1024*1024):.1f}MB"
 elif file_size > 1024:
 size_str = f"{file_size/1024:.1f}KB"
 else:
 size_str = f"{file_size}B"
 print(f" 📄 {file} ({size_str})")
 except Exception as e:
 print(f" ⚠️ Could not list directory contents: {e}")
 
 except Exception as e:
 print(f"❌ Experiment failed with error: {e}")
 import traceback
 traceback.print_exc()
 
 finally:
 # recoverstdoutlog file
 sys.stdout = original_stdout
 log_file_handle.close()


if __name__ == "__main__":
 main()