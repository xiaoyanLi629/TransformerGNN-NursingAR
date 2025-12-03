"""
Advanced Visualization Module for TransformerGNN-CareNet
Specialized for generating various heatmaps and visualization analyses for research papers
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from typing import Dict, List, Tuple, Optional
import warnings

warnings.filterwarnings('ignore')

# Set font and style
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
sns.set_palette("husl")


class AdvancedVisualizationModule:
    """Advanced Visualization Module"""
    
    def __init__(self, 
                 save_dir: str = '../results/advanced_visualizations',
                 dpi: int = 300,
                 figsize: Tuple[int, int] = (12, 8)):
        
        self.save_dir = save_dir
        self.dpi = dpi
        self.figsize = figsize
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        
        # Sensor position labels
        self.sensor_labels = [
            'Head/Chest', 'Left Hand', 'Right Hand', 'Waist', 'Legs'
        ]
    
    def plot_transformer_attention_heatmap(self, 
                                         attention_weights: torch.Tensor,
                                         title: str = "Transformer Attention Heatmap",
                                         save_name: str = "transformer_attention") -> None:
        """Plot Transformer attention heatmap"""
        
        if attention_weights.dim() == 3:
            attention = attention_weights.mean(dim=0).cpu().numpy()
        else:
            attention = attention_weights.cpu().numpy()
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'{title} - Temporal Dependencies', fontsize=16, fontweight='bold')
        
        # 1. Overall attention heatmap
        ax1 = axes[0, 0]
        im1 = ax1.imshow(attention, cmap='viridis', aspect='auto')
        ax1.set_title('Complete Attention Matrix', fontweight='bold')
        ax1.set_xlabel('Key Position (Time Step)')
        ax1.set_ylabel('Query Position (Time Step)')
        plt.colorbar(im1, ax=ax1)
        
        # 2. Attention distribution statistics
        ax2 = axes[0, 1]
        attention_mean = attention.mean(axis=0)
        ax2.plot(attention_mean, linewidth=2, label='Mean Attention')
        ax2.set_title('Attention Score Distribution', fontweight='bold')
        ax2.set_xlabel('Time Step')
        ax2.set_ylabel('Average Attention Score')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Diagonal attention pattern
        ax3 = axes[1, 0]
        diagonal_values = np.diag(attention)
        ax3.bar(range(len(diagonal_values)), diagonal_values, alpha=0.8)
        ax3.set_title('Self-Attention (Diagonal Values)', fontweight='bold')
        ax3.set_xlabel('Time Step')
        ax3.set_ylabel('Self-Attention Score')
        ax3.grid(True, alpha=0.3)
        
        # 4. Attention concentration analysis
        ax4 = axes[1, 1]
        attention_entropy = []
        for i in range(attention.shape[0]):
            row = attention[i] + 1e-8
            entropy = -np.sum(row * np.log(row))
            attention_entropy.append(entropy)
        
        ax4.plot(attention_entropy, marker='o', linewidth=2)
        ax4.set_title('Attention Entropy (Focus Degree)', fontweight='bold')
        ax4.set_xlabel('Query Position')
        ax4.set_ylabel('Entropy')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/{save_name}.png', dpi=self.dpi, bbox_inches='tight')
        plt.savefig(f'{self.save_dir}/{save_name}.pdf', bbox_inches='tight')
        plt.show()
    
    def plot_feature_selection_heatmap(self,
                                     feature_weights: torch.Tensor,
                                     title: str = "Feature Selection Analysis",
                                     save_name: str = "feature_selection") -> None:
        """Plot feature selection analysis heatmap"""
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'{title} - Adaptive Feature Selection', fontsize=16, fontweight='bold')
        
        feature_weights_np = feature_weights.cpu().numpy()
        
        # 1. Feature importance weight distribution
        ax1 = axes[0, 0]
        sorted_indices = np.argsort(feature_weights_np)[::-1]
        sorted_weights = feature_weights_np[sorted_indices]
        
        ax1.bar(range(len(sorted_weights)), sorted_weights, alpha=0.8)
        ax1.set_title('Feature Importance Ranking', fontweight='bold')
        ax1.set_xlabel('Feature Index (Sorted)')
        ax1.set_ylabel('Importance Weight')
        ax1.grid(True, alpha=0.3)
        
        # 2. Feature importance grouped by sensor
        ax2 = axes[0, 1]
        features_per_sensor = len(feature_weights_np) // len(self.sensor_labels)
        sensor_importance = []
        
        for i in range(len(self.sensor_labels)):
            start_idx = i * features_per_sensor
            end_idx = (i + 1) * features_per_sensor
            sensor_weight = feature_weights_np[start_idx:end_idx].mean()
            sensor_importance.append(sensor_weight)
        
        ax2.bar(range(len(self.sensor_labels)), sensor_importance, alpha=0.8)
        ax2.set_title('Sensor-wise Feature Importance', fontweight='bold')
        ax2.set_xlabel('Sensor')
        ax2.set_ylabel('Average Importance Weight')
        ax2.set_xticks(range(len(self.sensor_labels)))
        ax2.set_xticklabels([f'S{i}' for i in range(len(self.sensor_labels))])
        ax2.grid(True, alpha=0.3)
        
        # 3. Weight distribution histogram
        ax3 = axes[1, 0]
        ax3.hist(feature_weights_np, bins=30, alpha=0.7, edgecolor='black')
        ax3.axvline(feature_weights_np.mean(), color='red', linestyle='--', 
                   label=f'Mean: {feature_weights_np.mean():.3f}')
        ax3.set_title('Feature Weight Distribution', fontweight='bold')
        ax3.set_xlabel('Weight Value')
        ax3.set_ylabel('Frequency')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Feature importance heatmap
        ax4 = axes[1, 1]
        weights_2d = feature_weights_np.reshape(-1, 1)
        im4 = ax4.imshow(weights_2d, cmap='viridis', aspect='auto')
        ax4.set_title('Feature Weights Heatmap', fontweight='bold')
        ax4.set_xlabel('Weight Dimension')
        ax4.set_ylabel('Feature Index')
        plt.colorbar(im4, ax=ax4)
        
        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/{save_name}.png', dpi=self.dpi, bbox_inches='tight')
        plt.savefig(f'{self.save_dir}/{save_name}.pdf', bbox_inches='tight')
        plt.show()


def create_visualization_module(save_dir: str = '../results/advanced_visualizations') -> AdvancedVisualizationModule:
    """Factory function to create visualization module"""
    return AdvancedVisualizationModule(save_dir=save_dir)