"""
Advanced Hybrid Model: TransformerGNN-CareNet
Advanced nursing activity recognition model fusing Transformer temporal modeling and Graph Neural Network spatial modeling

Features:
1. Human Body Structure Graph Neural Network
2. Transformer for Time Series
3. Spatio-Temporal Fusion
4. Ablation Study Framework
5. Advanced Visualization & Heatmaps
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Union
import math
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool
from torch_geometric.data import Data, Batch
import warnings

warnings.filterwarnings('ignore')


class PositionalEncoding(nn.Module):
 """Positional encoding for Transformer"""
 
 def __init__(self, d_model: int, dropout: float = 0.0, max_len: int = 5000):
 super().__init__()
 self.dropout = nn.Dropout(p=dropout)
 
 position = torch.arange(max_len).unsqueeze(1)
 div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
 pe = torch.zeros(max_len, 1, d_model)
 pe[:, 0, 0::2] = torch.sin(position * div_term)
 pe[:, 0, 1::2] = torch.cos(position * div_term)
 self.register_buffer('pe', pe)
 
 def forward(self, x: torch.Tensor) -> torch.Tensor:
 # x shape: (seq_len, batch_size, d_model)
 seq_len = x.size(0)
 pe = self.pe[:seq_len].to(x.device)
 x = x + pe
 return self.dropout(x)


class TimeSeriesTransformer(nn.Module):
 """Transformer encoder specialized for temporal modeling"""
 
 def __init__(self, 
 input_dim: int,
 d_model: int = 128,
 nhead: int = 8,
 num_layers: int = 4,
 dim_feedforward: int = 512,
 dropout: float = 0.0,
 max_seq_len: int = 100):
 super().__init__()
 
 self.d_model = d_model
 self.input_projection = nn.Linear(input_dim, d_model)
 self.pos_encoder = PositionalEncoding(d_model, dropout, max_seq_len)
 
 encoder_layer = nn.TransformerEncoderLayer(
 d_model=d_model,
 nhead=nhead,
 dim_feedforward=dim_feedforward,
 dropout=dropout,
 batch_first=False # (seq_len, batch, feature)
 )
 
 self.transformer_encoder = nn.TransformerEncoder(
 encoder_layer, 
 num_layers=num_layers
 )
 
 # Output layer
 self.output_projection = nn.Linear(d_model, d_model)
 self.layer_norm = nn.LayerNorm(d_model)
 
 def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
 """
 Args:
 x: (batch_size, seq_len, input_dim)
 mask: (seq_len, seq_len) attention mask
 Returns:
 output: (batch_size, seq_len, d_model)
 attention_weights: Attention weights for visualization
 """
 # Convert to (seq_len, batch_size, input_dim)
 x = x.transpose(0, 1)
 
 # Project input to d_model dimension
 x = self.input_projection(x) * math.sqrt(self.d_model)
 
 # Positional encoding
 x = self.pos_encoder(x)
 
 # Transformer encoding
 output = self.transformer_encoder(x, mask=mask)
 
 # Output projection and normalization
 output = self.layer_norm(self.output_projection(output))
 
 # Convert back to (batch_size, seq_len, d_model)
 output = output.transpose(0, 1)
 
 return output


class HumanBodyGNN(nn.Module):
 """Graph neural network based on human body structure"""
 
 def __init__(self, 
 node_features: int = 14, # Number of features per sensor
 hidden_dim: int = 64,
 num_layers: int = 3,
 num_sensors: int = 5,
 gnn_type: str = 'GAT'): # 'GCN' or 'GAT'
 super().__init__()
 
 self.num_sensors = num_sensors
 self.node_features = node_features
 self.hidden_dim = hidden_dim
 self.gnn_type = gnn_type
 
 # Define adjacency relationships of human body sensor connection graph
 self.body_adjacency = self._create_body_graph()
 
 # GNN layers
 if gnn_type == 'GAT':
 self.convs = nn.ModuleList()
 self.norms = nn.ModuleList()
 
 for i in range(num_layers):
 if i == 0:
 # First layer: input is node_features
 in_dim = node_features
 out_dim = hidden_dim
 heads = 4
 concat = True
 actual_out_dim = hidden_dim * heads if concat else hidden_dim
 elif i == num_layers - 1:
 # Last layer: no concatenation, single head
 in_dim = hidden_dim * 4 # Output from previous layer
 out_dim = hidden_dim
 heads = 1
 concat = False
 actual_out_dim = hidden_dim
 else:
 # Intermediate layer
 in_dim = hidden_dim * 4 # Output from previous layer
 out_dim = hidden_dim
 heads = 4
 concat = True
 actual_out_dim = hidden_dim * heads
 
 self.convs.append(GATConv(
 in_dim, out_dim, 
 heads=heads, concat=concat, dropout=0.1
 ))
 self.norms.append(nn.LayerNorm(actual_out_dim))
 
 else: # GCN
 self.convs = nn.ModuleList([
 GCNConv(node_features if i == 0 else hidden_dim, hidden_dim)
 for i in range(num_layers)
 ])
 self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
 
 self.dropout = nn.Dropout(0.0)
 
 def _create_body_graph(self) -> torch.Tensor:
 """Create human body sensor connection graph"""
 # Define 5 sensor connection relationships（Based on human body structure）
 # Sensor position assumption: 0-head/chest, 1-left hand, 2-right hand, 3-waist, 4-legs
 edges = [
 (0, 1), (0, 2), (0, 3), # Chest connects both hands and waist
 (1, 3), (2, 3), # Both hands connected through body
 (3, 4), # waistConnectionlegs
 (1, 2) # Coordination relationship between both hands
 ]
 
 # CreateundirectedGraph
 edge_list = []
 for (i, j) in edges:
 edge_list.extend([(i, j), (j, i)])
 
 edge_index = torch.tensor(edge_list).t().contiguous()
 return edge_index
 
 def forward(self, node_features: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
 """
 Args:
 node_features: (batch_size, num_sensors, node_features)
 Returns:
 graph_output: (batch_size, num_sensors, hidden_dim)
 attention_info: Dictionary containing information such as attention weights
 """
 batch_size = node_features.size(0)
 attention_info = {}
 
 # for eachbatchCreateGraph data
 graph_list = []
 for b in range(batch_size):
 data = Data(
 x=node_features[b], # (num_sensors, node_features)
 edge_index=self.body_adjacency.to(node_features.device)
 )
 graph_list.append(data)
 
 # Batch process graph data
 batch_data = Batch.from_data_list(graph_list)
 x, edge_index = batch_data.x, batch_data.edge_index
 
 # GNN layers forward propagation
 layer_outputs = []
 for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
 if self.gnn_type == 'GAT' and i < len(self.convs) - 1:
 x, attention_weights = conv(x, edge_index, return_attention_weights=True)
 attention_info[f'layer_{i}_attention'] = attention_weights
 else:
 x = conv(x, edge_index)
 
 x = norm(x)
 x = F.relu(x)
 x = self.dropout(x)
 layer_outputs.append(x.clone())
 
 # Reshape back to original batch shape
 x = x.view(batch_size, self.num_sensors, self.hidden_dim)
 
 attention_info['layer_outputs'] = layer_outputs
 return x, attention_info


class SpatioTemporalFusion(nn.Module):
 """spatio-temporal fusionModule"""
 
 def __init__(self, 
 spatial_dim: int,
 temporal_dim: int,
 fusion_dim: int = 128,
 fusion_type: str = 'cross_attention'):
 super().__init__()
 
 self.fusion_type = fusion_type
 self.fusion_dim = fusion_dim
 
 if fusion_type == 'cross_attention':
 # Cross attention fusion
 self.spatial_proj = nn.Linear(spatial_dim, fusion_dim)
 self.temporal_proj = nn.Linear(temporal_dim, fusion_dim)
 
 self.cross_attention = nn.MultiheadAttention(
 embed_dim=fusion_dim,
 num_heads=8,
 dropout=0.1,
 batch_first=True
 )
 
 elif fusion_type == 'concat':
 # simpleConcatenatefusion
 self.fusion_proj = nn.Linear(spatial_dim + temporal_dim, fusion_dim)
 
 elif fusion_type == 'gated':
 # gated fusion
 self.spatial_proj = nn.Linear(spatial_dim, fusion_dim)
 self.temporal_proj = nn.Linear(temporal_dim, fusion_dim)
 self.gate = nn.Sequential(
 nn.Linear(spatial_dim + temporal_dim, fusion_dim),
 nn.Sigmoid()
 )
 
 self.layer_norm = nn.LayerNorm(fusion_dim)
 self.dropout = nn.Dropout(0.0)
 
 def forward(self, spatial_features: torch.Tensor, temporal_features: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
 """
 Args:
 spatial_features: (batch_size, num_sensors, spatial_dim)
 temporal_features: (batch_size, seq_len, temporal_dim)
 Returns:
 fused_features: (batch_size, seq_len, fusion_dim)
 fusion_info: fusion process information
 """
 fusion_info = {}
 
 if self.fusion_type == 'cross_attention':
 # Projectionto sameDimension
 spatial_proj = self.spatial_proj(spatial_features) # (B, num_sensors, fusion_dim)
 temporal_proj = self.temporal_proj(temporal_features) # (B, seq_len, fusion_dim)
 
 # attention：Query spatial features with temporal features
 fused, attention_weights = self.cross_attention(
 query=temporal_proj,
 key=spatial_proj,
 value=spatial_proj
 )
 
 fusion_info['cross_attention_weights'] = attention_weights
 
 elif self.fusion_type == 'concat':
 # broadcast andConcatenate
 batch_size, seq_len, temporal_dim = temporal_features.shape
 num_sensors = spatial_features.size(1)
 
 # Expand spatial features to temporal dimension
 spatial_expanded = spatial_features.unsqueeze(2).repeat(1, 1, seq_len, 1)
 spatial_expanded = spatial_expanded.view(batch_size, seq_len, -1)
 
 # Concatenate
 concat_features = torch.cat([temporal_features, spatial_expanded], dim=-1)
 fused = self.fusion_proj(concat_features)
 
 elif self.fusion_type == 'gated':
 # gated fusion
 batch_size, seq_len, temporal_dim = temporal_features.shape
 
 # ExpandspatialFeature
 spatial_expanded = spatial_features.mean(dim=1, keepdim=True).repeat(1, seq_len, 1)
 
 # Projection
 spatial_proj = self.spatial_proj(spatial_expanded)
 temporal_proj = self.temporal_proj(temporal_features)
 
 # gating
 gate_input = torch.cat([spatial_expanded, temporal_features], dim=-1)
 gate_weights = self.gate(gate_input)
 
 fused = gate_weights * spatial_proj + (1 - gate_weights) * temporal_proj
 fusion_info['gate_weights'] = gate_weights
 
 # Post-process
 fused = self.layer_norm(fused)
 fused = self.dropout(fused)
 
 return fused, fusion_info


class TransformerGNNCareNet(nn.Module):
 """
 TransformerGNN-CareNet: fusion Transformer and GNN advanced nursing activity recognition model
 """
 
 def __init__(self,
 num_classes: int,
 input_features: int = 70,
 num_sensors: int = 5,
 seq_len: int = 20,
 # TransformerParameters
 transformer_dim: int = 128,
 transformer_heads: int = 8,
 transformer_layers: int = 4,
 # GNNParameters
 gnn_hidden: int = 64,
 gnn_layers: int = 3,
 gnn_type: str = 'GAT',
 # fusionParameters
 fusion_dim: int = 128,
 fusion_type: str = 'cross_attention',
 # ablation studyParameters
 enable_transformer: bool = True,
 enable_gnn: bool = True,
 enable_feature_selection: bool = True,
 enable_correlation: bool = True,
 # visualizationParameters
 save_attention_maps: bool = True):
 
 super().__init__()
 
 # SaveConfiguration
 self.num_classes = num_classes
 self.input_features = input_features
 self.num_sensors = num_sensors
 self.seq_len = seq_len
 self.features_per_sensor = input_features // num_sensors
 
 # ablation study control switches
 self.enable_transformer = enable_transformer
 self.enable_gnn = enable_gnn
 self.enable_feature_selection = enable_feature_selection
 self.enable_correlation = enable_correlation
 self.save_attention_maps = save_attention_maps
 
 # Store visualization information
 self.visualization_data = {}
 
 # 1. InputPreprocess
 self.input_norm = nn.LayerNorm(input_features)
 
 # 2. Feature selectionModule（from originalCareAttenNet）
 if enable_feature_selection:
 self.feature_selector = nn.Sequential(
 nn.Linear(input_features, input_features // 2),
 nn.ReLU(),
 nn.Dropout(0.0),
 nn.Linear(input_features // 2, input_features),
 nn.Sigmoid()
 )
 
 # 3. sensorFeaturegrouping
 self.sensor_grouping = self._create_sensor_groups()
 
 # 4. GraphneuralNetworkModule
 if enable_gnn:
 self.gnn = HumanBodyGNN(
 node_features=self.features_per_sensor,
 hidden_dim=gnn_hidden,
 num_layers=gnn_layers,
 num_sensors=num_sensors,
 gnn_type=gnn_type
 )
 
 # 5. TransformerModule
 if enable_transformer:
 self.transformer = TimeSeriesTransformer(
 input_dim=input_features,
 d_model=transformer_dim,
 nhead=transformer_heads,
 num_layers=transformer_layers,
 max_seq_len=seq_len
 )
 
 # 6. spatio-temporal fusionModule
 if enable_transformer and enable_gnn:
 self.fusion = SpatioTemporalFusion(
 spatial_dim=gnn_hidden,
 temporal_dim=transformer_dim,
 fusion_dim=fusion_dim,
 fusion_type=fusion_type
 )
 final_dim = fusion_dim
 elif enable_transformer:
 final_dim = transformer_dim
 elif enable_gnn:
 final_dim = gnn_hidden
 else:
 final_dim = input_features
 
 # 7. Correlation modeling（from originalCareAttenNet）
 if enable_correlation:
 self.correlation_conv = nn.Conv1d(
 in_channels=final_dim * 2, # originalFeature + correlationFeature
 out_channels=final_dim,
 kernel_size=3,
 padding=1
 )
 
 # 8. globalFeatureAggregation
 self.global_pool = nn.AdaptiveAvgPool1d(1)
 self.global_norm = nn.LayerNorm(final_dim, eps=1e-6) # increaseepsprevent numericalValueinstability
 
 # 9. Class - useSettings
 classifier_hidden = max(32, final_dim // 4) # at least32
 self.classifier = nn.Sequential(
 nn.Linear(final_dim, classifier_hidden),
 nn.LayerNorm(classifier_hidden, eps=1e-6),
 nn.ReLU(),
 nn.Dropout(0.0),
 nn.Linear(classifier_hidden, num_classes)
 )
 
 # InitializeParameters
 self._initialize_weights()
 
 def _create_sensor_groups(self) -> Dict[str, Tuple[int, int]]:
 """Create sensor feature groups"""
 groups = {}
 for i in range(self.num_sensors):
 start_idx = i * self.features_per_sensor
 end_idx = (i + 1) * self.features_per_sensor
 groups[f'sensor_{i}'] = (start_idx, end_idx)
 return groups
 
 def _initialize_weights(self):
 """InitializemodelWeight"""
 for module in self.modules():
 if isinstance(module, nn.Linear):
 # Use smaller initialization variance
 nn.init.xavier_uniform_(module.weight, gain=0.5)
 if module.bias is not None:
 nn.init.zeros_(module.bias)
 elif isinstance(module, nn.Conv1d):
 nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
 if module.bias is not None:
 nn.init.zeros_(module.bias)
 elif isinstance(module, nn.LayerNorm):
 nn.init.ones_(module.weight)
 nn.init.zeros_(module.bias)
 elif isinstance(module, nn.LSTM):
 for name, param in module.named_parameters():
 if 'weight' in name:
 nn.init.orthogonal_(param.data)
 elif 'bias' in name:
 nn.init.zeros_(param.data)
 
 def _extract_sensor_features(self, x: torch.Tensor) -> torch.Tensor:
 """Extract features of each sensor"""
 batch_size, seq_len, _ = x.shape
 sensor_features = torch.zeros(
 batch_size, seq_len, self.num_sensors, self.features_per_sensor
 ).to(x.device)
 
 for i, (start, end) in enumerate(self.sensor_grouping.values()):
 sensor_features[:, :, i, :] = x[:, :, start:end]
 
 return sensor_features
 
 def _compute_correlation_features(self, x: torch.Tensor) -> torch.Tensor:
 """CalculatecorrelationFeature"""
 # x: (batch_size, seq_len, features)
 batch_size, seq_len, features = x.shape
 
 # CalculateBatchcorrelation
 x_norm = F.normalize(x, p=2, dim=-1)
 correlation = torch.bmm(x_norm, x_norm.transpose(1, 2)) # (B, T, T)
 
 # Integrate correlation information into original features
 correlation_features = torch.bmm(correlation, x) # (B, T, F)
 
 return correlation_features
 
 def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
 """
 Forward propagation
 
 Args:
 x: (batch_size, seq_len, input_features)
 
 Returns:
 logits: (batch_size, num_classes)
 visualization_data: Dictionary containing various visualization information
 """
 batch_size, seq_len, input_features = x.shape
 self.visualization_data = {}
 
 # 1. InputNormalize
 x = self.input_norm(x)
 self.visualization_data['input_normalized'] = x.clone().detach()
 
 # 2. Feature selection
 if self.enable_feature_selection:
 # CalculateFeatureimportanceWeight
 feature_weights = self.feature_selector(x.mean(dim=1)) # (B, F)
 x = x * feature_weights.unsqueeze(1) # applyWeight
 self.visualization_data['feature_weights'] = feature_weights.detach()
 self.visualization_data['selected_features'] = x.clone().detach()
 
 # 3. Extract sensor features forGNN
 sensor_features = self._extract_sensor_features(x) # (B, T, num_sensors, features_per_sensor)
 
 # 4. Graph neural network processes spatial relationships
 if self.enable_gnn:
 # eachtimeapplyGNN
 gnn_outputs = []
 gnn_attention_info = []
 
 for t in range(seq_len):
 gnn_out, attention_info = self.gnn(sensor_features[:, t, :, :])
 gnn_outputs.append(gnn_out)
 gnn_attention_info.append(attention_info)
 
 spatial_features = torch.stack(gnn_outputs, dim=1) # (B, T, num_sensors, gnn_hidden)
 spatial_features = spatial_features.mean(dim=2) # AggregationsensorDimension: (B, T, gnn_hidden)
 
 self.visualization_data['gnn_outputs'] = spatial_features.detach()
 self.visualization_data['gnn_attention'] = gnn_attention_info
 
 # 5. TransformerProcesstemporal relationship
 if self.enable_transformer:
 temporal_features = self.transformer(x) # (B, T, transformer_dim)
 self.visualization_data['transformer_outputs'] = temporal_features.detach()
 
 # 6. spatio-temporal fusion
 if self.enable_transformer and self.enable_gnn:
 fused_features, fusion_info = self.fusion(spatial_features, temporal_features)
 features = fused_features
 self.visualization_data['fusion_info'] = fusion_info
 elif self.enable_transformer:
 features = temporal_features
 elif self.enable_gnn:
 features = spatial_features
 else:
 features = x
 
 # 7. Correlation modeling
 if self.enable_correlation:
 correlation_features = self._compute_correlation_features(features)
 # Concatenate original features and correlation features
 combined_features = torch.cat([features, correlation_features], dim=-1)
 # Convert toConv1dFormat: (B, F, T)
 combined_features = combined_features.transpose(1, 2)
 corr_output = self.correlation_conv(combined_features)
 features = corr_output.transpose(1, 2) # Convert back to (B, T, F)
 
 self.visualization_data['correlation_features'] = correlation_features.detach()
 self.visualization_data['correlation_output'] = features.clone().detach()
 
 # 8. globalFeatureAggregation
 # Convert toConv1dFormatRowpooling
 pooled_features = self.global_pool(features.transpose(1, 2)).squeeze(-1) # (B, F)
 pooled_features = self.global_norm(pooled_features)
 
 self.visualization_data['pooled_features'] = pooled_features.detach()
 
 # 9. Class
 logits = self.classifier(pooled_features)
 
 return logits, self.visualization_data
 
 def get_attention_maps(self) -> Dict[str, torch.Tensor]:
 """Get attention maps for visualization"""
 attention_maps = {}
 
 if 'gnn_attention' in self.visualization_data:
 attention_maps['gnn_attention'] = self.visualization_data['gnn_attention']
 
 if 'fusion_info' in self.visualization_data:
 fusion_info = self.visualization_data['fusion_info']
 if 'cross_attention_weights' in fusion_info:
 attention_maps['cross_attention'] = fusion_info['cross_attention_weights']
 
 return attention_maps
 
 def get_feature_importance(self) -> Dict[str, torch.Tensor]:
 """getFeatureimportance"""
 importance = {}
 
 if 'feature_weights' in self.visualization_data:
 importance['feature_selection'] = self.visualization_data['feature_weights']
 
 return importance


def create_advanced_model(num_classes: int, **kwargs) -> TransformerGNNCareNet:
 """Factory function to create advanced hybrid model"""
 return TransformerGNNCareNet(num_classes=num_classes, **kwargs)


# ablation studyConfiguration
ABLATION_CONFIGS = {
 # Configurationstart
 'transformer_only': {
 'enable_transformer': True,
 'enable_gnn': False,
 'enable_feature_selection': False,
 'enable_correlation': False
 },
 'gnn_only': {
 'enable_transformer': False,
 'enable_gnn': True,
 'enable_feature_selection': False,
 'enable_correlation': False
 },
 'transformer_gnn': {
 'enable_transformer': True,
 'enable_gnn': True,
 'enable_feature_selection': False,
 'enable_correlation': False
 },
 'transformer_feature': {
 'enable_transformer': True,
 'enable_gnn': False,
 'enable_feature_selection': True,
 'enable_correlation': False
 },
 'gnn_feature': {
 'enable_transformer': False,
 'enable_gnn': True,
 'enable_feature_selection': True,
 'enable_correlation': False
 },
 'transformer_correlation': {
 'enable_transformer': True,
 'enable_gnn': False,
 'enable_feature_selection': False,
 'enable_correlation': True
 },
 'gnn_correlation': {
 'enable_transformer': False,
 'enable_gnn': True,
 'enable_feature_selection': False,
 'enable_correlation': True
 },
 'full_model': {
 'enable_transformer': True,
 'enable_gnn': True,
 'enable_feature_selection': True,
 'enable_correlation': True
 },
 # originalmodel - All components but without wavelet transform ()
 'full_model_no_wavelet': {
 'enable_transformer': True,
 'enable_gnn': True,
 'enable_feature_selection': True,
 'enable_correlation': True
 },
 # - Use only feature selection as minimal enhancement
 'minimal_baseline': {
 'enable_transformer': False,
 'enable_gnn': False,
 'enable_feature_selection': True,
 'enable_correlation': False
 }
}