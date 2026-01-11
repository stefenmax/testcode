"""
iTARFlow: Improved Transformer Autoregressive Flow (Forward Model)
修复版：采用 Data(16) + Condition(384) 双流架构，解决维度欺诈问题
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List, Optional
from einops import rearrange # 建议安装 einops，如果没有可以用 reshape 替代

from ..modules import (
    CausalMultiHeadAttention, MLP, PatchEmbed, PatchUnembed,
    ClassEmbedding, AdaLN
)
from ..config import ModelConfig


class AffineCouplingLayer(nn.Module):
    """
    仿射耦合层 (Dual Stream Version)
    同时处理 Conditioning Stream (384维) 和 Data Stream (16维)
    """
    
    def __init__(self, dim: int, num_heads: int, data_dim: int, dropout: float = 0.0):
        super().__init__()
        # Transformer 部分处理 hidden_dim (384)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = CausalMultiHeadAttention(dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, dropout=dropout)
        
        # Projection: 从 384 维隐层预测 -> 16 维数据的参数 (scale & shift)
        # 输出维度 = data_dim * 2 (s, t)
        self.to_params = nn.Linear(dim, data_dim * 2)
        
        # === 关键修复：零初始化 (保留之前的 Fix) ===
        nn.init.zeros_(self.to_params.weight)
        nn.init.zeros_(self.to_params.bias)
    
    def forward(self, x: torch.Tensor, h: torch.Tensor, clip_val: float = 1.0
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Data Stream (B, N, 16) - 真实数据
            h: Condition Stream (B, N+1, 384) - 包含 Class Token 的隐层特征
        """
        # 1. 更新 Conditioning Stream (Transformer 正常工作)
        # Standard Pre-Norm Block
        h_norm1 = self.norm1(h)
        h = h + self.attn(h_norm1)
        h_norm2 = self.norm2(h)
        h = h + self.mlp(h_norm2)
        
        # 2. 预测 Flow 参数
        # 取 Class 到倒数第二个，错位预测
        h_patches = h[:, :-1, :] # (B, N, 384)
        
        params = self.to_params(h_patches) # (B, N, 32) -> 映射回数据维度
        
        # Norm Control
        params = torch.clamp(params, -clip_val, clip_val)
        
        log_s, t = params.chunk(2, dim=-1) # (B, N, 16)
        s = torch.exp(log_s)
        
        # 3. 变换 Data Stream (在 16 维空间进行，数学正确)
        # y = s * x + t
        out_x = s * x + t
        
        # Log determinant (对 16 维求和，不再是 384 维)
        log_det = log_s.sum(dim=[1, 2])  # (B,)
        
        return out_x, h, log_det
    
    def inverse(self, y: torch.Tensor, h: torch.Tensor, clip_val: float = 1.0
               ) -> Tuple[torch.Tensor, torch.Tensor]:
        """逆变换"""
        # 1. 更新 Conditioning Stream (与 forward 一致)
        h_norm1 = self.norm1(h)
        h = h + self.attn(h_norm1)
        h_norm2 = self.norm2(h)
        h = h + self.mlp(h_norm2)
        
        # 2. 预测参数
        h_patches = h[:, :-1, :]
        params = self.to_params(h_patches)
        params = torch.clamp(params, -clip_val, clip_val)
        
        log_s, t = params.chunk(2, dim=-1)
        s = torch.exp(log_s)
        
        # 3. 逆变换 Data
        x = (y - t) / s
        return x, h


class FlowBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, num_layers: int, 
                 data_dim: int, dropout: float = 0.0):
        super().__init__()
        self.layers = nn.ModuleList([
            AffineCouplingLayer(dim, num_heads, data_dim, dropout)
            for _ in range(num_layers)
        ])
    
    def forward(self, x: torch.Tensor, h: torch.Tensor, clip_val: float = 1.0
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        total_log_det = 0
        for layer in self.layers:
            x, h, log_det = layer(x, h, clip_val)
            total_log_det = total_log_det + log_det
        return x, h, total_log_det
    
    def inverse(self, y: torch.Tensor, h: torch.Tensor, clip_val: float = 1.0
               ) -> Tuple[torch.Tensor, torch.Tensor]:
        for layer in reversed(self.layers):
            y, h = layer.inverse(y, h, clip_val)
        return y, h


class iTARFlow(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
        # 计算真实数据维度: 2 * 2 * 4 = 16
        self.data_dim = config.patch_size * config.patch_size * config.latent_channels
        
        # Patch embedding (用于初始化 Conditioning Stream)
        self.patch_embed = PatchEmbed(
            latent_size=config.latent_size,
            patch_size=config.patch_size,
            in_channels=config.latent_channels,
            embed_dim=config.hidden_dim
        )
        self.num_patches = self.patch_embed.num_patches
        
        # Class embedding
        self.class_embed = ClassEmbedding(config.num_classes, config.hidden_dim)
        
        # Positional embedding
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches + 1, config.hidden_dim)
        )
        
        # Flow blocks
        self.blocks = nn.ModuleList([
            FlowBlock(
                dim=config.hidden_dim,        # 384
                num_heads=config.num_heads,
                num_layers=config.layers_per_block,
                data_dim=self.data_dim,       # 16 (新增)
                dropout=config.dropout
            )
            for _ in range(config.num_blocks)
        ])
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
    
    def _flatten_input(self, x):
        """将 (B, C, H, W) 展平为 (B, N, data_dim)"""
        # 简单实现，对应 PatchEmbed 的逻辑
        B, C, H, W = x.shape
        P = self.config.patch_size
        # (B, C, H//P, P, W//P, P) -> (B, H//P * W//P, C * P * P)
        x = x.view(B, C, H // P, P, W // P, P)
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
        x = x.view(B, -1, C * P * P)
        return x
        
    def _unflatten_output(self, x):
        """将 (B, N, data_dim) 还原为 (B, C, H, W)"""
        B, N, D = x.shape
        P = self.config.patch_size
        C = self.config.latent_channels
        H = self.config.latent_size
        W = self.config.latent_size
        
        x = x.view(B, H // P, W // P, C, P, P)
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
        x = x.view(B, C, H, W)
        return x

    def forward(self, x: torch.Tensor, labels: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        
        # 1. 准备 Conditioning Stream (h) - 384维
        h = self.patch_embed(x)  # (B, N, 384)
        class_token = self.class_embed(labels).unsqueeze(1)
        h = torch.cat([class_token, h], dim=1)
        h = h + self.pos_embed
        
        # 2. 准备 Data Stream (z) - 16维
        # 我们需要直接操作数据，所以先把它展平
        z = self._flatten_input(x) # (B, N, 16)
        
        trajectory = [self._unflatten_output(z)]
        
        # 3. 双流处理
        total_log_det = 0
        for block in self.blocks:
            # z 在变 (Flow)，h 也在变 (Transformer 更新特征)
            z, h, log_det = block(z, h, self.config.norm_clip)
            total_log_det = total_log_det + log_det
            
            # 保存中间状态 (还原回图片形状)
            trajectory.append(self._unflatten_output(z))
        
        # 4. 输出
        final_z = self._unflatten_output(z)
        
        return final_z, total_log_det, trajectory
    
    def log_prob(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        z, log_det, _ = self.forward(x, labels)
        
        # Prior: Standard Gaussian
        # 现在的 z 是 (B, 4, 32, 32)，完全对齐，可以直接算
        log_pz = -0.5 * (z ** 2 + torch.log(torch.tensor(2 * 3.14159265))).sum(dim=[1, 2, 3])
        
        log_px = log_pz + log_det
        return log_px