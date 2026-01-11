"""基础层模块"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PatchEmbed(nn.Module):
    """将 latent 转换为 patch embeddings"""
    
    def __init__(self, latent_size: int = 32, patch_size: int = 2, 
                 in_channels: int = 4, embed_dim: int = 384):
        super().__init__()
        self.latent_size = latent_size
        self.patch_size = patch_size
        self.num_patches = (latent_size // patch_size) ** 2
        
        self.proj = nn.Conv2d(in_channels, embed_dim, 
                              kernel_size=patch_size, stride=patch_size)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W) -> (B, N, D)
        x = self.proj(x)  # (B, D, H/p, W/p)
        x = x.flatten(2).transpose(1, 2)  # (B, N, D)
        return x


class PatchUnembed(nn.Module):
    """将 patch embeddings 转换回 latent"""
    
    def __init__(self, latent_size: int = 32, patch_size: int = 2,
                 out_channels: int = 4, embed_dim: int = 384):
        super().__init__()
        self.latent_size = latent_size
        self.patch_size = patch_size
        self.grid_size = latent_size // patch_size
        
        self.proj = nn.Linear(embed_dim, patch_size * patch_size * out_channels)
        self.out_channels = out_channels
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, D) -> (B, C, H, W)
        B, N, D = x.shape
        x = self.proj(x)  # (B, N, p*p*C)
        x = x.reshape(B, self.grid_size, self.grid_size, 
                      self.patch_size, self.patch_size, self.out_channels)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
        x = x.reshape(B, self.out_channels, self.latent_size, self.latent_size)
        return x


class MLP(nn.Module):
    """标准 MLP"""
    
    def __init__(self, dim: int, hidden_dim: int = None, dropout: float = 0.0):
        super().__init__()
        hidden_dim = hidden_dim or dim * 4
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class AdaLN(nn.Module):
    """Adaptive Layer Normalization (用于条件注入)"""
    
    def __init__(self, dim: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.proj = nn.Linear(cond_dim, dim * 2)
    
    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # cond: (B, cond_dim)
        scale_shift = self.proj(cond)  # (B, dim*2)
        scale, shift = scale_shift.chunk(2, dim=-1)  # (B, dim) each
        scale = scale.unsqueeze(1)  # (B, 1, dim)
        shift = shift.unsqueeze(1)  # (B, 1, dim)
        return self.norm(x) * (1 + scale) + shift


class SinusoidalPosEmbed(nn.Module):
    """正弦位置编码"""
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


class ClassEmbedding(nn.Module):
    """类别嵌入"""
    
    def __init__(self, num_classes: int, embed_dim: int):
        super().__init__()
        self.embed = nn.Embedding(num_classes, embed_dim)
    
    def forward(self, labels: torch.Tensor) -> torch.Tensor:
        return self.embed(labels)


class CFGEmbedding(nn.Module):
    """CFG scale 嵌入"""
    
    def __init__(self, embed_dim: int):
        super().__init__()
        self.pos_embed = SinusoidalPosEmbed(embed_dim // 2)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim // 2, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim)
        )
    
    def forward(self, cfg_scale: torch.Tensor) -> torch.Tensor:
        # cfg_scale: (B,)
        emb = self.pos_embed(cfg_scale)
        return self.mlp(emb)
