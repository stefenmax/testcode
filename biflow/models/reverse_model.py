"""
BiFlow Reverse Model: 双向 Transformer
将噪声 z 直接映射回数据 x (1-NFE 生成)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List, Optional

from ..modules import (
    MultiHeadAttention, MLP, PatchEmbed, PatchUnembed,
    ClassEmbedding, CFGEmbedding, AdaLN
)
from ..config import ModelConfig


class BiFlowBlock(nn.Module):
    """双向 Transformer Block with AdaLN"""
    
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        # AdaLN for conditioning
        self.adaln1 = AdaLN(dim, dim)
        self.attn = MultiHeadAttention(dim, num_heads, dropout)
        self.adaln2 = AdaLN(dim, dim)
        self.mlp = MLP(dim, dropout=dropout)
    
    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input features (B, N, D)
            cond: Conditioning vector (B, D) - class + cfg embedding
        """
        x = x + self.attn(self.adaln1(x, cond))
        x = x + self.mlp(self.adaln2(x, cond))
        return x


class ProjectionHead(nn.Module):
    """投影头 - 将逆向隐层映射到前向状态空间"""
    
    def __init__(self, dim: int, out_channels: int, latent_size: int, patch_size: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim)
        )
        self.unembed = PatchUnembed(
            latent_size=latent_size,
            patch_size=patch_size,
            out_channels=out_channels,
            embed_dim=dim
        )
    
    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: Hidden state (B, N, D)
        Returns:
            projected: (B, C, H, W)
        """
        h = self.mlp(h)
        return self.unembed(h)


class BiFlowReverseModel(nn.Module):
    """
    BiFlow Reverse Model
    
    特性:
    1. 双向 (Non-causal) Transformer
    2. Training-time CFG
    3. Learned Denoising (额外的 Block 0)
    4. Projection Heads 用于 Hidden Alignment
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
        # Patch embedding
        self.patch_embed = PatchEmbed(
            latent_size=config.latent_size,
            patch_size=config.patch_size,
            in_channels=config.latent_channels,
            embed_dim=config.hidden_dim
        )
        self.num_patches = self.patch_embed.num_patches
        
        # Conditioning embeddings
        self.class_embed = ClassEmbedding(config.num_classes, config.hidden_dim)
        self.cfg_embed = CFGEmbedding(config.hidden_dim)
        self.null_class_embed = nn.Parameter(torch.zeros(1, config.hidden_dim))
        
        # Positional embedding
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches, config.hidden_dim)
        )
        
        # Main blocks (对应 Forward Model 的 blocks)
        self.blocks = nn.ModuleList([
            BiFlowBlock(config.hidden_dim, config.num_heads, config.dropout)
            for _ in range(config.num_blocks)
        ])
        
        # Denoising block (Block 0) - 额外的去噪块
        self.denoising_block = BiFlowBlock(
            config.hidden_dim, config.num_heads, config.dropout
        )
        
        # Projection heads for hidden alignment
        self.proj_heads = nn.ModuleList([
            ProjectionHead(
                dim=config.hidden_dim,
                out_channels=config.latent_channels,
                latent_size=config.latent_size,
                patch_size=config.patch_size
            )
            for _ in range(config.num_blocks)
        ])
        
        # Output projection
        self.patch_unembed = PatchUnembed(
            latent_size=config.latent_size,
            patch_size=config.patch_size,
            out_channels=config.latent_channels,
            embed_dim=config.hidden_dim
        )
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.zeros_(self.null_class_embed)
    
    def _get_conditioning(self, labels: torch.Tensor, cfg_scale: torch.Tensor,
                          use_cfg: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """获取条件嵌入"""
        B = labels.shape[0]
        
        # Class embedding
        class_emb = self.class_embed(labels)  # (B, D)
        
        # CFG embedding
        cfg_emb = self.cfg_embed(cfg_scale)  # (B, D)
        
        # Conditional embedding
        cond_emb = class_emb + cfg_emb
        
        if use_cfg:
            # Unconditional embedding (null class)
            uncond_emb = self.null_class_embed.expand(B, -1) + cfg_emb
            return cond_emb, uncond_emb
        
        return cond_emb, None
    
    def forward(self, z: torch.Tensor, labels: torch.Tensor, 
                cfg_scale: torch.Tensor, return_trajectory: bool = True
                ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Forward pass with Training-time CFG
        
        Args:
            z: Input noise (B, C, H, W)
            labels: Class labels (B,)
            cfg_scale: Guidance scale (B,)
            return_trajectory: Whether to return intermediate states
        
        Returns:
            x_recon: Reconstructed latent (B, C, H, W)
            trajectory: List of projected intermediate states
        """
        B = z.shape[0]
        trajectory = []
        
        # Patch embed
        h = self.patch_embed(z)  # (B, N, D)
        h = h + self.pos_embed
        
        # Get conditioning
        cond_emb, uncond_emb = self._get_conditioning(labels, cfg_scale, use_cfg=True)
        
        # Process through blocks (reverse order to match forward trajectory)
        for i, block in enumerate(reversed(self.blocks)):
            # Conditional forward
            h_cond = block(h, cond_emb)
            
            # Unconditional forward (with stop gradient for stability)
            with torch.no_grad():
                h_uncond = block(h, uncond_emb)
            h_uncond = h_uncond.detach()
            
            # CFG mixing: h = h_uncond + w * (h_cond - h_uncond)
            w = cfg_scale.view(B, 1, 1)
            h = h_uncond + w * (h_cond - h_uncond)
            
            # Project for hidden alignment
            if return_trajectory:
                proj_idx = self.config.num_blocks - 1 - i
                projected = self.proj_heads[proj_idx](h)
                trajectory.append(projected)
        
        # Denoising block (Block 0)
        h = self.denoising_block(h, cond_emb)
        
        # Output
        x_recon = self.patch_unembed(h)
        
        # Reverse trajectory to match forward order
        trajectory = trajectory[::-1]
        
        return x_recon, trajectory
    
    @torch.no_grad()
    def sample(self, num_samples: int, labels: torch.Tensor, 
               cfg_scale: float = 2.0, device: torch.device = None
               ) -> torch.Tensor:
        """
        1-NFE 采样
        
        Args:
            num_samples: Number of samples
            labels: Class labels (num_samples,)
            cfg_scale: Guidance scale (scalar)
            device: Device
        
        Returns:
            samples: Generated latents (num_samples, C, H, W)
        """
        if device is None:
            device = next(self.parameters()).device
        
        # Sample from prior
        z = torch.randn(
            num_samples, 
            self.config.latent_channels,
            self.config.latent_size,
            self.config.latent_size,
            device=device
        )
        
        # CFG scale as tensor
        cfg_tensor = torch.full((num_samples,), cfg_scale, device=device)
        
        # Single forward pass
        x_recon, _ = self.forward(z, labels, cfg_tensor, return_trajectory=False)
        
        return x_recon
