"""BiFlow 损失函数"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional
import torchvision.models as models


class AdaptiveMSELoss(nn.Module):
    """自适应加权 MSE Loss"""
    
    def __init__(self, p: float = 1.0):
        super().__init__()
        self.p = p
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Predicted tensor
            target: Target tensor
        """
        # 计算每个样本的 MSE
        mse = F.mse_loss(pred, target, reduction='none')
        
        # 自适应加权 (基于 target 的范数)
        if self.p != 0:
            weight = (target.detach() ** 2).mean(dim=[1, 2, 3], keepdim=True) ** (self.p / 2)
            weight = weight / (weight.mean() + 1e-8)
            mse = mse * weight
        
        return mse.mean()


class AlignmentLoss(nn.Module):
    """Hidden Alignment Loss - 对齐前向和逆向轨迹"""
    
    def __init__(self, p: float = 1.0):
        super().__init__()
        self.adaptive_mse = AdaptiveMSELoss(p)
    
    def forward(self, forward_trajectory: List[torch.Tensor],
                reverse_trajectory: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            forward_trajectory: List of forward intermediate states
            reverse_trajectory: List of projected reverse intermediate states
        """
        assert len(forward_trajectory) == len(reverse_trajectory), \
            f"Trajectory length mismatch: {len(forward_trajectory)} vs {len(reverse_trajectory)}"
        
        total_loss = 0
        for fwd, rev in zip(forward_trajectory, reverse_trajectory):
            total_loss = total_loss + self.adaptive_mse(rev, fwd.detach())
        
        return total_loss / len(forward_trajectory)


class VGGPerceptualLoss(nn.Module):
    """VGG-based Perceptual Loss (LPIPS style)"""
    
    def __init__(self):
        super().__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        self.features = nn.Sequential(*list(vgg.features)[:23]).eval()
        
        for param in self.features.parameters():
            param.requires_grad = False
        
        # Normalization
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Predicted image (B, 3, H, W) in [-1, 1]
            target: Target image (B, 3, H, W) in [-1, 1]
        """
        # Normalize to ImageNet range
        pred = (pred + 1) / 2  # [-1, 1] -> [0, 1]
        target = (target + 1) / 2
        
        pred = (pred - self.mean) / self.std
        target = (target - self.mean) / self.std
        
        # Extract features
        pred_feat = self.features(pred)
        target_feat = self.features(target)
        
        return F.mse_loss(pred_feat, target_feat)


class ConvNeXtPerceptualLoss(nn.Module):
    """ConvNeXt V2 based Perceptual Loss"""
    
    def __init__(self):
        super().__init__()
        # 使用 ConvNeXt Tiny 作为替代
        convnext = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        self.features = nn.Sequential(*list(convnext.features)[:6]).eval()
        
        for param in self.features.parameters():
            param.requires_grad = False
        
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = (pred + 1) / 2
        target = (target + 1) / 2
        
        pred = (pred - self.mean) / self.std
        target = (target - self.mean) / self.std
        
        pred_feat = self.features(pred)
        target_feat = self.features(target)
        
        return F.mse_loss(pred_feat, target_feat)


class BiFlowLoss(nn.Module):
    """BiFlow 总损失函数"""
    
    def __init__(self, lpips_weight: float = 1.0, convnext_weight: float = 0.4,
                 adaptive_p: float = 1.0):
        super().__init__()
        self.alignment_loss = AlignmentLoss(adaptive_p)
        self.recon_loss = nn.MSELoss()
        self.vgg_loss = VGGPerceptualLoss()
        self.convnext_loss = ConvNeXtPerceptualLoss()
        
        self.lpips_weight = lpips_weight
        self.convnext_weight = convnext_weight
    
    def forward(self, 
                forward_trajectory: List[torch.Tensor],
                reverse_trajectory: List[torch.Tensor],
                x_recon: torch.Tensor,
                x_target: torch.Tensor,
                x_recon_image: Optional[torch.Tensor] = None,
                x_target_image: Optional[torch.Tensor] = None
                ) -> dict:
        """
        Args:
            forward_trajectory: Forward model intermediate states
            reverse_trajectory: Reverse model projected states
            x_recon: Reconstructed latent
            x_target: Target latent
            x_recon_image: Reconstructed image (decoded by VAE)
            x_target_image: Target image
        
        Returns:
            Dictionary with loss components
        """
        losses = {}
        
        # Alignment loss
        losses['align'] = self.alignment_loss(forward_trajectory, reverse_trajectory)
        
        # Reconstruction loss (in latent space)
        losses['recon'] = self.recon_loss(x_recon, x_target)
        
        # Perceptual losses (in image space)
        if x_recon_image is not None and x_target_image is not None:
            losses['vgg'] = self.vgg_loss(x_recon_image, x_target_image) * self.lpips_weight
            losses['convnext'] = self.convnext_loss(x_recon_image, x_target_image) * self.convnext_weight
        else:
            losses['vgg'] = torch.tensor(0.0, device=x_recon.device)
            losses['convnext'] = torch.tensor(0.0, device=x_recon.device)
        
        # Total loss
        losses['total'] = (
            losses['align'] + 
            losses['recon'] + 
            losses['vgg'] + 
            losses['convnext']
        )
        
        return losses
