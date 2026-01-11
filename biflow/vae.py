"""VAE Wrapper - 使用预训练的 Stable Diffusion VAE"""
import torch
import torch.nn as nn
from typing import Optional


class VAEWrapper(nn.Module):
    """
    VAE Encoder/Decoder Wrapper
    
    将 256x256 图像编码为 32x32x4 的 latent
    """
    
    def __init__(self, pretrained_path: Optional[str] = None):
        super().__init__()
        self.scale_factor = 0.18215  # SD VAE scaling factor
        self.vae = None
        
        if pretrained_path:
            self._load_vae(pretrained_path)
    
    def _load_vae(self, path: str):
        """加载预训练 VAE"""
        try:
            from diffusers import AutoencoderKL
            self.vae = AutoencoderKL.from_pretrained(path, subfolder="vae")
            self.vae.eval()
            for param in self.vae.parameters():
                param.requires_grad = False
        except ImportError:
            print("Warning: diffusers not installed. Using placeholder VAE.")
            self.vae = None
    
    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode image to latent
        
        Args:
            x: Image tensor (B, 3, 256, 256) in [-1, 1]
        
        Returns:
            latent: (B, 4, 32, 32)
        """
        if self.vae is not None:
            latent = self.vae.encode(x).latent_dist.sample()
            latent = latent * self.scale_factor
        else:
            # Placeholder: simple downsampling
            latent = nn.functional.interpolate(x, size=(32, 32), mode='bilinear')
            # Expand channels
            latent = torch.cat([latent, latent[:, :1]], dim=1)  # 3 -> 4 channels
        
        return latent
    
    @torch.no_grad()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """
        Decode latent to image
        
        Args:
            latent: (B, 4, 32, 32)
        
        Returns:
            image: (B, 3, 256, 256) in [-1, 1]
        """
        if self.vae is not None:
            latent = latent / self.scale_factor
            image = self.vae.decode(latent).sample
        else:
            # Placeholder: simple upsampling
            image = latent[:, :3]  # 4 -> 3 channels
            image = nn.functional.interpolate(image, size=(256, 256), mode='bilinear')
        
        return image.clamp(-1, 1)


class DummyVAE(nn.Module):
    """用于测试的简单 VAE"""
    
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(256, 4, 1),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(4, 256, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 3, 4, 2, 1),
            nn.Tanh(),
        )
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)
