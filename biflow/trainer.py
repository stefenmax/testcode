"""BiFlow 训练器"""
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
from typing import Optional, Dict
import os
from tqdm import tqdm

from .config import BiFlowConfig
from .models import iTARFlow, BiFlowReverseModel
from .losses import BiFlowLoss
from .vae import VAEWrapper
from .data import get_dataloader


class BiFlowTrainer:
    """BiFlow 两阶段训练器"""
    
    def __init__(self, config: BiFlowConfig, device: str = 'cuda'):
        self.config = config
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # 模型
        self.forward_model = iTARFlow(config.model).to(self.device)
        self.reverse_model = BiFlowReverseModel(config.model).to(self.device)
        
        # VAE (可选)
        self.vae = None
        
        # 损失函数
        self.loss_fn = BiFlowLoss(
            lpips_weight=config.training.lpips_weight,
            convnext_weight=config.training.convnext_weight,
            adaptive_p=config.training.adaptive_p
        ).to(self.device)
        
        # 优化器
        self.forward_optimizer = None
        self.reverse_optimizer = None
        
        self.current_epoch = 0
    
    def _get_lr_scheduler(self, optimizer, warmup_epochs: int, total_epochs: int):
        """Warmup + Constant LR scheduler"""
        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                return epoch / warmup_epochs
            return 1.0
        return LambdaLR(optimizer, lr_lambda)
    
    def setup_forward_training(self):
        """设置前向模型训练"""
        self.forward_optimizer = Adam(
            self.forward_model.parameters(),
            lr=self.config.training.learning_rate,
            betas=(self.config.training.beta1, self.config.training.beta2),
            weight_decay=self.config.training.weight_decay
        )
        self.forward_scheduler = self._get_lr_scheduler(
            self.forward_optimizer,
            self.config.training.warmup_epochs,
            self.config.training.total_epochs
        )
    
    def setup_reverse_training(self):
        """设置逆向模型训练"""
        # 冻结前向模型
        for param in self.forward_model.parameters():
            param.requires_grad = False
        self.forward_model.eval()
        
        self.reverse_optimizer = Adam(
            self.reverse_model.parameters(),
            lr=self.config.training.learning_rate,
            betas=(self.config.training.beta1, self.config.training.beta2),
            weight_decay=self.config.training.weight_decay
        )
        self.reverse_scheduler = self._get_lr_scheduler(
            self.reverse_optimizer,
            self.config.training.warmup_epochs,
            self.config.training.total_epochs
        )
    
    def train_forward_epoch(self, dataloader) -> Dict[str, float]:
        """训练前向模型一个 epoch (MLE)"""
        self.forward_model.train()
        total_loss = 0
        num_batches = 0
        
        pbar = tqdm(dataloader, desc=f"Forward Epoch {self.current_epoch}")
        for batch in pbar:
            latents, labels = batch
            latents = latents.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            log_prob = self.forward_model.log_prob(latents, labels)
            loss = -log_prob.mean()  # Negative log-likelihood
            
            # Backward
            self.forward_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.forward_model.parameters(), 1.0)
            self.forward_optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix({'nll': loss.item()})
        
        self.forward_scheduler.step()
        return {'nll': total_loss / num_batches}
    
    def train_reverse_epoch(self, dataloader) -> Dict[str, float]:
        """训练逆向模型一个 epoch (Hidden Alignment)"""
        self.reverse_model.train()
        losses_sum = {'total': 0, 'align': 0, 'recon': 0, 'vgg': 0, 'convnext': 0}
        num_batches = 0
        
        pbar = tqdm(dataloader, desc=f"Reverse Epoch {self.current_epoch}")
        for batch in pbar:
            latents, labels = batch
            latents = latents.to(self.device)
            labels = labels.to(self.device)
            B = latents.shape[0]
            
            # 添加噪声 (Learned Denoising)
            noise = torch.randn_like(latents) * self.config.training.noise_sigma
            noisy_latents = latents + noise
            
            # 前向模型生成轨迹
            with torch.no_grad():
                z, _, forward_traj = self.forward_model(noisy_latents, labels)
            
            # 采样 CFG scale
            cfg_scale = torch.rand(B, device=self.device) * self.config.model.cfg_max
            
            # 逆向模型
            x_recon, reverse_traj = self.reverse_model(z, labels, cfg_scale)
            
            # 计算损失
            losses = self.loss_fn(
                forward_trajectory=forward_traj[1:],  # 跳过初始状态
                reverse_trajectory=reverse_traj,
                x_recon=x_recon,
                x_target=latents
            )
            
            # Backward
            self.reverse_optimizer.zero_grad()
            losses['total'].backward()
            torch.nn.utils.clip_grad_norm_(self.reverse_model.parameters(), 1.0)
            self.reverse_optimizer.step()
            
            for k, v in losses.items():
                losses_sum[k] += v.item()
            num_batches += 1
            pbar.set_postfix({'loss': losses['total'].item()})
        
        self.reverse_scheduler.step()
        return {k: v / num_batches for k, v in losses_sum.items()}
    
    def train_forward(self, dataloader, num_epochs: int, save_dir: str = './checkpoints'):
        """阶段一：训练前向模型"""
        print("=== Stage 1: Training Forward Model (iTARFlow) ===")
        self.setup_forward_training()
        os.makedirs(save_dir, exist_ok=True)
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            metrics = self.train_forward_epoch(dataloader)
            print(f"Epoch {epoch}: NLL = {metrics['nll']:.4f}")
            
            if (epoch + 1) % self.config.training.save_every == 0:
                self.save_checkpoint(os.path.join(save_dir, f'forward_epoch_{epoch}.pt'))
        
        # 保存最终模型
        self.save_checkpoint(os.path.join(save_dir, 'forward_final.pt'))
        print("Forward model training complete!")
    
    def train_reverse(self, dataloader, num_epochs: int, save_dir: str = './checkpoints'):
        """阶段二：训练逆向模型"""
        print("=== Stage 2: Training Reverse Model (BiFlow) ===")
        self.setup_reverse_training()
        os.makedirs(save_dir, exist_ok=True)
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            metrics = self.train_reverse_epoch(dataloader)
            print(f"Epoch {epoch}: Total={metrics['total']:.4f}, "
                  f"Align={metrics['align']:.4f}, Recon={metrics['recon']:.4f}")
            
            if (epoch + 1) % self.config.training.save_every == 0:
                self.save_checkpoint(os.path.join(save_dir, f'reverse_epoch_{epoch}.pt'))
        
        self.save_checkpoint(os.path.join(save_dir, 'reverse_final.pt'))
        print("Reverse model training complete!")
    
    def save_checkpoint(self, path: str):
        """保存检查点"""
        torch.save({
            'forward_model': self.forward_model.state_dict(),
            'reverse_model': self.reverse_model.state_dict(),
            'config': self.config,
            'epoch': self.current_epoch
        }, path)
    
    def load_checkpoint(self, path: str):
        """加载检查点"""
        ckpt = torch.load(path, map_location=self.device)
        self.forward_model.load_state_dict(ckpt['forward_model'])
        self.reverse_model.load_state_dict(ckpt['reverse_model'])
        self.current_epoch = ckpt.get('epoch', 0)
    
    @torch.no_grad()
    def sample(self, num_samples: int, labels: torch.Tensor, 
               cfg_scale: float = 2.0) -> torch.Tensor:
        """生成样本"""
        self.reverse_model.eval()
        return self.reverse_model.sample(num_samples, labels, cfg_scale, self.device)
