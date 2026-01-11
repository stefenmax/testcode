"""BiFlow 配置文件"""
from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelConfig:
    """模型配置 - BiFlow-B/2"""
    # 共享配置
    hidden_dim: int = 256
    num_heads: int = 6
    patch_size: int = 2
    num_blocks: int = 9
    layers_per_block: int = 8
    dropout: float = 0.0
    
    # Latent space (VAE encoded)
    latent_size: int = 32  # 32x32
    latent_channels: int = 4
    
    # Forward Model (iTARFlow) 特有
    norm_clip: float = 1.0  # Norm control clipping range
    
    # Reverse Model 特有
    num_classes: int = 1000  # ImageNet classes
    cfg_max: float = 4.0  # Max guidance scale for training


@dataclass
class TrainingConfig:
    """训练配置"""
    # Optimizer
    learning_rate: float = 4e-4
    beta1: float = 0.9
    beta2: float = 0.95
    weight_decay: float = 0.0
    
    # Schedule
    warmup_epochs: int = 10
    total_epochs: int = 350
    
    # Batch
    batch_size: int = 128  # GPU适配
    
    # Loss weights
    lpips_weight: float = 1.0
    convnext_weight: float = 0.4
    
    # Noise for learned denoising
    noise_sigma: float = 0.1
    
    # Adaptive weighting
    adaptive_p: float = 1.0
    
    # Checkpointing
    save_every: int = 10
    eval_every: int = 5


@dataclass
class BiFlowConfig:
    """完整配置"""
    model: ModelConfig = None
    training: TrainingConfig = None
    
    def __post_init__(self):
        if self.model is None:
            self.model = ModelConfig()
        if self.training is None:
            self.training = TrainingConfig()


def get_default_config() -> BiFlowConfig:
    return BiFlowConfig()
