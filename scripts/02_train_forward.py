"""
阶段二：训练前向模型 (iTARFlow) - 多卡 DDP 版本
目标：最大化对数似然 (NLL)
使用方式: torchrun --nproc_per_node=6 scripts/02_train_forward.py [args]
"""
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from torch.cuda.amp import autocast, GradScaler
from pathlib import Path
import argparse
import time
import sys
import os

# WandB 可视化监控
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from biflow import BiFlowConfig, iTARFlow


VAE_SCALE_FACTOR = 0.18215


def setup_distributed():
    """初始化分布式训练"""
    if 'RANK' in os.environ:
        rank = int(os.environ['RANK'])
        local_rank = int(os.environ['LOCAL_RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        dist.init_process_group('nccl')
        torch.cuda.set_device(local_rank)
        return rank, local_rank, world_size
    return 0, 0, 1


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


class ShardedLatentDataset(Dataset):
    """分片存储的 Latent 数据集 (shard_xxxxx.pt 格式)"""
    def __init__(self, latent_dir: str):
        self.latent_dir = Path(latent_dir)
        
        # 加载所有 shard 文件
        shard_files = sorted(self.latent_dir.glob('shard_*.pt'))
        
        if is_main_process():
            print(f"Found {len(shard_files)} shard files")
        
        # 合并所有 shard 到内存
        all_latents = []
        all_labels = []
        
        for sf in shard_files:
            data = torch.load(sf, map_location='cpu')
            all_latents.append(data['latents'])
            all_labels.append(data['labels'])
        
        if all_latents:
            self.latents = torch.cat(all_latents, dim=0)
            self.labels = torch.cat(all_labels, dim=0)
        else:
            self.latents = torch.empty(0, 4, 32, 32)
            self.labels = torch.empty(0, dtype=torch.long)
        
        if is_main_process():
            print(f"Loaded {len(self.latents)} latent samples")
    
    def __len__(self):
        return len(self.latents)
    
    def __getitem__(self, idx):
        return self.latents[idx].float(), self.labels[idx].long()


class LatentDataset(Dataset):
    """预编码的 Latent 数据集 (按类别文件夹格式)"""
    def __init__(self, latent_dir: str):
        self.latent_dir = Path(latent_dir)
        self.samples = []
        
        for class_dir in self.latent_dir.iterdir():
            if class_dir.is_dir() and class_dir.name.isdigit():
                class_idx = int(class_dir.name)
                for f in class_dir.glob('*.pt'):
                    self.samples.append((f, class_idx))
        
        if is_main_process():
            print(f"Found {len(self.samples)} latent samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        latent = torch.load(path, map_location='cpu')
        return latent, label


class DummyLatentDataset(Dataset):
    """测试用虚拟数据集"""
    def __init__(self, num_samples=100000):
        self.num_samples = num_samples
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        latent = torch.randn(4, 32, 32) * VAE_SCALE_FACTOR
        label = idx % 1000
        return latent, label


class iTARFlowTrainer:
    """iTARFlow 多卡训练器"""
    
    def __init__(self, config, local_rank, world_size, save_dir='./checkpoints/forward', use_wandb=False):
        self.config = config
        self.local_rank = local_rank
        self.world_size = world_size
        self.device = torch.device(f'cuda:{local_rank}')
        self.save_dir = Path(save_dir)
        self.use_wandb = use_wandb and WANDB_AVAILABLE and is_main_process()
        
        if is_main_process():
            self.save_dir.mkdir(parents=True, exist_ok=True)
            print("Initializing iTARFlow...")
        
        # 模型
        self.model = iTARFlow(config.model).to(self.device)
        
        # DDP 包装
        if world_size > 1:
            self.model = DDP(self.model, device_ids=[local_rank])
        
        # torch.compile 加速
        if hasattr(torch, 'compile'):
            if is_main_process():
                print("Compiling model with torch.compile...")
            self.model = torch.compile(self.model)
        
        # 统计参数量
        num_params = sum(p.numel() for p in self.model.parameters()) / 1e6
        if is_main_process():
            print(f"Model parameters: {num_params:.1f}M")
            print(f"World size: {world_size}")
        
        # 优化器
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.training.learning_rate,
            betas=(config.training.beta1, config.training.beta2),
            weight_decay=config.training.weight_decay
        )
        
        # 学习率调度
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config.training.total_epochs
        )
        
        # 混合精度
        self.scaler = GradScaler()
        
        # 状态
        self.epoch = 0
        self.global_step = 0
        self.best_nll = float('inf')
        self.loss_history = []
    
    def train_epoch(self, dataloader, sampler, grad_accum_steps=4):
        """训练一个 epoch"""
        self.model.train()
        if sampler is not None:
            sampler.set_epoch(self.epoch)
        
        total_nll = 0
        num_batches = 0
        
        self.optimizer.zero_grad()
        
        for batch_idx, (latents, labels) in enumerate(dataloader):
            latents = latents.to(self.device)
            labels = labels.to(self.device)
            
            with autocast(enabled=True, dtype=torch.bfloat16):
                # 计算 log p(x)
                log_prob = self.model.module.log_prob(latents, labels) if hasattr(self.model, 'module') else self.model.log_prob(latents, labels)
                nll = -log_prob.mean()
                
                # 梯度累积
                loss = nll / grad_accum_steps
            
            self.scaler.scale(loss).backward()
            
            if (batch_idx + 1) % grad_accum_steps == 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                self.global_step += 1
            
            total_nll += nll.item()
            num_batches += 1
            
            if (batch_idx + 1) % 100 == 0 and is_main_process():
                print(f"  Batch {batch_idx+1}/{len(dataloader)}: NLL={nll.item():.4f}")
                
                if self.use_wandb:
                    wandb.log({
                        "train/nll": nll.item(),
                        "train/lr": self.optimizer.param_groups[0]['lr'],
                        "train/step": self.global_step,
                    })
        
        self.scheduler.step()
        
        # 同步所有进程的 loss
        avg_nll = total_nll / num_batches
        if self.world_size > 1:
            avg_nll_tensor = torch.tensor(avg_nll, device=self.device)
            dist.all_reduce(avg_nll_tensor, op=dist.ReduceOp.AVG)
            avg_nll = avg_nll_tensor.item()
        
        return avg_nll
    
    def train(self, dataloader, sampler, num_epochs, grad_accum_steps=4):
        """完整训练"""
        if is_main_process():
            print(f"\n{'='*60}")
            print(f"Training iTARFlow for {num_epochs} epochs")
            print(f"Batch size per GPU: {dataloader.batch_size}")
            print(f"Effective batch size: {dataloader.batch_size * self.world_size * grad_accum_steps}")
            print(f"{'='*60}\n")
        
        for epoch in range(num_epochs):
            self.epoch = epoch
            start = time.time()
            
            if is_main_process():
                print(f"Epoch {epoch+1}/{num_epochs}")
            
            avg_nll = self.train_epoch(dataloader, sampler, grad_accum_steps)
            
            elapsed = time.time() - start
            lr = self.optimizer.param_groups[0]['lr']
            
            if is_main_process():
                print(f"  Completed in {elapsed:.1f}s")
                print(f"  Average NLL: {avg_nll:.4f}")
                print(f"  Learning Rate: {lr:.6f}")
                
                self.loss_history.append({'epoch': epoch, 'nll': avg_nll})
                
                if self.use_wandb:
                    wandb.log({
                        "epoch/nll": avg_nll,
                        "epoch/lr": lr,
                        "epoch/time": elapsed,
                        "epoch": epoch + 1,
                    })
                
                # 保存最佳
                if avg_nll < self.best_nll:
                    self.best_nll = avg_nll
                    self.save_checkpoint('best_forward.pt')
                    print(f"  ✓ New best model!")
                
                # 定期保存
                if (epoch + 1) % 5 == 0:
                    self.save_checkpoint(f'forward_epoch_{epoch+1}.pt')
            
            # 同步所有进程
            if self.world_size > 1:
                dist.barrier()
        
        if is_main_process():
            self.save_checkpoint('forward_final.pt')
            print("\nTraining completed!")
    
    def save_checkpoint(self, filename):
        if not is_main_process():
            return
        path = self.save_dir / filename
        model_state = self.model.module.state_dict() if hasattr(self.model, 'module') else self.model.state_dict()
        # 移除 torch.compile 的 _orig_mod 前缀
        model_state = {k.replace('_orig_mod.', ''): v for k, v in model_state.items()}
        torch.save({
            'epoch': self.epoch,
            'global_step': self.global_step,
            'model': model_state,
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
            'scaler': self.scaler.state_dict(),
            'best_nll': self.best_nll,
            'loss_history': self.loss_history,
            'config': self.config
        }, path)
        print(f"  Saved: {path}")
    
    def load_checkpoint(self, path):
        ckpt = torch.load(path, map_location=self.device)
        state_dict = ckpt['model']
        if any(k.startswith('_orig_mod.') for k in state_dict.keys()):
            state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}
        
        if hasattr(self.model, 'module'):
            self.model.module.load_state_dict(state_dict)
        else:
            self.model.load_state_dict(state_dict)
        
        self.optimizer.load_state_dict(ckpt['optimizer'])
        self.scheduler.load_state_dict(ckpt['scheduler'])
        self.scaler.load_state_dict(ckpt['scaler'])
        self.epoch = ckpt['epoch']
        self.global_step = ckpt['global_step']
        self.best_nll = ckpt['best_nll']
        if is_main_process():
            print(f"Loaded checkpoint from epoch {self.epoch}, NLL={self.best_nll:.4f}")


def main():
    parser = argparse.ArgumentParser(description='Train iTARFlow (Forward Model) - Multi-GPU')
    parser.add_argument('--data_dir', type=str, default='./latents/train')
    parser.add_argument('--save_dir', type=str, default='./checkpoints/forward')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size per GPU')
    parser.add_argument('--grad_accum', type=int, default=4)
    parser.add_argument('--lr', type=float, default=4e-4)
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--dummy', action='store_true')
    parser.add_argument('--full_scale', action='store_true')
    parser.add_argument('--wandb', action='store_true', help='Enable WandB logging')
    parser.add_argument('--wandb_project', type=str, default='biflow-forward')
    parser.add_argument('--wandb_name', type=str, default=None)
    args = parser.parse_args()
    
    # 初始化分布式
    rank, local_rank, world_size = setup_distributed()
    
    if is_main_process():
        print(f"Device: cuda:{local_rank}, World size: {world_size}")
        if not WANDB_AVAILABLE:
            print("Warning: wandb not installed.")
    
    # 配置
    config = BiFlowConfig()
    if args.full_scale:
        config.model.hidden_dim = 384
        config.model.num_heads = 6
        config.model.num_blocks = 9
        config.model.layers_per_block = 8
    else:
        config.model.hidden_dim = 256
        config.model.num_heads = 4
        config.model.num_blocks = 6
        config.model.layers_per_block = 4
    
    config.training.learning_rate = args.lr
    config.training.total_epochs = args.epochs
    
    # 初始化 WandB (仅主进程)
    use_wandb = args.wandb and WANDB_AVAILABLE and is_main_process()
    if use_wandb:
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_name or f"forward-{world_size}gpu-{time.strftime('%m%d-%H%M')}",
            config={
                "model": vars(config.model),
                "training": vars(config.training),
                "batch_size_per_gpu": args.batch_size,
                "grad_accum": args.grad_accum,
                "world_size": world_size,
                "effective_batch": args.batch_size * world_size * args.grad_accum,
            }
        )
        print("WandB initialized!")
    
    # 数据
    if args.dummy:
        dataset = DummyLatentDataset(100000)
    else:
        # 优先使用 shard 格式，否则使用按类别文件夹格式
        shard_files = list(Path(args.data_dir).glob('shard_*.pt'))
        if shard_files:
            dataset = ShardedLatentDataset(args.data_dir)
        else:
            dataset = LatentDataset(args.data_dir)
    
    # 分布式采样器
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=8,
        pin_memory=True,
        drop_last=True
    )
    
    # 训练
    trainer = iTARFlowTrainer(config, local_rank, world_size, args.save_dir, use_wandb=use_wandb)
    
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    try:
        trainer.train(dataloader, sampler, args.epochs, args.grad_accum)
    finally:
        if use_wandb:
            wandb.finish()
        cleanup_distributed()


if __name__ == '__main__':
    main()
