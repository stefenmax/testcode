"""
阶段三：训练逆向模型 (BiFlow Reverse Model) - 多卡 DDP 版本
使用训练好的 Forward Model 指导 Reverse Model
Loss: Alignment + Reconstruction + Perceptual (VGG + ConvNeXt)
使用方式: torchrun --nproc_per_node=6 scripts/03_train_reverse.py [args]
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from torch.cuda.amp import autocast, GradScaler
from pathlib import Path
import argparse
import time
import sys
import os

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from biflow import BiFlowConfig, iTARFlow, BiFlowReverseModel

VAE_SCALE_FACTOR = 0.18215

def setup_distributed():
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


class NormalizedAlignmentLoss(nn.Module):
    def __init__(self, p=1.0):
        super().__init__()
        self.p = p
    
    def forward(self, forward_traj, reverse_traj):
        total = 0
        for fwd, rev in zip(forward_traj, reverse_traj):
            mse = F.mse_loss(rev, fwd.detach(), reduction='mean')
            if self.p != 0:
                w = (fwd.detach() ** 2).mean() ** (self.p / 2)
                mse = mse * w / (w + 1e-8)
            total += mse
        return total / len(forward_traj)

class VGGLoss(nn.Module):
    def __init__(self):
        super().__init__()
        import torchvision.models as models
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        self.features = nn.Sequential(*list(vgg.features)[:23]).eval()
        for p in self.features.parameters():
            p.requires_grad = False
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1))
    
    def forward(self, pred, target):
        pred = (pred + 1) / 2
        target = (target + 1) / 2
        pred = (pred - self.mean) / self.std
        target = (target - self.mean) / self.std
        return F.mse_loss(self.features(pred), self.features(target))

class ConvNeXtLoss(nn.Module):
    def __init__(self):
        super().__init__()
        import torchvision.models as models
        cn = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        self.features = nn.Sequential(*list(cn.features)[:6]).eval()
        for p in self.features.parameters():
            p.requires_grad = False
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1))
    
    def forward(self, pred, target):
        pred = (pred + 1) / 2
        target = (target + 1) / 2
        pred = (pred - self.mean) / self.std
        target = (target - self.mean) / self.std
        return F.mse_loss(self.features(pred), self.features(target))

class LatentDataset(Dataset):
    """支持两种格式：shard 格式和按类别文件夹格式"""
    def __init__(self, latent_dir):
        latent_dir = Path(latent_dir)
        
        # 优先检查 shard 格式
        shard_files = sorted(latent_dir.glob('shard_*.pt'))
        if shard_files:
            if is_main_process():
                print(f"Found {len(shard_files)} shard files, loading...")
            all_latents = []
            all_labels = []
            for sf in shard_files:
                data = torch.load(sf, map_location='cpu')
                all_latents.append(data['latents'])
                all_labels.append(data['labels'])
            self.latents = torch.cat(all_latents, dim=0)
            self.labels = torch.cat(all_labels, dim=0)
            self.use_shard = True
            if is_main_process():
                print(f"Found {len(self.latents)} samples")
        else:
            # 按类别文件夹格式
            self.samples = []
            for class_dir in latent_dir.iterdir():
                if class_dir.is_dir() and class_dir.name.isdigit():
                    class_idx = int(class_dir.name)
                    for f in class_dir.glob('*.pt'):
                        self.samples.append((f, class_idx))
            self.use_shard = False
            if is_main_process():
                print(f"Found {len(self.samples)} samples")
    
    def __len__(self):
        if self.use_shard:
            return len(self.latents)
        return len(self.samples)
    
    def __getitem__(self, idx):
        if self.use_shard:
            return self.latents[idx].float(), self.labels[idx].long()
        path, label = self.samples[idx]
        return torch.load(path, map_location='cpu'), label

class DummyDataset(Dataset):
    def __init__(self, n=100000, latent_size=64):
        self.n = n
        self.latent_size = latent_size
    def __len__(self):
        return self.n
    def __getitem__(self, i):
        # 去掉 * VAE_SCALE_FACTOR，保持标准差为 1，与真实数据一致
        return torch.randn(4, self.latent_size, self.latent_size), i % 1000


class BiFlowReverseTrainer:
    def __init__(self, config, local_rank, world_size, save_dir, forward_ckpt=None, vae_path=None, use_wandb=False):
        self.config = config
        self.local_rank = local_rank
        self.world_size = world_size
        self.device = torch.device(f'cuda:{local_rank}')
        self.save_dir = Path(save_dir)
        self.use_wandb = use_wandb and WANDB_AVAILABLE and is_main_process()
        self.global_step = 0
        
        if is_main_process():
            self.save_dir.mkdir(parents=True, exist_ok=True)
            self.sample_dir = self.save_dir / 'samples'
            self.sample_dir.mkdir(exist_ok=True)
        
        self.fixed_seed = 42
        self.fixed_classes = [207, 360, 387, 971]
        
        if is_main_process():
            print("Loading Forward Model...")
        self.forward_model = iTARFlow(config.model).to(self.device)
        if forward_ckpt:
            ckpt = torch.load(forward_ckpt, map_location=self.device, weights_only=False)
            state_dict = ckpt['model']
            if any(k.startswith('_orig_mod.') for k in state_dict.keys()):
                state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}
            self.forward_model.load_state_dict(state_dict)
            if is_main_process():
                print(f"  Loaded from {forward_ckpt}")
        else:
            # 强制报错，不准用随机权重
            raise ValueError("❌ 致命错误：必须提供 forward_ckpt！Forward Model 不能用随机权重。")
        self.forward_model.eval()
        for p in self.forward_model.parameters():
            p.requires_grad = False
        
        if is_main_process():
            print("Initializing Reverse Model...")
        self.reverse_model = BiFlowReverseModel(config.model).to(self.device)
        
        if world_size > 1:
            self.reverse_model = DDP(self.reverse_model, device_ids=[local_rank])
        
        if hasattr(torch, 'compile'):
            if is_main_process():
                print("Compiling model with torch.compile...")
            self.reverse_model = torch.compile(self.reverse_model)
        
        num_params = sum(p.numel() for p in self.reverse_model.parameters()) / 1e6
        if is_main_process():
            print(f"  Parameters: {num_params:.1f}M, World size: {world_size}")
        
        self.vae = None
        if vae_path:
            if is_main_process():
                print(f"Loading VAE from {vae_path}...")
            try:
                from diffusers import AutoencoderKL
                try:
                    self.vae = AutoencoderKL.from_pretrained(vae_path).to(self.device)
                except:
                    self.vae = AutoencoderKL.from_pretrained(vae_path, subfolder="vae").to(self.device)
                self.vae.eval()
                for p in self.vae.parameters():
                    p.requires_grad = False
                if is_main_process():
                    print("  VAE loaded!")
            except Exception as e:
                if is_main_process():
                    print(f"  Warning: {e}")
        
        self.align_loss = NormalizedAlignmentLoss()
        self.recon_loss = nn.MSELoss()
        if self.vae:
            self.vgg_loss = VGGLoss().to(self.device)
            self.convnext_loss = ConvNeXtLoss().to(self.device)
        
        self.optimizer = torch.optim.AdamW(
            self.reverse_model.parameters(),
            lr=config.training.learning_rate,
            betas=(config.training.beta1, config.training.beta2)
        )
        self.scaler = GradScaler()
        self.epoch = 0
        self.best_loss = float('inf')
    
    def _get_model(self):
        model = self.reverse_model
        if hasattr(model, 'module'):
            model = model.module
        if hasattr(model, '_orig_mod'):
            model = model._orig_mod
        return model
    
    @torch.no_grad()
    def decode(self, latent):
        if self.vae is None:
            return None
        return self.vae.decode(latent / VAE_SCALE_FACTOR).sample.clamp(-1, 1)

    
    def train_epoch(self, loader, sampler, grad_accum=8, perceptual_every=2):
        self.reverse_model.train()
        if sampler is not None:
            sampler.set_epoch(self.epoch)
        
        losses = {'align': 0, 'recon': 0, 'vgg': 0, 'convnext': 0, 'total': 0}
        n = 0
        self.optimizer.zero_grad()
        
        for i, (latents, labels) in enumerate(loader):
            latents = latents.to(self.device)
            labels = labels.to(self.device)
            B = latents.shape[0]
            
            noise = torch.randn_like(latents) * 0.5  # 增大噪声强度 (相对于 latent std ~0.8)
            noisy = latents + noise
            cfg = torch.rand(B, device=self.device) * self.config.model.cfg_max
            
            do_perceptual = self.vae and (i % perceptual_every == 0)
            
            with autocast(dtype=torch.bfloat16):
                with torch.no_grad():
                    z, _, fwd_traj = self.forward_model(noisy, labels)
                
                if hasattr(self.reverse_model, 'module'):
                    x_recon, rev_traj = self.reverse_model.module(z, labels, cfg)
                else:
                    x_recon, rev_traj = self.reverse_model(z, labels, cfg)
                
                # 修复：rev_traj 在 Reverse Model 返回前已做 [::-1]，变成 [proj_1, ..., proj_N]
                # fwd_traj = [z_in, h1, h2, ..., hN]，长度 N+1
                # 应该让 proj_k 对齐 h_k，即 fwd_traj[1:] 对齐 rev_traj
                l_align = self.align_loss(fwd_traj[1:], rev_traj)
                l_recon = self.recon_loss(x_recon, latents)
                total = l_align + l_recon
                
                l_vgg = l_cn = torch.tensor(0.0, device=self.device)
                if do_perceptual:
                    with torch.no_grad():
                        img_gt = self.decode(latents)
                    img_pred = self.decode(x_recon.float())
                    if img_gt is not None and img_pred is not None:
                        l_vgg = self.vgg_loss(img_pred, img_gt) * 1.0
                        l_cn = self.convnext_loss(img_pred, img_gt) * 0.4
                        total = total + l_vgg + l_cn
                
                total = total / grad_accum
            
            self.scaler.scale(total).backward()
            
            if (i + 1) % grad_accum == 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.reverse_model.parameters(), 1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                self.global_step += 1
            
            losses['align'] += l_align.item()
            losses['recon'] += l_recon.item()
            losses['vgg'] += l_vgg.item()
            losses['convnext'] += l_cn.item()
            losses['total'] += total.item() * grad_accum
            n += 1
            
            if (i + 1) % 100 == 0 and is_main_process():
                print(f"  [{i+1}/{len(loader)}] align={l_align.item():.4f} recon={l_recon.item():.4f} vgg={l_vgg.item():.4f}")
                if self.use_wandb:
                    wandb.log({"train/align": l_align.item(), "train/recon": l_recon.item(),
                               "train/vgg": l_vgg.item(), "train/step": self.global_step})
        
        result = {k: v/n for k, v in losses.items()}
        if self.world_size > 1:
            for k in result:
                t = torch.tensor(result[k], device=self.device)
                dist.all_reduce(t, op=dist.ReduceOp.AVG)
                result[k] = t.item()
        return result

    
    def train(self, loader, sampler, total_epochs, grad_accum=8, perceptual_every=2):
        # [优化] 从断点处继续，而不是从 0 开始
        start_epoch = self.epoch
        
        if is_main_process():
            print(f"\n{'='*60}")
            print(f"Training Reverse Model: epoch {start_epoch + 1} -> {total_epochs}")
            print(f"Batch size per GPU: {loader.batch_size}")
            print(f"Effective batch size: {loader.batch_size * self.world_size * grad_accum}")
            print(f"Perceptual loss: {'Enabled' if self.vae else 'Disabled'}")
            print(f"{'='*60}\n")
        
        for ep in range(start_epoch, total_epochs):
            self.epoch = ep
            t0 = time.time()
            if is_main_process():
                print(f"Epoch {ep+1}/{total_epochs}")
            
            losses = self.train_epoch(loader, sampler, grad_accum, perceptual_every)
            elapsed = time.time() - t0
            
            if is_main_process():
                print(f"  Time: {elapsed:.1f}s")
                print(f"  Align: {losses['align']:.6f}, Recon: {losses['recon']:.6f}")
                if self.vae:
                    print(f"  VGG: {losses['vgg']:.6f}, ConvNeXt: {losses['convnext']:.6f}")
                print(f"  Total: {losses['total']:.6f}")
                
                if self.use_wandb:
                    wandb.log({"epoch/align": losses['align'], "epoch/recon": losses['recon'],
                               "epoch/total": losses['total'], "epoch/time": elapsed, "epoch": ep + 1})
                
                if losses['total'] < self.best_loss:
                    self.best_loss = losses['total']
                    self.save('best_reverse.pt')
                    print("  ✓ Best model saved!")
                
                self._save_fixed_samples(ep + 1)
                
                if (ep + 1) % 2 == 0:
                    self.save(f'reverse_epoch_{ep+1}.pt')
            
            if self.world_size > 1:
                dist.barrier()
        
        if is_main_process():
            self.save('reverse_final.pt')
    
    @torch.no_grad()
    def _save_fixed_samples(self, epoch, cfg_scale=2.0):
        if not is_main_process() or self.vae is None:
            return
        self.reverse_model.eval()
        gen = torch.Generator(device=self.device).manual_seed(self.fixed_seed)
        labels = torch.tensor(self.fixed_classes, device=self.device)
        # 动态获取 Config 中的尺寸
        H = W = self.config.model.latent_size
        z = torch.randn(len(self.fixed_classes), 4, H, W, device=self.device, generator=gen)
        cfg = torch.full((len(self.fixed_classes),), cfg_scale, device=self.device)
        
        model = self._get_model()
        x_gen, _ = model(z, labels, cfg)
        images = self.decode(x_gen.float())
        
        if images is not None:
            from torchvision.utils import save_image
            images = ((images + 1) / 2).clamp(0, 1)
            save_image(images, self.sample_dir / f'epoch_{epoch:03d}.png', nrow=2, padding=2)
            print(f"  📸 Samples saved: {self.sample_dir / f'epoch_{epoch:03d}.png'}")
            if self.use_wandb:
                wandb.log({"fixed_samples": [wandb.Image(img.cpu()) for img in images], "epoch": epoch})
        self.reverse_model.train()
    
    def save(self, name):
        if not is_main_process():
            return
        model = self._get_model()
        state_dict = {k.replace('_orig_mod.', ''): v for k, v in model.state_dict().items()}
        torch.save({'epoch': self.epoch, 'reverse_model': state_dict, 'optimizer': self.optimizer.state_dict(),
                    'best_loss': self.best_loss, 'config': self.config}, self.save_dir / name)
        print(f"  Saved: {self.save_dir / name}")



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='./latents/train')
    parser.add_argument('--save_dir', type=str, default='./checkpoints/reverse')
    parser.add_argument('--forward_ckpt', type=str, default='./teacher_forward.pt')
    parser.add_argument('--resume_from', type=str, default='./student_base.pt', help='Resume from Phase 3 checkpoint')
    parser.add_argument('--vae_path', type=str, default='stabilityai/sd-vae-ft-mse')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--grad_accum', type=int, default=8)
    parser.add_argument('--perceptual_every', type=int, default=2)
    parser.add_argument('--lr', type=float, default=4e-4)
    parser.add_argument('--dummy', action='store_true')
    parser.add_argument('--full_scale', action='store_true')
    parser.add_argument('--wandb', action='store_true')
    parser.add_argument('--wandb_project', type=str, default='biflow')
    parser.add_argument('--wandb_name', type=str, default='biflow-reverse')
    args = parser.parse_args()
    
    # === [修复] 强制要求 Forward Ckpt ===
    # 无论是否 resume，都需要 Forward Model (Teacher) 来指导训练
    if not args.forward_ckpt:
        raise ValueError("❌ Error: --forward_ckpt is required! You need the Teacher model to train the Student.")
    
    rank, local_rank, world_size = setup_distributed()
    
    if is_main_process():
        print(f"Device: cuda:{local_rank}, World size: {world_size}")
    
    config = BiFlowConfig()
    if args.full_scale:
        # 显式确认使用 384 (其实 config.py 默认就是 384)
        print("⚡ Using Full Scale Model (384 dim)")
        config.model.hidden_dim = 384
        config.model.num_heads = 6
        config.model.num_blocks = 9
        config.model.layers_per_block = 8
    # 否则使用 config.py 的默认配置 (384 dim)
    # latent_size 已在 config.py 中设为 64 (对应 512px 图片)
    config.training.learning_rate = args.lr
    
    use_wandb = args.wandb and WANDB_AVAILABLE and is_main_process()
    if use_wandb:
        wandb.init(project=args.wandb_project,
                   name=args.wandb_name or f"reverse-{world_size}gpu-{time.strftime('%m%d-%H%M')}",
                   config={"batch_size_per_gpu": args.batch_size, "world_size": world_size,
                           "effective_batch": args.batch_size * world_size * args.grad_accum})
        print("WandB initialized!")
    
    dataset = DummyDataset(100000, config.model.latent_size) if args.dummy else LatentDataset(args.data_dir)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=(sampler is None),
                        sampler=sampler, num_workers=8, pin_memory=True, drop_last=True)
    
    trainer = BiFlowReverseTrainer(config, local_rank, world_size, args.save_dir,
                                   forward_ckpt=args.forward_ckpt,
                                   vae_path=args.vae_path if not args.dummy else None,
                                   use_wandb=use_wandb)
    
    # === Resume from Phase 3 checkpoint ===
    if args.resume_from and os.path.exists(args.resume_from):
        if is_main_process():
            print(f"♻️ Resuming from {args.resume_from}...")
        checkpoint = torch.load(args.resume_from, map_location=f'cuda:{local_rank}', weights_only=False)
        
        # 1. 加载模型权重
        pretrained_dict = {k.replace('module.', '').replace('_orig_mod.', ''): v 
                          for k, v in checkpoint['reverse_model'].items()}
        
        # === [修复] 智能解包，兼容 DDP 和 torch.compile ===
        model_to_load = trainer.reverse_model
        # 1. 解包 DDP
        if hasattr(model_to_load, 'module'):
            model_to_load = model_to_load.module
        # 2. 解包 torch.compile (OptimizedModule)
        if hasattr(model_to_load, '_orig_mod'):
            model_to_load = model_to_load._orig_mod
        # 3. 加载到最底层的模型里
        model_to_load.load_state_dict(pretrained_dict)
        
        # 2. 加载优化器 (如果存在且形状匹配)
        if 'optimizer' in checkpoint:
            try:
                trainer.optimizer.load_state_dict(checkpoint['optimizer'])
                # 强制修改学习率为新的 LR
                for param_group in trainer.optimizer.param_groups:
                    param_group['lr'] = args.lr
                if is_main_process():
                    print("  Optimizer state loaded")
            except Exception as e:
                if is_main_process():
                    print(f"  Optimizer state skipped (shape mismatch or resized checkpoint)")
        
        # 3. 恢复 Epoch 和 Best Loss (可选，从头开始也行)
        # 如果是 resized checkpoint，建议从 epoch 0 开始
        if 'resized' not in checkpoint:
            if 'epoch' in checkpoint:
                trainer.epoch = checkpoint['epoch']
            if 'best_loss' in checkpoint:
                trainer.best_loss = checkpoint['best_loss']
        else:
            if is_main_process():
                print("  Resized checkpoint detected, starting from epoch 0")
        
        if is_main_process():
            print(f"  Starting from epoch {trainer.epoch}, best_loss={trainer.best_loss:.6f}")
            print(f"  Learning rate: {args.lr}")
    
    try:
        trainer.train(loader, sampler, args.epochs, args.grad_accum, args.perceptual_every)
    finally:
        if use_wandb:
            wandb.finish()
        cleanup_distributed()


if __name__ == '__main__':
    main()
