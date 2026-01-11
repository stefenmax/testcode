"""
阶段四：评估 - 生成样本并计算 FID
"""
import torch
import torch.nn as nn
from torch.cuda.amp import autocast
from pathlib import Path
import argparse
import sys
import os
from tqdm import tqdm
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from biflow import BiFlowConfig, BiFlowReverseModel


VAE_SCALE_FACTOR = 0.18215


def load_reverse_model(ckpt_path, device):
    """加载训练好的 Reverse Model"""
    ckpt = torch.load(ckpt_path, map_location=device)
    config = ckpt['config']
    
    model = BiFlowReverseModel(config.model).to(device)
    model.load_state_dict(ckpt['reverse_model'])
    model.eval()
    
    return model, config


def load_vae(vae_path, device):
    """加载 VAE Decoder"""
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(vae_path, subfolder="vae").to(device)
    vae.eval()
    return vae


@torch.no_grad()
def generate_samples(model, vae, num_samples, batch_size, cfg_scale, device, output_dir):
    """生成样本并保存"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    num_batches = (num_samples + batch_size - 1) // batch_size
    sample_idx = 0
    
    print(f"Generating {num_samples} samples with CFG={cfg_scale}...")
    
    for _ in tqdm(range(num_batches)):
        B = min(batch_size, num_samples - sample_idx)
        
        # 采样噪声
        z = torch.randn(B, 4, 32, 32, device=device)
        labels = torch.randint(0, 1000, (B,), device=device)
        cfg = torch.full((B,), cfg_scale, device=device)
        
        # 生成 latent
        with autocast(dtype=torch.bfloat16):
            x_latent, _ = model(z, labels, cfg, return_trajectory=False)
        
        # 解码为图像
        x_latent = x_latent.float() / VAE_SCALE_FACTOR
        images = vae.decode(x_latent).sample
        images = (images.clamp(-1, 1) + 1) / 2  # -> [0, 1]
        images = (images * 255).to(torch.uint8)
        
        # 保存
        for i in range(B):
            img = images[i].permute(1, 2, 0).cpu().numpy()
            from PIL import Image
            Image.fromarray(img).save(output_dir / f'{sample_idx:06d}.png')
            sample_idx += 1
    
    print(f"Saved {sample_idx} images to {output_dir}")
    return output_dir


def compute_fid(generated_dir, reference_dir):
    """计算 FID (需要安装 clean-fid)"""
    try:
        from cleanfid import fid
        score = fid.compute_fid(str(generated_dir), str(reference_dir))
        return score
    except ImportError:
        print("Warning: clean-fid not installed. Run: pip install clean-fid")
        return None


def main():
    parser = argparse.ArgumentParser(description='Evaluate BiFlow')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to trained Reverse Model checkpoint')
    parser.add_argument('--vae_path', type=str, default='stabilityai/sd-vae-ft-mse')
    parser.add_argument('--output_dir', type=str, default='./generated')
    parser.add_argument('--num_samples', type=int, default=50000)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--cfg_scale', type=float, default=2.0)
    parser.add_argument('--reference_dir', type=str, default=None,
                        help='Path to reference images for FID calculation')
    parser.add_argument('--skip_generation', action='store_true',
                        help='Skip generation, only compute FID')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # 加载模型
    print(f"Loading model from {args.checkpoint}...")
    model, config = load_reverse_model(args.checkpoint, device)
    
    print(f"Loading VAE from {args.vae_path}...")
    vae = load_vae(args.vae_path, device)
    
    # 生成样本
    if not args.skip_generation:
        output_dir = generate_samples(
            model, vae,
            args.num_samples,
            args.batch_size,
            args.cfg_scale,
            device,
            args.output_dir
        )
    else:
        output_dir = Path(args.output_dir)
    
    # 计算 FID
    if args.reference_dir:
        print(f"\nComputing FID against {args.reference_dir}...")
        fid_score = compute_fid(output_dir, args.reference_dir)
        if fid_score is not None:
            print(f"\n{'='*40}")
            print(f"FID Score: {fid_score:.2f}")
            print(f"{'='*40}")
            
            # 保存结果
            with open(output_dir / 'fid_result.txt', 'w') as f:
                f.write(f"FID: {fid_score:.4f}\n")
                f.write(f"Samples: {args.num_samples}\n")
                f.write(f"CFG Scale: {args.cfg_scale}\n")
    else:
        print("\nNo reference directory provided. Skipping FID calculation.")
        print("To compute FID, run with --reference_dir /path/to/imagenet/val")


if __name__ == '__main__':
    main()
