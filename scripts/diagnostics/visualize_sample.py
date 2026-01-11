"""
采样可视化工具
从 Reverse Model 生成样本并保存为图片
"""
import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from biflow import BiFlowConfig, BiFlowReverseModel
from diffusers import AutoencoderKL
from torchvision.utils import save_image

# === 配置区 ===
device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt_path = "checkpoints/reverse/best_reverse.pt"
vae_path = "stabilityai/sd-vae-ft-mse"
output_path = "results/sample_preview.png"


def visualize_sample(cfg_scale_value=2.0, ckpt_path=None):
    print("🎨 Loading Reverse Model...")
    
    config = BiFlowConfig()
    config.model.hidden_dim = 256
    config.model.num_heads = 4
    config.model.num_blocks = 6
    config.model.layers_per_block = 4
    
    model = BiFlowReverseModel(config.model).to(device)
    
    # 使用指定的 checkpoint 路径
    if ckpt_path is None:
        ckpt_path = "checkpoints/reverse/best_reverse.pt"
    
    ckpt = torch.load(ckpt_path, map_location=device)
    
    state_dict = {k.replace('_orig_mod.', '').replace('module.', ''): v for k, v in ckpt['reverse_model'].items()}
    model.load_state_dict(state_dict)
    model.eval()
    
    # 加载 VAE
    print("🎨 Loading VAE...")
    try:
        vae = AutoencoderKL.from_pretrained(vae_path).to(device)
    except:
        vae = AutoencoderKL.from_pretrained(vae_path, subfolder="vae").to(device)
    vae.eval()
    
    # 采样
    print(f"🎲 Sampling with CFG={cfg_scale_value}...")
    z = torch.randn(4, 4, 32, 32, device=device)
    labels = torch.tensor([207, 360, 387, 971], device=device)  # 金毛, 水獭, 猕猴, 气泡
    cfg_scale = torch.full((4,), cfg_scale_value, device=device)
    
    with torch.no_grad():
        x_recon, _ = model(z, labels, cfg_scale)
        images = vae.decode(x_recon / 0.18215).sample
        images = ((images + 1) / 2).clamp(0, 1)
        
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        save_image(images, output_path, nrow=2)
    
    print(f"✅ Saved to {output_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=float, default=2.0, help='CFG scale')
    parser.add_argument('--output', type=str, default='results/sample_preview.png')
    parser.add_argument('--ckpt', type=str, default=None, help='Checkpoint path')
    parser.add_argument('--steps', type=int, default=1, help='Sampling steps (not used in current implementation)')
    args = parser.parse_args()
    
    output_path = args.output
    visualize_sample(args.cfg, args.ckpt)
