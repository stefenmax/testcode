"""
Forward Model 验证工具 (Phase 2)
使用真实 Latent 数据验证 Forward Model 的 Z 空间分布
期望: Z Mean ≈ 0.0, Z Std ≈ 1.0
"""
import torch
import os
import sys
import glob

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from biflow import BiFlowConfig, iTARFlow

# === 配置区 ===
device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt_path = "checkpoints/forward/best_forward.pt"
data_root = "latents/train"


def validate_forward():
    print(f"🔍 Loading Forward Model from {ckpt_path}...")
    
    config = BiFlowConfig()
    # 确保维度与训练时一致 (Small: 256, Large: 384)
    config.model.hidden_dim = 256
    config.model.num_heads = 4
    config.model.num_blocks = 6
    config.model.layers_per_block = 4
    
    model = iTARFlow(config.model).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    
    # 加载权重
    state_dict = ckpt['model']
    state_dict = {k.replace('_orig_mod.', '').replace('module.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model.eval()
    
    # === 寻找真实数据 ===
    print(f"📂 Searching for real latents in {data_root}...")
    
    files = sorted(glob.glob(os.path.join(data_root, "shard_*.pt")))
    use_shard = True
    
    if not files:
        files = sorted(glob.glob(os.path.join(data_root, "**/*.pt"), recursive=True))
        use_shard = False
    
    if not files:
        print("❌ Error: No .pt files found in latents/train! Please check path.")
        return
    
    print(f"   Found {len(files)} files. Testing with: {files[0]}")
    
    # === 加载数据 ===
    data = torch.load(files[0], map_location=device)
    
    if use_shard:
        latents = data['latents'][:128].float().to(device)
        labels = data['labels'][:128].long().to(device)
    else:
        latents = data.unsqueeze(0).repeat(32, 1, 1, 1).float().to(device)
        try:
            parent_dir = os.path.basename(os.path.dirname(files[0]))
            label_idx = int(parent_dir)
        except:
            label_idx = 0
        labels = torch.full((32,), label_idx, device=device).long()
    
    print(f"   Loaded Batch Shape: {latents.shape}")
    print(f"   Input Real Latent Stats -> Mean: {latents.mean():.4f}, Std: {latents.std():.4f} (Should be ~0.18)")
    
    # === 核心测试 ===
    print("-" * 60)
    print("🚀 Running Forward Pass on REAL DATA...")
    
    with torch.no_grad():
        z, _, _ = model(latents, labels)
    
    z_mean = z.mean().item()
    z_std = z.std().item()
    
    print("-" * 60)
    print(f"📊 Final Report (Phase 2 Health Check):")
    print(f"   Output Z Mean: {z_mean:.4f}  (Target: 0.00)")
    print(f"   Output Z Std : {z_std:.4f}   (Target: 1.00)")
    print("-" * 60)
    
    # === 判定 ===
    if 0.90 <= z_std <= 1.10:
        print("✅ 完美 (Excellent)! 模型对真实数据的理解非常透彻。")
        return True
    elif 0.80 <= z_std < 0.90:
        print("🆗 合格 (Good). 虽然有点保守，但作为生成模型的老师足够了。")
        return True
    else:
        print("⚠️ 偏差 (Deviation). 如果 Std < 0.8 或 > 1.2，可能影响生成多样性。")
        return False


if __name__ == "__main__":
    validate_forward()
