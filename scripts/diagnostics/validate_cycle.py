"""
双向一致性验证工具 (Phase 3)
检查 Forward + Reverse 的 Round-Trip 重建误差
期望: MSE < 0.02
"""
import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from biflow import BiFlowConfig, iTARFlow, BiFlowReverseModel

# === 配置区 ===
device = "cuda" if torch.cuda.is_available() else "cpu"
forward_ckpt = "checkpoints/forward/best_forward.pt"
reverse_ckpt = "checkpoints/reverse/best_reverse.pt"


def validate_cycle():
    print(f"🔍 Loading models...")
    
    config = BiFlowConfig()
    config.model.hidden_dim = 256
    config.model.num_heads = 4
    config.model.num_blocks = 6
    config.model.layers_per_block = 4
    
    # 1. 加载 Forward Model
    f_model = iTARFlow(config.model).to(device)
    f_ckpt = torch.load(forward_ckpt, map_location=device)
    f_state = {k.replace('_orig_mod.', '').replace('module.', ''): v for k, v in f_ckpt['model'].items()}
    f_model.load_state_dict(f_state)
    f_model.eval()
    
    # 2. 加载 Reverse Model
    r_model = BiFlowReverseModel(config.model).to(device)
    r_ckpt = torch.load(reverse_ckpt, map_location=device)
    r_state = {k.replace('_orig_mod.', '').replace('module.', ''): v for k, v in r_ckpt['reverse_model'].items()}
    r_model.load_state_dict(r_state)
    r_model.eval()
    
    # 3. 构造测试数据 (使用真实 Latent)
    print("🧪 Loading REAL test data from disk...")
    import glob
    import os
    
    # 自动搜索 shard 文件
    files = sorted(glob.glob("latents/train/shard_*.pt"))
    if not files:
        # Fallback 到普通文件夹结构
        files = sorted(glob.glob("latents/train/**/*.pt", recursive=True))
    
    if len(files) > 0:
        print(f"   📂 Found {len(files)} data files. Using: {files[0]}")
        data = torch.load(files[0], map_location=device)
        
        # 判断格式并提取
        if isinstance(data, dict) and 'latents' in data:  # Shard 格式
            real_x = data['latents'][:32].float().to(device)
            labels = data['labels'][:32].long().to(device)
        else:  # 单文件格式 (如果 fallback)
            print("   ⚠️ Warning: Data format not recognized, falling back to random.")
            real_x = torch.randn(32, 4, 32, 32).to(device) * 0.18215
            labels = torch.randint(0, 1000, (32,)).to(device)
    else:
        print("   ⚠️ Warning: No real data found, falling back to random.")
        real_x = torch.randn(32, 4, 32, 32).to(device) * 0.18215
        labels = torch.randint(0, 1000, (32,)).to(device)
    
    print(f"   Stats -> Mean: {real_x.mean():.4f}, Std: {real_x.std():.4f}")
    
    # === 双向测试 ===
    print("🔄 Running Round-Trip Check...")
    
    with torch.no_grad():
        # Forward: X -> Z
        z_fwd, _, _ = f_model(real_x, labels)
        
        z_mean = z_fwd.mean().item()
        z_std = z_fwd.std().item()
        print(f"   [Forward] Z_Mean: {z_mean:.4f}, Z_Std: {z_std:.4f}")
        
        # Reverse: Z -> X_recon
        cfg_scale = torch.full((32,), 1.0, device=device)
        x_recon, _ = r_model(z_fwd, labels, cfg_scale)
        
        # 计算误差
        mse = torch.mean((real_x - x_recon) ** 2).item()
        mae = torch.mean(torch.abs(real_x - x_recon)).item()
    
    print("-" * 40)
    print(f"📊 Phase 3 Health Report:")
    print(f"   Reconstruction MSE: {mse:.6f}")
    print(f"   Reconstruction MAE: {mae:.6f}")
    print("-" * 40)
    
    if mse < 0.005:
        print("✅ 完美！双向完全打通")
        return True
    elif mse < 0.02:
        print("🆗 正常，正在收敛中")
        return True
    else:
        print("❌ 警告，对齐较差，继续训练")
        return False


if __name__ == "__main__":
    validate_cycle()
