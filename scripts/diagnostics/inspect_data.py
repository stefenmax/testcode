"""
数据质量检查工具
检查 Latent 数据是否存在 NaN/Inf 或异常值
"""
import torch
import os
from pathlib import Path

# 检查前 10 个 shard
data_dir = Path("latents/train")


def inspect_data():
    print("🔍 Inspecting latent data quality...")
    print(f"   Data directory: {data_dir}")
    print("-" * 50)
    
    for i in range(10):
        shard_path = data_dir / f"shard_{i:05d}.pt"
        if shard_path.exists():
            print(f"Checking {shard_path.name}...")
            data = torch.load(shard_path)
            latents = data['latents']
            
            # 检查 NaN 和 Inf
            if torch.isnan(latents).any() or torch.isinf(latents).any():
                print(f"❌ ALARM: Found NaN/Inf in shard {i}!")
                break
            
            # 检查数值范围
            print(f"  Max: {latents.max():.4f}, Min: {latents.min():.4f}, Mean: {latents.mean():.4f}")
            
            # 正常范围应该是 -10 到 10 左右（因为是高斯分布附近）
            if latents.abs().max() > 20:
                print(f"⚠️ Warning: Latent values seem too large! (>20)")
    
    print("-" * 50)
    print("✅ Data inspection complete.")


if __name__ == "__main__":
    inspect_data()
