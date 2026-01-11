# [ARCHIVED] 这个脚本使用随机噪声测试 Forward Model，只能检测严重的坍缩。
# 推荐使用 check_forward_real.py 进行更准确的测试。

# check_forward_z.py
import torch
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from biflow import BiFlowConfig, iTARFlow

# 1. 加载 Phase 2 模型
device = "cuda"
ckpt_path = "checkpoints/forward/best_forward.pt"

config = BiFlowConfig()
# 确保配置与训练时一致 (256维，不是384)
config.model.hidden_dim = 256
config.model.num_heads = 4
config.model.num_blocks = 6
config.model.layers_per_block = 4

model = iTARFlow(config.model).to(device)
ckpt = torch.load(ckpt_path, map_location=device)

# 处理权重键名
state_dict = {k.replace('_orig_mod.', '').replace('module.', ''): v for k, v in ckpt['model'].items()}
model.load_state_dict(state_dict)
model.eval()

# 2. 构造伪数据 (模拟真实 Latent)
# 假设 Latent 是标准正态分布附近的 (虽然会有偏差，但不影响结论)
x = torch.randn(32, 4, 32, 32).to(device) * 0.18215
labels = torch.randint(0, 1000, (32,)).to(device)

# 3. 前向传播
with torch.no_grad():
    z, _, _ = model(x, labels)

# 4. 检查统计量
print(f"Input Mean: {x.mean():.4f}, Std: {x.std():.4f}")
print("------------------------------------------------")
print(f"Output Z Mean: {z.mean():.4f} (Expect ~0.0)")
print(f"Output Z Std : {z.std().item():.4f} (Expect ~1.0)")
print("------------------------------------------------")

if abs(z.mean()) > 0.5 or abs(z.std() - 1.0) > 0.5:
    print("❌ 结论：Z 空间严重偏离高斯分布！Phase 2 训练无效。")
else:
    print("✅ 结论：Z 空间看起来正常。")
