import torch
import os
import sys

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from biflow import BiFlowConfig, iTARFlow


def check_invertibility():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🕵️‍♂️ Test Device: {device}")

    # 1. 加载 Forward Model 配置
    config = BiFlowConfig()
    # 注意：请确认您现在使用的是 small (256) 还是 full (384)
    # 既然您在跑 fine-tune，我假设是默认的 small
    config.model.hidden_dim = 256
    config.model.num_heads = 4
    config.model.num_blocks = 6
    config.model.layers_per_block = 4
    
    model = iTARFlow(config.model).to(device)
    
    # 加载训练好的权重
    ckpt_path = "checkpoints/forward/best_forward.pt"
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = {k.replace('_orig_mod.', '').replace('module.', ''): v for k, v in ckpt['model'].items()}
    model.load_state_dict(state_dict)
    model.eval()

    # 2. 制造一个假的输入 (模拟真实图片 Latent)
    # 形状: [Batch=2, Channel=4, H=32, W=32]
    x_input = torch.randn(2, 4, 32, 32).to(device)
    labels = torch.tensor([0, 1]).to(device)  # 随便给个标签

    print("\n🧪 Running Forward-Inverse Cycle Check...")
    print(f"   Input shape: {x_input.shape}")

    with torch.no_grad():
        # === 手动执行 Forward 流程 ===
        # 1. 准备条件 h
        h = model.patch_embed(x_input)
        class_token = model.class_embed(labels).unsqueeze(1)
        h = torch.cat([class_token, h], dim=1)
        h = h + model.pos_embed

        # 2. 准备数据 z
        z = model._flatten_input(x_input)

        # 3. 保存初始状态用于逆变换
        # 注意：Flow 的可逆性是基于"给定相同的条件 h"。
        # 在 BiFlow 中，h 是由 x 决定的。我们验证的是：
        # "如果我知道 x 的特征 h，我能不能无损地把 z 变回 x？"
        # 只要这一步成立，说明 z 保留了 x 的所有残差信息。
        h_forward = h.clone()
        h_inverse = h.clone()

        # 4. Forward Pass
        z_out = z
        for block in model.blocks:
            z_out, h_forward, _ = block(z_out, h_forward, clip_val=10.0)

        print(f"   Forward Done. Z stats: Mean={z_out.mean():.4f}, Std={z_out.std():.4f}")

        # === 手动执行 Inverse 流程 ===
        # 这是一个数学上的强制逆变换，用来验证模型结构的无损性
        z_rec = z_out
        for block in reversed(model.blocks):
            z_rec, h_inverse = block.inverse(z_rec, h_inverse, clip_val=10.0)

        # 5. 还原形状
        x_recon = model._unflatten_output(z_rec)

    # === 结果验证 ===
    # 比较原始输入 x_input 和 还原回去的 x_recon
    diff = (x_input - x_recon).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()

    print("-" * 50)
    print(f"📊 Integrity Report:")
    print(f"   Max Difference:  {max_diff:.8f}")
    print(f"   Mean Difference: {mean_diff:.8f}")
    print("-" * 50)

    if max_diff < 1e-4:
        print("✅ PASS: 老师模型是完美无损的！信息完全保留。")
        print("   结论: 别怪老师，是学生(Reverse Model)还没学会怎么解题。")
    else:
        print("❌ FAIL: 老师模型存在严重的信息丢失！请检查代码实现。")


if __name__ == "__main__":
    check_invertibility()
