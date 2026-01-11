import torch
from diffusers import AutoencoderKL
from torchvision.utils import save_image
import glob

# 1. 随便找一张真实图片（从 Latent 还原）
device = "cuda"
print("🔍 Loading VAE...")
try:
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device)
except:
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", subfolder="vae").to(device)

print("🧪 Loading Real Data...")
files = sorted(glob.glob("latents/train/shard_*.pt"))
if not files:
    print("❌ 没找到数据，请检查 latents/train 路径")
    exit()

# 加载数据
data = torch.load(files[0], map_location=device)
if isinstance(data, dict):
    # 取第一张图的 Latent
    latent = data['latents'][0:1].float().to(device)  # (1, 4, 32, 32)
else:
    latent = data[0:1].float().to(device)

# 2. 核心测试：直接解码
# 这一步如果不清晰，说明是 Scale Factor 或者 VAE 坏了
print("🔄 Decoding...")
with torch.no_grad():
    # 记得除以 Scale Factor
    image = vae.decode(latent / 0.18215).sample

# 3. 保存
image = ((image + 1) / 2).clamp(0, 1)
save_image(image, "debug_vae_reconstruction.png")
print("✅ Saved to debug_vae_reconstruction.png")