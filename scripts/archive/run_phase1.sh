# [ARCHIVED] 旧版 Phase 1 启动脚本，已被多卡版本替代
#!/bin/bash
. /root/miniconda/etc/profile.d/conda.sh
conda activate biflow
cd /root/biflow
export HF_ENDPOINT=https://hf-mirror.com

# 优化参数（内存友好版）：
# - batch_size=32: 适配显存
# - num_workers=4: 减少内存占用（每个worker会缓存数据）
# - save_threads=4: 减少线程
/root/miniconda/envs/biflow/bin/python scripts/01_prepare_latents.py \
    --imagenet_dir /root/lanyun-pub/imagenet-1k \
    --output_dir ./latents \
    --vae_path stabilityai/sd-vae-ft-mse \
    --batch_size 32 \
    --num_workers 4 \
    --save_threads 4 \
    --split train
