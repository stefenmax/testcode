# [ARCHIVED] 单卡版本 - 推荐使用 01_prepare_latents_multigpu.py 进行多卡并行处理
"""
阶段一：数据准备 - 将 ImageNet 预编码为 Latents (单卡版)
使用分片存储 (sharded storage) 减少磁盘占用

输出格式: latents/train/shard_{idx}.pt
每个 shard 包含 {latents: Tensor[N,4,32,32], labels: Tensor[N]}
"""
import torch
from torch.utils.data import DataLoader, IterableDataset
from torchvision import datasets, transforms
from pathlib import Path
import argparse
from tqdm import tqdm
from PIL import Image
import io


VAE_SCALE_FACTOR = 0.18215
SHARD_SIZE = 5000  # 每个 shard 存 5000 个样本


def decode_image(img_data, transform):
    """解码单张图片"""
    if isinstance(img_data, dict):
        img_bytes = img_data.get('bytes', img_data.get('data'))
    else:
        img_bytes = img_data
    
    image = Image.open(io.BytesIO(img_bytes)).convert('RGB')
    if transform:
        image = transform(image)
    return image


class ParquetIterableDataset(IterableDataset):
    """流式 Parquet 数据集"""
    
    def __init__(self, data_dir, split='train', transform=None):
        self.transform = transform
        self.data_dir = Path(data_dir)
        
        if split == 'train':
            pattern = 'train-*.parquet'
        elif split == 'val':
            pattern = 'validation-*.parquet'
        else:
            pattern = f'{split}-*.parquet'
        
        self.parquet_files = sorted(self.data_dir.glob(pattern))
        if not self.parquet_files:
            self.parquet_files = sorted((self.data_dir / 'data').glob(pattern))
        
        print(f"Found {len(self.parquet_files)} parquet files for split '{split}'")
        
        import pyarrow.parquet as pq
        self.total_samples = 0
        valid_files = []
        for pf in self.parquet_files:
            try:
                self.total_samples += pq.read_metadata(pf).num_rows
                valid_files.append(pf)
            except Exception as e:
                print(f"Warning: Skipping corrupted file {pf}: {e}")
        self.parquet_files = valid_files
        print(f"Valid files: {len(self.parquet_files)}, Total samples: {self.total_samples}")
    
    def __iter__(self):
        import pyarrow.parquet as pq
        
        worker_info = torch.utils.data.get_worker_info()
        
        if worker_info is None:
            file_list = self.parquet_files
        else:
            per_worker = len(self.parquet_files) // worker_info.num_workers
            worker_id = worker_info.id
            start = worker_id * per_worker
            end = start + per_worker if worker_id < worker_info.num_workers - 1 else len(self.parquet_files)
            file_list = self.parquet_files[start:end]
        
        for pf in file_list:
            table = pq.read_table(pf)
            for i in range(table.num_rows):
                row = table.slice(i, 1).to_pandas().iloc[0]
                img_data = row['image']
                label = row['label']
                
                try:
                    image = decode_image(img_data, self.transform)
                    yield image, label
                except Exception as e:
                    continue


def get_vae(vae_path, device):
    """加载预训练 VAE"""
    from diffusers import AutoencoderKL
    try:
        vae = AutoencoderKL.from_pretrained(vae_path)
    except Exception:
        vae = AutoencoderKL.from_pretrained(vae_path, subfolder="vae")
    vae = vae.to(device)
    vae.eval()
    for param in vae.parameters():
        param.requires_grad = False
    return vae


@torch.no_grad()
def encode_batch(vae, images, scale_factor=VAE_SCALE_FACTOR):
    """编码一批图像为 latent"""
    latents = vae.encode(images).latent_dist.sample()
    latents = latents * scale_factor
    return latents


def main():
    parser = argparse.ArgumentParser(description='Prepare ImageNet Latents (Sharded)')
    parser.add_argument('--imagenet_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./latents')
    parser.add_argument('--vae_path', type=str, default='stabilityai/sd-vae-ft-mse')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--split', type=str, default='train')
    parser.add_argument('--image_size', type=int, default=256)
    parser.add_argument('--format', type=str, default='auto')
    parser.add_argument('--shard_size', type=int, default=SHARD_SIZE)
    parser.add_argument('--resume_shard', type=int, default=0, help='Resume from shard index')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Batch size: {args.batch_size}, Shard size: {args.shard_size}")
    
    # 加载 VAE
    print(f"Loading VAE from {args.vae_path}...")
    vae = get_vae(args.vae_path, device)
    
    # 数据变换
    transform = transforms.Compose([
        transforms.Resize(args.image_size),
        transforms.CenterCrop(args.image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    
    # 检测数据格式
    data_path = Path(args.imagenet_dir)
    
    if args.format == 'auto':
        if list(data_path.glob('*.parquet')) or list((data_path / 'data').glob('*.parquet')):
            data_format = 'parquet'
        else:
            data_format = 'folder'
    else:
        data_format = args.format
    
    print(f"Data format: {data_format}")
    
    # 加载数据集
    if data_format == 'parquet':
        if list((data_path / 'data').glob('*.parquet')):
            parquet_dir = data_path / 'data'
        else:
            parquet_dir = data_path
        dataset = ParquetIterableDataset(parquet_dir, args.split, transform)
        num_classes = 1000
        total_samples = dataset.total_samples
    else:
        split_dir = 'val' if args.split == 'validation' else args.split
        folder_path = data_path / split_dir
        dataset = datasets.ImageFolder(folder_path, transform=transform)
        num_classes = len(dataset.classes)
        total_samples = len(dataset)
    
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        prefetch_factor=2 if args.num_workers > 0 else None,
        persistent_workers=True if args.num_workers > 0 else False
    )
    
    # 输出目录
    output_split = 'val' if args.split == 'validation' else args.split
    output_dir = Path(args.output_dir) / output_split
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Dataset size: {total_samples}")
    print(f"Expected shards: {(total_samples + args.shard_size - 1) // args.shard_size}")
    
    # 检查已存在的 shards（断点续传）
    existing_shards = sorted(output_dir.glob('shard_*.pt'))
    if existing_shards:
        last_shard = int(existing_shards[-1].stem.split('_')[1])
        args.resume_shard = last_shard + 1
        skip_samples = args.resume_shard * args.shard_size
        print(f"Found {len(existing_shards)} existing shards, resuming from shard {args.resume_shard}")
        print(f"Skipping first {skip_samples} samples")
    else:
        skip_samples = 0
    
    # 编码并分片保存
    print("Encoding images to latents...")
    
    shard_latents = []
    shard_labels = []
    shard_idx = args.resume_shard
    sample_idx = 0
    
    pbar = tqdm(total=total_samples, desc="Processing", initial=skip_samples)
    
    for images, labels in dataloader:
        batch_size = images.shape[0]
        
        # 跳过已处理的样本
        if sample_idx + batch_size <= skip_samples:
            sample_idx += batch_size
            continue
        
        # 部分跳过
        if sample_idx < skip_samples:
            offset = skip_samples - sample_idx
            images = images[offset:]
            labels = labels[offset:]
            sample_idx = skip_samples
        
        images = images.to(device, non_blocking=True)
        
        # GPU 编码
        latents = encode_batch(vae, images)
        latents_cpu = latents.cpu().half()  # float16 节省空间
        
        shard_latents.append(latents_cpu)
        shard_labels.append(labels)
        
        sample_idx += latents_cpu.shape[0]
        pbar.update(latents_cpu.shape[0])
        
        # 检查是否需要保存 shard
        current_shard_size = sum(l.shape[0] for l in shard_latents)
        if current_shard_size >= args.shard_size:
            # 合并并保存
            all_latents = torch.cat(shard_latents, dim=0)
            all_labels = torch.cat(shard_labels, dim=0)
            
            # 保存当前 shard
            shard_path = output_dir / f'shard_{shard_idx:05d}.pt'
            torch.save({
                'latents': all_latents[:args.shard_size],
                'labels': all_labels[:args.shard_size]
            }, shard_path)
            
            # 保留多余的到下一个 shard
            if all_latents.shape[0] > args.shard_size:
                shard_latents = [all_latents[args.shard_size:]]
                shard_labels = [all_labels[args.shard_size:]]
            else:
                shard_latents = []
                shard_labels = []
            
            shard_idx += 1
    
    # 保存最后一个不完整的 shard
    if shard_latents:
        all_latents = torch.cat(shard_latents, dim=0)
        all_labels = torch.cat(shard_labels, dim=0)
        shard_path = output_dir / f'shard_{shard_idx:05d}.pt'
        torch.save({
            'latents': all_latents,
            'labels': all_labels
        }, shard_path)
        shard_idx += 1
    
    pbar.close()
    
    print(f"\nDone! Saved {shard_idx} shards to {output_dir}")
    
    # 保存元数据
    meta = {
        'num_samples': sample_idx,
        'num_shards': shard_idx,
        'shard_size': args.shard_size,
        'num_classes': num_classes,
        'latent_shape': [4, 32, 32],
        'scale_factor': VAE_SCALE_FACTOR,
        'dtype': 'float16'
    }
    torch.save(meta, output_dir / 'metadata.pt')
    print(f"Metadata saved")
    
    # 显示磁盘占用
    import subprocess
    result = subprocess.run(['du', '-sh', str(output_dir)], capture_output=True, text=True)
    print(f"Disk usage: {result.stdout.strip()}")


if __name__ == '__main__':
    main()
