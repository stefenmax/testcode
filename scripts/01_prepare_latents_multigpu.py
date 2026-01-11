"""
阶段一：数据准备 - 多GPU并行版本
每张GPU处理不同的parquet文件分片，最后合并

用法: python scripts/01_prepare_latents_multigpu.py --imagenet_dir /path/to/imagenet --output_dir ./latents
"""
import torch
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, IterableDataset
from torchvision import transforms
from pathlib import Path
import argparse
from tqdm import tqdm
from PIL import Image
import io
import os

VAE_SCALE_FACTOR = 0.18215
SHARD_SIZE = 5000


def decode_image(img_data, transform):
    if isinstance(img_data, dict):
        img_bytes = img_data.get('bytes', img_data.get('data'))
    else:
        img_bytes = img_data
    image = Image.open(io.BytesIO(img_bytes)).convert('RGB')
    if transform:
        image = transform(image)
    return image


class ParquetFileDataset(IterableDataset):
    """处理指定parquet文件列表的数据集"""
    
    def __init__(self, parquet_files, transform=None):
        self.parquet_files = parquet_files
        self.transform = transform
        
        import pyarrow.parquet as pq
        self.total_samples = 0
        for pf in self.parquet_files:
            try:
                self.total_samples += pq.read_metadata(pf).num_rows
            except:
                pass
    
    def __iter__(self):
        import pyarrow.parquet as pq
        for pf in self.parquet_files:
            try:
                table = pq.read_table(pf)
                for i in range(table.num_rows):
                    row = table.slice(i, 1).to_pandas().iloc[0]
                    img_data = row['image']
                    label = row['label']
                    try:
                        image = decode_image(img_data, self.transform)
                        yield image, label
                    except:
                        continue
            except:
                continue


def get_vae(vae_path, device):
    from diffusers import AutoencoderKL
    try:
        vae = AutoencoderKL.from_pretrained(vae_path)
    except:
        vae = AutoencoderKL.from_pretrained(vae_path, subfolder="vae")
    vae = vae.to(device)
    vae.eval()
    for param in vae.parameters():
        param.requires_grad = False
    return vae


@torch.no_grad()
def encode_batch(vae, images):
    latents = vae.encode(images).latent_dist.sample()
    latents = latents * VAE_SCALE_FACTOR
    return latents


def worker_fn(gpu_id, parquet_files, args, return_dict):
    """单个GPU worker"""
    device = torch.device(f'cuda:{gpu_id}')
    torch.cuda.set_device(device)
    
    print(f"[GPU {gpu_id}] Starting, processing {len(parquet_files)} files")
    
    # 加载VAE
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
    vae = get_vae(args.vae_path, device)
    
    transform = transforms.Compose([
        transforms.Resize(args.image_size),
        transforms.CenterCrop(args.image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    
    dataset = ParquetFileDataset(parquet_files, transform)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=2,
        pin_memory=True,
        prefetch_factor=2
    )
    
    output_dir = Path(args.output_dir) / args.split
    output_dir.mkdir(parents=True, exist_ok=True)
    
    shard_latents = []
    shard_labels = []
    shard_idx = gpu_id * 1000  # 每个GPU的shard从不同起点开始，避免冲突
    processed = 0
    
    pbar = tqdm(total=dataset.total_samples, desc=f"GPU {gpu_id}", position=gpu_id)
    
    for images, labels in dataloader:
        images = images.to(device, non_blocking=True)
        latents = encode_batch(vae, images)
        latents_cpu = latents.cpu().half()
        
        shard_latents.append(latents_cpu)
        shard_labels.append(labels)
        processed += latents_cpu.shape[0]
        pbar.update(latents_cpu.shape[0])
        
        current_size = sum(l.shape[0] for l in shard_latents)
        if current_size >= SHARD_SIZE:
            all_latents = torch.cat(shard_latents, dim=0)
            all_labels = torch.cat(shard_labels, dim=0)
            
            shard_path = output_dir / f'shard_{shard_idx:05d}.pt'
            torch.save({
                'latents': all_latents[:SHARD_SIZE],
                'labels': all_labels[:SHARD_SIZE]
            }, shard_path)
            
            if all_latents.shape[0] > SHARD_SIZE:
                shard_latents = [all_latents[SHARD_SIZE:]]
                shard_labels = [all_labels[SHARD_SIZE:]]
            else:
                shard_latents = []
                shard_labels = []
            shard_idx += 1
    
    # 保存剩余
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
    return_dict[gpu_id] = processed
    print(f"[GPU {gpu_id}] Done, processed {processed} samples")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--imagenet_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./latents')
    parser.add_argument('--vae_path', type=str, default='stabilityai/sd-vae-ft-mse')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--split', type=str, default='train')
    parser.add_argument('--image_size', type=int, default=256)
    parser.add_argument('--num_gpus', type=int, default=6)
    args = parser.parse_args()
    
    # 找parquet文件
    data_path = Path(args.imagenet_dir)
    if list((data_path / 'data').glob('*.parquet')):
        parquet_dir = data_path / 'data'
    else:
        parquet_dir = data_path
    
    pattern = 'train-*.parquet' if args.split == 'train' else 'validation-*.parquet'
    all_files = sorted(parquet_dir.glob(pattern))
    
    # 过滤损坏文件
    import pyarrow.parquet as pq
    valid_files = []
    total_samples = 0
    for pf in all_files:
        try:
            total_samples += pq.read_metadata(pf).num_rows
            valid_files.append(pf)
        except Exception as e:
            print(f"Skipping corrupted: {pf}")
    
    print(f"Found {len(valid_files)} valid parquet files, {total_samples} samples")
    print(f"Using {args.num_gpus} GPUs")
    
    # 分配文件给各GPU
    files_per_gpu = len(valid_files) // args.num_gpus
    gpu_files = []
    for i in range(args.num_gpus):
        start = i * files_per_gpu
        end = start + files_per_gpu if i < args.num_gpus - 1 else len(valid_files)
        gpu_files.append(valid_files[start:end])
        print(f"GPU {i}: {len(gpu_files[i])} files")
    
    # 启动多进程
    mp.set_start_method('spawn', force=True)
    manager = mp.Manager()
    return_dict = manager.dict()
    
    processes = []
    for gpu_id in range(args.num_gpus):
        p = mp.Process(target=worker_fn, args=(gpu_id, gpu_files[gpu_id], args, return_dict))
        p.start()
        processes.append(p)
    
    for p in processes:
        p.join()
    
    total_processed = sum(return_dict.values())
    print(f"\nAll done! Total processed: {total_processed}")
    
    # 保存元数据
    output_dir = Path(args.output_dir) / args.split
    shards = sorted(output_dir.glob('shard_*.pt'))
    meta = {
        'num_samples': total_processed,
        'num_shards': len(shards),
        'shard_size': SHARD_SIZE,
        'num_classes': 1000,
        'latent_shape': [4, 32, 32],
        'scale_factor': VAE_SCALE_FACTOR,
        'dtype': 'float16'
    }
    torch.save(meta, output_dir / 'metadata.pt')
    print(f"Saved {len(shards)} shards to {output_dir}")


if __name__ == '__main__':
    main()
