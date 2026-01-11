"""数据加载模块"""
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from typing import Optional, Tuple
import os


class ImageNetLatentDataset(Dataset):
    """ImageNet Latent Dataset - 预编码的 latent"""
    
    def __init__(self, latent_dir: str, split: str = 'train'):
        self.latent_dir = os.path.join(latent_dir, split)
        self.samples = []
        
        # 扫描目录获取所有 latent 文件
        if os.path.exists(self.latent_dir):
            for class_idx in range(1000):
                class_dir = os.path.join(self.latent_dir, str(class_idx))
                if os.path.exists(class_dir):
                    for fname in os.listdir(class_dir):
                        if fname.endswith('.pt'):
                            self.samples.append((
                                os.path.join(class_dir, fname),
                                class_idx
                            ))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        latent = torch.load(path)
        return latent, label


class ImageNetDataset(Dataset):
    """ImageNet Dataset - 原始图像"""
    
    def __init__(self, root: str, split: str = 'train', image_size: int = 256):
        self.transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])  # -> [-1, 1]
        ])
        
        split_dir = 'train' if split == 'train' else 'val'
        self.dataset = datasets.ImageFolder(
            os.path.join(root, split_dir),
            transform=self.transform
        )
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        return self.dataset[idx]


class DummyDataset(Dataset):
    """用于测试的虚拟数据集"""
    
    def __init__(self, num_samples: int = 1000, latent_size: int = 32,
                 latent_channels: int = 4, num_classes: int = 1000):
        self.num_samples = num_samples
        self.latent_size = latent_size
        self.latent_channels = latent_channels
        self.num_classes = num_classes
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        latent = torch.randn(self.latent_channels, self.latent_size, self.latent_size)
        label = idx % self.num_classes
        return latent, label


def get_dataloader(
    dataset_type: str = 'dummy',
    root: str = './data',
    batch_size: int = 128,
    num_workers: int = 4,
    split: str = 'train',
    **kwargs
) -> DataLoader:
    """获取 DataLoader"""
    
    if dataset_type == 'dummy':
        dataset = DummyDataset(**kwargs)
    elif dataset_type == 'imagenet':
        dataset = ImageNetDataset(root, split)
    elif dataset_type == 'latent':
        dataset = ImageNetLatentDataset(root, split)
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == 'train'),
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(split == 'train')
    )
