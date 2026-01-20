import torch
import numpy as np
import xarray as xr
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Tuple, Dict, Optional, List
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings('ignore')


class FlareDataset(Dataset):
    """太阳耀斑预测数据集 - 从CSV索引加载NC文件"""
    
    def __init__(
        self,
        csv_file: str,
        nc_root_dir: str = None,
        scaler: StandardScaler = None,
        augment: bool = False,
        normalize: bool = False
    ):
        """
        Args:
            csv_file: CSV索引文件路径
            nc_root_dir: NC文件根目录
            scaler: StandardScaler用于标准化
            augment: 是否进行数据增强
            normalize: 是否进行min-max标准化 (快速版本)
        """
        self.csv_file = csv_file
        self.nc_root_dir = Path(nc_root_dir) if nc_root_dir else None
        self.scaler = scaler
        self.augment = augment
        self.normalize = normalize
        
        # 加载CSV索引
        self.df = pd.read_csv(csv_file)
        print(f"✓ 加载数据集: {csv_file}")
        print(f"  样本数: {len(self.df)}")
        
        # 显示标签统计
        if 'label' in self.df.columns:
            label_counts = self.df['label'].value_counts().sort_index()
            print(f"  标签分布: {dict(label_counts)}")
            if len(self.df) > 0:
                print(f"  正样本率: {label_counts.get(1, 0) / len(self.df):.2%}")
    
    def __len__(self) -> int:
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Dict:
        row = self.df.iloc[idx]
        
        # 解析NC文件路径
        if 'window_files' not in row:
            raise ValueError("CSV必须包含 'window_files' 列")
        
        nc_files = [f.strip() for f in str(row['window_files']).split(',')]
        
        # 加载4个NC文件
        frames = []
        for nc_file in nc_files:
            try:
                # 如果是相对路径且指定了根目录，则拼接
                if self.nc_root_dir and not Path(nc_file).is_absolute():
                    nc_file = self.nc_root_dir / nc_file
                
                # 使用xarray加载
                ds = xr.open_dataset(nc_file)
                
                # 提取数据
                if len(ds.data_vars) == 1:
                    var_name = list(ds.data_vars.keys())[0]
                    data = ds[var_name].values.astype(np.float32)
                else:
                    data = np.stack([ds[var].values for var in ds.data_vars], axis=0)
                    data = data.astype(np.float32)
                
                # 确保是3D: [C, H, W]
                if data.ndim == 2:
                    data = np.expand_dims(data, axis=0)
                
                frames.append(data)
                ds.close()
            
            except Exception as e:
                print(f"⚠️  加载失败: {nc_file}")
                print(f"   错误: {e}")
                raise
        
        # 堆叠为 [T, C, H, W]
        frames = np.stack(frames, axis=0)
        
        # 转换为 [C, T, H, W]
        data = frames.transpose(1, 0, 2, 3)
        
        # 标准化 (使用预计算的scaler)
        if self.scaler is not None:
            C, T, H, W = data.shape
            data_flat = data.reshape(C, -1)
            data_norm = self.scaler.transform(data_flat.T).T
            data = data_norm.reshape(C, T, H, W)
        
        # 快速标准化 (min-max)
        elif self.normalize:
            data_min = data.min()
            data_max = data.max()
            if data_max > data_min:
                data = (data - data_min) / (data_max - data_min)
        
        # 数据增强
        if self.augment:
            data = self._augment(data)
        
        # 提取标签
        label = float(row.get('label', 0))
        max_flare_class = row.get('max_flare_class', 'N/A')
        
        return {
            'data': torch.from_numpy(data),
            'label': torch.tensor([label], dtype=torch.float32),
            'window_id': row.get('window_id', ''),
            'max_flare_class': max_flare_class
        }
    
    def _augment(self, data: np.ndarray) -> np.ndarray:
        """数据增强"""
        C, T, H, W = data.shape
        
        # 随机高斯噪声
        if np.random.rand() > 0.7:
            noise = np.random.normal(0, 0.01, data.shape)
            data = data + noise
        
        # 随机通道缩放
        if np.random.rand() > 0.7:
            scale = np.random.uniform(0.95, 1.05, size=(C, 1, 1, 1))
            data = data * scale
        
        return data.astype(np.float32)


def build_dataloaders(
    train_csv: str,
    val_csv: str,
    test_csv: str,
    config: dict,
    nc_root_dir: str = None,
    skip_statistics: bool = True
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    从CSV文件构建数据加载器
    
    Args:
        train_csv: 训练集CSV路径
        val_csv: 验证集CSV路径
        test_csv: 测试集CSV路径
        config: 配置字典
        nc_root_dir: NC文件根目录
        skip_statistics: 跳过统计计算 (推荐True，速度快)
    
    Returns:
        (train_loader, val_loader, test_loader)
    """
    
    print("\n加载数据集...")
    
    # ========== 关键改进：跳过统计计算 ==========
    if skip_statistics:
        print("⚠️  跳过数据统计 (使用min-max快速标准化)")
        scaler = None
        
        train_dataset = FlareDataset(
            train_csv,
            nc_root_dir=nc_root_dir,
            scaler=None,
            augment=False,
            normalize=True  # 使用快速标准化
        )
        
        val_dataset = FlareDataset(
            val_csv,
            nc_root_dir=nc_root_dir,
            scaler=None,
            augment=False,
            normalize=True
        )
        
        test_dataset = FlareDataset(
            test_csv,
            nc_root_dir=nc_root_dir,
            scaler=None,
            augment=False,
            normalize=True
        )
        
        print("✓ 数据集加载完成")
    
    else:
        # 原始的统计计算方式 (较慢)
        print("计算数据统计信息...")
        
        # 临时加载训练集
        temp_dataset = FlareDataset(
            train_csv,
            nc_root_dir=nc_root_dir,
            scaler=None,
            augment=False,
            normalize=False
        )
        
        # 计算统计
        all_data = []
        sample_size = min(len(temp_dataset), 50)  # 只用50个样本
        sample_indices = np.random.choice(len(temp_dataset), size=sample_size, replace=False)
        
        print(f"  采样 {sample_size} 个样本计算统计...")
        for i, idx in enumerate(sample_indices):
            try:
                if (i + 1) % 10 == 0:
                    print(f"    进度: {i+1}/{sample_size}")
                
                sample = temp_dataset[idx]
                data = sample['data'].numpy()
                C, T, H, W = data.shape
                data_flat = data.reshape(C, -1).T
                all_data.append(data_flat)
            except Exception as e:
                print(f"  ⚠️  样本 {idx} 加载失败: {str(e)[:50]}")
                continue
        
        # 计算scaler
        if len(all_data) > 0:
            print("  合并样本数据...")
            all_data = np.vstack(all_data)
            print("  计算标准化参数...")
            scaler = StandardScaler()
            scaler.fit(all_data)
            print(f"✓ 统计完成 (使用 {len(all_data)} 个数据点)")
        else:
            print("⚠️  无法获取样本，跳过标准化")
            scaler = None
        
        # 使用scaler创建数据集
        train_dataset = FlareDataset(
            train_csv,
            nc_root_dir=nc_root_dir,
            scaler=scaler,
            augment=False,
            normalize=False
        )
        
        val_dataset = FlareDataset(
            val_csv,
            nc_root_dir=nc_root_dir,
            scaler=scaler,
            augment=False,
            normalize=False
        )
        
        test_dataset = FlareDataset(
            test_csv,
            nc_root_dir=nc_root_dir,
            scaler=scaler,
            augment=False,
            normalize=False
        )
    
    # 创建数据加载器
    batch_size = config.get('training', {}).get('batch_size', 8)
    num_workers = config.get('data', {}).get('num_workers', 0)  # 改成0避免多进程问题
    pin_memory = config.get('data', {}).get('pin_memory', False)  # 改成False
    
    print(f"\n创建DataLoader (batch_size={batch_size}, num_workers={num_workers})...")
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    print("✓ DataLoader创建完成\n")
    
    return train_loader, val_loader, test_loader
