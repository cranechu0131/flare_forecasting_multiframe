import numpy as np
from typing import Callable


class NetCDFAugmentation:
    """NetCDF数据增强"""
    
    @staticmethod
    def random_rotation(data: np.ndarray, p: float = 0.5) -> np.ndarray:
        """随机旋转"""
        if np.random.rand() < p:
            k = np.random.randint(1, 4)
            return np.rot90(data, k=k, axes=(1, 2))
        return data
    
    @staticmethod
    def random_flip_h(data: np.ndarray, p: float = 0.5) -> np.ndarray:
        """随机水平翻转"""
        if np.random.rand() < p:
            return np.flip(data, axis=2)
        return data
    
    @staticmethod
    def random_flip_v(data: np.ndarray, p: float = 0.5) -> np.ndarray:
        """随机竖直翻转"""
        if np.random.rand() < p:
            return np.flip(data, axis=1)
        return data
    
    @staticmethod
    def random_noise(data: np.ndarray, noise_level: float = 0.01, p: float = 0.3) -> np.ndarray:
        """添加随机噪声"""
        if np.random.rand() < p:
            noise = np.random.normal(0, noise_level, data.shape)
            return data + noise
        return data
    
    @staticmethod
    def apply_augmentations(data: np.ndarray) -> np.ndarray:
        """应用所有增强"""
        data = NetCDFAugmentation.random_rotation(data)
        data = NetCDFAugmentation.random_flip_h(data)
        data = NetCDFAugmentation.random_flip_v(data)
        data = NetCDFAugmentation.random_noise(data)
        return data