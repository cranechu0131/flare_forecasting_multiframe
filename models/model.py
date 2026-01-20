import torch
import torch.nn as nn
from torchvision import models
from typing import Optional, Literal


class TemporalConvEncoder(nn.Module):
    """时间编码器 - Conv3D处理4个时间步"""
    
    def __init__(self, in_channels: int = 13, out_channels: int = 64):
        super().__init__()
        self.temporal_conv = nn.Sequential(
            # Conv3D: [B, 13, 4, H, W] → [B, 64, 4, H, W]
            nn.Conv3d(
                in_channels, 
                out_channels, 
                kernel_size=(1, 3, 3),  # 只在空间维度卷积
                padding=(0, 1, 1),
                bias=False
            ),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            
            # 第二层Conv3D
            nn.Conv3d(
                out_channels,
                out_channels,
                kernel_size=(1, 3, 3),
                padding=(0, 1, 1),
                bias=False
            ),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, 13, 4, H, W] - 4个时间步的NetCDF数据
        Returns:
            [B, 64, 4, H, W]
        """
        return self.temporal_conv(x)


class ChannelEncoder(nn.Module):
    """通道编码器 - 64通道 → 3通道"""
    
    def __init__(self, in_channels: int = 64):
        super().__init__()
        self.conv_encode = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(16, 3, kernel_size=3, padding=1),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B*T, 64, H, W] (T=4时间步)
        Returns:
            [B*T, 3, H, W]
        """
        return self.conv_encode(x)


class TemporalAttention(nn.Module):
    """时间注意力 - 学习时间步权重"""
    
    def __init__(self, feature_dim: int, temporal_dim: int = 4):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 4),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim // 4, temporal_dim),
            nn.Softmax(dim=1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, D] - T个时间步的特征
        Returns:
            [B, D] - 加权平均
        """
        # 计算注意力权重
        weights = self.attention(x)  # [B, T, D] → [B, T]
        weights = weights.unsqueeze(-1)  # [B, T, 1]
        
        # 加权求和
        out = (x * weights).sum(dim=1)  # [B, D]
        return out


class Conv3DResNetFlarePredictor(nn.Module):
    """Conv3D + ResNet50 太阳耀斑预测模型"""
    
    def __init__(
        self,
        in_channels: int = 13,
        num_timesteps: int = 4,
        pretrained: bool = True,
        dropout_rate: float = 0.3,
        aggregation: Literal['concat', 'average', 'attention'] = 'attention'
    ):
        """
        Args:
            in_channels: 输入通道数 (13)
            num_timesteps: 时间步数 (4)
            pretrained: 是否使用预训练ResNet50
            dropout_rate: Dropout比例
            aggregation: 时间聚合方式
        """
        super().__init__()
        
        self.num_timesteps = num_timesteps
        self.aggregation = aggregation
        
        # 1. 时间编码器: 13通道 → 64通道 (Conv3D)
        self.temporal_encoder = TemporalConvEncoder(
            in_channels=in_channels,
            out_channels=64
        )
        
        # 2. 通道编码器: 64通道 → 3通道 (for ResNet)
        self.channel_encoder = ChannelEncoder(in_channels=64)
        
        # 3. 预训练ResNet50骨干网络
        self.backbone = models.resnet50(pretrained=pretrained)
        
        # 移除原始全连接层
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        
        # 4. 时间注意力 (可选)
        if aggregation == 'attention':
            self.temporal_attention = TemporalAttention(
                feature_dim=in_features,
                temporal_dim=num_timesteps
            )
        
        # 5. 分类头
        if aggregation == 'concat':
            classifier_input_dim = in_features * num_timesteps
        else:
            classifier_input_dim = in_features
        
        self.classifier = nn.Sequential(
            nn.Linear(classifier_input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.75),
            
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.5),
            
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, 13, 4, H, W] - 输入4个时间步的NetCDF数据
        Returns:
            [B, 1] - 预测概率 ∈ [0, 1]
        """
        B, C, T, H, W = x.shape
        assert C == 13 and T == self.num_timesteps, \
            f"Expected ({B}, 13, {self.num_timesteps}, {H}, {W}), got {x.shape}"
        
        # 1. 时间编码: [B, 13, 4, H, W] → [B, 64, 4, H, W]
        x = self.temporal_encoder(x)
        
        # 2. 重塑为 [B*T, 64, H, W] 用于2D处理
        x = x.permute(0, 2, 1, 3, 4)  # [B, 4, 64, H, W]
        x = x.reshape(B * T, 64, H, W)  # [B*T, 64, H, W]
        
        # 3. 通道编码: [B*T, 64, H, W] → [B*T, 3, H, W]
        x = self.channel_encoder(x)
        
        # 4. ResNet50骨干: [B*T, 3, H, W] → [B*T, 2048]
        x = self.backbone(x)
        
        # 5. 重塑为 [B, T, 2048]
        x = x.reshape(B, T, -1)
        
        # 6. 时间聚合
        if self.aggregation == 'concat':
            x = x.reshape(B, -1)  # [B, T*2048]
        elif self.aggregation == 'average':
            x = x.mean(dim=1)  # [B, 2048]
        elif self.aggregation == 'attention':
            x = self.temporal_attention(x)  # [B, 2048]
        
        # 7. 分类头: [B, 2048] → [B, 1]
        x = self.classifier(x)
        
        return x


def build_model(
    config: dict,
    device: Optional[torch.device] = None
) -> Conv3DResNetFlarePredictor:
    """
    构建模型
    
    Args:
        config: 配置字典
        device: 设备 ('cuda' 或 'cpu')
    
    Returns:
        模型实例
    """
    model = Conv3DResNetFlarePredictor(
        in_channels=config['model'].get('in_channels', 13),
        num_timesteps=config['data'].get('num_timesteps', 4),
        pretrained=config['model'].get('pretrained', True),
        dropout_rate=config['model'].get('dropout_rate', 0.3),
        aggregation=config['model'].get('aggregation', 'attention')
    )
    
    if device is not None:
        model = model.to(device)
    
    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n模型信息:")
    print(f"  总参数数: {total_params:,}")
    print(f"  可训练参数: {trainable_params:,}")
    print(f"  时间步数: {config['data'].get('num_timesteps', 4)}")
    print(f"  输入通道数: {config['model'].get('in_channels', 13)}")
    print(f"  聚合方式: {config['model'].get('aggregation', 'attention')}")
    print()
    
    return model
