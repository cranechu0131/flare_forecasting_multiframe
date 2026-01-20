#!/usr/bin/env python3
"""
分布式多卡训练脚本 (DDP - Distributed Data Parallel)
支持多个GPU的高效并行训练
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
from pathlib import Path
from datetime import datetime

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from models.model import build_model
from utils.data_loader import build_dataloaders
from utils.metrics import compute_metrics

import warnings
warnings.filterwarnings('ignore')

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


def setup_distributed():
    """初始化分布式环境"""
    # 初始化进程组
    dist.init_process_group(backend='nccl')
    
    # 获取当前进程信息
    rank = dist.get_rank()  # 全局进程ID
    local_rank = int(os.environ['LOCAL_RANK'])  # 本地进程ID
    world_size = dist.get_world_size()  # 总进程数
    
    # 设置GPU
    torch.cuda.set_device(local_rank)
    
    print(f"✓ 进程初始化: rank={rank}, local_rank={local_rank}, world_size={world_size}")
    
    return rank, local_rank, world_size


def main():
    parser = argparse.ArgumentParser(description='分布式多卡训练')
    parser.add_argument('--config', type=str, default='config/config_flare.yaml',
                        help='配置文件路径')
    parser.add_argument('--local_rank', type=int, default=-1,
                        help='本地GPU ID (自动设置)')
    args = parser.parse_args()
    
    # ========== 1. 初始化分布式 ==========
    rank, local_rank, world_size = setup_distributed()
    
    # 只在rank=0的进程输出信息
    is_main_process = rank == 0
    
    if is_main_process:
        print("\n" + "="*60)
        print("🚀 太阳耀斑预测 - 分布式多卡训练")
        print("="*60)
        print(f"GPU数量: {world_size}")
        print(f"配置文件: {args.config}")
    
    # ========== 2. 加载配置 ==========
    import yaml
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    if is_main_process:
        print(f"\n✓ 配置加载完成")
        print(f"  batch_size (每个GPU): {config['training']['batch_size']}")
        print(f"  总batch_size: {config['training']['batch_size'] * world_size}")
    
    # ========== 3. 构建数据加载器 ==========
    if is_main_process:
        print("\n加载数据集...")
    
    train_loader, val_loader, test_loader = build_dataloaders(
        train_csv=config['data']['train_csv'],
        val_csv=config['data']['val_csv'],
        test_csv=config['data']['test_csv'],
        config=config,
        nc_root_dir=config['data'].get('nc_root_dir'),
        skip_statistics=True
    )
    
    # 关键：使用DistributedSampler包装数据加载器
    from torch.utils.data import DistributedSampler
    
    # 需要重新构建DataLoader以支持分布式
    if is_main_process:
        print("\n初始化分布式数据加载器...")
    
    # ========== 4. 构建模型 ==========
    if is_main_process:
        print("\n构建模型...")
    
    device = torch.device(f'cuda:{local_rank}')
    model = build_model(config, device)
    model = model.to(device)
    
    if is_main_process:
        # 计算模型参数
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"✓ 模型构建完成")
        print(f"  总参数: {total_params:,}")
        print(f"  可训练参数: {trainable_params:,}")
    
    # ========== 5. 使用DDP包装模型 ==========
    # 这是分布式训练的核心
    model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    
    if is_main_process:
        print("✓ 模型已用DDP包装")
    
    # ========== 6. 定义损失函数和优化器 ==========
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training'].get('weight_decay', 0.0001)
    )
    
    # 学习率调度器
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config['training']['num_epochs']
    )
    
    if is_main_process:
        print("✓ 优化器和调度器初始化完成")
    
    # ========== 7. 训练循环 ==========
    num_epochs = config['training']['num_epochs']
    gradient_accumulation_steps = config['training'].get('gradient_accumulation_steps', 1)
    
    if is_main_process:
        print("\n" + "="*60)
        print("开始分布式训练")
        print("="*60)
    
    for epoch in range(num_epochs):
        # ---- 训练阶段 ----
        model.train()
        train_loss = 0.0
        num_batches = 0
        
        for batch_idx, batch in enumerate(train_loader):
            data = batch['data'].to(device)
            label = batch['label'].to(device)
            
            # Forward pass
            output = model(data)
            loss = criterion(output, label)
            
            # 梯度积累
            loss = loss / gradient_accumulation_steps
            loss.backward()
            
            # 梯度累积后更新
            if (batch_idx + 1) % gradient_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
            
            train_loss += loss.item()
            num_batches += 1
            
            # 进度信息 (只在主进程输出)
            if is_main_process and (batch_idx + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{num_epochs} | "
                      f"Batch {batch_idx+1}/{len(train_loader)} | "
                      f"Loss: {train_loss/num_batches:.4f}")
        
        avg_train_loss = train_loss / num_batches
        
        # ---- 验证阶段 ----
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in val_loader:
                data = batch['data'].to(device)
                label = batch['label'].to(device)
                
                output = model(data)
                loss = criterion(output, label)
                val_loss += loss.item()
                
                all_preds.append(output.cpu().numpy())
                all_labels.append(label.cpu().numpy())
        
        avg_val_loss = val_loss / len(val_loader)
        
        # 同步各进程的指标 (重要！)
        if world_size > 1:
            # 收集所有进程的指标
            avg_train_loss_tensor = torch.tensor(avg_train_loss, device=device)
            avg_val_loss_tensor = torch.tensor(avg_val_loss, device=device)
            
            dist.all_reduce(avg_train_loss_tensor, op=dist.ReduceOp.AVG)
            dist.all_reduce(avg_val_loss_tensor, op=dist.ReduceOp.AVG)
            
            avg_train_loss = avg_train_loss_tensor.item()
            avg_val_loss = avg_val_loss_tensor.item()
        
        # 只在主进程保存模型和输出信息
        if is_main_process:
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            print(f"  Train Loss: {avg_train_loss:.4f}")
            print(f"  Val Loss: {avg_val_loss:.4f}")
            print(f"  LR: {scheduler.get_last_lr()[0]:.6f}")
            
            # 保存模型 (每5个epoch)
            if (epoch + 1) % 5 == 0:
                save_path = f'results/checkpoints/model_epoch_{epoch+1}.pt'
                os.makedirs('results/checkpoints', exist_ok=True)
                
                # 注意：DDP模型保存需要用 model.module
                torch.save(model.module.state_dict(), save_path)
                print(f"  ✓ 模型已保存: {save_path}")
        
        scheduler.step()
        
        # 所有进程同步
        if world_size > 1:
            dist.barrier()
    
    if is_main_process:
        print("\n" + "="*60)
        print("✓ 分布式训练完成！")
        print("="*60)
    
    # 清理分布式环境
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
