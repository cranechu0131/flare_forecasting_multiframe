import torch
import torch.nn as nn
from torch.optim import Adam, SGD
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
import yaml
import logging
from tqdm import tqdm
import argparse
import numpy as np
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix
import warnings

warnings.filterwarnings('ignore')


def setup_logging(log_dir):
    """设置日志"""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_dir / 'training.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def load_config(config_file):
    """加载YAML配置"""
    with open(config_file, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


class EarlyStopping:
    """早停机制"""
    
    def __init__(self, patience=5, verbose=True):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, val_loss):
        if self.best_score is None:
            self.best_score = val_loss
        elif val_loss < self.best_score:
            self.best_score = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping: {self.counter}/{self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True


def train_epoch(model, loader, optimizer, criterion, device, logger, epoch, config):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    
    # 动态解冻backbone
    if config.get('freezing', {}).get('freeze_backbone', False):
        freeze_until = config.get('freezing', {}).get('freeze_until_epoch', 20)
        if epoch >= freeze_until:
            for param in model.backbone.parameters():
                param.requires_grad = True
            if epoch == freeze_until:
                logger.info(f"✓ Epoch {epoch}: 解冻backbone权重")
    
    pbar = tqdm(loader, desc=f'Training Epoch {epoch}', leave=False)
    for batch in pbar:
        data = batch['data'].to(device)  # [B, C, T, H, W]
        labels = batch['label'].to(device)  # [B, 1]
        
        optimizer.zero_grad()
        outputs = model(data)
        loss = criterion(outputs, labels)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss_meter.avg:.4f}'})
    
    avg_loss = total_loss / len(loader)
    return avg_loss


def validate(model, loader, criterion, device, logger):
    """验证"""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        pbar = tqdm(loader, desc='Validating', leave=False)
        for batch in pbar:
            data = batch['data'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(data)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            
            all_preds.extend(outputs.cpu().numpy().flatten().tolist())
            all_labels.extend(labels.cpu().numpy().flatten().tolist())
    
    avg_loss = total_loss / len(loader)
    
    # 计算指标
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    preds_binary = (all_preds > 0.5).astype(int)
    
    try:
        auc = roc_auc_score(all_labels, all_preds)
    except:
        auc = 0.0
    
    precision = precision_score(all_labels, preds_binary, zero_division=0)
    recall = recall_score(all_labels, preds_binary, zero_division=0)
    f1 = f1_score(all_labels, preds_binary, zero_division=0)
    
    # 混淆矩阵
    tn, fp, fn, tp = confusion_matrix(all_labels, preds_binary).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    return {
        'loss': avg_loss,
        'auc': auc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'specificity': specificity,
        'tp': tp,
        'tn': tn,
        'fp': fp,
        'fn': fn
    }


def main(config_file='config/config_flare.yaml'):
    """主训练函数"""
    
    # 加载配置
    config = load_config(config_file)
    logger = setup_logging(config['logging']['log_dir'])
    logger.info("="*60)
    logger.info(f"配置: {config}")
    logger.info("="*60)
    
    # 设备
    device = torch.device('cuda' if config['device'].get('use_cuda', True) and torch.cuda.is_available() else 'cpu')
    logger.info(f"使用设备: {device}")
    
    # 创建目录
    checkpoint_dir = Path(config['logging']['checkpoint_dir'])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # 导入模块
    try:
        from utils.data_loader import build_dataloaders
        from models.model import build_model
    except ImportError as e:
        logger.error(f"无法导入模块: {e}")
        return
    
    # 加载数据
    logger.info("\n加载数据...")
    try:
        train_csv = config['data'].get('train_csv', 'train.csv')
        val_csv = config['data'].get('val_csv', 'val.csv')
        test_csv = config['data'].get('test_csv', 'test.csv')
        nc_root_dir = config['data'].get('nc_root_dir', None)
        
        train_loader, val_loader, test_loader = build_dataloaders(
            train_csv, val_csv, test_csv,
            config,
            nc_root_dir=nc_root_dir
        )
    except Exception as e:
        logger.error(f"加载数据失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 构建模型
    logger.info("\n构建模型...")
    model = build_model(config, device)
    
    # 初始冻结backbone
    if config.get('freezing', {}).get('freeze_backbone', False):
        for param in model.backbone.parameters():
            param.requires_grad = False
        logger.info("✓ 冻结backbone权重")
    
    # 优化器和损失函数
    optimizer_type = config['training'].get('optimizer', 'adam')
    if optimizer_type == 'adam':
        optimizer = Adam(
            model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training'].get('weight_decay', 0.0001)
        )
    else:
        optimizer = SGD(
            model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training'].get('weight_decay', 0.0001)
        )
    
    criterion = nn.BCELoss()
    
    # TensorBoard
    if config['logging'].get('tensorboard', True):
        writer = SummaryWriter(config['logging']['log_dir'])
    else:
        writer = None
    
    # 早停
    early_stopping = EarlyStopping(patience=config['training'].get('early_stopping_patience', 5))
    
    # 训练循环
    logger.info("\n开始训练...\n")
    best_val_auc = 0
    
    for epoch in range(config['training']['num_epochs']):
        logger.info(f"{'='*60}")
        logger.info(f"Epoch {epoch+1}/{config['training']['num_epochs']}")
        
        # 训练
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, logger, epoch, config)
        logger.info(f"  Train Loss: {train_loss:.4f}")
        
        # 验证
        val_metrics = validate(model, val_loader, criterion, device, logger)
        logger.info(f"  Val Loss: {val_metrics['loss']:.4f}")
        logger.info(f"  Val AUC: {val_metrics['auc']:.4f}")
        logger.info(f"  Val Precision: {val_metrics['precision']:.4f}")
        logger.info(f"  Val Recall: {val_metrics['recall']:.4f}")
        logger.info(f"  Val F1: {val_metrics['f1']:.4f}")
        logger.info(f"  Val Specificity: {val_metrics['specificity']:.4f}")
        
        # TensorBoard记录
        if writer:
            writer.add_scalar('Loss/train', train_loss, epoch)
            writer.add_scalar('Loss/val', val_metrics['loss'], epoch)
            writer.add_scalar('AUC/val', val_metrics['auc'], epoch)
            writer.add_scalar('F1/val', val_metrics['f1'], epoch)
            writer.add_scalar('Recall/val', val_metrics['recall'], epoch)
            writer.add_scalar('Specificity/val', val_metrics['specificity'], epoch)
        
        # 保存最好的模型
        if val_metrics['auc'] > best_val_auc:
            best_val_auc = val_metrics['auc']
            save_path = checkpoint_dir / 'best_model.pth'
            torch.save(model.state_dict(), save_path)
            logger.info(f"  ✓ 保存最好模型 (AUC: {best_val_auc:.4f})")
        
        # 定期保存checkpoint
        if (epoch + 1) % config['logging'].get('save_frequency', 5) == 0:
            save_path = checkpoint_dir / f'checkpoint_epoch_{epoch+1}.pth'
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_auc': val_metrics['auc']
            }, save_path)
            logger.info(f"  ✓ 保存checkpoint: epoch_{epoch+1}")
        
        # 早停检查
        early_stopping(val_metrics['loss'])
        if early_stopping.early_stop:
            logger.info(f"提前停止训练 (epoch {epoch+1})")
            break
    
    # 测试集评估
    logger.info("\n" + "="*60)
    logger.info("在测试集上进行评估...")
    logger.info("="*60)
    
    model.load_state_dict(torch.load(checkpoint_dir / 'best_model.pth'))
    test_metrics = validate(model, test_loader, criterion, device, logger)
    
    logger.info(f"Test Loss: {test_metrics['loss']:.4f}")
    logger.info(f"Test AUC: {test_metrics['auc']:.4f}")
    logger.info(f"Test Precision: {test_metrics['precision']:.4f}")
    logger.info(f"Test Recall: {test_metrics['recall']:.4f}")
    logger.info(f"Test F1: {test_metrics['f1']:.4f}")
    logger.info(f"Test Specificity: {test_metrics['specificity']:.4f}")
    logger.info(f"\nConfusion Matrix:")
    logger.info(f"  TP: {test_metrics['tp']}, FP: {test_metrics['fp']}")
    logger.info(f"  TN: {test_metrics['tn']}, FN: {test_metrics['fn']}")
    
    if writer:
        writer.close()
    
    logger.info("\n" + "="*60)
    logger.info("✓ 训练完成！")
    logger.info("="*60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='太阳耀斑预测训练脚本')
    parser.add_argument('--config', type=str, default='config/config_flare.yaml', help='配置文件路径')
    
    args = parser.parse_args()
    main(args.config)
