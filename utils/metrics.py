import numpy as np
from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_auc_score
from typing import List, Dict


class AverageMeter:
    """用于计算平均值的工具类"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def compute_metrics(
    outputs: List[np.ndarray],
    labels: List[np.ndarray],
    threshold: float = 0.5
) -> Dict[str, float]:
    """
    计算评估指标
    
    Args:
        outputs: 模型输出概率列表
        labels: 真实标签列表
        threshold: 二分类阈值
    
    Returns:
        包含各项指标的字典
    """
    # 合并所有输出和标签
    all_outputs = np.concatenate(outputs, axis=0).flatten()
    all_labels = np.concatenate(labels, axis=0).flatten()
    
    # 二分类预测
    preds = (all_outputs >= threshold).astype(int)
    
    # 计算指标
    accuracy = accuracy_score(all_labels, preds)
    recall = recall_score(all_labels, preds, zero_division=0)
    f1 = f1_score(all_labels, preds, zero_division=0)
    
    # AUC需要概率值
    try:
        auc = roc_auc_score(all_labels, all_outputs)
    except:
        auc = 0.0
    
    return {
        'accuracy': accuracy,
        'recall': recall,
        'f1': f1,
        'auc': auc
    }
