"""
评估指标计算
Dice, IoU, Precision, Recall, MAE等
"""

import torch
import numpy as np


def dice_coefficient(pred, target, eps=1e-6):
    """
    计算Dice系数
    pred: (B, 1, H, W) 或 (H, W) 概率图或二值图
    target: (B, 1, H, W) 或 (H, W) 二值图
    """
    if len(pred.shape) == 4:
        pred = pred.squeeze(1)
    if len(target.shape) == 4:
        target = target.squeeze(1)
    
    pred = (pred > 0.5).float()
    target = target.float()
    
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() + eps
    dice = 2.0 * intersection / union
    return dice.item()


def iou_score(pred, target, eps=1e-6):
    """
    计算IoU
    """
    if len(pred.shape) == 4:
        pred = pred.squeeze(1)
    if len(target.shape) == 4:
        target = target.squeeze(1)
    
    pred = (pred > 0.5).float()
    target = target.float()
    
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection + eps
    iou = intersection / union
    return iou.item()


def precision_recall(pred, target, eps=1e-6):
    """
    计算Precision和Recall
    """
    if len(pred.shape) == 4:
        pred = pred.squeeze(1)
    if len(target.shape) == 4:
        target = target.squeeze(1)
    
    pred = (pred > 0.5).float()
    target = target.float()
    
    tp = (pred * target).sum()
    fp = (pred * (1 - target)).sum()
    fn = ((1 - pred) * target).sum()
    
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    
    return precision.item(), recall.item()


def mae_score(pred, target):
    """
    计算平均绝对误差
    pred: 概率图
    target: 二值图
    """
    if len(pred.shape) == 4:
        pred = pred.squeeze(1)
    if len(target.shape) == 4:
        target = target.squeeze(1)
    
    pred = torch.sigmoid(pred) if pred.max() > 1.0 else pred
    target = target.float()
    
    mae = torch.abs(pred - target).mean()
    return mae.item()


def calculate_metrics(pred, target):
    """
    计算所有指标
    pred: (B, 1, H, W) logits或概率图
    target: (B, 1, H, W) 二值图
    """
    if isinstance(pred, torch.Tensor):
        pred = torch.sigmoid(pred) if pred.max() > 1.0 else pred
    else:
        pred = torch.sigmoid(torch.from_numpy(pred))
    
    if isinstance(target, np.ndarray):
        target = torch.from_numpy(target)
    
    batch_size = pred.shape[0]
    metrics = {
        'dice': [],
        'iou': [],
        'precision': [],
        'recall': [],
        'mae': []
    }
    
    for i in range(batch_size):
        p = pred[i]
        t = target[i]
        
        metrics['dice'].append(dice_coefficient(p, t))
        metrics['iou'].append(iou_score(p, t))
        prec, rec = precision_recall(p, t)
        metrics['precision'].append(prec)
        metrics['recall'].append(rec)
        metrics['mae'].append(mae_score(p, t))
    
    # 计算平均值
    avg_metrics = {k: np.mean(v) for k, v in metrics.items()}
    return avg_metrics, metrics

