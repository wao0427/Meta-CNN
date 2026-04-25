"""
结构感知分割损失 (wBCE + wIoU) + 边界 BCE

作用（解决瓶颈2-边界精度不足）：
- 通过计算权重图 weit，强调边界区域的监督
- weit 通过计算像素值与其局部平均值的差异来确定，边界区域权重显著高于内部区域
- 迫使网络在训练时更关注难以区分的边界像素，直接优化边界精度，从而降低 MAE
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def structure_loss(pred, mask):
    """
    结构感知损失：加权 BCE + 加权 IoU
    
    通过权重图强调边界区域的监督，提升边界刻画精度
    
    Args:
        pred: (B, 1, H, W) - 预测 logits
        mask: (B, 1, H, W) - GT 掩码
    
    Returns:
        loss: 标量损失值
    """
    mask = mask.float()
    
    # 计算权重图：通过池化差异确定边界区域
    # 边界区域（差异大）权重高，内部区域（差异小）权重低
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    
    # 加权 BCE
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    # 加权 IoU
    pred_prob = torch.sigmoid(pred)
    intersection = ((pred_prob * mask) * weit).sum(dim=(2, 3))
    union = ((pred_prob + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (intersection + 1) / (union - intersection + 1)
    
    return (wbce + wiou).mean()


class SegBoundaryLoss(nn.Module):
    def __init__(self, lambda_b=1.0):
        super().__init__()
        self.lambda_b = lambda_b
        self.bd_bce = nn.BCEWithLogitsLoss()

    def forward(self, seg_logit, boundary_logit, seg_gt, boundary_gt):
        seg_loss = structure_loss(seg_logit, seg_gt)
        bd_loss = self.bd_bce(boundary_logit, boundary_gt.float())
        total = seg_loss + self.lambda_b * bd_loss
        stats = {
            "seg_structure": float(seg_loss.item()),
            "bd_bce": float(bd_loss.item()),
        }
        return total, stats

