"""
语义引导边界分支 (SGB)

作用（解决瓶颈2-边界精度不足）：
- 利用最深层特征 F4（强语义）生成上下文掩码，过滤浅层特征 F1/F2 的背景噪声
- 有效抑制背景区域（如肠道褶皱）的边缘响应，使提取的边界特征更专注于真正的息肉边界
- 生成的中间特征 h_bd 用于后续的 BFG（边界特征引导），提升边界刻画精度
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .utils import ConvBNReLU


class SemanticallyGuidedBoundaryBranch(nn.Module):
    """
    语义引导边界分支 (SGB)
    
    流程：
    1. 使用 F4 生成上下文掩码 M_c（粗略的前景/背景区分）
    2. 用 M_c 对 F1, F2 进行加权（抑制背景区域）
    3. 融合 F1', F2', F3 生成高质量的边界特征 h_bd
    4. 从 h_bd 预测边界图 boundary_logit
    """

    def __init__(self, in_channels_list, mid_channels=64):
        super().__init__()
        if len(in_channels_list) != 4:
            raise ValueError("in_channels_list 必须包含 F1~F4 四个通道数")

        c1, c2, c3, c4 = in_channels_list
        self.context_proj = nn.Sequential(
            ConvBNReLU(c4, mid_channels),
            nn.Conv2d(mid_channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )

        self.red1 = ConvBNReLU(c1, mid_channels)
        self.red2 = ConvBNReLU(c2, mid_channels)
        self.red3 = ConvBNReLU(c3, mid_channels)

        self.fuse = ConvBNReLU(mid_channels * 3, mid_channels)
        self.out = nn.Conv2d(mid_channels, 1, kernel_size=1)

    def forward(self, feats, out_size):
        """
        Args:
            feats: [F1, F2, F3, F4] - Backbone 提取的多尺度特征
            out_size: (H, W) - 最终输出大小
        
        Returns:
            boundary_logit: (B, 1, H, W) - 边界预测 logits
            h_bd: (B, mid_channels, H/4, W/4) - 中间边界特征，用于 BFG
        """
        f1, f2, f3, f4 = feats
        h2, w2 = f2.shape[-2:]  # 目标融合尺度 (1/4)

        # 使用 F4 的强语义生成上下文掩码 M_c（在 F2 尺度）
        # M_c 用于区分前景/背景，抑制背景噪声
        context_mask = F.interpolate(
            self.context_proj(f4), size=(h2, w2), mode="bilinear", align_corners=False
        )

        # 语义引导过滤：用 M_c 对浅层特征进行加权，抑制背景区域
        f1_guided = F.interpolate(self.red1(f1), size=(h2, w2), mode="bilinear", align_corners=False) * context_mask
        f2_guided = self.red2(f2) * context_mask
        f3_proj = F.interpolate(self.red3(f3), size=(h2, w2), mode="bilinear", align_corners=False)

        # 融合生成高质量的边界特征 h_bd
        h_bd = self.fuse(torch.cat([f1_guided, f2_guided, f3_proj], dim=1))
        
        # 边界预测
        boundary_low = self.out(h_bd)
        boundary_logit = F.interpolate(boundary_low, size=out_size, mode="bilinear", align_corners=False)
        
        return boundary_logit, h_bd

