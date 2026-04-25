"""
AFRAD 解码器：反向注意力 + 自适应融合 + 边界特征引导

作用（解决瓶颈1、2、3）：
- RA (Reverse Attention): 抑制背景噪声，提升敏感性（瓶颈1）
- AFM (Adaptive Fusion Module): 自适应整合异质特征，提升鲁棒性（瓶颈3）
- BFG (Boundary Feature Guidance): 利用 SGB 的 h_bd 精炼边界，提升边界精度（瓶颈2）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .utils import ConvBNReLU


class AdaptiveFusionModule(nn.Module):
    """
    自适应融合模块 (AFM)
    
    作用（解决瓶颈3-鲁棒性有限）：
    - 使用通道注意力机制（类似 SE Block）动态调整融合后特征的通道权重
    - 根据输入图像内容，动态平衡不同特征的贡献度
    - 例如：在模糊区域依赖全局上下文，在清晰边界依赖局部细节
    - 这种自适应能力使模型能更好地处理多样化场景，提升鲁棒性和泛化能力
    """
    def __init__(self, num_inputs, embed_dim):
        super().__init__()
        self.fuse_conv = ConvBNReLU(embed_dim * num_inputs, embed_dim)
        hidden = max(embed_dim // 4, 16)
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(embed_dim, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, embed_dim, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, *features):
        """
        自适应融合多个输入特征
        
        Args:
            *features: 多个特征图，可能来自不同来源（局部CNN、全局Transformer、不同层级）
        
        Returns:
            fused * attn: 经过通道注意力加权的融合特征
        """
        # 空间对齐
        target_size = features[0].shape[-2:]
        aligned = []
        for feat in features:
            if feat.shape[-2:] != target_size:
                feat = F.interpolate(feat, size=target_size, mode="bilinear", align_corners=False)
            aligned.append(feat)
        
        # 拼接并融合
        fused = self.fuse_conv(torch.cat(aligned, dim=1))
        
        # 通道注意力：动态调整各通道的重要性
        attn = self.channel_attn(fused)
        return fused * attn


class AFRADecoder(nn.Module):
    def __init__(self, in_channels_list, embed_dim=256, boundary_channels=64):
        super().__init__()
        self.proj_convs = nn.ModuleList(
            [ConvBNReLU(c, embed_dim, k=1, s=1, p=0) for c in in_channels_list]
        )

        self.afm4 = AdaptiveFusionModule(2, embed_dim)
        self.afm3 = AdaptiveFusionModule(3, embed_dim)
        self.afm2 = AdaptiveFusionModule(2, embed_dim)
        self.afm1 = AdaptiveFusionModule(2, embed_dim)

        self.bfg_proj = nn.Sequential(
            ConvBNReLU(boundary_channels, embed_dim),
            nn.Conv2d(embed_dim, 1, kernel_size=1),
            nn.Sigmoid(),
        )

        self.ra_estimator = nn.Sequential(
            nn.Conv2d(embed_dim, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.out_conv = nn.Conv2d(embed_dim, 1, kernel_size=1)

    def _apply_bfg(self, feature, h_bd):
        """
        鲁棒边界特征引导 (BFG)
        
        作用（解决瓶颈2-边界精度不足）：
        - 利用 SGB 提取的高质量边界特征 h_bd 生成空间注意力图
        - 采用残差注意力方式增强主干特征（feature + feature * attn）
        - 相比于依赖预测结果的乘法门控，这种基于中间特征的残差引导更鲁棒
        - 能稳定地提升边界区域的特征表达能力，使分割边缘更锐利
        """
        attn = F.interpolate(
            self.bfg_proj(h_bd), size=feature.shape[-2:], mode="bilinear", align_corners=False
        )
        return feature + feature * attn

    def _apply_ra(self, low_feat, high_feat):
        """
        反向注意力 (RA)
        
        作用（解决瓶颈1-敏感性不足）：
        - 利用高层语义信息（来自更深层解码阶段的精炼特征）估计前景概率
        - 生成反向注意力图 M_ra = 1 - P（前景概率）
        - 用 M_ra 擦除低层特征中的背景区域（low_feat * mask）
        - 通过减少背景干扰（如肠液、褶皱），息肉区域的特征响应得以凸显
        - 直接有助于提升召回率，减少漏分
        """
        prob = self.ra_estimator(high_feat)  # 估计前景概率 P
        mask = 1.0 - F.interpolate(prob, size=low_feat.shape[-2:], mode="bilinear", align_corners=False)  # M_ra = 1 - P
        return low_feat * mask  # 擦除背景区域

    def forward(self, feats, g3, g4, h_bd, out_size):
        """
        AFRAD 解码流程：RA -> AFM -> BFG
        
        Args:
            feats: [F1, F2, F3, F4] - Backbone 特征
            g3, g4: EACG 输出的全局特征
            h_bd: SGB 提取的边界特征
            out_size: 输出大小
        
        Returns:
            seg_logit: (B, 1, H, W) - 最终分割 logits
        """
        f1, f2, f3, f4 = feats
        # 特征投影到统一维度
        p1 = self.proj_convs[0](f1)
        p2 = self.proj_convs[1](f2)
        p3 = self.proj_convs[2](f3)
        p4 = self.proj_convs[3](f4)

        # Level 4 (1/16): 顶层没有 RA，直接 AFM + BFG
        f4_refined = self._apply_bfg(self.afm4(p4, g4), h_bd)

        # Level 3 (1/8): RA -> AFM -> BFG
        p3_ra = self._apply_ra(p3, f4_refined)  # 反向注意力抑制背景
        f3_refined = self._apply_bfg(self.afm3(p3_ra, g3, f4_refined), h_bd)  # 自适应融合 + 边界引导

        # Level 2 (1/4): RA -> AFM -> BFG
        p2_ra = self._apply_ra(p2, f3_refined)
        f2_refined = self._apply_bfg(self.afm2(p2_ra, f3_refined), h_bd)

        # Level 1 (1/2): RA -> AFM -> BFG
        p1_ra = self._apply_ra(p1, f2_refined)
        f1_refined = self._apply_bfg(self.afm1(p1_ra, f2_refined), h_bd)

        # 最终输出
        seg_low = self.out_conv(f1_refined)
        seg_logit = F.interpolate(seg_low, size=out_size, mode="bilinear", align_corners=False)
        return seg_logit
