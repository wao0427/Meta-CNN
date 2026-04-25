"""
Mate-CNN++ (Revised)：EACG + SGB + AFRAD

针对基线模型三大瓶颈的系统性解决方案：
1. 敏感性（Recall）不足：通过 EACG（全局原型学习 + 跨尺度注意力）和 RA（反向注意力）解决
2. 边界精度不足（高MAE）：通过 SGB（语义引导边界提取）、BFG（边界特征引导）和结构感知损失解决
3. 鲁棒性有限：通过 Res2Net 多尺度 Backbone 和 AFM（自适应融合模块）解决
"""

import torch.nn as nn
from .mateformer import MateFormerBlock
from .csa import CrossScaleAttention
from .decoder import AFRADecoder
from .boundary_head import SemanticallyGuidedBoundaryBranch


class MateCNNet(nn.Module):
    """
    Mate-CNN++ 主网络
    
    架构流程：
    1. Backbone (Res2Net-50) 提取多尺度特征 [F1, F2, F3, F4]
    2. EACG: F4 -> MateFormer -> G4 (全局原型学习)
            F3 + G4 -> CSA -> G3 (跨尺度注意力引导)
    3. SGB: F1~F4 -> 语义引导边界分支 -> h_bd (边界特征) + boundary_logit
    4. AFRAD: [F1~F4, G3, G4, h_bd] -> RA + AFM + BFG -> seg_logit
    """
    def __init__(self, backbone, in_channels_list=(64, 64, 128, 512),
                 embed_dim=256, num_heads=4, num_prototypes=16, boundary_channels=64):
        super().__init__()
        self.backbone = backbone
        c1, c2, c3, c4 = in_channels_list

        self.mate_proj4 = nn.Conv2d(c4, embed_dim, kernel_size=1)
        self.mateformer = MateFormerBlock(
            embed_dim, num_heads=num_heads, num_prototypes=num_prototypes
        )

        self.csa = CrossScaleAttention(
            local_dim=c3, global_dim=embed_dim, embed_dim=embed_dim, num_heads=num_heads
        )
        self.g3_proj = nn.Conv2d(c3, embed_dim, kernel_size=1)

        self.boundary_branch = SemanticallyGuidedBoundaryBranch(
            in_channels_list, mid_channels=boundary_channels
        )

        self.decoder = AFRADecoder(
            in_channels_list=in_channels_list,
            embed_dim=embed_dim,
            boundary_channels=boundary_channels,
        )

    def _mateformer_on_feature(self, feat):
        """
        在 F4 上应用 MateFormer 进行全局原型学习
        
        作用（解决瓶颈1-敏感性不足）：
        - 通过学习息肉原型（scenario_proto, label_proto）并执行类比推理
        - 生成对息肉区域高度敏感的全局特征 G4
        - 即使局部对比度低或尺度小，也能通过全局上下文提供强有力的定位信号
        """
        b, _, h, w = feat.shape
        tokens = self.mate_proj4(feat).view(b, -1, h * w).transpose(1, 2)
        refined = self.mateformer(tokens)
        return refined.transpose(1, 2).view(b, -1, h, w)

    def forward(self, x):
        # 1. Backbone 提取多尺度特征
        feats = self.backbone(x)
        f1, f2, f3, f4 = feats

        # 2. SGB: 语义引导边界分支（解决瓶颈2-边界精度）
        #    利用 F4 的强语义生成上下文掩码，过滤 F1/F2 的背景噪声
        boundary_logit, h_bd = self.boundary_branch(feats, out_size=x.shape[-2:])

        # 3. EACG: 高效非对称跨尺度引导（解决瓶颈1-敏感性不足）
        #    3.1 全局原型学习：F4 -> G4
        g4 = self._mateformer_on_feature(f4)
        #    3.2 跨尺度注意力引导：F3 + G4 -> G3
        #        将全局定位信息高效传递到具有更丰富细节的中层特征
        g3_raw = self.csa(f3, g4)
        g3 = self.g3_proj(g3_raw)

        # 4. AFRAD: 自适应融合与反向注意力解码器
        #    RA（反向注意力）抑制背景噪声（解决瓶颈1）
        #    AFM（自适应融合）整合异质特征（解决瓶颈3-鲁棒性）
        #    BFG（边界特征引导）精炼边界（解决瓶颈2）
        seg_logit = self.decoder(feats, g3, g4, h_bd, out_size=x.shape[-2:])
        return seg_logit, boundary_logit

