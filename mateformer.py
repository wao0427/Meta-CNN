"""
MateFormer 式二部 Transformer 模块
实现相对性建模和非线性类比推理
"""

import torch
import torch.nn as nn


class MateFormerBlock(nn.Module):
    """
    简化版 MateFormer 风格的二部 Transformer，用于视觉 token：
    - part 1: 计算图像 token 与 K 个场景原型之间的相对性（注意力权重 + 组合特征）
    - part 2: 将标签原型与相对性特征串接，通过 TransformerEncoder 进行非线性类比
    """
    def __init__(self, dim, num_heads=4, num_prototypes=16, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.num_prototypes = num_prototypes

        # 场景原型（参考样本）与标签原型（标签空间中的原型）
        self.scenario_proto = nn.Parameter(torch.randn(num_prototypes, dim))
        self.label_proto = nn.Parameter(torch.randn(num_prototypes, dim))

        # part 1: relativity encoding (image tokens -> weights over scenario prototypes)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads,
            dropout=dropout, batch_first=True
        )

        # part 2: analogy decoding (weights guide synthesis from label prototypes)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=num_heads,
            dim_feedforward=4 * dim,
            dropout=dropout, batch_first=True
        )
        self.analogy_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)

        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x):
        """
        x: (B, N, C)  展平后的图像 tokens
        return: refined tokens (B, N, C)
        """
        B, N, C = x.shape

        # part 1: 计算 x 与场景原型的注意力（相对性）
        scenario = self.scenario_proto.unsqueeze(0).expand(B, -1, -1)  # (B, K, C)

        q = self.q_proj(x)          # (B, N, C)
        k = self.k_proj(scenario)   # (B, K, C)
        v = self.v_proj(scenario)   # (B, K, C)

        # 注意力从 tokens 指向原型 (N queries, K keys)
        relativity, _ = self.attn(q, k, v)  # (B, N, C)

        # part 2: 标签原型 + 相对性特征 序列上做 TransformerEncoder
        label = self.label_proto.unsqueeze(0).expand(B, -1, -1)  # (B, K, C)
        seq = torch.cat([label, relativity], dim=1)              # (B, K+N, C)
        seq_refined = self.analogy_encoder(seq)                  # (B, K+N, C)

        # 取后 N 个 token 作为 refined tokens
        refined_tokens = seq_refined[:, -N:, :]                  # (B, N, C)
        refined_tokens = self.out_proj(refined_tokens)
        return refined_tokens

