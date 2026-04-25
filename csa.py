import torch
import torch.nn as nn


class CrossScaleAttention(nn.Module):
    """
    高效跨尺度注意力 (CSA)
    
    作用（解决瓶颈1-敏感性不足）：
    - 利用全局特征 G4 (Key, Value) 引导中层特征 F3 (Query)
    - 将全局定位信息高效传递到具有更丰富细节的中层特征
    - 计算复杂度 O(N3 * N4)，远低于在 F3 上执行自注意力的 O(N3^2)
    - 确保全局信号能指导局部特征的精炼，提高对困难样本的检测敏感性
    """

    def __init__(self, local_dim, global_dim, embed_dim=256, num_heads=4):
        super().__init__()
        self.q_proj = nn.Linear(local_dim, embed_dim)
        self.k_proj = nn.Linear(global_dim, embed_dim)
        self.v_proj = nn.Linear(global_dim, embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=0.0,
            batch_first=True,
        )
        self.out_proj = nn.Linear(embed_dim, local_dim)
        self.norm = nn.LayerNorm(local_dim)

    def forward(self, local_feat, global_feat):
        """
        Args:
            local_feat: F3 (B, C_l, H_l, W_l) - 中层局部特征，富细节
            global_feat: G4 (B, C_g, H_g, W_g) - 全局特征，强语义
        
        Returns:
            refined: (B, C_l, H_l, W_l) - 经过全局引导精炼的局部特征
        """
        b, c_l, h_l, w_l = local_feat.shape
        _, c_g, h_g, w_g = global_feat.shape

        # Tokenization
        local_tokens = local_feat.view(b, c_l, -1).permute(0, 2, 1)  # (B, N_l, C_l)
        global_tokens = global_feat.view(b, c_g, -1).permute(0, 2, 1)  # (B, N_g, C_g)

        # 跨尺度注意力：F3 作为 Query，G4 作为 Key 和 Value
        q = self.q_proj(local_tokens)  # (B, N_l, D)
        k = self.k_proj(global_tokens)  # (B, N_g, D)
        v = self.v_proj(global_tokens)  # (B, N_g, D)

        # 高效跨注意力：O(N_l * N_g)
        attn_out, _ = self.attn(q, k, v)
        attn_out = self.out_proj(attn_out)
        
        # 残差连接 + LayerNorm
        refined = self.norm(local_tokens + attn_out)

        # Reshape 回特征图
        refined = refined.permute(0, 2, 1).view(b, c_l, h_l, w_l)
        return refined

