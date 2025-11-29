import torch
import torch.nn as nn
import torch.nn.functional as F

"""
传统卷积：单个卷积核的尺寸为K*K*C_in，卷积核的通道数与输入特征的通道数相同
卷积核的数量与输出通道相同
深度可分离卷积：输入为  H*W*C_in
深度卷积：为每个输入通道单独分配一个卷积核，输出    H'*W'*C_in
逐点卷积：用1*1的卷积核将C_in通道融合为c_out个，做一次1*1的卷积，输入通道是C_in，输出通道是C_out
"""


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class DepthwiseConv1d(nn.Module):
    def __init__(self, dim, kernel_size=3, padding=1, dropout=0.1):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size, padding=padding, groups=dim),
            nn.BatchNorm1d(dim),
            nn.GELU(),
            nn.Conv1d(dim, dim, 1),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        # x: [B,L,C]
        x = x.transpose(1, 2)
        x = self.net(x)
        return x.transpose(1, 2)


class ConformerBlock(nn.Module):
    def __init__(self, dim, num_heads=8, ffn_dim=1024, kernel_size=3, dropout=0.1):
        super().__init__()
        self.ffn1 = FeedForward(dim, dim // 2, dropout)
        self.norm1 = nn.LayerNorm(dim)

        self.attn = nn.MultiheadAttention(dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(dim)

        self.conv = DepthwiseConv1d(dim, kernel_size, kernel_size // 2, dropout)
        self.norm3 = nn.LayerNorm(dim)

        self.ffn2 = FeedForward(dim, ffn_dim, dropout)
        self.norm4 = nn.LayerNorm(dim)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        """
        Args:
            x: 输入特征 [B, L, C]（B=批次，L=序列长度，C=通道/维度）
            mask: 注意力掩码 [B, L]（可选）
        Returns:
            out: 输出特征 [B, L, C]（维度与输入一致）
        """
        x = x + 0.5 * self.dropout(self.ffn1(self.norm1(x)))

        attn_out, _ = self.attn(x, x, x)
        x = x + self.dropout(attn_out)
        x = self.norm2(x)

        conv_out = self.conv(x)
        x = x + self.dropout(conv_out)
        x = self.norm3(x)

        x = x + 0.5 * self.dropout(self.ffn2(self.norm4(x)))

        return x


if __name__ == "__main__":
    block = ConformerBlock(256, 8, 1024, 3)
    x = torch.randn(2, 100, 256)
    output = block(x)

    # 打印输入输出维度
    print(f"输入维度: {x.shape}")  # torch.Size([2, 100, 256])
    print(f"输出维度: {output.shape}")  # torch.Size([2, 100, 256])
