import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionGate(nn.Module):

    def __init__(self, F_g, F_l, F_int):
        super(AttentionGate, self).__init__()
        # 对gating signal进行1x1卷积降维
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(F_int)
        )

        # 对skip connection进行1x1卷积降维
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(F_int)
        )

        # 生成注意力权重图（降维到1通道）
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x, y=None):

        # 1. 对gating signal进行卷积降维
        g1 = self.W_g(g)  # (B, F_int, H, W)
        # 2. 对skip connection进行卷积降维
        x1 = self.W_x(x)  # (B, F_int, H, W)
        psi = self.relu(g1 + x1)  # (B, F_int, H, W)
        # 4. 降维到1通道，经过Sigmoid得到注意力权重图 [0, 1]
        psi = self.psi(psi)  # (B, 1, H, W)

        # 5. 将权重图与原始skip connection相乘，得到加权特征
        #    权重高的区域（接近1）会被保留，权重低的区域（接近0）会被抑制
        return x * psi  # (B, F_l, H, W)
