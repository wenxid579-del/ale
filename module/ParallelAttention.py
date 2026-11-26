import torch
import torch.nn as nn

# ---------------- 现成的两个分支 ----------------
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, scaling=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // scaling, 1, bias=False)
        self.relu1 = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(in_planes // scaling, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)          # [N,C,1,1]


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7)
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)            # [N,1,H,W]


# ---------------- 新模块：三分支并行 ----------------
class ParallelAttention(nn.Module):
    def __init__(self, channels, kernel_size=7, ca_scaling=16):
        super(ParallelAttention, self).__init__()
        self.branch_ca = ChannelAttention(channels, scaling=ca_scaling)
        self.branch_sa = SpatialAttention(kernel_size=kernel_size)

        # 第三分支：1×1 卷积 + BN（不做非线性，仅做线性变换+标准化）
        self.branch_linear = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels)
        )

    def forward(self, x):
        # 分支1：通道注意力加权
        ca_w = self.branch_ca(x)          # [N,C,1,1]
        out1 = x * ca_w                   # 广播到 [N,C,H,W]

        # 分支2：空间注意力加权
        sa_w = self.branch_sa(x)          # [N,1,H,W]
        out2 = x * sa_w                   # 广播到 [N,C,H,W]

        # 分支3：纯 1×1 卷积+BN
        #out3 = self.branch_linear(x)
        out3 = x + self.branch_linear(x)

        # 三分支均值融合，保证输入输出形状一致
        return (out1 + out2 + out3) / 3.


# ---------------- 使用示例 ----------------
if __name__ == '__main__':
    x = torch.randn(2, 64, 32, 32)
    att = ParallelAttention(channels=64)
    y = att(x)
    print(x.shape)  # torch.Size([2, 64, 32, 32])
    print(y.shape)  # torch.Size([2, 64, 32, 32])