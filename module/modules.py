"""
模块化改进组件
包含三个创新模块：
1. DMC - 密集多尺度上下文
2. SRR - 超分辨率亚像素重建
3. iAFF - 迭代注意力特征融合
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class DMC(nn.Module):
    def __init__(self, in_ch, rates=(1, 2, 3, 6)):
        super().__init__()
        self.in_ch = in_ch
        self.rates = rates
        
        # 每个分支的通道数（确保总和不超过输入通道数）
        self.split_ch = max(4, in_ch // (len(rates) + 1))
        
        # 空洞卷积分支
        self.convs = nn.ModuleList([
            nn.Conv2d(in_ch, self.split_ch, 3, padding=r, dilation=r, bias=False)
            for r in rates
        ])
        
        # 全局特征分支（输出通道与输入一致）
        self.glob = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, in_ch, 1),  # 输出通道数 = in_ch
            nn.Sigmoid()
        )
        
        # 特征融合层
        self.fuse = nn.Sequential(
            nn.Conv2d(in_ch + len(rates)*self.split_ch, in_ch, 1),  # 移除了多余的in_ch
            nn.BatchNorm2d(in_ch),
            nn.ReLU()
        )

    def forward(self, x):
        B, C, H, W = x.shape
        
        # 多尺度特征提取
        branch_outs = [F.relu(conv(x)) for conv in self.convs]
        
        # 全局注意力（输出通道已匹配，直接插值调整空间维度）
        att = self.glob(x)
        att = F.interpolate(att, size=(H, W), mode='nearest')
        
        # 特征拼接与融合（移除了多余的x）
        out = torch.cat([x] + branch_outs, dim=1)
        out = self.fuse(out) * att  # 注意力加权
        return out

class SRR(nn.Module):
    def __init__(self, in_ch, scale_factor=2):
        super().__init__()
        # 确保数学关系正确：输出通道 = 输入通道 × (scale_factor^2)
        self.scale_factor = scale_factor
        self.conv = nn.Conv2d(
            in_channels=in_ch,  
            out_channels=in_ch * (scale_factor ** 2),  # 严格保持这个数学关系
            kernel_size=3,
            padding=1,
            bias=False
        )
        self.ps = nn.PixelShuffle(scale_factor)
        
        # 科学初始化
        nn.init.kaiming_normal_(self.conv.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x):
        # 添加维度检查
        assert x.size(1) == self.conv.in_channels, \
            f"SRR输入通道不匹配: 需要{self.conv.in_channels} 但得到{x.size(1)}"
        return self.ps(self.conv(x))

class iAFF(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        
        # 轻量级通道注意力
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, max(4, channels//8), 1),
            nn.ReLU(),
            nn.Conv2d(max(4, channels//8), channels, 1),
            nn.Sigmoid()
        )
        
        # 轻量级空间注意力
        self.sa = nn.Sequential(
            nn.Conv2d(channels, 1, 7, padding=3),
            nn.Sigmoid()
        )
        
        # 初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x, y):
        # 自动确保输入相同维度
        if y.shape[1] != self.channels:
            y = nn.Conv2d(y.shape[1], self.channels, 1).to(x.device)(y)
        
        # 注意力计算
        att = torch.sigmoid(self.sa(x * y))
        return x * att + y * (1 - att)
