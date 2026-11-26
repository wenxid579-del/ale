"""
CBAM与TripletAttention创新融合方案集合
包含6种不同的融合策略，每种都有独特的创新点
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============= 基础模块 =============
class ChannelAttention(nn.Module):
    """CBAM的通道注意力模块"""
    def __init__(self, in_channels, reduction_ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction_ratio, kernel_size=1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_channels // reduction_ratio, in_channels, kernel_size=1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    """CBAM的空间注意力模块"""
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, 
                             padding=(kernel_size // 2), bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv(x)
        return self.sigmoid(x)


class BasicConv(nn.Module):
    """TripletAttention的基础卷积模块"""
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, 
                 padding=0, dilation=1, groups=1, relu=True, bn=True, bias=False):
        super(BasicConv, self).__init__()
        self.out_channels = out_planes
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, 
                             stride=stride, padding=padding, dilation=dilation, 
                             groups=groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_planes, eps=1e-5, momentum=0.01, affine=True) if bn else None
        self.relu = nn.ReLU() if relu else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x


class ZPool(nn.Module):
    """TripletAttention的池化模块"""
    def forward(self, x):
        return torch.cat((torch.max(x, 1)[0].unsqueeze(1), 
                         torch.mean(x, 1).unsqueeze(1)), dim=1)


# ============= 创新方案1: 层次化融合 (Hierarchical Fusion) =============
class HierarchicalCBAMTriplet(nn.Module):
    """
    创新点：CBAM作为全局预处理，TripletAttention作为局部精细化
    优势：先全局后局部，充分利用两者优势
    适用场景：需要多尺度特征提取的任务
    """
    def __init__(self, in_channels, reduction_ratio=16, kernel_size=7):
        super(HierarchicalCBAMTriplet, self).__init__()
        
        # 第一阶段：CBAM全局注意力
        self.channel_attention = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_attention = SpatialAttention(kernel_size)
        
        # 第二阶段：TripletAttention精细化
        self.compress = ZPool()
        self.cw = BasicConv(2, 1, kernel_size, stride=1, 
                           padding=(kernel_size - 1) // 2, relu=False)
        self.hc = BasicConv(2, 1, kernel_size, stride=1, 
                           padding=(kernel_size - 1) // 2, relu=False)
        self.hw = BasicConv(2, 1, kernel_size, stride=1, 
                           padding=(kernel_size - 1) // 2, relu=False)

    def forward(self, x):
        # 阶段1: CBAM全局注意力
        cbam_out = self.channel_attention(x) * x
        cbam_out = self.spatial_attention(cbam_out) * cbam_out
        
        # 阶段2: TripletAttention精细化（基于CBAM输出）
        # C-W分支
        x_perm1 = cbam_out.permute(0, 2, 1, 3).contiguous()
        x_compress1 = self.compress(x_perm1)
        x_out1 = torch.sigmoid(self.cw(x_compress1)) * x_perm1
        x_out1 = x_out1.permute(0, 2, 1, 3).contiguous()
        
        # H-C分支
        x_perm2 = cbam_out.permute(0, 3, 2, 1).contiguous()
        x_compress2 = self.compress(x_perm2)
        x_out2 = torch.sigmoid(self.hc(x_compress2)) * x_perm2
        x_out2 = x_out2.permute(0, 3, 2, 1).contiguous()
        
        # H-W分支
        x_compress3 = self.compress(cbam_out)
        x_out3 = torch.sigmoid(self.hw(x_compress3)) * cbam_out
        
        # 融合三个分支
        out = (x_out1 + x_out2 + x_out3) / 3.0
        
        return out


# ============= 创新方案2: MLP增强的三重注意力 =============
class MLPEnhancedTriplet(nn.Module):
    """
    创新点：在TripletAttention的每个分支中加入CBAM的MLP机制
    优势：增强通道建模能力，保持三维度交互
    适用场景：通道数较多，需要强通道建模的任务
    """
    def __init__(self, in_channels, reduction_ratio=16, kernel_size=7):
        super(MLPEnhancedTriplet, self).__init__()
        
        self.compress = ZPool()
        
        # 为每个分支添加MLP（通道压缩-激活-恢复）
        self.mlp_cw = nn.Sequential(
            nn.Conv2d(2, 2 // reduction_ratio if 2 // reduction_ratio > 0 else 1, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(2 // reduction_ratio if 2 // reduction_ratio > 0 else 1, 2, 1, bias=False)
        )
        self.mlp_hc = nn.Sequential(
            nn.Conv2d(2, 2 // reduction_ratio if 2 // reduction_ratio > 0 else 1, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(2 // reduction_ratio if 2 // reduction_ratio > 0 else 1, 2, 1, bias=False)
        )
        self.mlp_hw = nn.Sequential(
            nn.Conv2d(2, 2 // reduction_ratio if 2 // reduction_ratio > 0 else 1, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(2 // reduction_ratio if 2 // reduction_ratio > 0 else 1, 2, 1, bias=False)
        )
        
        # 空间卷积
        self.conv_cw = BasicConv(2, 1, kernel_size, stride=1, 
                                 padding=(kernel_size - 1) // 2, relu=False)
        self.conv_hc = BasicConv(2, 1, kernel_size, stride=1, 
                                 padding=(kernel_size - 1) // 2, relu=False)
        self.conv_hw = BasicConv(2, 1, kernel_size, stride=1, 
                                 padding=(kernel_size - 1) // 2, relu=False)

    def forward(self, x):
        # C-W分支（增强版）
        x_perm1 = x.permute(0, 2, 1, 3).contiguous()
        x_compress1 = self.compress(x_perm1)
        x_compress1 = self.mlp_cw(x_compress1)  # MLP增强
        x_out1 = torch.sigmoid(self.conv_cw(x_compress1)) * x_perm1
        x_out1 = x_out1.permute(0, 2, 1, 3).contiguous()
        
        # H-C分支（增强版）
        x_perm2 = x.permute(0, 3, 2, 1).contiguous()
        x_compress2 = self.compress(x_perm2)
        x_compress2 = self.mlp_hc(x_compress2)  # MLP增强
        x_out2 = torch.sigmoid(self.conv_hc(x_compress2)) * x_perm2
        x_out2 = x_out2.permute(0, 3, 2, 1).contiguous()
        
        # H-W分支（增强版）
        x_compress3 = self.compress(x)
        x_compress3 = self.mlp_hw(x_compress3)  # MLP增强
        x_out3 = torch.sigmoid(self.conv_hw(x_compress3)) * x
        
        # 融合
        out = (x_out1 + x_out2 + x_out3) / 3.0
        
        return out


# ============= 创新方案3: 自适应权重融合 =============
class AdaptiveWeightedFusion(nn.Module):
    """
    创新点：CBAM和TripletAttention并行处理，使用可学习权重自适应融合
    优势：网络自动学习最优融合比例，适应不同层级特征
    适用场景：特征多样性强，需要动态平衡的任务
    """
    def __init__(self, in_channels, reduction_ratio=16, kernel_size=7):
        super(AdaptiveWeightedFusion, self).__init__()
        
        # CBAM分支
        self.channel_attention = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_attention = SpatialAttention(kernel_size)
        
        # TripletAttention分支
        self.compress = ZPool()
        self.cw = BasicConv(2, 1, kernel_size, stride=1, 
                           padding=(kernel_size - 1) // 2, relu=False)
        self.hc = BasicConv(2, 1, kernel_size, stride=1, 
                           padding=(kernel_size - 1) // 2, relu=False)
        self.hw = BasicConv(2, 1, kernel_size, stride=1, 
                           padding=(kernel_size - 1) // 2, relu=False)
        
        # 自适应权重学习模块
        self.weight_net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction_ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_channels // reduction_ratio, 2, 1, bias=False),  # 输出2个权重
            nn.Softmax(dim=1)  # 确保权重和为1
        )

    def forward(self, x):
        # CBAM分支
        cbam_out = self.channel_attention(x) * x
        cbam_out = self.spatial_attention(cbam_out) * cbam_out
        
        # TripletAttention分支
        x_perm1 = x.permute(0, 2, 1, 3).contiguous()
        x_compress1 = self.compress(x_perm1)
        x_out1 = torch.sigmoid(self.cw(x_compress1)) * x_perm1
        x_out1 = x_out1.permute(0, 2, 1, 3).contiguous()
        
        x_perm2 = x.permute(0, 3, 2, 1).contiguous()
        x_compress2 = self.compress(x_perm2)
        x_out2 = torch.sigmoid(self.hc(x_compress2)) * x_perm2
        x_out2 = x_out2.permute(0, 3, 2, 1).contiguous()
        
        x_compress3 = self.compress(x)
        x_out3 = torch.sigmoid(self.hw(x_compress3)) * x
        
        triplet_out = (x_out1 + x_out2 + x_out3) / 3.0
        
        # 学习自适应权重
        weights = self.weight_net(x)  # [B, 2, 1, 1]
        w1 = weights[:, 0:1, :, :]  # CBAM权重
        w2 = weights[:, 1:2, :, :]  # Triplet权重
        
        # 加权融合
        out = w1 * cbam_out + w2 * triplet_out
        
        return out


# ============= 创新方案4: 交叉增强注意力 =============
class CrossEnhancedAttention(nn.Module):
    """
    创新点：CBAM的通道注意力增强Triplet的三个分支
    优势：通道信息引导空间注意力，提升跨维度交互效果
    适用场景：需要强通道-空间交互的分割任务
    """
    def __init__(self, in_channels, reduction_ratio=16, kernel_size=7):
        super(CrossEnhancedAttention, self).__init__()
        
        # 通道注意力（共享给所有分支）
        self.channel_attention = ChannelAttention(in_channels, reduction_ratio)
        
        # TripletAttention的三个分支
        self.compress = ZPool()
        self.cw = BasicConv(2, 1, kernel_size, stride=1, 
                           padding=(kernel_size - 1) // 2, relu=False)
        self.hc = BasicConv(2, 1, kernel_size, stride=1, 
                           padding=(kernel_size - 1) // 2, relu=False)
        self.hw = BasicConv(2, 1, kernel_size, stride=1, 
                           padding=(kernel_size - 1) // 2, relu=False)

    def forward(self, x):
        # 先用CBAM的通道注意力增强输入
        channel_weight = self.channel_attention(x)
        x_enhanced = channel_weight * x
        
        # C-W分支（使用增强后的特征）
        x_perm1 = x_enhanced.permute(0, 2, 1, 3).contiguous()
        x_compress1 = self.compress(x_perm1)
        x_out1 = torch.sigmoid(self.cw(x_compress1)) * x_perm1
        x_out1 = x_out1.permute(0, 2, 1, 3).contiguous()
        
        # H-C分支
        x_perm2 = x_enhanced.permute(0, 3, 2, 1).contiguous()
        x_compress2 = self.compress(x_perm2)
        x_out2 = torch.sigmoid(self.hc(x_compress2)) * x_perm2
        x_out2 = x_out2.permute(0, 3, 2, 1).contiguous()
        
        # H-W分支
        x_compress3 = self.compress(x_enhanced)
        x_out3 = torch.sigmoid(self.hw(x_compress3)) * x_enhanced
        
        # 融合三个分支，并再次应用通道注意力
        out = (x_out1 + x_out2 + x_out3) / 3.0
        out = channel_weight * out  # 二次通道增强
        
        return out


# ============= 创新方案5: 四分支增强注意力（CBAM+Triplet） =============
class QuadBranchAttention(nn.Module):
    """
    创新点：将CBAM作为第四个分支，与Triplet的三个分支并行
    优势：保留CBAM的串行优势，同时享受Triplet的并行处理
    适用场景：计算资源充足，追求最佳性能的场景
    """
    def __init__(self, in_channels, reduction_ratio=16, kernel_size=7):
        super(QuadBranchAttention, self).__init__()
        
        # CBAM分支（第四个分支）
        self.channel_attention = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_attention = SpatialAttention(kernel_size)
        
        # TripletAttention的三个分支
        self.compress = ZPool()
        self.cw = BasicConv(2, 1, kernel_size, stride=1, 
                           padding=(kernel_size - 1) // 2, relu=False)
        self.hc = BasicConv(2, 1, kernel_size, stride=1, 
                           padding=(kernel_size - 1) // 2, relu=False)
        self.hw = BasicConv(2, 1, kernel_size, stride=1, 
                           padding=(kernel_size - 1) // 2, relu=False)
        
        # 四分支融合权重（可学习）
        self.branch_weights = nn.Parameter(torch.ones(4) / 4.0)

    def forward(self, x):
        # 分支1: CBAM
        cbam_out = self.channel_attention(x) * x
        cbam_out = self.spatial_attention(cbam_out) * cbam_out
        
        # 分支2: C-W
        x_perm1 = x.permute(0, 2, 1, 3).contiguous()
        x_compress1 = self.compress(x_perm1)
        x_out1 = torch.sigmoid(self.cw(x_compress1)) * x_perm1
        x_out1 = x_out1.permute(0, 2, 1, 3).contiguous()
        
        # 分支3: H-C
        x_perm2 = x.permute(0, 3, 2, 1).contiguous()
        x_compress2 = self.compress(x_perm2)
        x_out2 = torch.sigmoid(self.hc(x_compress2)) * x_perm2
        x_out2 = x_out2.permute(0, 3, 2, 1).contiguous()
        
        # 分支4: H-W
        x_compress3 = self.compress(x)
        x_out3 = torch.sigmoid(self.hw(x_compress3)) * x
        
        # 使用可学习权重融合四个分支
        weights = F.softmax(self.branch_weights, dim=0)
        out = (weights[0] * cbam_out + 
               weights[1] * x_out1 + 
               weights[2] * x_out2 + 
               weights[3] * x_out3)
        
        return out


# ============= 创新方案6: 门控融合注意力 =============
class GatedFusionAttention(nn.Module):
    """
    创新点：使用门控机制动态选择CBAM和Triplet的特征
    优势：根据输入特征自适应选择注意力机制，灵活性最高
    适用场景：特征差异大、需要智能选择的复杂任务
    """
    def __init__(self, in_channels, reduction_ratio=16, kernel_size=7):
        super(GatedFusionAttention, self).__init__()
        
        # CBAM分支
        self.channel_attention = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_attention = SpatialAttention(kernel_size)
        
        # TripletAttention分支
        self.compress = ZPool()
        self.cw = BasicConv(2, 1, kernel_size, stride=1, 
                           padding=(kernel_size - 1) // 2, relu=False)
        self.hc = BasicConv(2, 1, kernel_size, stride=1, 
                           padding=(kernel_size - 1) // 2, relu=False)
        self.hw = BasicConv(2, 1, kernel_size, stride=1, 
                           padding=(kernel_size - 1) // 2, relu=False)
        
        # 门控网络（决定使用CBAM还是Triplet的比例）
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction_ratio, 1),
            nn.ReLU(),
            nn.Conv2d(in_channels // reduction_ratio, 1, 1),
            nn.Sigmoid()  # 输出0-1之间的门控值
        )
        
        # 特征融合卷积
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, 1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU()
        )

    def forward(self, x):
        # CBAM分支
        cbam_out = self.channel_attention(x) * x
        cbam_out = self.spatial_attention(cbam_out) * cbam_out
        
        # TripletAttention分支
        x_perm1 = x.permute(0, 2, 1, 3).contiguous()
        x_compress1 = self.compress(x_perm1)
        x_out1 = torch.sigmoid(self.cw(x_compress1)) * x_perm1
        x_out1 = x_out1.permute(0, 2, 1, 3).contiguous()
        
        x_perm2 = x.permute(0, 3, 2, 1).contiguous()
        x_compress2 = self.compress(x_perm2)
        x_out2 = torch.sigmoid(self.hc(x_compress2)) * x_perm2
        x_out2 = x_out2.permute(0, 3, 2, 1).contiguous()
        
        x_compress3 = self.compress(x)
        x_out3 = torch.sigmoid(self.hw(x_compress3)) * x
        
        triplet_out = (x_out1 + x_out2 + x_out3) / 3.0
        
        # 门控机制
        gate_value = self.gate(x)  # [B, 1, 1, 1]
        
        # 门控融合：gate接近1时更倾向CBAM，接近0时更倾向Triplet
        gated_out = gate_value * cbam_out + (1 - gate_value) * triplet_out
        
        # 额外的特征融合（可选）
        concat_features = torch.cat([cbam_out, triplet_out], dim=1)
        refined_out = self.fusion_conv(concat_features)
        
        # 最终输出：门控融合 + 精炼特征
        out = gated_out + refined_out
        
        return out


# ============= 测试代码 =============
if __name__ == "__main__":
    # 测试输入
    batch_size = 2
    channels = 64
    height = 32
    width = 32
    x = torch.randn(batch_size, channels, height, width)
    
    print("=" * 80)
    print("CBAM与TripletAttention创新融合方案测试")
    print("=" * 80)
    
    # 方案1: 层次化融合
    print("\n[方案1] 层次化融合 (Hierarchical)")
    model1 = HierarchicalCBAMTriplet(channels)
    out1 = model1(x)
    params1 = sum(p.numel() for p in model1.parameters())
    print(f"  输入: {x.shape} -> 输出: {out1.shape}")
    print(f"  参数量: {params1:,}")
    print(f"  创新点: CBAM全局预处理 + Triplet局部精细化")
    
    # 方案2: MLP增强
    print("\n[方案2] MLP增强的三重注意力")
    model2 = MLPEnhancedTriplet(channels)
    out2 = model2(x)
    params2 = sum(p.numel() for p in model2.parameters())
    print(f"  输入: {x.shape} -> 输出: {out2.shape}")
    print(f"  参数量: {params2:,}")
    print(f"  创新点: 每个Triplet分支加入MLP通道建模")
    
    # 方案3: 自适应权重融合
    print("\n[方案3] 自适应权重融合")
    model3 = AdaptiveWeightedFusion(channels)
    out3 = model3(x)
    params3 = sum(p.numel() for p in model3.parameters())
    print(f"  输入: {x.shape} -> 输出: {out3.shape}")
    print(f"  参数量: {params3:,}")
    print(f"  创新点: 可学习权重动态平衡CBAM和Triplet")
    
    # 方案4: 交叉增强
    print("\n[方案4] 交叉增强注意力")
    model4 = CrossEnhancedAttention(channels)
    out4 = model4(x)
    params4 = sum(p.numel() for p in model4.parameters())
    print(f"  输入: {x.shape} -> 输出: {out4.shape}")
    print(f"  参数量: {params4:,}")
    print(f"  创新点: 通道注意力引导Triplet的三个分支")
    
    # 方案5: 四分支
    print("\n[方案5] 四分支增强注意力")
    model5 = QuadBranchAttention(channels)
    out5 = model5(x)
    params5 = sum(p.numel() for p in model5.parameters())
    print(f"  输入: {x.shape} -> 输出: {out5.shape}")
    print(f"  参数量: {params5:,}")
    print(f"  创新点: CBAM作为第四分支并行处理")
    
    # 方案6: 门控融合
    print("\n[方案6] 门控融合注意力")
    model6 = GatedFusionAttention(channels)
    out6 = model6(x)
    params6 = sum(p.numel() for p in model6.parameters())
    print(f"  输入: {x.shape} -> 输出: {out6.shape}")
    print(f"  参数量: {params6:,}")
    print(f"  创新点: 门控机制智能选择特征")
    
    print("\n" + "=" * 80)
    print("参数量对比:")
    print(f"  方案1 (层次化): {params1:,}")
    print(f"  方案2 (MLP增强): {params2:,}")
    print(f"  方案3 (自适应): {params3:,}")
    print(f"  方案4 (交叉增强): {params4:,}")
    print(f"  方案5 (四分支): {params5:,}")
    print(f"  方案6 (门控): {params6:,}")
    print("=" * 80)
    
    # 推荐场景
    print("\n📌 推荐使用场景:")
    print("  • 医疗图像分割: 方案1(层次化) 或 方案4(交叉增强)")
    print("  • 自然图像分割: 方案3(自适应) 或 方案6(门控)")
    print("  • 高分辨率图像: 方案2(MLP增强) - 参数少")
    print("  • 追求极致性能: 方案5(四分支) - 参数多但效果好")
    print("=" * 80)

