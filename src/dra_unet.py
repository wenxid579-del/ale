from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Hardsigmoid
from module.EMA import EMA
from module.CBAM import CBAM
class DoubleConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, mid_channels=None):
        if mid_channels is None:
            mid_channels = out_channels

        super().__init__(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            # CBAM(out_channels)  # ✅ 关键修正：将EMA加入序列
        )


class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride=1, expand_ratio=6, use_se=True):
        super().__init__()
        hidden_dim = int(round(inp * expand_ratio))
        self.identity = stride == 1 and inp == oup
        self.use_se = use_se

        # 扩展层（升维）
        if expand_ratio != 1:
            self.conv_expand = nn.Sequential(
                nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                Hswish() if inp == 16 else nn.ReLU6(inplace=True)  # 首层用ReLU6:ml-citation{ref="7" data="citationList"}
            )
        else:
            self.conv_expand = nn.Identity()

        # 深度可分离卷积
        self.conv_dw = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1,
                      groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            Hswish() if use_se else nn.ReLU6(inplace=True)  # SE前用h-swish:ml-citation{ref="3" data="citationList"}
        )

        # SE注意力模块（MobileNetV3核心改进）:ml-citation{ref="1,3" data="citationList"}
        if use_se:
            self.se = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(hidden_dim, hidden_dim // 4, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_dim // 4, hidden_dim, 1),
                Hardsigmoid()  # 官方实现使用h-sigmoid:ml-citation{ref="7" data="citationList"}
            )
            # self.ema = EMA(hidden_dim)

        # 压缩层（降维）
        self.conv_project = nn.Sequential(
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup)
        )

    def forward(self, x):
        identity = x

        # 扩展阶段
        if hasattr(self, 'conv_expand'):
            x = self.conv_expand(x)

        # 深度卷积
        x = self.conv_dw(x)

        # SE注意力（通道重标定）:ml-citation{ref="3" data="citationList"}
        if self.use_se:
            se_weight = self.se(x)
            x = x * se_weight
            # x = self.ema(x)

        # 压缩阶段
        x = self.conv_project(x)

        # 残差连接
        if self.identity:
            return x + identity
        return x


class Hswish(nn.Module):
    def forward(self, x):
        return x * F.relu6(x + 3, inplace=True) / 6  # 近似实现swish:ml-citation{ref="7" data="citationList"}

class EncoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.dconv = DoubleConv(in_ch, out_ch)
        self.inv_res = InvertedResidual(out_ch, out_ch)
        self.skip_conv = nn.Conv2d(out_ch, out_ch, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        f = self.dconv(x)  # DoubleConv特征提取
        f_main = self.inv_res(f)  # 倒残差主路径
        f_skip = self.skip_conv(f)  # 1x1跳跃路径
        f_out = f_main + f_skip  # 特征相加融合
        p = self.pool(f_out)  # 池化下采样
        return p, f  # 返回池化结果和DoubleConv特征提取

class Up(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True):
        super(Up, self).__init__()
        if bilinear:#需要修改DoubleConv的定义
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        # [N, C, H, W]
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]

        # padding_left, padding_right, padding_top, padding_bottom
        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2,
                        diff_y // 2, diff_y - diff_y // 2])

        x = torch.cat([x2, x1], dim=1)
        x = self.conv(x)
        return x
class DRA_net(nn.Module):
    def __init__(self, in_channel=3, num_classes=2,bilinear: bool = True,base_c: int = 64):
        super().__init__()
        # 编码器部分（4个改进模块）
        self.enc1 = EncoderBlock(in_channel, 64)
        self.enc2 = EncoderBlock(64, 128)
        self.enc3 = EncoderBlock(128, 256)
        self.enc4 = EncoderBlock(256, 512)

        # 中间层
        self.conv5 = DoubleConv(512, 512)
        factor = 2 if bilinear else 1
        self.up1 = Up(base_c * 16, base_c * 8 // factor, bilinear)
        self.up2 = Up(base_c * 8, base_c * 4 // factor, bilinear)
        self.up3 = Up(base_c * 4, base_c * 2 // factor, bilinear)
        self.up4 = Up(base_c * 2, base_c, bilinear)
        # self.out_conv = OutConv(64, 2)

        # # 解码器部分
        # self.up6 = TransConv(512, 512)
        # self.conv6 = DoubleConv(1024, 512)
        #
        # self.up7 = TransConv(512, 256)
        # self.conv7 = DoubleConv(512, 256)
        #
        # self.up8 = TransConv(256, 128)
        # self.conv8 = DoubleConv(256, 128)
        #
        # self.up9 = TransConv(128, 64)
        # self.conv9 = DoubleConv(128, 64)

        self.conv10 = nn.Conv2d(64, num_classes, 1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # 编码过程（改进后的模块）
        p1, s1 = self.enc1(x)
        p2, s2 = self.enc2(p1)
        p3, s3 = self.enc3(p2)
        p4, s4 = self.enc4(p3)

        # 中间层
        c5 = self.conv5(p4)

        # 解码过程（使用融合后的特征）
        x = self.up1(c5,s4)
        x = self.up2(x, s3)
        x = self.up3(x, s2)
        x = self.up4(x, s1)


        d10 = self.conv10(x)
        return {"out": d10}

def count_parameters(model: nn.Module) -> int:
    """统计模型总参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = DRA_net(in_channel=3, num_classes=2)

    # 总参数量统计
    total_params = count_parameters(model)
    print(f"\n▼▼▼ 模型总参数量 ▼▼▼\n{total_params:,} (约 {total_params / 1e6:.2f}M)")
    print("▼▼▼ 模型结构验证 ▼▼▼")
    print(model)
    # 验证输入输出
    # test_input = torch.randn(1, 3, 480, 480)
    # with torch.no_grad():
    #     output_dict = model(test_input)  # 获取输出字典
    #     output_tensor = output_dict["out"]  # ✅ 提取张量
    #     print("\n▼▼▼ 输入输出形状 ▼▼▼")
    #     print(f"Input shape: {test_input.shape}")
    #     print(f"Output shape: {output_tensor.shape}")