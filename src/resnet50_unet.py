from collections import OrderedDict
from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torchvision.models import resnet50
# try:
#     from .unet import Up, OutConv
# except ImportError:
#     # 当直接运行此文件时的备用导入方式
#     import sys
#     import os
#     sys.path.append(os.path.dirname(__file__))
#     from unet import Up, OutConv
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
        )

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
        # x = self.TA(x)
        x = self.conv(x)
        return x


class OutConv(nn.Sequential):
    def __init__(self, in_channels, num_classes):
        super(OutConv, self).__init__(
            nn.Conv2d(in_channels, num_classes, kernel_size=1)
        )



class IntermediateLayerGetter(nn.ModuleDict):
    """
    Module wrapper that returns intermediate layers from a model
    
    It has a strong assumption that the modules have been registered
    into the model in the same order as they are used.
    This means that one should **not** reuse the same nn.Module
    twice in the forward if you want this to work.
    
    Additionally, it is only able to query submodules that are directly
    assigned to the model. So if `model` is passed, `model.feature1` can
    be returned, but not `model.feature1.layer2`.
    
    Args:
        model (nn.Module): model on which we will extract the features
        return_layers (Dict[name, new_name]): a dict containing the names
            of the modules for which the activations will be returned as
            the key of the dict, and the value of the dict is the name
            of the returned activation (which the user can specify).
    """
    _version = 2
    __annotations__ = {
        "return_layers": Dict[str, str],
    }

    def __init__(self, model: nn.Module, return_layers: Dict[str, str]) -> None:
        if not set(return_layers).issubset([name for name, _ in model.named_children()]):
            raise ValueError("return_layers are not present in model")
        orig_return_layers = return_layers
        return_layers = {str(k): str(v) for k, v in return_layers.items()}

        # 重新构建backbone，将没有使用到的模块全部删掉
        layers = OrderedDict()
        for name, module in model.named_children():
            layers[name] = module
            if name in return_layers:
                del return_layers[name]
            if not return_layers:
                break

        super(IntermediateLayerGetter, self).__init__(layers)
        self.return_layers = orig_return_layers

    def forward(self, x: Tensor) -> Dict[str, Tensor]:
        out = OrderedDict()
        for name, module in self.items():
            x = module(x)
            if name in self.return_layers:
                out_name = self.return_layers[name]
                out[out_name] = x
        return out


class ResNet50UNet(nn.Module):
    """
    ResNet50作为UNet的backbone实现
    
    ResNet50结构分析:
    - conv1: 7x7 conv, stride=2, 输出64通道, 分辨率H/2×W/2
    - bn1 + relu: BatchNorm + ReLU激活
    - maxpool: 3x3 maxpool, stride=2, 分辨率H/4×W/4  
    - layer1: 3个Bottleneck块, 输出256通道, 分辨率H/4×W/4
    - layer2: 4个Bottleneck块, 输出512通道, 分辨率H/8×W/8
    - layer3: 6个Bottleneck块, 输出1024通道, 分辨率H/16×W/16
    - layer4: 3个Bottleneck块, 输出2048通道, 分辨率H/32×W/32
    """
    
    def __init__(self, num_classes: int, pretrain_backbone: bool = False):
        super(ResNet50UNet, self).__init__()
        
        # 1. 创建ResNet50 backbone
        backbone = resnet50(pretrained=pretrain_backbone)
        
        # 2. 移除分类相关的层(avgpool, fc)，只保留特征提取部分
        # ResNet50的主要组件: conv1, bn1, relu, maxpool, layer1, layer2, layer3, layer4
        
        # 3. 定义需要提取特征的层
        # 我们选择5个不同分辨率的特征层作为跳跃连接
        return_layers = {
            'relu': 'stage0',      # 64通道,  H/2×W/2  (初始卷积后)
            'layer1': 'stage1',    # 256通道, H/4×W/4  (第1个残差块组)
            'layer2': 'stage2',    # 512通道, H/8×W/8  (第2个残差块组)
            'layer3': 'stage3',    # 1024通道,H/16×W/16(第3个残差块组)
            'layer4': 'stage4',    # 2048通道,H/32×W/32(第4个残差块组)
        }
        
        # 4. 使用IntermediateLayerGetter提取中间层特征
        self.backbone = IntermediateLayerGetter(backbone, return_layers=return_layers)
        
        # 5. 定义各阶段的输出通道数
        # 这些通道数对应ResNet50各层的输出通道数
        self.stage_out_channels = [64, 256, 512, 1024, 2048]
        
        # 6. 构建UNet解码器
        # 解码器采用自底向上的特征融合策略
        
        # Up1: 融合最深两层 (2048 + 1024 → 1024)
        c = self.stage_out_channels[4] + self.stage_out_channels[3]  # 2048 + 1024 = 3072
        self.up1 = Up(c, self.stage_out_channels[3])  # 3072 → 1024
        
        # Up2: 融合中深层 (1024 + 512 → 512)
        c = self.stage_out_channels[3] + self.stage_out_channels[2]  # 1024 + 512 = 1536
        self.up2 = Up(c, self.stage_out_channels[2])  # 1536 → 512
        
        # Up3: 融合中浅层 (512 + 256 → 256)
        c = self.stage_out_channels[2] + self.stage_out_channels[1]  # 512 + 256 = 768
        self.up3 = Up(c, self.stage_out_channels[1])  # 768 → 256
        
        # Up4: 融合浅层 (256 + 64 → 64)
        c = self.stage_out_channels[1] + self.stage_out_channels[0]  # 256 + 64 = 320
        self.up4 = Up(c, self.stage_out_channels[0])  # 320 → 64
        
        # 7. 最终分类层
        self.conv = OutConv(self.stage_out_channels[0], num_classes=num_classes)  # 64 → num_classes

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        前向传播过程:
        1. 通过backbone提取多尺度特征
        2. 通过解码器逐步上采样并融合特征
        3. 输出最终的分割结果
        """
        input_shape = x.shape[-2:]  # 保存输入尺寸用于最终插值
        
        # 1. 特征提取: 获取5个不同尺度的特征图
        backbone_out = self.backbone(x)
        
        # backbone_out包含:
        # stage0: [B, 64, H/2, W/2]     - 初始卷积特征
        # stage1: [B, 256, H/4, W/4]    - 第1层残差块特征  
        # stage2: [B, 512, H/8, W/8]    - 第2层残差块特征
        # stage3: [B, 1024, H/16, W/16] - 第3层残差块特征
        # stage4: [B, 2048, H/32, W/32] - 第4层残差块特征(最深)
        
        # 2. 解码器: 自底向上的特征融合
        # Up1: 融合最深层特征 (H/32 → H/16)
        x = self.up1(backbone_out['stage4'], backbone_out['stage3'])  # [B, 1024, H/16, W/16]
        
        # Up2: 继续上采样融合 (H/16 → H/8)  
        x = self.up2(x, backbone_out['stage2'])  # [B, 512, H/8, W/8]
        
        # Up3: 继续上采样融合 (H/8 → H/4)
        x = self.up3(x, backbone_out['stage1'])  # [B, 256, H/4, W/4]
        
        # Up4: 最后上采样融合 (H/4 → H/2)
        x = self.up4(x, backbone_out['stage0'])  # [B, 64, H/2, W/2]
        
        # 3. 最终分类
        x = self.conv(x)  # [B, num_classes, H/2, W/2]
        
        # 4. 双线性插值恢复到原始输入尺寸
        x = F.interpolate(x, size=input_shape, mode="bilinear", align_corners=False)
        # 输出: [B, num_classes, H, W]
        
        return {"out": x}

def count_parameters(model: nn.Module) -> int:
    """统计模型总参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def calculate_flops(model: nn.Module, input_shape: tuple, device: torch.device = None) -> int:
    """
    计算模型的FLOPs (浮点运算次数)

    ⚠️ 注意：Mamba模块需要在GPU上运行，因此FLOPs计算也必须在GPU上进行

    Args:
        model: PyTorch模型
        input_shape: 输入形状 (C, H, W)
        device: 计算设备（如果为None，则自动选择cuda或cpu）
    Returns:
        FLOPs数量
    """
    try:
        from thop import profile

        # 如果没有指定设备，优先使用CUDA
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # ⚠️ Mamba模块必须在GPU上运行
        if not torch.cuda.is_available():
            print("   ⚠️  警告: 未检测到GPU，Mamba模块需要GPU支持，跳过FLOPs计算")
            return 0

        # 将模型和输入移到指定设备
        model = model.to(device)
        input_tensor = torch.randn(1, *input_shape).to(device)

        flops, params = profile(model, inputs=(input_tensor,), verbose=False)

        return flops
    except Exception as e:
        print(f"   ⚠️  警告: 计算FLOPs时出错: {e}")
        return 0


def format_flops(flops: int) -> str:
    """格式化FLOPs显示"""
    if flops >= 1e12:
        return f"{flops / 1e12:.2f}T"
    elif flops >= 1e9:
        return f"{flops / 1e9:.2f}G"
    elif flops >= 1e6:
        return f"{flops / 1e6:.2f}M"
    elif flops >= 1e3:
        return f"{flops / 1e3:.2f}K"
    else:
        return str(flops)


if __name__ == "__main__":
    # 检查CUDA可用性
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🔍 TransUNet 模型分析")
    print("=" * 50)
    print(f"🖥️ 使用设备: {device}")
    if torch.cuda.is_available():
        print(f"🎮 GPU型号: {torch.cuda.get_device_name(0)}")
        print(f"💾 GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f} GB")

    # 创建TransUNet模型并移动到GPU
    model = ResNet50UNet(num_classes=2)
    model = model.to(device)
    print(model)

    # 统计参数量
    total_params = count_parameters(model)
    print(f"📊 参数量: {total_params:,} ({total_params / 1e6:.2f}M)")

    # 计算FLOPs（⚠️ Mamba模块必须在GPU上运行）
    input_shape = (3, 512, 512)  # (C, H, W)
    print(f"💻 正在计算FLOPs...")
    if torch.cuda.is_available():
        # 在GPU上创建新模型计算FLOPs
        model_flops = ResNet50UNet( num_classes=2)
        flops = calculate_flops(model_flops, input_shape, device=device)
        if flops > 0:
            print(f"💻 FLOPs: {flops:,} ({format_flops(flops)})")
        del model_flops  # 释放内存
        torch.cuda.empty_cache()
    else:
        print("   ⚠️  跳过FLOPs计算（需要GPU支持）")
        flops = 0

    # 模型大小估算
    model_size_mb = total_params * 4 / (1024 * 1024)  # float32，每个参数4字节
    print(f"💾 模型大小: {model_size_mb:.2f} MB")

    # 测试前向传播和推理时间
    print(f"\n🧪 模型测试")
    print("-" * 30)
    test_input = torch.randn(1, *input_shape).to(device)  # 移动到GPU

    # 推理时间测试
    import time

    model.eval()

    # GPU预热 - 重要！
    if device.type == 'cuda':
        torch.cuda.empty_cache()  # 清空GPU缓存
        torch.cuda.synchronize()  # 同步GPU操作

    with torch.no_grad():
        # 预热 - 让GPU充分预热
        print("🔥 GPU预热中...")
        for _ in range(10):  # 增加预热次数
            _ = model(test_input)

        if device.type == 'cuda':
            torch.cuda.synchronize()  # 确保所有GPU操作完成

        # 计时测试 - 使用更精确的计时方法
        print("⏱️ 开始性能测试...")
        if device.type == 'cuda':
            # GPU计时
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)

            times = []
            for _ in range(50):  # 增加测试次数提高精度
                start_event.record()
                output_tensor = model(test_input)
                end_event.record()
                torch.cuda.synchronize()
                times.append(start_event.elapsed_time(end_event))  # 毫秒

            avg_time_ms = sum(times) / len(times)
            avg_time = avg_time_ms / 1000.0  # 转换为秒
        else:
            # CPU计时
            times = []
            for _ in range(20):
                start_time = time.perf_counter()
                output_tensor = model(test_input)
                end_time = time.perf_counter()
                times.append(end_time - start_time)

            avg_time = sum(times) / len(times)
            avg_time_ms = avg_time * 1000

        fps = 1.0 / avg_time

    output_tensor = output_tensor["out"]
    print(f"✅ 输入形状: {test_input.shape}")
    print(f"✅ 输出形状: {output_tensor.shape}")
    print(f"⏱️ 推理时间: {avg_time_ms:.2f} ms")
    print(f"🚀 FPS: {fps:.1f}")

    # 内存使用情况
    if device.type == 'cuda':
        memory_allocated = torch.cuda.memory_allocated(0) / 1024 ** 3
        memory_reserved = torch.cuda.memory_reserved(0) / 1024 ** 3
        print(f"🎮 GPU内存使用: {memory_allocated:.2f} GB / {memory_reserved:.2f} GB")

    # 性能总结
    print(f"\n📈 性能总结")
    print("-" * 30)
    print(f"🎯 参数: {total_params / 1e6:.1f}M")
    if flops > 0:
        print(f"💻 FLOPs: {format_flops(flops)}")
    else:
        print(f"💻 FLOPs: N/A (需要GPU)")
    print(f"💾 模型大小: {model_size_mb:.2f} MB")
    print(f"⚡ 推理速度: {fps:.1f} FPS")
    print(f"🖥️ 设备: {device}")

    # 论文用数据格式
    print(f"\n📝 论文数据格式")
    print("-" * 30)
    print(f"Parameters: {total_params / 1e6:.2f}M")
    if flops > 0:
        print(f"FLOPs: {format_flops(flops)}")
    else:
        print(f"FLOPs: N/A (需要GPU)")
    print(f"Model Size: {model_size_mb:.2f} MB")
    print(f"Inference Time: {avg_time_ms:.2f} ms")
    print(f"Throughput: {fps:.1f} FPS")

    print(f"\n🎉 分析完成！")
