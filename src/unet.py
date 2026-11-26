from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F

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
            # ECA_layer(out_channels)  # ✅ 关键修正：将EMA加入序列
            # LSKA(dim=out_channels, k_size=7)    # ✅ 关键修正：将EMA加入序列
        )


class Down(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super(Down, self).__init__(
            nn.MaxPool2d(2, stride=2),
            DoubleConv(in_channels, out_channels)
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


class UNet(nn.Module):
    def __init__(self,
                 in_channels: int = 1,
                 num_classes: int = 2,
                 bilinear: bool = True,
                 base_c: int = 128):
        super(UNet, self).__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.bilinear = bilinear

        self.in_conv0 = DoubleConv(in_channels, base_c)
        self.down1 = Down(base_c, base_c * 2)
        self.down2 = Down(base_c * 2, base_c * 4)
        self.down3 = Down(base_c * 4, base_c * 8)
        factor = 2 if bilinear else 1
        self.down4 = Down(base_c * 8, base_c * 16 // factor)
        self.up1 = Up(base_c * 16, base_c * 8 // factor, bilinear)
        self.up2 = Up(base_c * 8, base_c * 4 // factor, bilinear)
        self.up3 = Up(base_c * 4, base_c * 2 // factor, bilinear)
        self.up4 = Up(base_c * 2, base_c, bilinear)
        self.out_conv = OutConv(base_c, num_classes)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x1 = self.in_conv0(x)
        x2 = self.down1(x1)

        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.out_conv(x)

        return {"out": logits}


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
    model = UNet(in_channels=3, num_classes=2)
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
        model_flops = UNet(in_channels=3, num_classes=2)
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
