import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
 
 
def init_weights(net, init_type='normal', gain=0.02):
 
    def init_func(m):
        classname = m.__class__.__name__
        if hasattr(m, 'weight') and (classname.find('Conv') != -1
                                     or classname.find('Linear') != -1):
            if init_type == 'normal':
                init.normal_(m.weight.data, 0.0, gain)
            elif init_type == 'xavier':
                init.xavier_normal_(m.weight.data, gain=gain)
            elif init_type == 'kaiming':
                init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                init.orthogonal_(m.weight.data, gain=gain)
            else:
                raise NotImplementedError(
                    'initialization method [%s] is not implemented' %
                    init_type)
            if hasattr(m, 'bias') and m.bias is not None:
                init.constant_(m.bias.data, 0.0)
        elif classname.find('BatchNorm2d') != -1:
            init.normal_(m.weight.data, 1.0, gain)
            init.constant_(m.bias.data, 0.0)
 
    print('initialize network with %s' % init_type)
    net.apply(init_func)
 
 
class conv_block(nn.Module):
 
    def __init__(self, ch_in, ch_out):
        super(conv_block, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ch_in,
                      ch_out,
                      kernel_size=3,
                      stride=1,
                      padding=1,
                      bias=True), 
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True),
 
            nn.Conv2d(ch_out,
                      ch_out,
                      kernel_size=3,
                      stride=1,
                      padding=1,
                      bias=True), 
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True))
 
    def forward(self, x):
        x = self.conv(x)
        return x
 
 
class up_conv(nn.Module):
    def __init__(self, ch_in, ch_out, convTranspose=True):
        super(up_conv, self).__init__()
        if convTranspose:
            self.up = nn.ConvTranspose2d(in_channels=ch_in, out_channels=ch_in,kernel_size=4,stride=2, padding=1)
        else:
            self.up = nn.Upsample(scale_factor=2)
 
        self.Conv = nn.Sequential(
            nn.Conv2d(ch_in,
                      ch_out,
                      kernel_size=3,
                      stride=1,
                      padding=1,
                      bias=True), 
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True))
 
    def forward(self, x):
        x = self.up(x)
        x = self.Conv(x)
        return x
 
 
class single_conv(nn.Module):
    def __init__(self, ch_in, ch_out):
        super(single_conv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ch_in,
                      ch_out,
                      kernel_size=3,
                      stride=1,
                      padding=1,
                      bias=True), 
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True))
 
    def forward(self, x):
        x = self.conv(x)
        return x
 
 
class Attention_block(nn.Module):
 
    def __init__(self, F_g, F_l, F_int):
        super(Attention_block, self).__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g,
                      F_int,
                      kernel_size=1,
                      stride=1,
                      padding=0,
                      bias=True), 
            nn.BatchNorm2d(F_int))
 
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l,
                      F_int,
                      kernel_size=1,
                      stride=1,
                      padding=0,
                      bias=True), 
            nn.BatchNorm2d(F_int))
 
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1), nn.Sigmoid())
 
        self.relu = nn.ReLU(inplace=True)
 
    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
 
        return x * psi
 
 
class AttU_Net(nn.Module):
    """
    in_channel: input image channels
    num_classes: output class number 
    channel_list: a channel list for adjust the model size
    checkpoint: 是否有checkpoint  if False： call normal init
    convTranspose: 是否使用反卷积上采样。True: use nn.convTranspose  Flase: use nn.Upsample
    """
    def __init__(self,
                 in_channel=3,
                 num_classes=2,
                 channel_list=[64, 128, 256, 512, 1024],
                 checkpoint=False,
                 convTranspose=True):
        super(AttU_Net, self).__init__()
 
        self.Maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
 
        self.Conv1 = conv_block(ch_in=in_channel, ch_out=channel_list[0])
        self.Conv2 = conv_block(ch_in=channel_list[0], ch_out=channel_list[1])
        self.Conv3 = conv_block(ch_in=channel_list[1], ch_out=channel_list[2])
        self.Conv4 = conv_block(ch_in=channel_list[2], ch_out=channel_list[3])
        self.Conv5 = conv_block(ch_in=channel_list[3], ch_out=channel_list[4])
 
        self.Up5 = up_conv(ch_in=channel_list[4], ch_out=channel_list[3], convTranspose=convTranspose)
        self.Att5 = Attention_block(F_g=channel_list[3],
                                    F_l=channel_list[3],
                                    F_int=channel_list[2])
        self.Up_conv5 = conv_block(ch_in=channel_list[4],
                                   ch_out=channel_list[3])
 
        self.Up4 = up_conv(ch_in=channel_list[3], ch_out=channel_list[2], convTranspose=convTranspose)
        self.Att4 = Attention_block(F_g=channel_list[2],
                                    F_l=channel_list[2],
                                    F_int=channel_list[1])
        self.Up_conv4 = conv_block(ch_in=channel_list[3],
                                   ch_out=channel_list[2])
 
        self.Up3 = up_conv(ch_in=channel_list[2], ch_out=channel_list[1], convTranspose=convTranspose)
        self.Att3 = Attention_block(F_g=channel_list[1],
                                    F_l=channel_list[1],
                                    F_int=64)
        self.Up_conv3 = conv_block(ch_in=channel_list[2],
                                   ch_out=channel_list[1])
 
        self.Up2 = up_conv(ch_in=channel_list[1], ch_out=channel_list[0], convTranspose=convTranspose)
        self.Att2 = Attention_block(F_g=channel_list[0],
                                    F_l=channel_list[0],
                                    F_int=channel_list[0] // 2)
        self.Up_conv2 = conv_block(ch_in=channel_list[1],
                                   ch_out=channel_list[0])
 
        self.Conv_1x1 = nn.Conv2d(channel_list[0],
                                  num_classes,
                                  kernel_size=1,
                                  stride=1,
                                  padding=0)
 
        if not checkpoint:
            init_weights(self)
 
    def forward(self, x):
        # encoder
        x1 = self.Conv1(x)
 
        x2 = self.Maxpool(x1)
        x2 = self.Conv2(x2)
 
        x3 = self.Maxpool(x2)
        x3 = self.Conv3(x3)
 
        x4 = self.Maxpool(x3)
        x4 = self.Conv4(x4)
 
        x5 = self.Maxpool(x4)
        x5 = self.Conv5(x5)
 
        # decoder
        d5 = self.Up5(x5)
        x4 = self.Att5(g=d5, x=x4)
        d5 = torch.cat((x4, d5), dim=1)
        d5 = self.Up_conv5(d5)
 
        d4 = self.Up4(d5)
        x3 = self.Att4(g=d4, x=x3)
        d4 = torch.cat((x3, d4), dim=1)
        d4 = self.Up_conv4(d4)
 
        d3 = self.Up3(d4)
        x2 = self.Att3(g=d3, x=x2)
        d3 = torch.cat((x2, d3), dim=1)
        d3 = self.Up_conv3(d3)
 
        d2 = self.Up2(d3)
        x1 = self.Att2(g=d2, x=x1)
        d2 = torch.cat((x1, d2), dim=1)
        d2 = self.Up_conv2(d2)
 
        d1 = self.Conv_1x1(d2)
 
        return {"out": d1}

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
    print(f"🖥️ 使用设备: {device}")
    if torch.cuda.is_available():
        print(f"🎮 GPU型号: {torch.cuda.get_device_name(0)}")
        print(f"💾 GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f} GB")

    # 创建TransUNet模型并移动到GPU
    model = AttU_Net(in_channel=3,
                 num_classes=2,
                 channel_list=[64, 128, 256, 512, 1024],
                 checkpoint=False,
                 convTranspose=False)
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
        model_flops = AttU_Net(in_channel=3,
                 num_classes=2,
                 channel_list=[64, 128, 256, 512, 1024],
                 checkpoint=False,
                 convTranspose=False)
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