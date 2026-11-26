import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, List, Optional
from collections import OrderedDict
import numpy as np

# 从原始文件导入必要的组件
try:
    from src.transunet_official_integrated import (
        ResNetV2, SegmentationHead,
    )
    from src.mamba_vision import (
        MambaVisionLayer, window_partition, window_reverse
    )
except ImportError:
    print("警告: 无法导入必要组件，请确保路径正确")
    print("请在Linux环境下运行此模型")
try:
    from module.EMA import (EMA
            # GatedFusionAttention, HierarchicalCBAMTriplet,
            # AdaptiveWeightedFusion, CrossEnhancedAttention, QuadBranchAttention
                                )
except ImportError:
    print("警告: 无法导入必要组件，请确保路径正确")
    print("请在Linux环境下运行此模型")

class Conv2dReLU(nn.Sequential):
    """Conv2d + BatchNorm + ReLU"""

    def __init__(self, in_channels, out_channels, kernel_size, padding=0,
                 stride=1, use_batchnorm=True):
        conv = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding,
            bias=not use_batchnorm
        )
        relu = nn.ReLU(inplace=True)
        bn = nn.BatchNorm2d(out_channels)
        super().__init__(conv, bn, relu)


class DecoderBlock(nn.Module):
    """解码器块"""

    def __init__(self, in_channels, out_channels, skip_channels=0, use_batchnorm=True):
        super().__init__()
        self.conv1 = Conv2dReLU(
            in_channels + skip_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            use_batchnorm=use_batchnorm,
        )
        self.conv2 = Conv2dReLU(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            use_batchnorm=use_batchnorm,
        )
        self.up = nn.UpsamplingBilinear2d(scale_factor=2)
        # self.vit = EMA(out_channels)
    def forward(self, x, skip=None):
        x = self.up(x)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        # x = self.EMA(x)
        # x = self.vit(x)
        return x

class ResNetMambaEncoder(nn.Module):
    """
    ResNet50 + MambaVision Stage2/3 编码器
    支持ViT多尺度跳跃连接的特征输出
    """
    def __init__(self,
                 resnet_num_layers: Tuple[int, int, int] = (3, 4, 9),
                 resnet_width_factor: int = 1,
                 stage2_depth: int = 10,
                 stage2_num_heads: int = 8,
                 stage2_window_size: int = 32,
                 stage3_depth: int = 5,
                 stage3_num_heads: int = 16,
                 stage3_window_size: int = 32,
                 mlp_ratio: float = 4.0,
                 drop_path_rate: float = 0.3,
                 layer_scale: float = 1e-5,
                 mamba_dim: int = 768,
                 output_vit_multiscale: bool = False):
        """
        Args:
            output_vit_multiscale: 是否输出ViT多尺度特征（用于多尺度跳跃连接）
        """
        super().__init__()
        
        self.output_vit_multiscale = output_vit_multiscale
        
        # ResNet50编码器
        self.resnet = ResNetV2(
            block_units=resnet_num_layers,
            width_factor=resnet_width_factor
        )
        
        resnet_out_channels = int(64 * resnet_width_factor * 16)
        
        # 通道转换层: 1024 → 768
        self.channel_adapter = nn.Sequential(
            nn.Conv2d(resnet_out_channels, 512, kernel_size=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )
        # DropPath调度
        total_depth = stage2_depth + stage3_depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, total_depth)]
        
        # MambaVision Stage2
        self.stage2 = MambaVisionLayer(
            dim=512,
            depth=stage2_depth,
            num_heads=stage2_num_heads,
            window_size=stage2_window_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=True,
            qk_scale=None,
            conv=False,
            drop=0.0,
            attn_drop=0.0,
            drop_path=dpr[:stage2_depth],
            downsample=True,
            layer_scale=layer_scale,
            layer_scale_conv=None,
            transformer_blocks=list(range(stage2_depth//2, stage2_depth)),
        )
        
        # MambaVision Stage3
        self.stage3 = MambaVisionLayer(
            dim=mamba_dim,
            depth=stage3_depth,
            num_heads=stage3_num_heads,
            window_size=stage3_window_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=True,
            qk_scale=None,
            conv=False,
            drop=0.0,
            attn_drop=0.0,
            drop_path=dpr[stage2_depth:],
            downsample=False,
            layer_scale=layer_scale,
            layer_scale_conv=None,
            transformer_blocks=list(range(stage3_depth//2+1, stage3_depth)) if stage3_depth%2!=0 else list(range(stage3_depth//2, stage3_depth)),
        )
        
        # 上采样和降维
        self.up = nn.UpsamplingBilinear2d(scale_factor=2)
        self.final_conv = nn.Sequential(
            nn.Conv2d(mamba_dim, 512, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )
        
        # 🚀 ViT多尺度跳跃连接生成器（可选）
        # 参考: shitoukuaifengeTransunet.py 中的实现
        if output_vit_multiscale:
            # 从32x32的ViT-Mamba特征生成多尺度跳跃连接
            # skip1: 256×256×128 (与CNN_skip1通道数匹配)
            self.vit_to_skip1 = nn.Sequential(
                nn.Upsample(scale_factor=8, mode='bilinear',align_corners=True),  # 512->256
                nn.Conv2d(512,128,kernel_size=1,bias=False),  # ⭐ 新增
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True)  # ⭐ 新增
)
            
# skip2: 128×128×256 ✅ 通道数一致
            self.vit_to_skip2 = nn.Sequential(
                nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True),  # 512->256
                nn.Conv2d(512, 256, kernel_size=1, bias=False),  # ⭐ 新增
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),  # ⭐ 新增
)

# skip3: 64×64×512 ✅ 通道数一致
            self.vit_to_skip3 = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 512->256
                nn.Conv2d(512, 512, kernel_size=1, bias=False),  # ⭐ 新增
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),  # ⭐ 新增
)

    def forward(self, x: torch.Tensor) -> Tuple:
        """
        前向传播
        Returns:
            主路径输出: (B, 512, 32, 32)
            CNN跳跃连接: [(B, 512, 64, 64), (B, 256, 128, 128), (B, 64, 256, 256)]
            ViT-Mamba特征: (B, 512, 32, 32)
            ViT多尺度跳跃连接: [(B, 128, 256, 256), (B, 256, 128, 128), (B, 512, 64, 64)] 或 None
        """
        # ResNet编码
        x, features = self.resnet(x)
        skip_connections = [features[0], features[1], features[2]]
        # 通道转换
        x = self.channel_adapter(x)
        # MambaVision Stage2 & Stage3
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.up(x)
        
        # 降维
        x = self.final_conv(x)
        vit_mamba_features = x  # (B, 512, 32, 32)
        
        # 生成ViT多尺度跳跃连接（可选）
        if self.output_vit_multiscale:
            vit_skip1 = self.vit_to_skip1(vit_mamba_features)  # (B, 128, 256, 256)
            vit_skip2 = self.vit_to_skip2(vit_mamba_features)  # (B, 256, 128, 128)
            vit_skip3 = self.vit_to_skip3(vit_mamba_features)  # (B, 512, 64, 64)
            vit_multiscale_skips = [vit_skip1, vit_skip2, vit_skip3]
        else:
            vit_multiscale_skips = None
        return x, skip_connections, vit_multiscale_skips

class FlexibleDecoder(nn.Module):
    """
    灵活的解码器
    支持基础CNN跳跃连接和可选ViT多尺度跳跃连接
    """
    def __init__(self,
                 decoder_channels: Tuple[int, int, int, int] = (256, 128, 64, 16),
                 skip_channels: List[int] = [512, 256, 64],
                 num_classes: int = 2,
                 use_vit_multiscale_skip: bool = False,
                 vit_multiscale_channels: List[int] = [128, 256, 512]):
        """
        Args:
            decoder_channels: 解码器各阶段通道数
            skip_channels: CNN跳跃连接通道数 [512, 256, 64]
            num_classes: 分类类别数
            use_vit_multiscale_skip: 是否使用ViT多尺度跳跃连接
            vit_multiscale_channels: ViT多尺度跳跃连接通道数 [128, 256, 512]
        """
        super().__init__()
        
        self.use_vit_multiscale_skip = use_vit_multiscale_skip
        
        head_channels = 512
        
        # ============ 计算解码器输入通道数 ============
        # 如果使用ViT多尺度跳跃连接，需要额外拼接ViT特征
        in_channels = [head_channels] + list(decoder_channels[:-1])
        
        # Decoder1的skip通道数
        decoder1_skip_channels = skip_channels[0]
        if use_vit_multiscale_skip:
            decoder1_skip_channels += vit_multiscale_channels[2]  # 512 + 512
        
        # Decoder2的skip通道数
        decoder2_skip_channels = skip_channels[1]
        if use_vit_multiscale_skip:
            decoder2_skip_channels += vit_multiscale_channels[1]  # 256 + 256
        
        # Decoder3的skip通道数
        decoder3_skip_channels = skip_channels[2]
        if use_vit_multiscale_skip:
            decoder3_skip_channels += vit_multiscale_channels[0]  # 64 + 128
        
        # ============ CBAM模块（用于跳跃连接） ============
        # 为每个跳跃连接添加CBAM注意力模块TripletAttention
        self.EMA1 = EMA(decoder1_skip_channels)
        self.EMA2 = EMA(decoder2_skip_channels)
        self.EMA3 = EMA(decoder3_skip_channels)
        # ============ 解码器块 ============
        self.decoder1 = DecoderBlock(
            in_channels=in_channels[0],
            out_channels=decoder_channels[0],
            skip_channels=decoder1_skip_channels,
            use_batchnorm=True
        )
        
        self.decoder2 = DecoderBlock(
            in_channels=in_channels[1],
            out_channels=decoder_channels[1],
            skip_channels=decoder2_skip_channels,
            use_batchnorm=True
        )
        
        self.decoder3 = DecoderBlock(
            in_channels=in_channels[2],
            out_channels=decoder_channels[2],
            skip_channels=decoder3_skip_channels,
            use_batchnorm=True
        )
        
        self.decoder4 = DecoderBlock(
            in_channels=in_channels[3],
            out_channels=decoder_channels[3],
            skip_channels=0,
            use_batchnorm=True
        )
        
        # ============ 分割头 ============
        self.segmentation_head = SegmentationHead(
            in_channels=decoder_channels[-1],
            out_channels=num_classes,
            kernel_size=3,
        )

        # 🚀 辅助分割头 (Deep Supervision)
        # 对应 decoder1, decoder2, decoder3 的输出尺度
        self.aux_head1 = SegmentationHead(decoder_channels[0], num_classes) # 64x64
        self.aux_head2 = SegmentationHead(decoder_channels[1], num_classes) # 128x128
        self.aux_head3 = SegmentationHead(decoder_channels[2], num_classes) # 256x256

    def forward(self, x: torch.Tensor, 
                cnn_skips: List[torch.Tensor],
                vit_multiscale_skips: Optional[List[torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
        """
        前向传播
        Returns:
            包含主输出和辅助输出的字典
        """
        # ============ Decoder1 ============
        skip1_attended = cnn_skips[0]
        if self.use_vit_multiscale_skip and vit_multiscale_skips is not None:
            skip1_attended = torch.cat([skip1_attended, vit_multiscale_skips[2]], dim=1)
            skip1_attended = self.EMA1(skip1_attended)
        x = self.decoder1(x, skip=skip1_attended)
        aux1 = self.aux_head1(x) if self.training else None  # (B, num_classes, 64, 64)
        
        # ============ Decoder2 ============
        skip2_attended = cnn_skips[1]
        if self.use_vit_multiscale_skip and vit_multiscale_skips is not None:
            skip2_attended = torch.cat([skip2_attended, vit_multiscale_skips[1]], dim=1)
            skip2_attended = self.EMA2(skip2_attended)
        x = self.decoder2(x, skip=skip2_attended)
        aux2 = self.aux_head2(x) if self.training else None  # (B, num_classes, 128, 128)
        #
        # ============ Decoder3 ============
        skip3_attended = cnn_skips[2]
        if self.use_vit_multiscale_skip and vit_multiscale_skips is not None:
            skip3_attended = torch.cat([skip3_attended, vit_multiscale_skips[0]], dim=1)
            skip3_attended = self.EMA3(skip3_attended)
        x = self.decoder3(x, skip=skip3_attended)
        aux3 = self.aux_head3(x) if self.training else None  # (B, num_classes, 256, 256)
        
        # ============ Decoder4 ============
        x = self.decoder4(x, skip=None)
        
        # ============ 主分割头 ============
        main_out = self.segmentation_head(x) # (B, num_classes, 512, 512)

        return {
            "out": main_out,
            "aux1": aux1,
            "aux2": aux2,
            "aux3": aux3
         }



class ResNetMambaUNetFlexible(nn.Module):

    def __init__(self,
                 in_channels: int = 3,
                 num_classes: int = 2,
                 img_size: int = 512,
                 resnet_num_layers: Tuple[int, int, int] = (3, 4, 9),
                 resnet_width_factor: int = 1,
                 stage2_depth: int = 12,
                 stage2_num_heads: int = 8,
                 stage2_window_size: int = 32,
                 stage3_depth: int = 8,
                 stage3_num_heads: int = 16,
                 stage3_window_size: int = 32,
                 mlp_ratio: float = 4.0,
                 drop_path_rate: float = 0.3,
                 layer_scale: float = 1e-5,
                 decoder_channels: Tuple[int, int, int, int] = (256, 128, 64, 16),
                 mamba_dim: int = 768,
                 # 灵活配置选项
                 use_vit_multiscale_skip: bool = True):

        super().__init__()
        
        # 保存配置
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.img_size = img_size
        self.use_vit_multiscale_skip = use_vit_multiscale_skip
        self.mamba_dim = mamba_dim
        
        # 编码器
        self.encoder = ResNetMambaEncoder(
            resnet_num_layers=resnet_num_layers,
            resnet_width_factor=resnet_width_factor,
            stage2_depth=stage2_depth,
            stage2_num_heads=stage2_num_heads,
            stage2_window_size=stage2_window_size,
            stage3_depth=stage3_depth,
            stage3_num_heads=stage3_num_heads,
            stage3_window_size=stage3_window_size,
            mlp_ratio=mlp_ratio,
            drop_path_rate=drop_path_rate,
            layer_scale=layer_scale,
            mamba_dim=mamba_dim,
            output_vit_multiscale=use_vit_multiscale_skip
        )
        
        # 解码器
        self.decoder = FlexibleDecoder(
            decoder_channels=decoder_channels,
            skip_channels=[512, 256, 64],
            num_classes=num_classes,
            use_vit_multiscale_skip=use_vit_multiscale_skip,
            vit_multiscale_channels=[128, 256, 512]
        )
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """前向传播"""
        # 编码
        encoded_features, cnn_skips, vit_multiscale_skips = self.encoder(x)
        
        # 解码
        outputs = self.decoder(
            encoded_features, 
            cnn_skips, 
            vit_multiscale_skips if self.use_vit_multiscale_skip else None
        )
        if self.training:
            outputs["aux1"] = F.interpolate(outputs["aux1"], size=x.shape[-2:], mode='bilinear', align_corners=True)
            outputs["aux2"] = F.interpolate(outputs["aux2"], size=x.shape[-2:], mode='bilinear', align_corners=True)
            outputs["aux3"] = F.interpolate(outputs["aux3"], size=x.shape[-2:], mode='bilinear', align_corners=True)
        else:
            # 推理模式下可以只保留主输出以节省显存，或者根据需要保留
            pass
        return outputs

def create_resnet_mamba_unet_flexible(**kwargs) -> ResNetMambaUNetFlexible:
    default_config = {
        'in_channels': 3,
        'num_classes': 2,
        'img_size': 512,
        'resnet_num_layers': (3, 4, 9),
        'resnet_width_factor': 1,
        'stage2_depth': 12,
        'stage2_num_heads': 8,
        'stage2_window_size': 32,
        'stage3_depth': 8,
        'stage3_num_heads': 4,
        'stage3_window_size': 16,
        'mlp_ratio': 4.0,
        'drop_path_rate': 0.3,
        'layer_scale': 1e-5,
        'decoder_channels': (256, 128, 64, 16),
        'mamba_dim': 768,
        'use_vit_multiscale_skip': True
    }


    default_config.update(kwargs)
    model = ResNetMambaUNetFlexible(**default_config)
    
    return model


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
    model = create_resnet_mamba_unet_flexible()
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
        model_flops = create_resnet_mamba_unet_flexible()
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

