"""
TransUNet 官方实现整合版
将配置和模型代码合并到一个文件，方便使用不同配置

使用方法：
    # 方式1: 使用预定义配置
    model = create_transunet('R50-ViT-B_16', img_size=224, num_classes=9)
    
    # 方式2: 自定义配置
    config = TransUNetConfig(
        model_type='R50-ViT-B_16',
        img_size=224,
        num_classes=9,
        hidden_size=768,
        num_heads=12,
        num_layers=12
    )
    model = TransUNet(config)
"""
import copy
import logging
import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional, Tuple, List
from os.path import join as pjoin

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy import ndimage

logger = logging.getLogger(__name__)
# try:
#     from module.EMA import (EMA
#          # GatedFusionAttention, HierarchicalCBAMTriplet,
#          # AdaptiveWeightedFusion, CrossEnhancedAttention, QuadBranchAttention
#     )
# except ImportError:
#     print("警告: 无法导入必要组件，请确保路径正确")
#     print("请在Linux环境下运行此模型")

# ==================== 配置类 ====================

@dataclass
class TransUNetConfig:
    """TransUNet模型配置类"""
    
    # 模型类型
    model_type: str = 'R50-ViT-B_16'  # 可选: R50-ViT-B_16, R50-ViT-L_16, ViT-B_16, ViT-L_16等
    
    # 基础设置
    img_size: int = 224
    num_classes: int = 9
    in_channels: int = 3
    
    # ViT设置
    hidden_size: int = 768
    patch_size: int = 1
    
    # Transformer设置
    num_heads: int = 12
    num_layers: int = 12
    mlp_dim: int = 512
    attention_dropout_rate: float = 0.0
    dropout_rate: float = 0.1
    
    # ResNet设置（用于混合模型）
    use_resnet: bool = True
    resnet_num_layers: Tuple[int, int, int] = (3, 4, 9)
    resnet_width_factor: int = 1
    
    # 解码器设置
    decoder_channels: Tuple[int, int, int, int] = (256, 128, 64, 16)
    skip_channels: List[int] = field(default_factory=lambda: [512, 256, 64, 16])
    n_skip: int = 3
    
    # 预训练权重路径
    pretrained_path: Optional[str] = None
    
    def __post_init__(self):
        """根据model_type自动设置参数"""
        if self.model_type == 'R50-ViT-B_16':
            self.hidden_size = 768#768
            self.num_heads = 12
            self.num_layers = 8
            self.mlp_dim = 3072#768chen4
            self.patch_size = 16
            self.use_resnet = True
            self.pretrained_path = self.pretrained_path or '../model/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz'
            
        elif self.model_type == 'R50-ViT-L_16':
            self.hidden_size = 1024
            self.num_heads = 16
            self.num_layers = 24
            self.mlp_dim = 4096
            self.patch_size = 16
            self.use_resnet = True
            self.pretrained_path = self.pretrained_path or '../model/vit_checkpoint/imagenet21k/R50+ViT-L_16.npz'
            
        elif self.model_type == 'ViT-B_16':
            self.hidden_size = 768
            self.num_heads = 12
            self.num_layers = 12
            self.mlp_dim = 3072
            self.patch_size = 16
            self.use_resnet = False
            self.pretrained_path = self.pretrained_path or '../model/vit_checkpoint/imagenet21k/ViT-B_16.npz'
            
        elif self.model_type == 'ViT-L_16':
            self.hidden_size = 1024
            self.num_heads = 16
            self.num_layers = 24
            self.mlp_dim = 4096
            self.patch_size = 16
            self.use_resnet = False
            self.pretrained_path = self.pretrained_path or '../model/vit_checkpoint/imagenet21k/ViT-L_16.npz'
            
        elif self.model_type == 'ViT-B_32':
            self.hidden_size = 768
            self.num_heads = 12
            self.num_layers = 12
            self.mlp_dim = 3072
            self.patch_size = 32
            self.use_resnet = False
            self.pretrained_path = self.pretrained_path or '../model/vit_checkpoint/imagenet21k/ViT-B_32.npz'


# ==================== ResNet混合编码器 ====================

def np2th(weights, conv=False):
    """Possibly convert HWIO to OIHW."""
    if conv:
        weights = weights.transpose([3, 2, 0, 1])
    return torch.from_numpy(weights)


class StdConv2d(nn.Conv2d):
    """使用权重标准化的Conv2d"""
    
    def forward(self, x):
        w = self.weight
        v, m = torch.var_mean(w, dim=[1, 2, 3], keepdim=True, unbiased=False)
        w = (w - m) / torch.sqrt(v + 1e-5)
        return F.conv2d(x, w, self.bias, self.stride, self.padding,
                        self.dilation, self.groups)


def conv3x3(cin, cout, stride=1, groups=1, bias=False):
    return StdConv2d(cin, cout, kernel_size=3, stride=stride,
                     padding=1, bias=bias, groups=groups)


def conv1x1(cin, cout, stride=1, bias=False):
    return StdConv2d(cin, cout, kernel_size=1, stride=stride,
                     padding=0, bias=bias)


class PreActBottleneck(nn.Module):
    """预激活ResNet瓶颈块"""
    
    def __init__(self, cin, cout=None, cmid=None, stride=1):
        super().__init__()
        cout = cout or cin
        cmid = cmid or cout // 4
        
        self.gn1 = nn.GroupNorm(32, cmid, eps=1e-6)
        self.conv1 = conv1x1(cin, cmid, bias=False)
        self.gn2 = nn.GroupNorm(32, cmid, eps=1e-6)
        self.conv2 = conv3x3(cmid, cmid, stride, bias=False)
        self.gn3 = nn.GroupNorm(32, cout, eps=1e-6)
        self.conv3 = conv1x1(cmid, cout, bias=False)
        self.relu = nn.ReLU(inplace=True)
        
        if (stride != 1 or cin != cout):
            self.downsample = conv1x1(cin, cout, stride, bias=False)
            self.gn_proj = nn.GroupNorm(cout, cout)
    
    def forward(self, x):
        residual = x
        if hasattr(self, 'downsample'):
            residual = self.downsample(x)
            residual = self.gn_proj(residual)
        
        y = self.relu(self.gn1(self.conv1(x)))
        y = self.relu(self.gn2(self.conv2(y)))
        y = self.gn3(self.conv3(y))
        y = self.relu(residual + y)
        return y
    
    def load_from(self, weights, n_block, n_unit):
        """从预训练权重加载"""
        conv1_weight = np2th(weights[pjoin(n_block, n_unit, "conv1/kernel")], conv=True)
        conv2_weight = np2th(weights[pjoin(n_block, n_unit, "conv2/kernel")], conv=True)
        conv3_weight = np2th(weights[pjoin(n_block, n_unit, "conv3/kernel")], conv=True)
        
        gn1_weight = np2th(weights[pjoin(n_block, n_unit, "gn1/scale")])
        gn1_bias = np2th(weights[pjoin(n_block, n_unit, "gn1/bias")])
        gn2_weight = np2th(weights[pjoin(n_block, n_unit, "gn2/scale")])
        gn2_bias = np2th(weights[pjoin(n_block, n_unit, "gn2/bias")])
        gn3_weight = np2th(weights[pjoin(n_block, n_unit, "gn3/scale")])
        gn3_bias = np2th(weights[pjoin(n_block, n_unit, "gn3/bias")])
        
        self.conv1.weight.copy_(conv1_weight)
        self.conv2.weight.copy_(conv2_weight)
        self.conv3.weight.copy_(conv3_weight)
        self.gn1.weight.copy_(gn1_weight.view(-1))
        self.gn1.bias.copy_(gn1_bias.view(-1))
        self.gn2.weight.copy_(gn2_weight.view(-1))
        self.gn2.bias.copy_(gn2_bias.view(-1))
        self.gn3.weight.copy_(gn3_weight.view(-1))
        self.gn3.bias.copy_(gn3_bias.view(-1))
        
        if hasattr(self, 'downsample'):
            proj_conv_weight = np2th(weights[pjoin(n_block, n_unit, "conv_proj/kernel")], conv=True)
            proj_gn_weight = np2th(weights[pjoin(n_block, n_unit, "gn_proj/scale")])
            proj_gn_bias = np2th(weights[pjoin(n_block, n_unit, "gn_proj/bias")])
            self.downsample.weight.copy_(proj_conv_weight)
            self.gn_proj.weight.copy_(proj_gn_weight.view(-1))
            self.gn_proj.bias.copy_(proj_gn_bias.view(-1))


class ResNetV2(nn.Module):
    """预激活ResNet V2"""
    
    def __init__(self, block_units, width_factor):
        super().__init__()
        width = int(64 * width_factor)
        self.width = width
        
        self.root = nn.Sequential(OrderedDict([
            ('conv', StdConv2d(3, width, kernel_size=7, stride=2, bias=False, padding=3)),
            ('gn', nn.GroupNorm(32, width, eps=1e-6)),
            ('relu', nn.ReLU(inplace=True)),
        ]))
        
        self.body = nn.Sequential(OrderedDict([
            ('block1', nn.Sequential(OrderedDict(
                [('unit1', PreActBottleneck(cin=width, cout=width*4, cmid=width))] +
                [(f'unit{i:d}', PreActBottleneck(cin=width*4, cout=width*4, cmid=width)) 
                 for i in range(2, block_units[0] + 1)],
            ))),
            ('block2', nn.Sequential(OrderedDict(
                [('unit1', PreActBottleneck(cin=width*4, cout=width*8, cmid=width*2, stride=2))] +
                [(f'unit{i:d}', PreActBottleneck(cin=width*8, cout=width*8, cmid=width*2)) 
                 for i in range(2, block_units[1] + 1)],
            ))),
            ('block3', nn.Sequential(OrderedDict(
                [('unit1', PreActBottleneck(cin=width*8, cout=width*16, cmid=width*4, stride=2))] +
                [(f'unit{i:d}', PreActBottleneck(cin=width*16, cout=width*16, cmid=width*4))
                 for i in range(2, block_units[2] + 1)],
            ))),
        ]))
    
    def forward(self, x):
        features = []
        b, c, in_size, _ = x.size()
        x = self.root(x)
        features.append(x)
        x = nn.MaxPool2d(kernel_size=3, stride=2, padding=0)(x)
        
        for i in range(len(self.body) - 1):
            x = self.body[i](x)
            right_size = int(in_size / 4 / (i + 1))
            if x.size()[2] != right_size:
                pad = right_size - x.size()[2]
                assert pad < 3 and pad > 0, "x {} should {}".format(x.size(), right_size)
                feat = torch.zeros((b, x.size()[1], right_size, right_size), device=x.device)
                feat[:, :, 0:x.size()[2], 0:x.size()[3]] = x[:]
            else:
                feat = x
            features.append(feat)
        x = self.body[-1](x)
        return x, features[::-1]


# ==================== Transformer组件 ====================

ATTENTION_Q = "MultiHeadDotProductAttention_1/query"
ATTENTION_K = "MultiHeadDotProductAttention_1/key"
ATTENTION_V = "MultiHeadDotProductAttention_1/value"
ATTENTION_OUT = "MultiHeadDotProductAttention_1/out"
FC_0 = "MlpBlock_3/Dense_0"
FC_1 = "MlpBlock_3/Dense_1"
ATTENTION_NORM = "LayerNorm_0"
MLP_NORM = "LayerNorm_2"


class Attention(nn.Module):
    """多头自注意力机制"""
    
    def __init__(self, config, vis=False):
        super().__init__()
        self.vis = vis
        self.num_attention_heads = config.num_heads
        self.attention_head_size = int(config.hidden_size / self.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        
        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)
        self.out = nn.Linear(config.hidden_size, config.hidden_size)
        
        self.attn_dropout = nn.Dropout(config.attention_dropout_rate)
        self.proj_dropout = nn.Dropout(config.attention_dropout_rate)
        self.softmax = nn.Softmax(dim=-1)
    
    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)
    
    def forward(self, hidden_states):
        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)
        
        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)
        
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        attention_probs = self.softmax(attention_scores)
        weights = attention_probs if self.vis else None
        attention_probs = self.attn_dropout(attention_probs)
        
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        attention_output = self.out(context_layer)
        attention_output = self.proj_dropout(attention_output)
        return attention_output, weights


class Mlp(nn.Module):
    """MLP模块"""
    
    def __init__(self, config):
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.mlp_dim)
        self.fc2 = nn.Linear(config.mlp_dim, config.hidden_size)
        self.act_fn = nn.GELU()
        self.dropout = nn.Dropout(config.dropout_rate)
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.normal_(self.fc1.bias, std=1e-6)
        nn.init.normal_(self.fc2.bias, std=1e-6)
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.act_fn(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    """Transformer编码器块"""
    
    def __init__(self, config, vis=False):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.attention_norm = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.ffn_norm = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.ffn = Mlp(config)
        self.attn = Attention(config, vis)
    
    def forward(self, x):
        h = x
        x = self.attention_norm(x)
        x, weights = self.attn(x)
        x = x + h
        
        h = x
        x = self.ffn_norm(x)
        x = self.ffn(x)
        x = x + h
        return x, weights
    
    def load_from(self, weights, n_block):
        """从预训练权重加载"""
        ROOT = f"Transformer/encoderblock_{n_block}"
        with torch.no_grad():
            query_weight = np2th(weights[pjoin(ROOT, ATTENTION_Q, "kernel")]).view(
                self.hidden_size, self.hidden_size).t()
            key_weight = np2th(weights[pjoin(ROOT, ATTENTION_K, "kernel")]).view(
                self.hidden_size, self.hidden_size).t()
            value_weight = np2th(weights[pjoin(ROOT, ATTENTION_V, "kernel")]).view(
                self.hidden_size, self.hidden_size).t()
            out_weight = np2th(weights[pjoin(ROOT, ATTENTION_OUT, "kernel")]).view(
                self.hidden_size, self.hidden_size).t()
            
            query_bias = np2th(weights[pjoin(ROOT, ATTENTION_Q, "bias")]).view(-1)
            key_bias = np2th(weights[pjoin(ROOT, ATTENTION_K, "bias")]).view(-1)
            value_bias = np2th(weights[pjoin(ROOT, ATTENTION_V, "bias")]).view(-1)
            out_bias = np2th(weights[pjoin(ROOT, ATTENTION_OUT, "bias")]).view(-1)
            
            self.attn.query.weight.copy_(query_weight)
            self.attn.key.weight.copy_(key_weight)
            self.attn.value.weight.copy_(value_weight)
            self.attn.out.weight.copy_(out_weight)
            self.attn.query.bias.copy_(query_bias)
            self.attn.key.bias.copy_(key_bias)
            self.attn.value.bias.copy_(value_bias)
            self.attn.out.bias.copy_(out_bias)
            
            mlp_weight_0 = np2th(weights[pjoin(ROOT, FC_0, "kernel")]).t()
            mlp_weight_1 = np2th(weights[pjoin(ROOT, FC_1, "kernel")]).t()
            mlp_bias_0 = np2th(weights[pjoin(ROOT, FC_0, "bias")]).t()
            mlp_bias_1 = np2th(weights[pjoin(ROOT, FC_1, "bias")]).t()
            
            self.ffn.fc1.weight.copy_(mlp_weight_0)
            self.ffn.fc2.weight.copy_(mlp_weight_1)
            self.ffn.fc1.bias.copy_(mlp_bias_0)
            self.ffn.fc2.bias.copy_(mlp_bias_1)
            
            self.attention_norm.weight.copy_(np2th(weights[pjoin(ROOT, ATTENTION_NORM, "scale")]))
            self.attention_norm.bias.copy_(np2th(weights[pjoin(ROOT, ATTENTION_NORM, "bias")]))
            self.ffn_norm.weight.copy_(np2th(weights[pjoin(ROOT, MLP_NORM, "scale")]))
            self.ffn_norm.bias.copy_(np2th(weights[pjoin(ROOT, MLP_NORM, "bias")]))


class TransformerEncoder(nn.Module):
    """Transformer编码器"""
    
    def __init__(self, config, vis=False):
        super().__init__()
        self.vis = vis
        self.layer = nn.ModuleList()
        self.encoder_norm = nn.LayerNorm(config.hidden_size, eps=1e-6)
        for _ in range(config.num_layers):
            layer = TransformerBlock(config, vis)
            self.layer.append(copy.deepcopy(layer))
    
    def forward(self, hidden_states):
        attn_weights = []
        for layer_block in self.layer:
            hidden_states, weights = layer_block(hidden_states)
            if self.vis:
                attn_weights.append(weights)
        encoded = self.encoder_norm(hidden_states)
        return encoded, attn_weights


class Embeddings(nn.Module):
    """Patch嵌入 + 位置编码"""
    
    def __init__(self, config, img_size):
        super().__init__()
        self.hybrid = None
        self.config = config
        
        if config.use_resnet:
            # 混合模型：ResNet + ViT
            # ResNet下采样16倍: 224 -> 14
            grid_size = img_size // 16
            patch_size = 1  # ResNet后使用1x1卷积
            n_patches = grid_size * grid_size
            self.hybrid = True
            self.hybrid_model = ResNetV2(
                block_units=config.resnet_num_layers,
                width_factor=config.resnet_width_factor
            )
            in_channels = self.hybrid_model.width * 16  # 1024
        else:
            # 纯ViT模型
            patch_size = config.patch_size  # 16
            n_patches = (img_size // patch_size) ** 2
            self.hybrid = False
            in_channels = config.in_channels  # 3
        
        self.patch_embeddings = nn.Conv2d(
            in_channels=in_channels,
            out_channels=config.hidden_size,
            kernel_size=patch_size,
            stride=patch_size
        )
        self.position_embeddings = nn.Parameter(torch.zeros(1, n_patches, config.hidden_size))
        self.dropout = nn.Dropout(config.dropout_rate)
    
    def forward(self, x):
        if self.hybrid:
            x, features = self.hybrid_model(x)
        else:
            features = None
        
        x = self.patch_embeddings(x)
        # print(x.shape)# (B, hidden, n_patches^0.5, n_patches^0.5)
        x = x.flatten(2)
        # print(f'flatten:{x.shape}')
        x = x.transpose(-1, -2)  # (B, n_patches, hidden)
        # print(f'x.transpose(-1, -2):{x.shape}')
        embeddings = x + self.position_embeddings
        embeddings = self.dropout(embeddings)
        return embeddings, features


class Transformer(nn.Module):
    """完整的Transformer模块"""
    
    def __init__(self, config, img_size, vis=False):
        super().__init__()
        self.embeddings = Embeddings(config, img_size)
        self.encoder = TransformerEncoder(config, vis)
    
    def forward(self, input_ids):
        embedding_output, features = self.embeddings(input_ids)
        encoded, attn_weights = self.encoder(embedding_output)
        return encoded, attn_weights, features

'''
==================== 解码器 ====================
'''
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
        # x = self.CBAM(x)
        # x = self.vit(x)
        return x
# class Conv2dReLU(nn.Sequential):
#     """Conv2d + BatchNorm + ReLU"""
#
#     def __init__(self, in_channels, out_channels, kernel_size, padding=0,
#                  stride=1, use_batchnorm=True):
#         conv = nn.Conv2d(
#             in_channels, out_channels, kernel_size,
#             stride=stride, padding=padding,
#             bias=not use_batchnorm
#         )
#         relu = nn.ReLU(inplace=True)
#         bn = nn.BatchNorm2d(out_channels)
#         super().__init__(conv, bn, relu)
#
#
# class DecoderBlock(nn.Module):
#     """解码器块（带残差连接）"""
#
#     def __init__(self, in_channels, out_channels, skip_channels=0, use_batchnorm=True):
#         super().__init__()
#         # 第一个卷积块：带ReLU
#         self.conv1 = Conv2dReLU(
#             in_channels + skip_channels,
#             out_channels,
#             kernel_size=3,
#             padding=1,
#             use_batchnorm=use_batchnorm,
#         )
#         # 第二个卷积块：不带ReLU（手动构建）
#         self.conv2 = nn.Sequential(
#             nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=not use_batchnorm),
#             nn.BatchNorm2d(out_channels) if use_batchnorm else nn.Identity()
#         )
#
#         self.up = nn.UpsamplingBilinear2d(scale_factor=2)
#         self.vit = EMA(out_channels)
#
#         # 残差连接的通道匹配层
#         self.residual_conv = None
#         if in_channels + skip_channels != out_channels:
#             self.residual_conv = nn.Sequential(
#                 nn.Conv2d(in_channels + skip_channels, out_channels, kernel_size=1, bias=False),
#                 nn.BatchNorm2d(out_channels) if use_batchnorm else nn.Identity()
#             )
#
#         # 相加后的ReLU
#         self.relu = nn.ReLU(inplace=True)
#
#     def forward(self, x, skip=None):
#         x = self.up(x)
#         if skip is not None:
#             x = torch.cat([x, skip], dim=1)
#
#         # 保存用于残差连接的输入
#         identity = x
#
#         # 主路径
#         x = self.conv1(x)  # Conv->BN->ReLU
#         x = self.conv2(x)  # Conv->BN (无ReLU)
#
#         # 残差连接：调整identity维度
#         if self.residual_conv is not None:
#             identity = self.residual_conv(identity)
#
#         # 相加后一起ReLU激活
#         x = self.relu(x + identity)
#
#         # 注意力模块
#         x = self.vit(x)
#         return x

class DecoderCup(nn.Module):
    """TransUNet解码器"""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        head_channels = 512
        
        self.conv_more = Conv2dReLU(
            config.hidden_size,
            head_channels,
            kernel_size=3,
            padding=1,
            use_batchnorm=True,
        )
        
        decoder_channels = config.decoder_channels
        in_channels = [head_channels] + list(decoder_channels[:-1])
        out_channels = decoder_channels
        
        # 处理skip连接通道数
        if config.use_resnet and config.n_skip != 0:
            # 有ResNet的混合模型，使用skip连接
            skip_channels = list(config.skip_channels)  # 复制一份
            for i in range(4 - config.n_skip):
                skip_channels[3 - i] = 0
        else:
            # 纯ViT或不使用skip连接
            skip_channels = [0, 0, 0, 0]
        
        blocks = [
            DecoderBlock(in_ch, out_ch, sk_ch)
            for in_ch, out_ch, sk_ch in zip(in_channels, out_channels, skip_channels)
        ]
        self.blocks = nn.ModuleList(blocks)
    
    def forward(self, hidden_states, features=None):
        B, n_patch, hidden = hidden_states.size()
        h, w = int(np.sqrt(n_patch)), int(np.sqrt(n_patch))
        x = hidden_states.permute(0, 2, 1)
        x = x.contiguous().view(B, hidden, h, w)
        x = self.conv_more(x)
        
        for i, decoder_block in enumerate(self.blocks):
            if features is not None:
                skip = features[i] if (i < self.config.n_skip) else None
            else:
                skip = None
            x = decoder_block(x, skip=skip)
        return x


class SegmentationHead(nn.Sequential):
    """分割头"""
    
    def __init__(self, in_channels, out_channels, kernel_size=3, upsampling=1):
        conv2d = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size,
                          padding=kernel_size // 2)
        upsampling = nn.UpsamplingBilinear2d(scale_factor=upsampling) if upsampling > 1 else nn.Identity()
        super().__init__(conv2d, upsampling)


# ==================== 主模型 ====================

class TransUNet(nn.Module):
    """
    TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation
    
    参数:
        config: TransUNetConfig配置对象
        img_size: 输入图像尺寸
        vis: 是否可视化注意力权重
    """
    
    def __init__(self, config: TransUNetConfig, vis=False):
        super().__init__()
        self.config = config
        self.num_classes = config.num_classes
        self.vis = vis
        
        self.transformer = Transformer(config, config.img_size, vis)
        self.decoder = DecoderCup(config)
        self.segmentation_head = SegmentationHead(
            in_channels=config.decoder_channels[-1],
            out_channels=config.num_classes,
            kernel_size=3,
        )
    
    def forward(self, x):
        if x.size()[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        x, attn_weights, features = self.transformer(x)
        x = self.decoder(x, features)
        x = self.segmentation_head(x)
        return {"out": x}
    
    def load_from(self, weights):
        """从预训练权重加载"""
        with torch.no_grad():
            # 加载patch embedding
            self.transformer.embeddings.patch_embeddings.weight.copy_(
                np2th(weights["embedding/kernel"], conv=True))
            self.transformer.embeddings.patch_embeddings.bias.copy_(
                np2th(weights["embedding/bias"]))
            
            # 加载encoder norm
            self.transformer.encoder.encoder_norm.weight.copy_(
                np2th(weights["Transformer/encoder_norm/scale"]))
            self.transformer.encoder.encoder_norm.bias.copy_(
                np2th(weights["Transformer/encoder_norm/bias"]))
            
            # 加载position embedding
            posemb = np2th(weights["Transformer/posembed_input/pos_embedding"])
            posemb_new = self.transformer.embeddings.position_embeddings
            
            if posemb.size() == posemb_new.size():
                self.transformer.embeddings.position_embeddings.copy_(posemb)
            elif posemb.size()[1] - 1 == posemb_new.size()[1]:
                posemb = posemb[:, 1:]
                self.transformer.embeddings.position_embeddings.copy_(posemb)
            else:
                logger.info("load_pretrained: resized variant: %s to %s" % 
                          (posemb.size(), posemb_new.size()))
                ntok_new = posemb_new.size(1)
                posemb_grid = posemb[:, 1:]
                gs_old = int(np.sqrt(len(posemb_grid[0])))
                gs_new = int(np.sqrt(ntok_new))
                print('load_pretrained: grid-size from %s to %s' % (gs_old, gs_new))
                posemb_grid = posemb_grid.reshape(gs_old, gs_old, -1)
                zoom = (gs_new / gs_old, gs_new / gs_old, 1)
                posemb_grid = ndimage.zoom(posemb_grid[0], zoom, order=1)
                posemb_grid = posemb_grid.reshape(1, gs_new * gs_new, -1)
                self.transformer.embeddings.position_embeddings.copy_(np2th(posemb_grid))
            
            # 加载Transformer blocks
            for bname, block in self.transformer.encoder.named_children():
                if bname == 'layer':
                    for uname, unit in enumerate(block):
                        unit.load_from(weights, n_block=uname)
            
            # 加载ResNet权重（如果是混合模型）
            if self.transformer.embeddings.hybrid:
                self.transformer.embeddings.hybrid_model.root.conv.weight.copy_(
                    np2th(weights["conv_root/kernel"], conv=True))
                gn_weight = np2th(weights["gn_root/scale"]).view(-1)
                gn_bias = np2th(weights["gn_root/bias"]).view(-1)
                self.transformer.embeddings.hybrid_model.root.gn.weight.copy_(gn_weight)
                self.transformer.embeddings.hybrid_model.root.gn.bias.copy_(gn_bias)
                
                for bname, block in self.transformer.embeddings.hybrid_model.body.named_children():
                    for uname, unit in block.named_children():
                        unit.load_from(weights, n_block=bname, n_unit=uname)


# ==================== 便捷创建函数 ====================

def create_transunet(
    model_type: str = 'R50-ViT-B_16',
    img_size: int = 224,
    num_classes: int = 9,
    n_skip: int = 3,
    pretrained_path: Optional[str] = None,
    vis: bool = False
) -> TransUNet:
    """
    便捷创建TransUNet模型
    
    参数:
        model_type: 模型类型，可选:
            - 'R50-ViT-B_16': ResNet50 + ViT-Base/16 (推荐)
            - 'R50-ViT-L_16': ResNet50 + ViT-Large/16
            - 'ViT-B_16': 纯ViT-Base/16
            - 'ViT-L_16': 纯ViT-Large/16
            - 'ViT-B_32': 纯ViT-Base/32
        img_size: 输入图像尺寸
        num_classes: 分割类别数
        n_skip: skip连接数量（0-3）
        pretrained_path: 预训练权重路径
        vis: 是否可视化注意力
    
    返回:
        TransUNet模型
    
    示例:
        >>> # 创建标准R50-ViT-B_16模型
        >>> model = create_transunet('R50-ViT-B_16', img_size=224, num_classes=9)
        >>> 
        >>> # 加载预训练权重
        >>> if pretrained_path and os.path.exists(pretrained_path):
        >>>     model.load_from(np.load(pretrained_path))
    """
    config = TransUNetConfig(
        model_type=model_type,
        img_size=img_size,
        num_classes=num_classes,
        n_skip=n_skip,
        pretrained_path=pretrained_path
    )
    model = TransUNet(config, vis=vis)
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
    model = create_transunet('R50-ViT-B_16', img_size=512, num_classes=2)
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
        model_flops = create_transunet('R50-ViT-B_16', img_size=512, num_classes=2)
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


