import gc
import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import time
import datetime
import numpy as np
import torch

from src.resnet_mamba_unet_flexible2 import create_resnet_mamba_unet_flexible
from train_utils.train_and_eval2 import train_one_epoch, evaluate, create_lr_scheduler
from my_dataset import DUTSDataset
import transforms as T

class SegmentationPresetTrain:
    def __init__(self, crop_size, hflip_prob=0.5, vflip_prob=0.5,
                 mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        """
        水下数据集训练预处理优化版本
        - 智能resize策略：保持更多原始信息
        - 适配不同长宽比的水下图像
        """
        # 🔥 水下数据集优化resize策略
        # 对于1920×1080: 768/1080 ≈ 0.71 (保持更多信息)
        # 对于1280×572: 768/572 ≈ 1.34 (适度放大低分辨率图像)
        min_size = int(0.7 * crop_size)   # 537 (更保守的最小尺寸)
        max_size = int(1.3 * crop_size)   # 998 (适度的最大尺寸)

        trans = [T.RandomResize(min_size, max_size)]
        
        # 🔥 水下数据增强策略：水平翻转更重要
        if hflip_prob > 0:
            trans.append(T.RandomHorizontalFlip(hflip_prob))
        if vflip_prob > 0:
            # 垂直翻转对水下场景意义不大，可降低概率
            trans.append(T.RandomVerticalFlip(vflip_prob * 0.3))
            
        trans.extend([
            T.RandomCrop(crop_size),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ])
        self.transforms = T.Compose(trans)

    def __call__(self, img, target):
        return self.transforms(img, target)

class SegmentationPresetEval:
    def __init__(self, crop_size, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        """
        水下数据集验证预处理优化版本
        - 使用中心裁剪替代随机裁剪，确保一致性
        - 添加智能resize以适配不同分辨率
        """
        self.transforms = T.Compose([
            # 🔥 验证时智能resize到合适尺寸
            T.RandomResize(crop_size, crop_size),  # 固定resize到crop_size
            T.CenterCrop(crop_size),  # 中心裁剪，更稳定
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ])

    def __call__(self, img, target):
        return self.transforms(img, target)


class SegmentationPresetTrainPreserveRatio:
    """保持长宽比的训练预处理（避免水下图像变形）"""
    def __init__(self, crop_size, hflip_prob=0.5, vflip_prob=0.2,
                 mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        
        trans = [T.SmartResize(crop_size)]  # 智能缩放，保持长宽比
        
        # 水下数据增强
        if hflip_prob > 0:
            trans.append(T.RandomHorizontalFlip(hflip_prob))
        if vflip_prob > 0:
            trans.append(T.RandomVerticalFlip(vflip_prob))
            
        trans.extend([
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ])
        self.transforms = T.Compose(trans)

    def __call__(self, img, target):
        return self.transforms(img, target)


class SegmentationPresetEvalPreserveRatio:
    """保持长宽比的验证预处理（避免水下图像变形）"""
    def __init__(self, crop_size, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        self.transforms = T.Compose([
            T.SmartResize(crop_size),  # 智能缩放，保持长宽比
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ])

    def __call__(self, img, target):
        return self.transforms(img, target)


def get_transform(train, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), strategy="balanced"):
    """
    针对水下数据集的多种数据变换策略
    
    Args:
        train: 是否为训练模式
        mean, std: 归一化参数
        strategy: 数据处理策略
            - "balanced": 平衡策略 (768×768, 推荐)
            - "high_res": 高分辨率策略 (1024×1024, 显存充足时)
            - "fast": 快速训练策略 (512×512, 显存不足时)
            - "preserve_ratio": 保持长宽比策略 (避免变形)
    """
    
    if strategy == "high_res":
        # 🚀 高分辨率策略：最大化保留水下细节
        crop_size = 1024
        print("🔥 使用高分辨率策略: 1024×1024 (需要充足显存)")
    elif strategy == "fast":
        # ⚡ 快速策略：显存不足时的选择
        crop_size = 512
        print("⚡ 使用快速训练策略: 512×512 (节省显存)")
    elif strategy == "preserve_ratio":
        # 🎯 保持比例策略：避免水下图像变形
        crop_size = 768
        print("🎯 使用保持比例策略: 智能resize避免变形")
        return get_preserve_ratio_transform(train, crop_size, mean, std)
    else:  # balanced (默认)
        # ⚖️ 平衡策略：性能与质量的最佳平衡
        crop_size = 768
        print("⚖️ 使用平衡策略: 768×768 (推荐)")
    
    if train:
        return SegmentationPresetTrain(crop_size, mean=mean, std=std)
    else:
        return SegmentationPresetEval(crop_size, mean=mean, std=std)


def get_preserve_ratio_transform(train, crop_size, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    """保持长宽比的变换策略（避免水下图像变形）"""
    if train:
        return SegmentationPresetTrainPreserveRatio(crop_size, mean=mean, std=std)
    else:
        return SegmentationPresetEvalPreserveRatio(crop_size, mean=mean, std=std)

# def init_weights(model):
#     """初始化模型权重，提高数值稳定性"""
#     for m in model.modules():
#         if isinstance(m, torch.nn.Conv2d):
#             torch.nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
#             if m.bias is not None:
#                 torch.nn.init.constant_(m.bias, 0)
#         elif isinstance(m, torch.nn.BatchNorm2d):
#             torch.nn.init.constant_(m.weight, 1)
#             torch.nn.init.constant_(m.bias, 0)
#         elif isinstance(m, torch.nn.Linear):
#             torch.nn.init.normal_(m.weight, 0, 0.01)
#             if m.bias is not None:
#                 torch.nn.init.constant_(m.bias, 0)
def create_model(num_classes, weights_path=None, model_size="m"):
    # model = UNet(in_channels=3, num_classes=num_classes)
    # model = DRA_net(in_ch=3, out_ch=2)
    # model = AttU_Net(in_channel=3,
    #                  num_classes=2,
    #                  channel_list=[64, 128, 256, 512, 1024],
    #                  checkpoint=False,
    #                  convTranspose=False)
    # model = VMUNet(input_channels=3,
    #              num_classes=2,
    #              depths=[2, 2, 9, 2],
    #              depths_decoder=[2, 9, 2, 2],
    #              drop_path_rate=0.2,
    #              load_ckpt_path=None,
    #              )
    # model = create_mamba_transunet_model()
    # model = create_mamba_transunet_multiscale_model()
    # model = ChannelConcatMambaTransUNet()
    # model = MobileV3Unet(num_classes=num_classes, pretrain_backbone=False)
    # model = ResNet50UNet(num_classes=2, pretrain_backbone=False)
    # model = TransUNet(img_dim=512, in_channels=3, out_channels=128, head_num=4, mlp_dim=2048, block_num=12, patch_dim=4,
    #                   num_classes=2)
    # model = create_transunet('R50-ViT-B_16', img_size=512, num_classes=2)

    # model = create_resnet_mamba_unet()
    model_depths = {"s": (8, 4), "m": (12, 8)}
    stage2_depth, stage3_depth = model_depths[model_size]
    model = create_resnet_mamba_unet_flexible(
        num_classes=num_classes,
        stage2_depth=stage2_depth,
        stage3_depth=stage3_depth,
    )
    #
    # CONFIGS = {
    #     'ViT-B_16': configs.get_b16_config(),
    #     'ViT-B_32': configs.get_b32_config(),
    #     'ViT-L_16': configs.get_l16_config(),
    #     'ViT-L_32': configs.get_l32_config(),
    #     'ViT-H_14': configs.get_h14_config(),
    #     'R50-ViT-B_16': configs.get_r50_b16_config(),
    #     'R50-ViT-L_16': configs.get_r50_l16_config(),
    #     'testing': configs.get_testing(),
    #  }
    # config = CONFIGS['R50-ViT-B_16']
    # model = DA_Transformer(config, img_size=512, num_classes=2)
    # model = create_resnet_mamba_unet_dual_ssm(
    #     num_classes=2,
    #     use_dual_ssm=True,
    #     share_ssm_params=True,
    # )
    # model = create_multiscale_mamba_unet()
    # model = SwinUnet(img_size=512, patch_size=4, in_chans=3, num_classes=num_classes,
    #                  embed_dim=96, zero_head=False)
    # model = TransUNetMultiSkip(img_dim=512, in_channels=3, out_channels=128, head_num=4, mlp_dim=512, block_num=8, patch_dim=4,
                      # num_classes=num_classes)
    # model = TransUNetResNet50MultiSkip( img_dim=512, 
    #     in_channels=3, 
    #     head_num=4, 
    #     mlp_dim=512, 
    #     block_num=8, 
    #     patch_dim=8, 
    #     num_classes=2,
    #     pretrained=False)       
    print(model)
    # model = MobileV3Unet(num_classes=2)

    # 如果提供了权重路径，则加载已训练的模型权重
    if weights_path:
        checkpoint = torch.load(weights_path, map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint['model'])
        print(f"已加载模型权重：{weights_path}")
    # else:
    #     # 如果没有预训练权重，进行权重初始化
    #     print("正在初始化模型权重...")
    #     init_weights(model)
    #     print("权重初始化完成")
    return model

    
def main(args):
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    # 检查CUDA
    if torch.cuda.is_available():
        device = torch.device(args.device if "cuda" in args.device.lower() else "cpu")
        print(f"CUDA可用，使用设备：{device}")
    else:
        device = torch.device("cpu")
        print("CUDA不可用，全部在CPU上跑")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU name: {torch.cuda.get_device_name(device)}")

    batch_size = args.batch_size
    # segmentation nun_classes + background
    num_classes = args.num_classes + 1

    # using compute_mean_std.py
    mean = (0.709, 0.381, 0.224)
    std = (0.127, 0.079, 0.043)

    # 用来保存训练以及验证过程中信息
    results_file = os.path.join(
        args.output_dir,
        "imt_{}_{}.txt".format(args.model_size, datetime.datetime.now().strftime("%Y%m%d-%H%M%S")),
    )
#model = create_transunet__100_{}.txt
    # 🔥 水下数据集策略选择
    strategy = getattr(args, 'strategy', 'balanced')  # 默认使用平衡策略
    print(f"\n🌊 水下数据集处理策略: {strategy}")
    
    train_dataset = DUTSDataset(args.data_path,
                                 train=True,
                                 transforms=get_transform(train=True, mean=mean, std=std, strategy=strategy))

    val_dataset = DUTSDataset(args.data_path,
                                train=False,
                                transforms=get_transform(train=False, mean=mean, std=std, strategy=strategy))

    num_workers = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])
    train_loader = torch.utils.data.DataLoader(train_dataset,
                                               batch_size=batch_size,
                                               num_workers=num_workers,
                                               shuffle=True,
                                               pin_memory=True,
                                               collate_fn=train_dataset.collate_fn)

    val_loader = torch.utils.data.DataLoader(val_dataset,
                                             batch_size=1,
                                             num_workers=num_workers,
                                             pin_memory=True,
                                             collate_fn=val_dataset.collate_fn)

    model = create_model(
        num_classes=num_classes,
        weights_path=args.weights_path,
        model_size=args.model_size,
    )
    model.to(device)

    params_to_optimize = [p for p in model.parameters() if p.requires_grad]

    # optimizer = torch.optim.SGD(
    #     params_to_optimize,
    #     lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay
    optimizer = torch.optim.Adam(
        params_to_optimize,
        lr=args.lr, weight_decay=args.weight_decay
    )

    scaler = torch.amp.GradScaler('cuda') if args.amp else None

    # 创建学习率更新策略，这里是每个step更新一次(不是每个epoch)
    lr_scheduler = create_lr_scheduler(optimizer, len(train_loader), args.epochs, warmup=True)

    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
        args.start_epoch = checkpoint['epoch'] + 1
        if args.amp:
            scaler.load_state_dict(checkpoint["scaler"])

    best_dice = 0.
    start_time = time.time()
    gc.collect(); torch.cuda.empty_cache()
    for epoch in range(args.start_epoch, args.epochs):
        #  根据loss_type决定是否计算类别权重
        if args.loss_type == 'improved':
            # 改进模式：计算类别权重
            def calculate_class_weights(dataset):
                fg_pixels = bg_pixels = 0
                for _, target in dataset:
                    target = target.to(device)
                    fg_pixels += (target == 1).sum().item()
                    bg_pixels += (target == 0).sum().item()
                
                total = max(fg_pixels + bg_pixels, 1)
                fg_ratio = max(fg_pixels / total, 0.01)
                bg_ratio = bg_pixels / total
                
                return {
                    'foreground_ratio': fg_ratio,
                    'background_ratio': bg_ratio,
                    'weight': torch.tensor([1.0, min(100.0, 1.0 / fg_ratio)], device=device)
                }

            train_stats = calculate_class_weights(train_dataset)
            val_stats = calculate_class_weights(val_dataset)
            print(f"\n=== 数据集类别分布 ===")
            print(f"训练集: 前景={train_stats['foreground_ratio']:.2%} 背景={train_stats['background_ratio']:.2%}")
            print(f"验证集: 前景={val_stats['foreground_ratio']:.2%} 背景={val_stats['background_ratio']:.2%}")
            print(f"自动计算损失权重: {train_stats['weight'].tolist()}")
            
            # 改进损失：有权重
            mean_loss, lr = train_one_epoch(
                model, optimizer, train_loader, device, epoch, num_classes,
                lr_scheduler, print_freq=args.print_freq, 
                scaler=scaler, auto_weight=train_stats['weight'], loss_type='improved'
            )#auto_weight=train_stats['weight']
        else:
            # 官方模式：不使用权重
            print(f"\n[Epoch {epoch}] ce+dice")
            mean_loss, lr = train_one_epoch(
                model, optimizer, train_loader, device, epoch, num_classes,
                lr_scheduler, print_freq=args.print_freq, 
                scaler=scaler, auto_weight=None, loss_type='official'
            )

        # 在 train_one_epoch 的梯度更新后添加：
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        print(f"[Debug] Gradient norm: {grad_norm:.4f}")

        confmat, dice = evaluate(model, val_loader, device=device, num_classes=num_classes)
        val_info = str(confmat)
        print(val_info)
        print(f"dice coefficient: {dice:.3f}")
        # write into txt
        with open(results_file, "a") as f:
            # 记录每个epoch对应的train_loss、lr以及验证集各指标
            train_info = f"[epoch: {epoch}]\n" \
                         f"train_loss: {mean_loss:.4f}\n" \
                         f"lr: {lr:.6f}\n" \
                         f"dice coefficient: {dice:.3f}\n"
            f.write(train_info + val_info + "\n\n")

        if args.save_best is True:
            if best_dice < dice:
                best_dice = dice
            else:
                continue

        save_file = {"model": model.state_dict(),
                     "optimizer": optimizer.state_dict(),
                     "lr_scheduler": lr_scheduler.state_dict(),
                     "epoch": epoch,
                     "args": args}
        if args.amp:
            save_file["scaler"] = scaler.state_dict()

        if args.save_best is True:
            torch.save(save_file, os.path.join(args.output_dir, f"imt_{args.model_size}_best.pth"))
        else:
            torch.save(save_file, os.path.join(args.output_dir, f"imt_{args.model_size}_epoch_{epoch}.pth"))

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print("training time {}".format(total_time_str))

def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description="Train the IMT-Net underwater segmentation model")
    parser.add_argument("--data-path", default="./data", help="dataset root containing DUTS-TR and DUTS-TE")
    parser.add_argument("--model-size", choices=("s", "m"), default="m", help="IMT-Net variant")
    parser.add_argument("--output-dir", default="save_weights", help="directory for checkpoints and logs")
    # exclude background
    parser.add_argument("--num-classes", default=1, type=int)
    parser.add_argument("--device", default="cuda", help="training device")
    parser.add_argument("-b", "--batch-size", default=3, type=int)
    
    # 🔥 水下数据集处理策略选择
    parser.add_argument("--strategy", default="fast", 
                       choices=["balanced", "high_res", "fast", "preserve_ratio"],
                       help="数据处理策略: balanced(推荐,768x768) | high_res(1024x1024,需要大显存) | fast(512x512,节省显存) | preserve_ratio(保持比例,避免变形)")
    
    # 🔥 损失函数选择
    parser.add_argument("--loss-type", default="improved",
                       choices=["official", "improved"],
                       help="TransUNet官方: 0.5*CE+0.5*Dice, 无权重) | 改进版: 0.5*Dice+0.5*Focal, 有权重)")
    
    parser.add_argument("--epochs", default=50, type=int, metavar="N",
                        help="number of total epochs to train")
    # 添加新参数：权重路径
    parser.add_argument("--weights-path", default="", help="路径到已训练的模型权重文件")
    parser.add_argument('--lr', default=0.0001, type=float, help='initial learning rate')
    parser.add_argument('--momentum', default=0.9, type=float, metavar='M',
                        help='momentum')
    parser.add_argument('--wd', '--weight-decay', default=1e-4, type=float,
                        metavar='W', help='weight decay (default: 1e-4)',
                        dest='weight_decay')
    parser.add_argument('--print-freq', default=1, type=int, help='print frequency')
    parser.add_argument('--resume', default=r'', help='resume from checkpoint')
    parser.add_argument('--start-epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--save-best', action=argparse.BooleanOptionalAction, default=True,
                        help='only save the best Dice checkpoint')
    # Mixed precision training parameters
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True,
                        help="Use torch.cuda.amp for mixed precision training")

    args = parser.parse_args()

    return args


if __name__ == '__main__':
    args = parse_args()

    if not os.path.exists("./save_weights"):
        os.mkdir("./save_weights")

    main(args)
