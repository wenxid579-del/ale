
import os
import time
import datetime
import numpy as np
import torch
# from src.transunet_baseline import TransUNet
# from src.unetgfdm import UNet
# from src.DRA_net import DRA_net
# from src.mobilenet_unet import MobileV3Unet
# from src.swim_unet import SwinUnet
# from src.attentionunet import AttU_Net
# from src.transunet_multiskip import TransUNetMultiSkip
from src.transunet import TransUNet
# 导入TransUNet原始损失函数版本
from train_utils.train_and_eval_original import train_one_epoch_original, evaluate, create_lr_scheduler
from my_dataset import DUTSDataset

import transforms as T

class SegmentationPresetTrain:
    def __init__(self, crop_size, hflip_prob=0.5, vflip_prob=0.5,
                 mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        """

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


def get_transform(train, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    crop_size   = 512
    if train:
        return SegmentationPresetTrain(crop_size, mean=mean, std=std)
    else:
        return SegmentationPresetEval(crop_size,mean=mean, std=std)

def create_model(num_classes,weights_path=None):
    """创建TransUNet基准模型"""
    # model = TransUNet(img_dim=512, in_channels=3, out_channels=128, head_num=4, mlp_dim=512, block_num=8, patch_dim=4,
    #                   num_classes=num_classes)
    # model = UNet(n_channels=3, n_classes=num_classes)
    # model = MobileV3Unet(num_classes=num_classes)
    # model = SwinUnet(img_size=512, patch_size=4, in_chans=3, num_classes=num_classes,
    #         embed_dim=96,zero_head=False)
    model = TransUNet(img_dim=512, in_channels=3, out_channels=128, head_num=4, mlp_dim=512, block_num=8, patch_dim=4,
                      num_classes=num_classes)
    # model = AttU_Net(in_channel=3,
    #              num_classes=num_classes,
    #              channel_list=[64, 128, 256, 512, 1024],
    #              checkpoint=False,
    #              convTranspose=True)
    # model = TransUNetMultiSkip(img_dim=512, in_channels=3, out_channels=128, head_num=4, mlp_dim=512, block_num=8, patch_dim=4,
                    #   num_classes=num_classes)
    # model = DRA_net(in_ch=3, out_ch=num_classes)
    # print("vit多尺度跳跃连接单独训练")                 
    print(model)

    # 如果提供了权重路径，则加载已训练的模型权重
    if weights_path: 
        checkpoint = torch.load(weights_path, map_location='cpu')
        model.load_state_dict(checkpoint['model'])
        print(f"已加载模型权重：{weights_path}")
    # else:
    #     # 如果没有预训练权重，进行权重初始化
    #     print("正在初始化模型权重...")
    #     init_weights(model)
    #     print("权重初始化完成")
    
    return model


def main(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    # 检查CUDA
    if torch.cuda.is_available():
        device = torch.device(args.device if "cuda" in args.device.lower() else "cpu")
        print(f"CUDA可用，使用设备：{device}")
    else:
        device = torch.device("cpu")
        print("CUDA不可用，全部在CPU上跑")
    print(f"Using device: {device}")
    print(f"GPU name: {torch.cuda.get_device_name(0)}")

    batch_size = args.batch_size
    # segmentation nun_classes + background
    num_classes = args.num_classes + 1

    # using compute_mean_std.py
    mean = (0.709, 0.381, 0.224)
    std = (0.127, 0.079, 0.043)

    # 🎯 TransUNet基准实验专用文件名
    results_file = "transunet_original_loss_epoch50_0.0001{}.txt".format(datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))

    train_dataset = DUTSDataset(args.data_path,
                                 train=True,
                                 transforms=get_transform(train=True, mean=mean, std=std))

    val_dataset = DUTSDataset(args.data_path,
                               train=False,
                               transforms=get_transform(train=False, mean=mean, std=std))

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

    model = create_model(num_classes=num_classes,weights_path=args.weights_path)
    model.to(device)

    params_to_optimize = [p for p in model.parameters() if p.requires_grad]

    optimizer = torch.optim.Adam(
        params_to_optimize,
        lr=args.lr, weight_decay=args.weight_decay
    )

    scaler = torch.amp.GradScaler('cuda') if args.amp else None

    # 创建学习率更新策略，这里是每个step更新一次(不是每个epoch)
    lr_scheduler = create_lr_scheduler(optimizer, len(train_loader), args.epochs, warmup=True)

    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
        args.start_epoch = checkpoint['epoch'] + 1
        if args.amp:
            scaler.load_state_dict(checkpoint["scaler"])

    best_dice = 0.
    start_time = time.time()
    
    for epoch in range(args.start_epoch, args.epochs):
        print(f"\n=== Epoch {epoch}/{args.epochs-1} ===")

        # 使用TransUNet原始损失函数训练（不使用任何自动权重）
        mean_loss, lr = train_one_epoch_original(
            model, optimizer, train_loader, device, epoch, num_classes,
            lr_scheduler, print_freq=args.print_freq, 
            scaler=scaler
        )

        # 梯度裁剪
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        print(f"[Debug] Gradient norm: {grad_norm:.4f}")

        confmat, dice = evaluate(model, val_loader, device=device, num_classes=num_classes)
        val_info = str(confmat)
        print(val_info)
        print(f"dice coefficient: {dice:.3f}")
        
        # TransUNet基准网络训练记录
        with open(results_file, "a", encoding='utf-8') as f:
            train_info = f"TransUNet基准网络训练\n" \
                         f"[epoch: {epoch}]\n" \
                         f"损失函数: 50% CrossEntropyLoss + 50% DiceLoss (无自动权重)\n" \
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
            # TransUNet基准网络权重文件名
            torch.save(save_file, "save_weights/transunet_original_loss_epoch50_0.0001.pt")
        else:
            torch.save(save_file, f"save_weights/transunetvit_baseline_epoch_{epoch}.pth")

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print("TransUNet基准网络训练完成!")
    print(f"Training time: {total_time_str}")
    print(f"Best Dice Score: {best_dice:.4f}")
    print(f"Results saved to: {results_file}")


def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description="dra_net基准网络训练 - 纯净版本")

    parser.add_argument("--data-path", default=r"C:\Users\xllh\Desktop\shuixia\a", help="dataset root path")
    # exclude background
    parser.add_argument("--num-classes", default=1, type=int)
    parser.add_argument("--device", default="cuda", help="training device")
    parser.add_argument("-b", "--batch-size", default=3, type=int)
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
    parser.add_argument('--save-best', default=True, type=bool, help='only save best dice weights')
    # Mixed precision training parameters
    parser.add_argument("--amp", default=True, type=bool,
                        help="Use torch.cuda.amp for mixed precision training")

    args = parser.parse_args()

    return args


if __name__ == '__main__':
    args = parse_args()

    if not os.path.exists("./save_weights"):
        os.mkdir("./save_weights")

    main(args)
