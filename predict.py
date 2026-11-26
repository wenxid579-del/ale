
import argparse
import os
import torch
from torchvision import transforms
import numpy as np
from PIL import Image

from src.resnet_mamba_unet_flexible2 import create_resnet_mamba_unet_flexible
import time
# 同步时间函数，用于计算推理时间
def time_synchronized():
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    return time.time()

# 加载模型函数，传入模型路径和设备
def load_model(weights_path, device, model_size, num_classes=2):
    # model = create_mamba_transunet_model()
    # model = create_resnet_mamba_unet()
    model_depths = {"s": (8, 4), "m": (12, 8)}
    stage2_depth, stage3_depth = model_depths[model_size]
    model = create_resnet_mamba_unet_flexible(
        num_classes=num_classes,
        stage2_depth=stage2_depth,
        stage3_depth=stage3_depth,
    )
    # model = UNet(in_channels=3, num_classes=2, base_c=128)  # 初始化UNet模型
    checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get("model", checkpoint)
    # model = create_transunet('R50-ViT-B_16', img_size=512, num_classes=2)
    # model = SwinUnet(img_size=512, patch_size=4, in_chans=3, num_classes=2,
    #         embed_dim=96,zero_head=False)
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
    # model = ResNet50UNet(num_classes=2, pretrain_backbone=False)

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
    # 加载模型权重
    model.load_state_dict(state_dict)
    model.to(device)  # 将模型移动到指定设备
    model.eval()
    return model

# 🚀 改进的大图预测：滑动窗口 + 重叠融合 + 多尺度策略



def create_colored_mask(mask):
    """创建彩色掩码"""
    colored_mask = np.zeros((*mask.shape, 3), dtype=np.uint8)
    color_map = {0: (0, 0, 0), 1: (100, 0, 0)}  # 背景黑色，前景暗红色
    
    for class_value, color in color_map.items():
        colored_mask[mask == class_value] = color
    
    return colored_mask

# 保持原有简单预测函数作为备用
def predict_single_image_simple(model, img_path, device, mean, std, save_path="colored_mask2.png"):
    """简单预测（仅用于小图或测试）"""
    original_img = Image.open(img_path).convert('RGB')

    data_transform = transforms.Compose([
        transforms.Resize((512, 512)),  # 直接resize（会失真）
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    img = data_transform(original_img)
    img = torch.unsqueeze(img, dim=0).to(device)

    with torch.no_grad():
        t_start = time_synchronized()
        output = model(img)
        t_end = time_synchronized()
        print("Inference time: {:.4f} seconds".format(t_end - t_start))

    pred = output['out'].argmax(1).squeeze(0).cpu().numpy().astype(np.uint8)
    
    # Resize预测结果回原尺寸
    original_w, original_h = original_img.size
    pred_resized = np.array(Image.fromarray(pred).resize((original_w, original_h), Image.NEAREST))
    
    colored_mask = create_colored_mask(pred_resized)
    
    mask_img = Image.fromarray(colored_mask)
    if not save_path.endswith(('.png', '.jpg', '.jpeg')):
        save_path += '.png'
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    mask_img.save(save_path)
    print(f"彩色掩码已保存到：{save_path}")

# 批量预测文件夹中的图片
def predict_folder(model, folder_path, device, mean, std, save_folder="pred_masks"):
    if not os.path.exists(save_folder):
        os.makedirs(save_folder)  # 如果保存文件夹不存在，则创建

    img_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]  # 获取文件夹中所有图片文件
    for filename in img_files:
        img_path = os.path.join(folder_path, filename)  # 图片完整路径
        save_path = os.path.join(save_folder, os.path.splitext(filename)[0])  # 保存路径
        predict_single_image_simple(model, img_path, device, mean, std, save_path)  # 预测单张图片

def parse_args():
    parser = argparse.ArgumentParser(description="Run IMT-Net segmentation inference")
    parser.add_argument("--weights", required=True, help="checkpoint produced by train1.py")
    parser.add_argument("--model-size", required=True, choices=("s", "m"), help="checkpoint variant")
    parser.add_argument("--num-classes", type=int, default=2, help="number of output classes, including background")
    parser.add_argument("--input", required=True, help="path to an image or a directory of images")
    parser.add_argument("--output", required=True, help="output mask path or directory")
    parser.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="inference device, for example cuda:0 or cpu",
    )
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    if not os.path.isfile(args.weights):
        raise FileNotFoundError(f"Checkpoint not found: {args.weights}")
    if not os.path.exists(args.input):
        raise FileNotFoundError(f"Input path not found: {args.input}")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but CUDA is not available")

    device = torch.device(args.device)
    mean = (0.709, 0.381, 0.224)
    std = (0.127, 0.079, 0.043)
    model = load_model(args.weights, device, args.model_size, args.num_classes)
    if os.path.isdir(args.input):
        predict_folder(model, args.input, device, mean, std, args.output)
    else:
        predict_single_image_simple(model, args.input, device, mean, std, args.output)

