"""
TransUNet原始损失函数版本 - 用于消融实验
基于TransUNet论文的原始实现：交叉熵损失 + Dice损失 (各占50%)
保持与原始TransUNet完全一致的损失函数配置
"""

import torch
import torch.nn.functional as F
from torch import nn
import train_utils.distributed_utils as utils


def criterion_original(inputs, target, num_classes: int = 2, ignore_index: int = 255):
    """
    TransUNet原始损失函数 - 纯净基准版本
    使用 CrossEntropyLoss + DiceLoss 的组合，各占50%权重
    不使用任何损失权重，完全按照TransUNet论文原始实现
    """
    if target.dim() == 3:
        target = target.unsqueeze(1)  # [B, H, W] -> [B, 1, H, W]
    target[target == ignore_index] = 0
    
    # 获取模型输出
    x = inputs['out']  # 主输出
    if x.shape[2:] != target.shape[2:]:
        x = F.interpolate(x, size=target.shape[2:], mode='bilinear', align_corners=False)
    
    # 1. 交叉熵损失 (CrossEntropyLoss) - 不使用权重
    ce_loss = nn.CrossEntropyLoss(ignore_index=ignore_index)
    target_ce = target.squeeze(1).long()  # [B, H, W] for CrossEntropyLoss
    loss_ce = ce_loss(x, target_ce)
    
    # 2. Dice损失
    loss_dice = dice_loss(x, target, num_classes=num_classes, ignore_index=ignore_index)
    
    # 3. 组合损失：50% CE + 50% Dice (TransUNet原始配比)
    total_loss = 0.5 * loss_ce + 0.5 * loss_dice
    
    return total_loss


def dice_loss(inputs, targets, num_classes: int = 2, ignore_index: int = 255):
    """
    计算Dice损失 - 修复数值稳定性
    Args:
        inputs: 模型预测输出 [B, C, H, W]
        targets: 真实标签 [B, 1, H, W]
        num_classes: 类别数
        ignore_index: 忽略的标签值
    """
    # 应用softmax获取概率，添加数值稳定性检查
    inputs = F.softmax(inputs, dim=1)
    
    # 检查输入是否包含NaN或无穷大
    if torch.isnan(inputs).any() or torch.isinf(inputs).any():
        print(f"[Warning] NaN/Inf detected in inputs after softmax")
        return torch.tensor(0.5, dtype=inputs.dtype, device=inputs.device)
    
    # 创建one-hot编码的targets
    targets = targets.squeeze(1).long()  # [B, H, W]
    
    # 创建有效mask (排除ignore_index)
    valid_mask = (targets != ignore_index)
    
    dice_losses = []
    smooth = 1e-6  # 增大平滑项，提高数值稳定性
    
    for class_idx in range(num_classes):
        # 获取当前类别的预测和真实标签
        pred_class = inputs[:, class_idx, :, :]  # [B, H, W]
        target_class = (targets == class_idx).float()  # [B, H, W]
        
        # 应用有效mask
        pred_class = pred_class * valid_mask.float()
        target_class = target_class * valid_mask.float()
        
        # 计算Dice系数 - 改进的数值稳定版本
        intersection = (pred_class * target_class).sum(dim=(1, 2))
        pred_sum = pred_class.sum(dim=(1, 2))
        target_sum = target_class.sum(dim=(1, 2))
        
        # 使用更稳定的Dice计算方式
        dice = (2.0 * intersection + smooth) / (pred_sum + target_sum + smooth)
        
        # 确保dice值在合理范围内
        dice = torch.clamp(dice, min=0.0, max=1.0)
        dice_loss_class = 1.0 - dice.mean()
        
        # 检查当前类别的损失是否异常
        if torch.isnan(dice_loss_class) or torch.isinf(dice_loss_class):
            print(f"[Warning] NaN/Inf detected in dice_loss for class {class_idx}")
            dice_loss_class = torch.tensor(0.5, dtype=dice_loss_class.dtype, device=dice_loss_class.device)
        
        dice_losses.append(dice_loss_class)
    
    # 返回所有类别的平均Dice损失
    total_loss = sum(dice_losses) / len(dice_losses)
    
    # 最终检查
    if torch.isnan(total_loss) or torch.isinf(total_loss):
        print(f"[Warning] Final dice loss is NaN/Inf, returning fallback value")
        return torch.tensor(0.5, dtype=total_loss.dtype, device=total_loss.device)
    
    return total_loss


def evaluate(model, data_loader, device, num_classes):
    """评估函数 - 与原版本保持一致"""
    model.eval()
    confmat = utils.ConfusionMatrix(num_classes)
    dice = utils.DiceCoefficient(num_classes=num_classes, ignore_index=255)
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'
    
    with torch.no_grad():
        for image, target in metric_logger.log_every(data_loader, 100, header):
            image, target = image.to(device), target.to(device)
            output = model(image)
            output = output['out']

            confmat.update(target.flatten(), output.argmax(1).flatten())
            dice.update(output, target)

        confmat.reduce_from_all_processes()
        dice.reduce_from_all_processes()

    return confmat, dice.value.item()


def train_one_epoch_original(model, optimizer, data_loader, device, epoch, num_classes,
                            lr_scheduler=None, print_freq=10, scaler=None):
    """
    使用TransUNet原始损失函数的训练函数 - 纯净基准版本
    不使用任何自动权重计算
    """
    model.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = f'Epoch: [{epoch}] - TransUNet Baseline (No Auto-Weight)'

    for images, targets in metric_logger.log_every(data_loader, print_freq, header):
        images = images.to(device)
        targets = targets.to(device)

        with torch.cuda.amp.autocast(enabled=scaler is not None):
            outputs = model(images)
            # 使用TransUNet原始损失函数，不传入任何权重
            loss = criterion_original(outputs, targets, num_classes=num_classes)

        # 反向传播
        optimizer.zero_grad()
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            # 监控原始梯度范数 (裁剪前)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float('inf'))
            if epoch % 10 == 0:  # 每10个epoch打印一次梯度范数
                print(f"[Debug] Original gradient norm: {grad_norm:.4f}")
            # 添加梯度裁剪防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            # 监控原始梯度范数 (裁剪前)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float('inf'))
            if epoch % 10 == 0:  # 每10个epoch打印一次梯度范数
                print(f"[Debug] Original gradient norm: {grad_norm:.4f}")
            # 添加梯度裁剪防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        lr_scheduler.step()
        
        metric_logger.update(loss=loss.item(), lr=optimizer.param_groups[0]["lr"])

    return metric_logger.meters["loss"].global_avg, optimizer.param_groups[0]["lr"]


def create_lr_scheduler(optimizer,
                        num_step: int,
                        epochs: int,
                        warmup=True,
                        warmup_epochs=1,
                        warmup_factor=1e-3):
    """学习率调度器 - 与原版本保持一致"""
    assert num_step > 0 and epochs > 0
    if warmup is False:
        warmup_epochs = 0

    def f(x):
        """
        根据step数返回一个学习率倍率因子，
        注意在训练开始之前，pytorch会提前调用一次lr_scheduler.step()方法
        """
        if warmup is True and x <= (warmup_epochs * num_step):
            alpha = float(x) / (warmup_epochs * num_step)
            # warmup过程中lr倍率因子从warmup_factor -> 1
            return warmup_factor * (1 - alpha) + alpha
        else:
            # warmup后lr倍率因子从1 -> 0
            # 参考deeplab_v2: Learning rate policy
            return (1 - (x - warmup_epochs * num_step) / ((epochs - warmup_epochs) * num_step)) ** 0.9

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=f)
