import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.modules.loss import CrossEntropyLoss
from monai.losses import DiceLoss, FocalLoss
import train_utils.distributed_utils as utils

def criterion(inputs, target, loss_weight=None, num_classes: int = 2, ignore_index: int = 255, loss_type='improved'):
    """
    损失函数（支持两种模式切换）
    
    Args:
        inputs: 模型输出
        target: 目标标签
        loss_weight: 类别权重（仅在improved模式下使用）
        num_classes: 类别数
        ignore_index: 忽略的索引
        loss_type: 损失函数类型
            - 'official': TransUNet官方损失 (0.5*CE + 0.5*Dice, 无权重)
            - 'improved': 改进损失 (0.5*Dice + 0.5*Focal, 有权重)
    
    Returns:
        total_loss: 总损失
    """
    # 处理target维度
    if target.dim() == 3:
        target_ce = target.clone()  # 用于CE Loss [B, H, W]
        target = target.unsqueeze(1)  # 用于Dice/Focal Loss [B, 1, H, W]
    elif target.dim() == 4:
        target_ce = target.squeeze(1)  # [B, 1, H, W] -> [B, H, W]
    else:
        target_ce = target
    
    # 确保 target 在有效范围内
    target[target == ignore_index] = 0
    target = torch.clamp(target, 0, num_classes - 1)
    target_ce[target_ce == ignore_index] = 0
    target_ce = torch.clamp(target_ce, 0, num_classes - 1)
    
    # 获取模型输出
    x = inputs['out']  # 主输出
    if x.shape[2:] != target.shape[2:]:
        x = F.interpolate(x, size=target.shape[2:], mode='bilinear', align_corners=False)
    
    if loss_type == 'official':
        # ========== TransUNet官方损失函数 ==========
        # 0.5 * CrossEntropyLoss + 0.5 * DiceLoss（无权重）
        ce_loss = CrossEntropyLoss()
        dice_loss = DiceLoss(include_background=False, to_onehot_y=True, softmax=True)
        
        loss_ce = ce_loss(x, target_ce.long())
        loss_dice = dice_loss(x, target)
        
        total_loss = 0.5 * loss_ce + 0.5 * loss_dice
        
        return total_loss
    
    else:
        # ========== 改进的损失函数 ==========
        # 0.5 * DiceLoss + 0.5 * FocalLoss（带权重）
        if loss_weight is not None:
            loss_weight = loss_weight.to(target.device)
        
        dice_loss = DiceLoss(include_background=False, to_onehot_y=True, softmax=True)
        focal_loss = FocalLoss(weight=loss_weight, gamma=2.0, to_onehot_y=True)
        
        loss_d = dice_loss(x, target)
        loss_f = focal_loss(x, target)
        
        total_loss = 0.5 * loss_d + 0.5 * loss_f
        
        return total_loss




def evaluate(model, data_loader, device, num_classes):
    model.eval()
    confmat = utils.ConfusionMatrix(num_classes)
    dice = utils.DiceCoefficient(num_classes=num_classes, ignore_index=255)
    # f1 = utils.F1Score(num_classes=num_classes, ignore_index=255)  # 初始化F1评价指标计算器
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


def train_one_epoch(model, optimizer, data_loader, device, epoch, num_classes,
                   lr_scheduler=None, print_freq=10, scaler=None, auto_weight=None, loss_type='improved'):
    """
    训练一个epoch
    
    Args:
        loss_type: 损失函数类型
            - 'official': TransUNet官方损失 (0.5*CE + 0.5*Dice, 无权重)
            - 'improved': 改进损失 (0.5*Dice + 0.5*Focal, 有权重)
    """
    model.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = f'Epoch: [{epoch}]'

    for images, targets in metric_logger.log_every(data_loader, print_freq, header):
        images = images.to(device)
        targets = targets.to(device)

        with torch.amp.autocast('cuda', enabled=scaler is not None):
            outputs = model(images)
            
            if loss_type == 'official':
                # TransUNet官方：无权重
                loss = criterion(outputs, targets, loss_weight=None, num_classes=num_classes, loss_type='official')
            else:
                # 改进版：有权重
                loss = criterion(outputs, targets, loss_weight=auto_weight, num_classes=num_classes, loss_type='improved')

        # 反向传播
        optimizer.zero_grad()
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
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
