import torch
import torch.nn.functional as F
from torch import nn
from monai.losses import DiceLoss, FocalLoss
import train_utils.distributed_utils as utils

def criterion(inputs, target, loss_weight=None, num_classes: int = 2, ignore_index: int = 255):
    if target.dim() == 3:
        target = target.unsqueeze(1)  # [B, H, W] -> [B, 1, H, W]

    # 确保 target 在有效范围内
    target = torch.clamp(target, 0, num_classes - 1)
    target[target == ignore_index] = 0

    # 确保 loss_weight 在正确的设备上
    if loss_weight is not None:
        loss_weight = loss_weight.to(target.device)
        # 检查权重是否有效
        if torch.isnan(loss_weight).any() or torch.isinf(loss_weight).any():
            loss_weight = None

    dice_loss = DiceLoss(include_background=False, to_onehot_y=True, softmax=True)
    focal_loss = FocalLoss(weight=loss_weight, gamma=2.0, to_onehot_y=True)

    # 直接计算并返回标量损失
    x = inputs['out']  # 主输出
    if x.shape[2:] != target.shape[2:]:
        x = F.interpolate(x, size=target.shape[2:], mode='bilinear', align_corners=False)

    total_loss = 0.5 * dice_loss(x, target) + 0.5 * focal_loss(x, target)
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
                   lr_scheduler=None, print_freq=10, scaler=None, auto_weight=None):
    model.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = f'Epoch: [{epoch}]'

    for images, targets in metric_logger.log_every(data_loader, print_freq, header):
        images = images.to(device)
        targets = targets.to(device)

        with torch.amp.autocast('cuda', enabled=scaler is not None):

            outputs = model(images)
            loss = criterion(outputs, targets, loss_weight=auto_weight)  # 直接获取标量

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
# def train_one_epoch(model, optimizer, data_loader, device, epoch, num_classes,
#                     lr_scheduler=None, print_freq=10, scaler=None, auto_weight=None,
#                     accumulation_steps=6):  # 新增参数：梯度累积步数
#     """
#     带梯度累积的训练函数
#
#     Args:
#         accumulation_steps: 梯度累积步数，默认8
#                            实际batch_size = batch_size * accumulation_steps
#                            例如：batch_size=2, accumulation_steps=8 → 等效batch_size=16
#     """
#     model.train()
#     metric_logger = utils.MetricLogger(delimiter="  ")
#     metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
#     header = f'Epoch: [{epoch}]'
#
#     # 初始化梯度
#     optimizer.zero_grad()
#
#     for step, (images, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
#         images = images.to(device)
#         targets = targets.to(device)
#
#         with torch.amp.autocast('cuda', enabled=scaler is not None):
#             outputs = model(images)
#             loss = criterion(outputs, targets, loss_weight=auto_weight)
#
#             # 关键：将损失除以累积步数
#             loss = loss / accumulation_steps
#
#         # 反向传播（累积梯度）
#         if scaler is not None:
#             scaler.scale(loss).backward()
#         else:
#             loss.backward()
#
#         # 每accumulation_steps步更新一次参数
#         if (step + 1) % accumulation_steps == 0:
#             if scaler is not None:
#                 # 梯度裁剪（防止梯度爆炸）
#                 scaler.unscale_(optimizer)
#                 torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#
#                 scaler.step(optimizer)
#                 scaler.update()
#             else:
#                 torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#                 optimizer.step()
#
#             optimizer.zero_grad()
#
#             # 学习率调度器也在这里更新
#             if lr_scheduler is not None:
#                 lr_scheduler.step()
#
#         # 记录指标（注意：这里记录的是缩放后的loss）
#         metric_logger.update(loss=loss.item() * accumulation_steps, lr=optimizer.param_groups[0]["lr"])
#
#     # 处理最后不足accumulation_steps的batch
#     if (step + 1) % accumulation_steps != 0:
#         if scaler is not None:
#             scaler.unscale_(optimizer)
#             torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#             scaler.step(optimizer)
#             scaler.update()
#         else:
#             torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#             optimizer.step()
#         optimizer.zero_grad()
#
#     return metric_logger.meters["loss"].global_avg, optimizer.param_groups[0]["lr"]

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
