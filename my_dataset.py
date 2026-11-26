#
# import os
# import torch
# import numpy as np
# from PIL import Image
# import cv2
# from torch.utils.data import Dataset
#
# class DUTSDataset(Dataset):
#     def __init__(self, root: str, train: bool = True, transforms=None):
#         self.class_colors = {
#             'm': [255, 0, 0],  # 红色
#             # 'm': [0, 255, 0],  # 绿色
#             'l': [0, 0, 255],  # 蓝色
#             'background': [255, 255, 255]  # 白色
#         }
#
#         if train:
#             self.image_dir = os.path.join(root, "DUTS-TR/DUTS-TR-Image")
#             self.mask_dir = os.path.join(root, "DUTS-TR/DUTS-TR-Mask")
#         else:
#             self.image_dir = os.path.join(root, "DUTS-TE/DUTS-TE-Image")
#             self.mask_dir = os.path.join(root, "DUTS-TE/DUTS-TE-Mask")
#
#         self.image_paths = sorted([
#             os.path.join(self.image_dir, f)
#             for f in os.listdir(self.image_dir)
#             if f.endswith('.jpg')
#         ])
#         self.mask_paths = sorted([
#             os.path.join(self.mask_dir, f.replace('.jpg', '.png'))
#             for f in os.listdir(self.image_dir)
#         ])
#
#         self.transforms = transforms
#         self.num_classes = len(self.class_colors)
#
#     def __len__(self):
#         return len(self.image_paths)
#
#     def __getitem__(self, idx):
#         # 读取图像和mask并转换为RGB
#         image = cv2.cvtColor(cv2.imread(self.image_paths[idx]), cv2.COLOR_BGR2RGB)
#         mask = cv2.cvtColor(cv2.imread(self.mask_paths[idx]), cv2.COLOR_BGR2RGB)
#
#         # 将彩色mask转换为类别索引
#         class_mask = np.zeros(mask.shape[:2], dtype=np.uint8)
#         for class_idx, (_, color) in enumerate(self.class_colors.items()):
#             class_mask[np.all(mask == color, axis=-1)] = class_idx
#
#         # 转换为PIL图像格式（兼容torchvision变换）
#         image_pil = Image.fromarray(image)
#         mask_pil = Image.fromarray(class_mask.astype(np.uint8))
#
#         if self.transforms:
#             # 修改后（正确写法）
#             augmented = self.transforms(image_pil, mask_pil)
#             image, class_mask = augmented  # 正确：解包元组
#         else:
#             # 若无变换则转换为tensor
#             image = torch.from_numpy(image).permute(2, 0, 1).float()
#             class_mask = torch.from_numpy(class_mask)
#         # print(f"Class mask shape: {class_mask.shape}")  # 调试用，之后应删除
#
#         return image, class_mask.long()
#
#     @staticmethod
#     def collate_fn(batch):
#         images, targets = list(zip(*batch))
#         batched_imgs = cat_list(images, fill_value=0)
#         batched_targets = cat_list(targets, fill_value=0)
#         return batched_imgs, batched_targets
#
# def cat_list(images, fill_value=0):
#     max_size = tuple(max(s) for s in zip(*[img.shape for img in images]))
#     batch_shape = (len(images),) + max_size
#     batched_imgs = images[0].new(*batch_shape).fill_(fill_value)
#     for img, pad_img in zip(images, batched_imgs):
#         pad_img[..., :img.shape[-2], :img.shape[-1]].copy_(img)
#     return batched_imgs
#
# if __name__ == '__main__':
#     dataset = DUTSDataset(r"C:\Users\xllh\Desktop\feng_json_22\feng_json_22")
#     img, mask = dataset[0]
#     print(np.unique(mask))  # 应输出各类别索引值
#     train_dataset = DUTSDataset(r"C:\Users\xllh\Desktop\feng_json_22\feng_json_22", train=True)
#     print(len(train_dataset))
#
#     val_dataset = DUTSDataset(r"C:\Users\xllh\Desktop\feng_json_22\feng_json_22", train=False)
#     print(len(val_dataset))
#
#     i, t = train_dataset[0]


import os
from PIL import Image
import cv2
import torch.utils.data as data
import numpy as np
import torch

class DUTSDataset(data.Dataset):
    def __init__(self, root: str, train: bool = True, transforms=None):
        assert os.path.exists(root), f"'{root}' does not exist."
        if train:
            self.image_root = os.path.join(root,r"DUTS-TR/DUTS-TR-Image")
            self.mask_root = os.path.join(root,r"DUTS-TR/DUTS-TR-Mask")
        else:
            self.image_root = os.path.join(root, r"DUTS-TE/DUTS-TE-Image")
            self.mask_root = os.path.join(root, r"DUTS-TE/DUTS-TE-Mask")
        assert os.path.exists(self.image_root), f"path '{self.image_root}' does not exist."
        assert os.path.exists(self.mask_root), f"path '{self.mask_root}' does not exist."

        image_names = [p for p in os.listdir(self.image_root) if p.endswith(".jpg")]
        mask_names = [p for p in os.listdir(self.mask_root) if p.endswith(".png")]
        assert len(image_names) > 0, f"not find any images in {self.image_root}."

        # check images and mask
        re_mask_names = []
        for p in image_names:
            mask_name = p.replace(".jpg", ".png")
            assert mask_name in mask_names, f"{p} has no corresponding mask."
            re_mask_names.append(mask_name)
        mask_names = re_mask_names

        self.images_path = [os.path.join(self.image_root, n) for n in image_names]
        self.masks_path = [os.path.join(self.mask_root, n) for n in mask_names]

        self.transforms = transforms
        # print(self.image_root)
        # print(os.listdir(self.image_root))
    def __getitem__(self, idx):
        # 读取图像并转换为RGB
        image = cv2.imread(self.images_path[idx], cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 读取标签并二值化
        target = cv2.imread(self.masks_path[idx], cv2.IMREAD_GRAYSCALE)
        target = (target > 0).astype(np.uint8)
        
        # 转换为PIL.Image格式
        image = Image.fromarray(image)
        target = Image.fromarray(target)
        
        # 应用变换（如果有）
        if self.transforms:
            image, target = self.transforms(image, target)
        
        # # 更新调试输出
        # if torch.is_tensor(image):
        #     print(f"[Dataset Debug] Image shape: {image.shape}, Target shape: {target.shape}")
        
        return image, target
        # print(type(images))  # 应输出 <class 'PIL.Image.Image'>
        # print(type(mask))  # 应输出 <class 'PIL.Image.Image'>

    def __len__(self):
        return len(self.images_path)

    @staticmethod
    def collate_fn(batch):
        images, targets = list(zip(*batch))
        batched_imgs = cat_list(images, fill_value=0)
        batched_targets = cat_list(targets, fill_value=0)

        return batched_imgs, batched_targets


def cat_list(images, fill_value=0):
    max_size = tuple(max(s) for s in zip(*[img.shape for img in images]))
    batch_shape = (len(images),) + max_size
    batched_imgs = images[0].new(*batch_shape).fill_(fill_value)
    for img, pad_img in zip(images, batched_imgs):
        pad_img[..., :img.shape[-2], :img.shape[-1]].copy_(img)
    return batched_imgs


if __name__ == '__main__':
    train_dataset = DUTSDataset(r"/home/cl/xiele_shuixia/a", train=True)
    print(len(train_dataset))

    val_dataset = DUTSDataset(r"/home/cl/xiele_shuixia/a", train=False)
    print(len(val_dataset))

    i, t = train_dataset[0]

