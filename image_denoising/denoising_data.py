import os
import torch
from PIL import Image
from torch.utils.data import Dataset, random_split
from common.utils import *
from torchvision import transforms as T
from denoising_config import *

# 定义一个数据及类，继承Dataset
class NoiseImageDataset(Dataset):
    """
    该类用于获取文件夹中所有图片文件，并输出正常图片跟噪声图片
    """
    # 初始化
    def __init__(self, image_dir, transform=None):
        self.image_dir = image_dir #
        self.transform = transform
        self.image_names = sorted_alphanum(os.listdir(image_dir))

    # 获取数据长度
    def __len__(self):
        return len(self.image_names)

    # 根据索引号获取元素
    def __getitem__(self, idx):
        # 1 构建图片的完整路径：拼接文件夹路径和文件名（如./dataset/images/img1.jpg）,后面self.image_names[idx]代表只有一个值
        image_path = os.path.join(self.image_dir, self.image_names[idx])
        # 2 打开图片,Image.open() 本质上一次只能打开「一个图片文件」（单张普通图片、或包含多帧的动图文件）
        image = Image.open(image_path).convert('RGB')
        # 3 应用转换操作，得到Tensor
        if self.transform is not None:
            image_tensor = self.transform(image)
        else:
            raise ValueError('transform must be defined')
        # 4 加入噪声，得到模型真正输入
        img_noise_tensor = image_tensor + torch.randn_like(image_tensor) * NOISE_FACTOR
        # 将图像数字范围限制在（0,1）
        img_noise_tensor = torch.clamp(img_noise_tensor, 0, 1)
        return img_noise_tensor, image_tensor


def create_datasets():
    # 定义图像转换操作（调整大小，转为Tensor）
    transform = T.Compose([
        T.Resize((IMG_H, IMG_H)),
        T.ToTensor(),
    ])
    # 创建数据集
    dataset = NoiseImageDataset(IMG_PATH, transform=transform)

    # 划分数据集跟
    train_dataset,val_dataset,test_dataset = random_split(dataset,[TRAIN_RATIO,VAL_RATIO,TEST_RATIO])
    return train_dataset,val_dataset,test_dataset


if __name__ == '__main__':
    # dataset = NoiseImageDataset(IMG_PATH)
    # print(dataset.image_names)
    train_dataset,val_dataset,test_dataset = create_datasets()
    print(f'Train dataset size: {len(train_dataset)},val dataset size: {len(val_dataset)},test dataset size: {len(test_dataset)}')