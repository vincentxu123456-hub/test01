import re
import numpy as np
import torch
import os
import random

from PIL import Image


# 实现一个同一设置随机数种子的函数，消除随机性
def seed_everything(seed):
    # 设置随机数种子
    random.seed(seed)
    # python自带随机数种子
    os.environ['PYTHONHASHSEED'] = str(seed)
    # numpy随机数种子
    np.random.seed(seed)
    # pytorch中随机数种子
    torch.manual_seed(seed) #   cpu运行
    torch.cuda.manual_seed(seed)  # cuda运行
    torch.backends.cudnn.deterministic = True # 确保cudnn，深度神经网络加速器，
    torch.backends.cudnn.benchmark = False #

# 实现对图像数据的排序
def sorted_alphanum(img_names):
    convert = lambda str:int(str) if str.isdigit() else str.lower() # 转换其
    alphanum_key = lambda name : [ convert(x) for x in re.split(r'([0-9]+)', name) ]
    return sorted(img_names, key = alphanum_key)


if __name__ == '__main__':
    imgs = os.listdir('../../../Teacher/image_processing/common/dataset')
    imgs = sorted_alphanum(imgs)
    print(type(imgs))