import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from denoising_model import *

from common.utils import *
from denoising_config import *
from denoising_data import *
from image_denoising.denoising_engine import *

if __name__ == '__main__':
    # 固定随机数种子
    seed_everything(SEED)

    # 1 定义设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 2 创建数据集
    train_dataset,val_dataset,_ = create_datasets()
    print('================数据集创建完成================')

    # 3 创建加载器
    train_loader = DataLoader(train_dataset,batch_size = TRAIN_BATCH_SIZE,shuffle = True,drop_last = True)
    val_loader = DataLoader(val_dataset,batch_size = VAL_BATCH_SIZE)
    print('================加载器创建完成================')

    # 4 创建模型
    model = ConvDenoiser().to(device)

    # 5 创建损失函数
    loss_fn = torch.nn.MSELoss()

    # 6 创建优化器
    optimizer = torch.optim.Adam(model.parameters(), lr = LEARNING_RATE)

    # 7 训练核心流程
    print('================训 练 开 始================')
    min_val_loss = float('inf')
    for epoch in tqdm(range(EPOCHS)):
        # 训练
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer,device)
        #  验证
        val_loss = valid_one_epoch(model, val_loader, loss_fn, device)

        if val_loss < min_val_loss:
            print('验证损失减少，保存模型')
            min_val_loss = val_loss
            torch.save(model.state_dict(), DENOISER_MODEL_NAME)
        else:
            print('验证集损失没有减小，不保存模型')

    print('================训 练 结 束================')