import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from common.utils import *
from similarity_config import *
from similarity_data import create_datasets
from similarity_model import ConvDecoder, ConvEncoder
from similarity_engine import train_one_epoch, validate
from tqdm import tqdm



if __name__ == '__main__':
    seed_everything(SEED)
    # 1 定义设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 2 创建数据集
    train_dataset, val_dataset, _ = create_datasets()
    print('===========数据集创建成功==========')
    # 3 创建加载器
    train_loader = DataLoader(train_dataset,batch_size=TRAIN_BATCH_SIZE,shuffle=True,drop_last=True)
    val_loader = DataLoader(val_dataset,batch_size=VAL_BATCH_SIZE)
    print('===========加载器创建成功==========')
    # 4 创建模型
    encoder = ConvEncoder().to(device)
    decoder = ConvDecoder().to(device)
    # 5 损失函数
    loss_fn = nn.MSELoss()
    # 6 优化器
    parameters = list(encoder.parameters()) + list(decoder.parameters())
    optimizer = optim.AdamW(parameters, lr=LEARNING_RATE)
    # 7 训练核心流程
    print('==========开始训练==========')
    min_val_loss = float('inf')
    for epoch in tqdm(range(EPOCHS)):
        train_loss = train_one_epoch(encoder, decoder,train_loader, loss_fn, optimizer,device)
        val_loss = validate(encoder, decoder, val_loader, loss_fn, device)
        print(f'epoch:{epoch}, train_loss:{train_loss}, val_loss:{val_loss}')
        if val_loss < min_val_loss:
            print('save model')
            min_val_loss = val_loss
            torch.save(encoder.state_dict(), ENCODER_MODEL_NAME)
            torch.save(decoder.state_dict(), DECODER_MODEL_NAME)
        else:
            print('not save model')
    print('==========训练结束==========')
