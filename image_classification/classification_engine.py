from tqdm import tqdm
import torch
from image_classification.classification_config import *


def train_one_epoch(model, train_loader,loss_fn, optimizer, device):
    model.train()
    train_loss = 0
    for epoch,(X,y) in tqdm(enumerate(train_loader)):
        input = X.to(device)
        target = y.to(device)
        # 前向传播
        output = model(input)
        # 计算损失
        loss = loss_fn(output, target)
        # 反向传播
        loss.backward()
        # 更新参数
        optimizer.step()
        # 梯度清零
        optimizer.zero_grad()
        # 计算本轮损失
        train_loss += loss.item()
    # 计算平均损失
    return train_loss / len(train_loader)

def test(model, test_loader, device):
    model.eval()
    total_num = 0
    test_acc_num = 0
    with torch.no_grad():
        for X,y in test_loader:
            input = X.to(device)
            target = y.to(device)
            output = model(input)
            test_acc_num += output.argmax(-1).eq(target).sum().item()
            total_num += input.size(0)
    return test_acc_num / total_num

