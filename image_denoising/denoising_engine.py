import torch
from tqdm import tqdm

# 训练一个轮次
def train_one_epoch(model, train_loader,loss_fn,optimizer, device):
    # 训练
    model.train()
    total_loss = 0
    for noise_img,image in train_loader:
        imput = noise_img.to(device)
        target = image.to(device)
        # 前向传播
        output = model(imput)
        # 计算损失
        loss = loss_fn(output, target)
        # 更新参数
        optimizer.step()
        # 梯度清0
        optimizer.zero_grad()

        total_loss += loss.item()
    # 本轮训练结束，返回平均损失
    return total_loss / len(train_loader)
# 验证一个轮次
def valid_one_epoch(model, valid_loader, loss_fn, device):
    # 验证
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for noise_img, image in valid_loader:
            imput = noise_img.to(device)
            target = image.to(device)
            # 前向传播
            output = model(imput)
            # 计算损失
            loss = loss_fn(output, target)
            # 累加损失
            total_loss += loss.item()
    # 本轮训练结束，返回平均损失
    return total_loss / len(valid_loader)

# 测试环节
def test_epoch(model, test_loader, loss_fn, device):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for noise_img, image in tqdm(test_loader,desc="Test"): # tqdm作为一个进度条工具
            imput = noise_img.to(device)
            target = image.to(device)
            # 前向传播
            output = model(imput)
            # 计算损失
            loss = loss_fn(output, target)

            total_loss += loss.item()
    # 本轮训练结束，返回平均损失
    return total_loss / len(test_loader)