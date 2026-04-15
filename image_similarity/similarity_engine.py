import torch
from tqdm import tqdm

# 训练一个轮次
def train_one_epoch(encoder,decoder,train_loader,loss_fn,optimizer, device):
    encoder.train()
    decoder.train()
    total_loss = 0
    total_num = 0
    for input,target in train_loader:
        input = input.to(device)
        target = target.to(device)
        # 前向传播
        embeddings = encoder(input)
        outputs = decoder(embeddings)
        # 计算损失
        loss = loss_fn(outputs, target)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total_loss += loss.item()*input.shape[0]
        total_num += input.shape[0]
    # 计算平均损失
    return total_loss/total_num

def validate(encoder,decoder,val_loader,loss_fn,device):
    encoder.eval()
    decoder.eval()
    total_loss = 0
    total_num = 0
    with torch.no_grad():
        for input,target in val_loader:
            input = input.to(device)
            target = target.to(device)
            embeddings = encoder(input)
            outputs = decoder(embeddings)
            loss = loss_fn(outputs, target)
            total_loss += loss.item()*input.shape[0]
            total_num += input.shape[0]
    return total_loss/total_num

def evaluate(encoder,decoder,test_loader,loss_fn,device):
    encoder.eval()
    decoder.eval()
    total_loss = 0
    total_num = 0
    with torch.no_grad():
        for input,target in test_loader:
            input = input.to(device)
            target = target.to(device)
            embeddings = encoder(input)
            outputs = decoder(embeddings)
            loss = loss_fn(outputs, target)
            total_loss += loss.item()*input.shape[0]
            total_num += input.shape[0]
    return total_loss/total_num