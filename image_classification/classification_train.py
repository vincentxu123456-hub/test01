from torch.utils.data import DataLoader
from classification_model import *
from common.utils import *
from image_classification.classification_config import *
from torch.optim import *
from classification_data import *
from classification_engine import *
if __name__ == '__main__':
    # 固定随机数种子
    seed_everything(42)
    # 定义设备
    device = DEVICE
    # 创建数据集
    train_dataset,test_dataset = create_datasets()
    # 创建数据加载器
    train_loader = DataLoader(train_dataset,batch_size=TRAIN_BATCH_SIZE,shuffle=True,drop_last=True)
    test_loader = DataLoader(test_dataset,batch_size=TEST_BATCH_SIZE)
    # 创建模型
    model = Classifier().to(device)
    # 创建损失函数
    loss_fn = torch.nn.CrossEntropyLoss()
    # 创建优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # 训练核心流程
    for epoch in range(EPOCHS):
        model.train()
        train_loss = train_one_epoch(model,train_loader,loss_fn,optimizer,device)

    # 保存模型
    torch.save(model.state_dict(),CLASSIFIER_MODEL_NAME)
    