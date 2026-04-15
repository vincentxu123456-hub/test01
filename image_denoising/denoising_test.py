import torch
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader
from common.utils import *
from denoising_config import *
from denoising_data import *
from image_denoising.denoising_engine import test_epoch
from image_denoising.denoising_model import ConvDenoiser


# 创建一个测试方法


def test_new_data(model,test_loader,device):
    # 1 取一个批次的数据
    data_iter = iter(test_loader)
    noisy_images,images = next(data_iter)

    # 2 推理预测
    with torch.no_grad():
        inputs = noisy_images.to(device)
        outputs = model(inputs)

    # 3 转成ndarray方便画图
    image_numpy = images.permute(0,2,3,1).data.cpu().numpy()
    noisy_image_numpy = noisy_images.permute(0,2,3,1).data.cpu().numpy()
    denoised_images_numpy = outputs.permute(0,2,3,1).data.cpu().numpy()

    # 画图
    fig,axes = plt.subplots(3,10,figsize=(25,4),sharex=True,sharey=True)
    for ax_row,imgs in zip(axes,[image_numpy,noisy_image_numpy,denoised_images_numpy]):
        for ax,img in zip(ax_row,imgs):
            ax.imshow(img)
            ax.set_axis_off()
    plt.show()

if __name__ == '__main__':
    seed_everything(SEED)

    # 1 定义设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 2 创建数据集
    _,_,test_dataset = create_datasets()

    # 3 创建数据加载器
    test_loader = DataLoader(test_dataset,batch_size=TEST_BATCH_SIZE)

    # 4 加载模型
    model = ConvDenoiser().to(device)
    state_dict = torch.load(DENOISER_MODEL_NAME)
    model.load_state_dict(state_dict)
    print('===============Model loaded===============')

    # 5 定义损失
    loss_fn = torch.nn.MSELoss()

    # 6 测试
    # 6.1 准备数据
    # test_new_data(model,test_loader,device)
    # test_loss = test_epoch(model,test_loader,loss_fn,device)
    test_loss = test_epoch(model,test_loader,loss_fn,device)

    print('test loss:',test_loss)