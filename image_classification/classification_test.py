from common.utils import *
from image_classification.classification_data import *
from torch.utils.data import DataLoader
from image_classification.classification_model import *
import matplotlib.pyplot as plt
from classification_engine import *


def predict(model, test_loader, device):
    data_iter = iter(test_loader)
    images, labels = next(data_iter)

    with torch.no_grad():
        inputs = images.to(device)
        outputs = model(inputs)
    predict_labels = torch.argmax(outputs, dim=-1).cpu().numpy()
    print(predict_labels.shape)

    images = images.permute(0, 2, 3, 1).numpy()
    print(images.shape)

    # 对比显示预测结果
    # fig, axes = plt.subplots(1, 10, figsize=(25, 4), sharex=True, sharey=True)
    # for i in range(10):
    #     axes[i].imshow(images[i])
    #     axes[i].axis('off')
    #     # 真实标签
    #     print(f"{i + 1}-label: {labels[i]}")
    #     # 预测标签
    #     pred_class = classification_names[pred_labels[i]]
    #     print(f"{i + 1}-pred: {pred_labels[i]}, 分类：{pred_class}")
    #     print()
    # plt.show()
if __name__ == '__main__':
    seed_everything(42)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    _,test_dataset = create_datasets()
    print('数据集创建成功')


    test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    print('加载器创建成功')

    model = Classifier().to(device)
    state_dict = torch.load(CLASSIFIER_MODEL_NAME)
    model.load_state_dict(state_dict)
    print('model loaded')

    predict(model, test_dataloader, device)
    acc = test(model, test_dataloader, device)
    print('test acc:', acc)