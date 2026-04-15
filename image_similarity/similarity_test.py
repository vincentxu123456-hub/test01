import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from common.utils import *
from image_similarity.similarity_data import *
from similarity_config import *
from similarity_model import *
from similarity_embeddings import *

if __name__ == '__main__':
    # 1 创建数据集
    _,_,test_dataset = create_datasets()
    print('test_dataset is already')

    # 2 从测试集中获取一张新图片
    image,_ = test_dataset[110]
    print(image.shape)

    # 3 加载模型
    model = ConvEncoder()
    state_dict = torch.load(ENCODER_MODEL_NAME)
    model.load_state_dict(state_dict)
    print('model loaded')

    # 4 获取chroma集合
    collection = get_embeddings_collection(model)
    print(collection.peek(5))

    # 5 测试，得到相似图片id
    similar_image_ids = search_similar_img_ids(collection,image,img_cnt=5)
    print(f'similar_image_ids is {similar_image_ids}')

    # 6 画图
    fig, ax = plt.subplots(2,5,figsize=(20,5))
    image = image.permute(1,2,0).cpu().numpy()
    ax[0,2].imshow(image)
    for i in range(len(similar_image_ids)):
        # 拼接文件名
        image_name = str(similar_image_ids[i])+'.jpg'
        # 读取图片
        image_path = os.path.join(IMG_PATH,image_name)
        image = Image.open(image_path).convert('RGB')
        # 画图显示
        ax[1,i].imshow(image)
    for a in ax.flat:
        a.axis('off')
    plt.show()


