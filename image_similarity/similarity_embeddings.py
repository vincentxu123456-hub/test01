
from PIL import Image
import os
import re
import torchvision.transforms as T
import torch
import numpy as np
from tqdm import tqdm

from image_similarity.similarity_model import *
from image_similarity.similarity_config import *
from common.utils import *
import chromadb
from chromadb import Documents,EmbeddingFunction,Embeddings
from math import ceil

def get_id2image(main_dir,transform):
    # 对所有图片按照顺序进行排序,并生成一个列表
    all_images = sorted_alphanum(os.listdir(main_dir))
    id2images = {} # 创建字典用于储存key,value，key是chroma中ids，字符串形式，values是图片的ndarray
    # for循环每张图片传入向量数据库
    with tqdm(total=len(all_images)) as pbar:
        for i,img in enumerate(all_images):
            # 拼接生成图片路径
            img_loc = os.path.join(main_dir,img)
            # 使用PIL下Image的open方法打开图片对象
            image = Image.open(img_loc).convert('RGB')
            # 将图片转化为标准格式
            tensor_image = transform(image)
            # 为符合chroma中ids的数据形式为字符串
            id2images[str(i)] = tensor_image.numpy()
            # 更新进度条
            pbar.update(1)
    return id2images

# 自定义嵌入模型
class MyEmbeddingFunction(EmbeddingFunction):
    def __init__(self,model):
        self.model = model
        model.to('cpu')
    def __call__(self,input:Documents):
        with torch.no_grad():# 不进行梯度计算，由于该模型仅做自编码
            # 为了统一输入数据的格式，确保 input（Documents 类型）能被 PyTorch 张量正确接收，同时规避不同数据类型 / 结构的兼容性问题。
            return self.model(torch.tensor(np.array(input))).squeeze(0).numpy()

# 将图片写入向量数据库，读取图片，写成向量传入chroma
def create_embeddings(encoder):
    """
    将图片嵌入向量写入数据库
    :param encoder: 嵌入模型
    :return: None
    """
    transform = T.Compose([
        T.Resize((IMG_H,IMG_W)),
    ])
    print('正在加载图片')
    id2imgs = get_id2image('IMAGE_PATH',transform)
    ids = list(id2imgs.keys())
    imgs = list(id2imgs.values())
    print('图片加载完毕')
    print('正在向嵌入数据库中写入向量')
    chroma_client = chromadb.PersistentClient(CHROMA_BACKEND_PATH)
    collection = chroma_client.get_or_create_collection(
        name='image_similarity',
        embedding_function=MyEmbeddingFunction(encoder)
    )
    insert_batch_size = 5000
    for i in range(ceil(len(imgs)/insert_batch_size)):
        collection.upsert(
            ids=ids[i*insert_batch_size:min(len(ids),(i+1)*insert_batch_size)],
            images=imgs[i*insert_batch_size:min(len(ids),(i+1)*insert_batch_size)],
        )
    print('向量写入完成')

# 获取向量数据库集合
def get_embeddings_collection(encoder):
    """
    :param encoder:编码器
    :return: 嵌入向量集合
    """
    chroma_client = chromadb.PersistentClient(CHROMA_BACKEND_PATH)
    return chroma_client.get_or_create_collection(
        name='image_similarity',
        embedding_function=MyEmbeddingFunction(encoder)
    )

def search_similar_img_ids(collection,image_tensor,img_cnt):
    """
    :param collection: 传入的集合
    :param image_tensor: 传入测试图片的张量
    :param img_cnt: 返回相似图片的数目
    :return: 返回相似图片
    """
    result = collection.query(
        query_images=[image_tensor.numpy()], # 为什么要转成一个列表？
        n_results = img_cnt,
    )
    ids = [int(id) for id in result['ids'][0]]
    return ids



if __name__ == '__main__':
    print('正在加载嵌入模型')
    encoder = ConvEncoder() # 初始化编码器
    encoder.load_state_dict(
        torch.load(
            os.path.join(
                '..',PACKAGE_NAME,ENCODER_MODEL_NAME
            )
        )
    )
    print('嵌入模型加载完毕')

    collection = get_embeddings_collection(encoder)
    print(collection.peek())

    transform = T.Compose([
        T.Resize((IMG_H,IMG_W)),
        T.ToTensor()
    ])
    test_img_path = os.path.join(IMG_PATH,'6582.jpg')
    test_img = Image.open(test_img_path).convert('RGB')
    test_img_tensor = transform(test_img)
    ids = search_similar_img_ids(collection,test_img_tensor,5)
    print('正在查询结果。。。')
    print(ids)