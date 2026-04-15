# 数据预处理
import torch

IMG_PATH = '../../../Teacher/image_processing/common/dataset'
IMG_H = 64
IMG_W = 64

# 随机性相关配置
SEED = 42
TRAIN_RATIO = 0.75
TEST_RATIO = 0.25


# 超参数
LEARNING_RATE = 0.001
TRAIN_BATCH_SIZE = 32
TEST_BATCH_SIZE = 32
EPOCHS = 5

# 项目配置
PACKAGE_NAME = 'image_classification'
CLASSIFIER_MODEL_NAME = 'classifier_model'

# 数据路径
MAIN_DIR = '../../../Teacher/image_processing/common/dataset'
LABEL_PATH = '../common/csv/fashion-labels.csv'

# 设备
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
