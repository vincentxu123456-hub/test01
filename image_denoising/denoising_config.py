# 数据预处理
IMG_PATH = '../../../Teacher/image_processing/common/dataset'
IMG_H = 64
IMG_W = 64

# 随机性相关配置
SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
NOISE_FACTOR = 0.5

# 超参数
LEARNING_RATE = 0.0001
TRAIN_BATCH_SIZE = 32
VAL_BATCH_SIZE = 32
TEST_BATCH_SIZE = 32
EPOCHS = 10

# 项目配置
PACKAGE_NAME = 'image_denoising'
DENOISER_MODEL_NAME = 'denoising_model'