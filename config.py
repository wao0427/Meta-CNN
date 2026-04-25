"""
配置文件
"""

# 数据路径
TRAIN_DATA_DIR = '/home/yantao/work2025/Meta-CNN/datasets/TrainDB'
TEST_DATA_DIR = '/home/yantao/work2025/Meta-CNN/datasets/TestDB'

# 训练参数
IMG_SIZE = 352
BATCH_SIZE = 8
EPOCHS = 200
LR = 1e-4
WEIGHT_DECAY = 1e-4
LAMBDA_B = 1.0  # 边界损失权重

# 模型参数
BACKBONE = 'res2net50'  # 'resnet34' | 'resnet50' | 'res2net50'
RES2NET_BASE_WIDTH = 26
RES2NET_SCALE = 4
RES2NET_WEIGHTS = '/home/yantao/work2025/Meta-CNN/res2net50_v1b_26w_4s-3cf99910.pth'
EMBED_DIM = 256
NUM_HEADS = 4
NUM_PROTOTYPES = 16

# 其他
NUM_WORKERS = 4
DEVICE = 'cuda'
SAVE_DIR = './checkpoints'
RESULTS_DIR = './results'

