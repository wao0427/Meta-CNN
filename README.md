# Mate-CNN++：EACG + SGB + AFRAD 的高效息肉分割网络

本项目实现了新版 **Mate-CNN++**：以 Res2Net-50 为默认 backbone，结合
高效非对称跨尺度引导（EACG）、语义引导边界分支（SGB）与自适应融合反向注意力解码器（AFRAD），并配合结构感知损失（wBCE+wIoU）显著提升小息肉与复杂边界的召回与鲁棒性。

## 项目结构

```
Meta-CNN/
├── models/              # 模型定义
│   ├── __init__.py
│   ├── mate_cnn.py      # 主网络
│   ├── mateformer.py    # MateFormer模块
│   ├── decoder.py       # 解码器
│   ├── boundary_head.py # 边界头
│   ├── encoder.py       # ResNet编码器
│   └── utils.py         # 工具函数
├── losses/              # 损失函数
│   ├── __init__.py
│   └── seg_boundary_loss.py
├── datasets/            # 数据集
│   └── polyp_dataset.py
├── utils/               # 工具函数
│   ├── __init__.py
│   └── metrics.py       # 评估指标
├── train.py             # 训练脚本
├── test.py              # 测试脚本
├── config.py            # 配置文件
├── requirements.txt     # 依赖包
└── README.md
```

## 网络架构

Mate-CNN++ 由以下核心组件组成：

1. **Res2Net 多尺度主干**：提取 F1~F4 四级特征（1/2~1/16 分辨率），兼顾浅层纹理与深层语义。
2. **EACG（Efficient Asymmetric Cross-scale Guidance）**：仅在最深层 F4 上应用 MateFormer 学习全局原型，再通过轻量级跨尺度注意力（CSA）引导 F3，避免多层 Transformer 带来的高计算量。
3. **SGB（Semantic-Guided Boundary branch）**：利用 F4 语义掩码过滤浅层噪声，融合 F1/F2/F3 生成鲁棒的边界特征 H_bd 与边界预测 B。
4. **AFRAD（Adaptive Fusion & Reverse Attention Decoder）**：在每个解码层执行“反向注意力(背景抑制) → 自适应融合 → 边界特征引导”三步组合，实现异质特征的高效整合。

## 安装

```bash
pip install -r requirements.txt
```

## 数据准备

数据集应按照以下结构组织：

```
datasets/
├── TrainDB/
│   ├── images/
│   └── masks/
└── TestDB/
    ├── images/
    └── masks/
```

## 快速开始

### 1. 检查数据

```bash
python check_data.py
```

### 2. 测试模型结构

```bash
python test_model.py
```

### 3. 训练

使用脚本：
```bash
bash run_train.sh
```

或直接运行：
```bash
python train.py \
    --train_dir /home/yantao/work2025/Meta-CNN/datasets/TrainDB \
    --img_size 352 \
    --batch_size 8 \
    --epochs 200 \
    --lr 1e-4 \
    --lambda_b 1.0 \
    --val_dir /home/yantao/work2025/Meta-CNN/datasets/ValDB \
    --val_interval 5 \
    --imagenet_norm \
    --backbone res2net50 \
    --save_dir ./checkpoints
```

主要参数：
- `--train_dir`: 训练数据目录（默认：/home/yantao/work2025/Meta-CNN/datasets/TrainDB）
- `--img_size`: 输入图像大小（默认352）
- `--batch_size`: batch size（默认8）
- `--epochs`: 训练轮数（默认200）
- `--lr`: 初始学习率（默认1e-4）
- `--weight_decay`: 权重衰减（默认1e-4）
- `--lambda_b`: 边界损失权重（默认1.0）
- `--val_dir`: 验证集路径（提供则自动保存 best.pth）
- `--val_interval`: 验证间隔（默认5）
- `--imagenet_norm / --no_imagenet_norm`: 是否启用 ImageNet 标准化（默认启用，可兼容旧模型）
- `--backbone`: 骨干网络（`resnet34`/`resnet50`/`res2net50`，默认`res2net50`）
- `--res2net_base_width`, `--res2net_scale`: 仅当使用 `res2net50` 骨干时有效
- `--embed_dim`: 特征嵌入维度（默认256）
- `--num_heads`: 注意力头数（默认4）
- `--num_prototypes`: 原型数量（默认16）
- `--save_dir`: 模型保存目录（默认./checkpoints）
- 使用 `run_train.sh` 时，可通过 `export RES2NET_BASE_WIDTH=26 RES2NET_SCALE=4` 等方式覆盖 Res2Net 相关超参

### 4. 测试

使用脚本：
```bash
bash run_test.sh
```

或直接运行：
```bash
python test.py \
    --test_dir /home/yantao/work2025/Meta-CNN/datasets/TestDB \
    --checkpoint ./checkpoints/latest.pth \
    --img_size 352 \
    --batch_size 8 \
    --backbone res2net50 \
    --save_pred \
    --save_dir ./results
```

主要参数：
- `--test_dir`: 测试数据目录（默认：/home/yantao/work2025/Meta-CNN/datasets/TestDB）
- `--checkpoint`: 模型checkpoint路径（必需）
- `--backbone`: 与训练保持一致，支持 `resnet34`/`resnet50`/`res2net50`
- `--res2net_base_width`, `--res2net_scale`: 仅当使用 Res2Net 时设置
- `--save_pred`: 是否保存预测结果
- `--save_dir`: 结果保存目录（默认./results）
- `run_test.sh` 同样支持 `RES2NET_BASE_WIDTH` / `RES2NET_SCALE` 环境变量

注意：测试脚本会自动检测TestDB目录结构。如果TestDB包含多个子数据集（如CVC-ClinicDB、Kvasir等），会自动在每个子数据集上分别测试。

### 5. 推理（生成掩码与 Overlay）

使用脚本：

```bash
bash run_predict.sh ./checkpoints/latest.pth /home/yantao/work2025/Meta-CNN/datasets/TestDB ./infer_outputs 352 4 res2net50
```

或直接运行：

```bash
python predict.py \
    --images_dir /path/to/images \
    --masks_dir /path/to/masks \
    --checkpoint ./checkpoints/latest.pth \
    --output_dir ./infer_outputs \
    --backbone res2net50
```

额外参数：
- `--res2net_base_width`, `--res2net_scale`: 在使用 `res2net50` 时对特征分辨率进行调节
- `--threshold`: 掩码二值化阈值（默认0.5）
- `--output_dir`: 将在 `masks/` 与 `overlay/` 子目录中分别保存掩码与可视化
- `--imagenet_norm`: `auto`（默认）会读取 checkpoint 中的标记，也可以强制 true/false，确保推理与训练一致
- `run_predict.sh` 支持通过环境变量 `RES2NET_BASE_WIDTH` / `RES2NET_SCALE` 调整 Res2Net 参数

## 评估指标

模型在测试集上计算以下指标：
- **Dice coefficient**: 分割重叠度
- **IoU (Intersection over Union)**: 交并比
- **Precision**: 精确率
- **Recall**: 召回率
- **MAE (Mean Absolute Error)**: 平均绝对误差

测试结果会保存为JSON格式，包含每个数据集的平均指标和标准差。

## 损失函数

总损失 = (wBCE + wIoU) + λ_b × BCE\_bd

- **wBCE + wIoU**（Structure Loss）通过局部均值差异生成权重，强调边界与难分像素；
- **λ_b** 控制边界 BCE 的权重（默认 1.0）；
- 边界 GT 通过形态学梯度从掩膜中提取，与 SGB/AFRAD 的边界特征引导协同。

## 模型架构细节

### EACG：MateFormer + Cross-Scale Attention

- **MateFormer on F4**：仅在最深层特征执行 MateFormer，学习紧凑的全局原型；
- **CSA 引导 F3**：使用轻量级跨尺度注意力，以 G4 作为 K/V 引导 F3（Q），实现高效的全局-局部交互；
- **渐进式全局上下文**：避免在多个尺度重复 Transformer，显著降低计算量。

### Res2Net 主干

- 复用 Res2Net-50 (26w×4s) 结构，输出 [64, 256, 512, 1024] 四级特征；
- `--res2net_base_width` / `--res2net_scale` 支持灵活调节感受野与计算量；
- 同样支持 ResNet-34/50 作为对照实验。

### SGB + AFRAD 解码器

- **SGB**：通过 F4 生成语义掩码抑制浅层背景噪声，融合 F1/F2/F3 获得边界特征 H_bd；
- **AFRAD**：在每个解码层执行 RA（背景擦除）→ AFM（自适应融合）→ BFG（边界特征引导），实现对异质特征的鲁棒整合；
- **BFG**：利用 H_bd 产生残差注意力图，比传统乘法门控更稳定。

### 数据增强

训练时使用以下数据增强策略（符合论文设置）：
- 随机水平/垂直翻转
- 随机旋转（±10度）
- 随机缩放（0.8-1.2倍）
- 随机裁剪
- 色彩抖动（亮度/对比度/饱和度）

### 训练策略

- **优化器**: AdamW
- **学习率**: 初始1e-4，使用Cosine Annealing调度
- **权重衰减**: 1e-4
- **训练轮数**: 200 epochs（可调整）
- **预训练**: CNN编码器使用ImageNet预训练权重

## 文件说明

- `models/`: 网络模型定义
  - `mate_cnn.py`: 主网络MateCNNet
  - `mateformer.py`: MateFormer模块
  - `decoder.py`: 全局-局部融合解码器
  - `boundary_head.py`: 边界预测头
- `encoder.py`: ResNet / Res2Net 编码器
- `losses/`: 损失函数
- `datasets/`: 数据集加载器
- `utils/`: 工具函数（评估指标等）
- `train.py`: 训练脚本
- `test.py`: 测试/评估脚本
- `check_data.py`: 数据检查脚本
- `test_model.py`: 模型结构测试脚本

## 引用

如果使用本代码，请引用原论文。

## 许可证

本项目仅供研究使用。

