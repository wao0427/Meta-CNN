#!/bin/bash
# 使用训练好的权重对指定数据集生成预测结果：
# - 二值化掩码（masks/）：uint8格式，0或255
# - 连续概率值（probs/）：float32格式（.npy）和可视化（.png）
# - 叠加可视化（overlay/）：原图+掩码叠加
export CUDA_VISIBLE_DEVICES=2
CKPT_PATH=${1:-./checkpoints/latest.pth}
DATA_ROOT=${2:-/home/yantao/work2025/Meta-CNN/datasets/TestDB}
OUTPUT_ROOT=${3:-./infer_outputs}
IMG_SIZE=${4:-352}
BATCH_SIZE=${5:-4}
BACKBONE=${6:-res2net50}
RES2NET_BASE_WIDTH=${RES2NET_BASE_WIDTH:-26}
RES2NET_SCALE=${RES2NET_SCALE:-4}
RES2NET_WEIGHTS=${RES2NET_WEIGHTS:-/home/yantao/work2025/Meta-CNN/res2net50_v1b_26w_4s-3cf99910.pth}

DATASETS=(
  CVC-ClinicDB
  CVC-ColonDB
  CVC-300
  ETIS-LaribPolypDB
  Kvasir
)

mkdir -p "$OUTPUT_ROOT"

echo "Using checkpoint: $CKPT_PATH"
echo "Data root: $DATA_ROOT"
echo "Saving outputs to: $OUTPUT_ROOT"

for DATASET in "${DATASETS[@]}"; do
  IMG_DIR="$DATA_ROOT/$DATASET/images"
  MASK_DIR="$DATA_ROOT/$DATASET/masks"

  if [ -d "$IMG_DIR" ]; then
    OUT_DIR="$OUTPUT_ROOT/$DATASET"
    echo "\nRunning inference on $DATASET ..."
    python predict.py \
      --images_dir "$IMG_DIR" \
      --masks_dir "$MASK_DIR" \
      --checkpoint "$CKPT_PATH" \
      --output_dir "$OUT_DIR" \
      --img_size "$IMG_SIZE" \
      --batch_size "$BATCH_SIZE" \
      --backbone "$BACKBONE" \
      --res2net_base_width "$RES2NET_BASE_WIDTH" \
      --res2net_scale "$RES2NET_SCALE" \
      --res2net_weights "$RES2NET_WEIGHTS" \
      --device cuda
  else
    echo "Skip $DATASET (images directory not found)"
  fi
done

echo "All datasets processed."
