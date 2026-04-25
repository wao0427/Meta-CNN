#!/bin/bash
# 训练脚本
export CUDA_VISIBLE_DEVICES=3
RES2NET_BASE_WIDTH=${RES2NET_BASE_WIDTH:-26}
RES2NET_SCALE=${RES2NET_SCALE:-4}
VAL_DIR=${VAL_DIR:-./datasets/TestDB_val}

LOG_FILE=${LOG_FILE:-train.log}
mkdir -p "$(dirname "$LOG_FILE")"
nohup python train.py \
    --train_dir ./datasets/TrainDB \
    --val_dir ${VAL_DIR} \
    --img_size 352 \
    --batch_size 4 \
    --gradient_accumulation_steps 2 \
    --use_amp \
    --epochs 200 \
    --lr 1e-4 \
    --weight_decay 1e-4 \
    --lambda_b 1.0 \
    --backbone res2net50 \
    --embed_dim 256 \
    --num_heads 4 \
    --num_prototypes 16 \
    --num_workers 4 \
    --res2net_base_width ${RES2NET_BASE_WIDTH} \
    --res2net_scale ${RES2NET_SCALE} \
    --res2net_weights ./res2net50_v1b_26w_4s-3cf99910.pth \
    --save_dir ./checkpoints \
    --device cuda \
    > "$LOG_FILE" 2>&1 &
echo "Training started in background (PID $!). Logs: $LOG_FILE"

