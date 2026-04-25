#!/bin/bash
# 测试脚本

RES2NET_BASE_WIDTH=${RES2NET_BASE_WIDTH:-26}
RES2NET_SCALE=${RES2NET_SCALE:-4}

python test.py \
    --test_dir /home/yantao/work2025/Meta-CNN/datasets/TestDB \
    --checkpoint ./checkpoints/latest.pth \
    --img_size 352 \
    --batch_size 8 \
    --backbone res2net50 \
    --embed_dim 256 \
    --num_heads 4 \
    --num_prototypes 16 \
    --num_workers 4 \
    --res2net_base_width ${RES2NET_BASE_WIDTH} \
    --res2net_scale ${RES2NET_SCALE} \
    --res2net_weights /home/yantao/work2025/Meta-CNN/res2net50_v1b_26w_4s-3cf99910.pth \
    --save_pred \
    --save_dir ./results \
    --device cuda

