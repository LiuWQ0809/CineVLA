#!/bin/bash

# 简单的训练启动脚本
# 直接调用 main.py，避免任何 Accelerator 状态冲突

cd /home/liuwq/workspaces/CineVLA

# 激活 conda 环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate cinevla

# 启动训练
python main.py ArAE \
    --cond_mode image+text \
    --path data \
    --train_split_file data/train_valid.txt \
    --workspace checkpoints/cinevla \
    --batch_size 4 \
    --num_epochs 50 \
    --checkpointing \
    --freeze_encoder

echo "训练完成！"
