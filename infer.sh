#!/bin/bash

MODEL_TYPE='motion'  # Default model: motion / directorial

# Validate model type
if [ "$MODEL_TYPE" != "motion" ] && [ "$MODEL_TYPE" != "directorial" ]; then
    echo "Error: Invalid model type '$MODEL_TYPE'"
    echo "Available models: motion, directorial"
    exit 1
fi

cd /home/liuwq/workspaces/CineVLA
rm -rf /home/liuwq/workspaces/CineVLA/outputs

# Initialize conda and activate environment
eval "$(conda shell.bash hook)"
conda activate cinevla

# Interactive input for shooting requirements
echo "Please enter shooting requirements (English):"
read -r USER_TEXT

# Check if user entered any content
if [ -z "$USER_TEXT" ]; then
    echo "Error: No input provided, exiting program"
    exit 1
fi

echo "Your shooting requirements: $USER_TEXT"
echo "Running with $MODEL_TYPE model..."
echo "----------------------------------------"

# 根据参数选择模型和用户输入的文本
python eval.py ArAE --workspace outputs --name test --resume "text_${MODEL_TYPE}.safetensors" \
      --cond_mode 'text' \
      --text "$USER_TEXT"

# visualize the trajectory
python visualize_trajectory.py /home/liuwq/workspaces/CineVLA/outputs/test_transforms_pred.json --show-axes --no-show 
