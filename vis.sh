#!/bin/bash
# source ~/.bashrc && cd /home/liuwq/workspaces/model_py/GenDoP
# conda init && conda activate gendop
# rm -rf /home/liuwq/workspaces/model_py/GenDoP/outputs
# python eval.py ArAE --workspace outputs --name test --resume "text_motion.safetensors" \
#       --cond_mode 'text' \
#       --text "The camera first rotates 90 degrees to the left in place, then moves 0.5 meters forward along its current direction. During the forward movement, it follows an arc that first dips downward and then rises upward."

python visualize_trajectory.py /home/liuwq/workspaces/CineVLA/outputs/test_transforms_pred.json --show-axes --no-show 