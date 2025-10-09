#!/usr/bin/env python3
"""
从头开始训练CineVLA模型（text+rgb输入）
"""

import os
import sys
import torch
from accelerate import Accelerator
from accelerate.utils import set_seed

# 设置环境变量
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

def main():
    print("=" * 80)
    print("开始从头训练CineVLA模型")
    print("=" * 80)
    
    # 检查数据集
    data_dir = "/home/liuwq/workspaces/CineVLA/data"
    train_file = "/home/liuwq/workspaces/CineVLA/data/train_valid.txt"
    
    if not os.path.exists(data_dir):
        print(f"错误：数据目录不存在: {data_dir}")
        return
    
    if not os.path.exists(train_file):
        print(f"错误：训练文件列表不存在: {train_file}")
        return
    
    # 检查训练文件数量
    with open(train_file, 'r') as f:
        train_files = [line.strip() for line in f if line.strip()]
    
    print(f"\n找到 {len(train_files)} 个训练样本")
    print(f"示例文件：")
    for i, f in enumerate(train_files[:3]):
        print(f"  {i+1}. {f}")
    
    # 设置输出目录
    output_dir = "/home/liuwq/workspaces/CineVLA/checkpoints/cinevla_text_rgb"
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n模型将保存到: {output_dir}")
    
    # 训练配置
    config = {
        'mode': 'train',
        'cond_mode': 'image+text',  # text + rgb 输入
        'path': data_dir,
        'train_valid_txt': train_file,
        'output_path': output_dir,
        'batch_size': 2,  # 小batch size，适合单GPU
        'num_workers': 4,
        'max_epochs': 50,  # 训练50个epoch
        'eval_interval': 5,  # 每5个epoch评估一次
        'save_interval': 5,  # 每5个epoch保存一次
        'gradient_accumulation_steps': 4,  # 梯度累积
        'lr': 1e-4,
        'weight_decay': 0.01,
        'warmup_steps': 100,
        'seed': 42,
        'checkpointing': True,  # 使用gradient checkpointing节省显存
        'freeze_encoder': True,  # 冻结预训练编码器
    }
    
    print("\n训练配置：")
    for k, v in config.items():
        print(f"  {k}: {v}")
    
    # 构建训练命令
    cmd_parts = [
        "python main.py train",
        f"--cond_mode {config['cond_mode']}",
        f"--path {config['path']}",
        f"--train_valid_txt {config['train_valid_txt']}",
        f"--output_path {config['output_path']}",
        f"--batch_size {config['batch_size']}",
        f"--num_workers {config['num_workers']}",
        f"--max_epochs {config['max_epochs']}",
        f"--eval_interval {config['eval_interval']}",
        f"--save_interval {config['save_interval']}",
        f"--gradient_accumulation_steps {config['gradient_accumulation_steps']}",
        f"--lr {config['lr']}",
        f"--weight_decay {config['weight_decay']}",
        f"--warmup_steps {config['warmup_steps']}",
        f"--seed {config['seed']}",
    ]
    
    if config['checkpointing']:
        cmd_parts.append("--checkpointing")
    if config['freeze_encoder']:
        cmd_parts.append("--freeze_encoder")
    
    cmd = " \\\n    ".join(cmd_parts)
    
    print("\n" + "=" * 80)
    print("训练命令：")
    print("=" * 80)
    print(cmd)
    print("=" * 80)
    
    # 执行训练
    import subprocess
    
    print("\n开始训练...\n")
    result = subprocess.run(
        " ".join(cmd_parts),
        shell=True,
        cwd="/home/liuwq/workspaces/CineVLA"
    )
    
    if result.returncode == 0:
        print("\n" + "=" * 80)
        print("训练完成！")
        print("=" * 80)
        print(f"\n检查点保存在: {output_dir}")
        
        # 列出保存的模型
        if os.path.exists(output_dir):
            checkpoints = [f for f in os.listdir(output_dir) if f.endswith('.safetensors')]
            if checkpoints:
                print(f"\n找到以下检查点：")
                for ckpt in sorted(checkpoints):
                    ckpt_path = os.path.join(output_dir, ckpt)
                    size_mb = os.path.getsize(ckpt_path) / (1024 * 1024)
                    print(f"  - {ckpt} ({size_mb:.2f} MB)")
            else:
                print("\n警告：未找到保存的检查点文件")
    else:
        print("\n训练失败，请检查错误信息")
        sys.exit(1)

if __name__ == "__main__":
    main()
