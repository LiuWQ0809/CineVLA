# CineVLA: Text+RGB Camera Trajectory Generation

基于Transformer的相机轨迹生成系统，支持文本和RGB图像的联合条件输入。

> **项目说明**: 本项目从GenDoP重构而来，完全移除了depth输入支持，专注于text+rgb双模态输入的相机轨迹生成。

## 📋 目录

- [特性](#特性)
- [安装](#安装)
- [快速开始](#快速开始)
- [训练](#训练)
- [推理](#推理)
- [网络架构](#网络架构)
- [数据格式](#数据格式)
- [常见问题](#常见问题)

## ✨ 特性

### 重构完成的工作

1. **✅ 网络结构修改**
   - 支持 `text`、`image`、`image+text` 三种条件模式
   - 完全移除 depth 输入通道
   - 修复 dtype 兼容性（支持 FlashAttention 的 bf16 要求）

2. **✅ 代码优化**
   - 修复 Accelerator 重复初始化问题
   - 动态计算条件 token 数量（text: 77, image: 257, image+text: 334）
   - 优化显存使用（gradient checkpointing + frozen encoders）

3. **✅ 训练验证**
   - 数据集: 28,970 训练样本
   - 模型: 1.11B 参数总量, 187M 可训练参数 (16.8%)
   - 训练稳定，loss 正常收敛

## 🛠️ 安装

### 环境要求

- Python 3.10+
- PyTorch 2.5.1+
- CUDA 11.8+ (支持 FlashAttention)
- 22GB+ GPU 显存 (推荐 A6000 或更好)

### 安装步骤

```bash
# 克隆仓库
git clone https://github.com/your-username/CineVLA.git
cd CineVLA

# 创建 conda 环境
conda create -n cinevla python=3.10
conda activate cinevla

# 安装依赖
pip install torch==2.5.1 torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt

# 安装 FlashAttention (必需)
pip install flash-attn --no-build-isolation
```

## 🚀 快速开始

### 1. 准备数据

数据应组织为以下结构:

```
data/
├── scene_id_1/
│   ├── shot_name_1_rgb.png           # RGB 图像
│   ├── shot_name_1_caption.json      # 文本描述
│   └── shot_name_1_transforms_cleaning.json  # 相机轨迹
├── scene_id_2/
│   └── ...
└── train_valid.txt                   # 训练列表
```

`train_valid.txt` 格式:
```
scene_id_1/shot_name_1
scene_id_2/shot_name_2
...
```

### 2. 快速验证

运行验证脚本确保环境配置正确:

```bash
python quick_test.py
```

预期输出:
```
✓ 数据集创建成功，大小: 28970
✓ Batch加载成功
✓ 模型创建成功 - 总参数: 1058.60M, 可训练: 87.45M
✓ 前向传播成功 - loss: 4.625
✓ 反向传播成功
✓ 所有测试通过！训练流程验证成功！
```

## 🎓 训练

### 训练命令

使用提供的训练脚本启动训练:

```bash
# 使用 image+text 模式训练
bash start_training.sh
```

或者直接使用 Python:

```bash
python main.py ArAE \
    --cond_mode image+text \
    --path data \
    --train_split_file data/train_valid.txt \
    --workspace checkpoints/cinevla \
    --batch_size 4 \
    --num_epochs 50 \
    --checkpointing \
    --freeze_encoder
```

### 训练参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `cond_mode` | 条件模式: text/image/image+text | text |
| `batch_size` | 批大小 | 4 |
| `num_epochs` | 训练轮数 | 50 |
| `lr` | 学习率 | 1e-5 |
| `freeze_encoder` | 冻结CLIP编码器 | True |
| `checkpointing` | 启用梯度检查点 | True |
| `mixed_precision` | 混合精度训练 | bf16 |

### 训练监控

查看训练日志:
```bash
tail -f checkpoints/cinevla/log.txt
```

检查保存的模型:
```bash
ls -lh checkpoints/cinevla/*.safetensors
```

## 🎬 推理

### 使用训练好的模型进行推理

```bash
python test_inference_new.py \
    --model_path checkpoints/cinevla/epoch_050.safetensors \
    --text "A smooth dolly shot moving forward" \
    --image_path data/scene_001/shot_001_rgb.png \
    --output_dir outputs/test_001
```

### 输出格式

推理会生成以下文件:

- `trajectory.tum`: TUM 格式轨迹文件
- `trajectory.npy`: NumPy 格式轨迹数组
- `metadata.json`: 推理元数据

TUM 格式示例:
```
timestamp tx ty tz qx qy qz qw
0.000 0.0 0.0 0.0 0.0 0.0 0.0 1.0
0.033 0.1 0.0 0.0 0.0 0.0 0.0 1.0
...
```

## 🏗️ 网络架构

### 整体架构

```
Input:
  - Text: "A smooth camera movement..."
  - RGB: [B, 3, 512, 512]

Encoders (Frozen, FP16):
  - CLIP Text Encoder    → [B, 77, 1024]
  - CLIP Vision Encoder  → [B, 257, 1280]

Projection Layers (Trainable, BF16):
  - proj_cond_text: Linear(1024 → 768)
  - proj_cond_image: Linear(1280 → 768)
  - Concat: [B, 334, 768]  (77 + 257 = 334 tokens)
  - LayerNorm

Transformer Decoder (Trainable, BF16):
  - 12 layers, 8 heads
  - Hidden dim: 1024
  - FlashAttention
  - Gradient Checkpointing

Output:
  - Camera Trajectory: positions + quaternions
  - Discretized to 256 bins
```

### 参数统计

- **总参数**: 1,113M
- **可训练参数**: 187M (16.8%)
- **冻结参数**: 926M (CLIP encoders)

### Dtype 管理

| 组件 | Dtype | 说明 |
|------|-------|------|
| CLIP Encoders | FP16 | 预训练模型，冻结 |
| Projection Layers | BF16 | 可训练，自动转换 |
| Transformer | BF16 | FlashAttention 要求 |

## 📊 数据格式

### JSON 文件格式

**caption.json**:
```json
{
  "caption": "A smooth dolly shot moving forward through the scene"
}
```

**transforms_cleaning.json**:
```json
{
  "camera_angle_x": 0.8575560450553894,
  "frames": [
    {
      "file_path": "shot_001_0000",
      "transform_matrix": [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
      ]
    },
    ...
  ]
}
```

## ❓ 常见问题

### Q1: 训练时显存不足怎么办？

**A**: 尝试以下方法:
1. 减小 batch_size: `--batch_size 2` 或 `--batch_size 1`
2. 启用梯度累积: `--gradient_accumulation_steps 2`
3. 确保启用了 `--checkpointing` 和 `--freeze_encoder`

### Q2: FlashAttention 安装失败？

**A**: 确保:
1. CUDA 版本 >= 11.8
2. PyTorch 版本 >= 2.0
3. 使用 `pip install flash-attn --no-build-isolation`

### Q3: 为什么要冻结 CLIP encoders？

**A**: 
- CLIP 已经在大规模数据上预训练
- 冻结可以减少 83% 的可训练参数
- 显著降低显存使用和训练时间

### Q4: AcceleratorState 初始化错误？

**A**: 这个问题已经修复:
- 删除了 `core/models.py` 中的全局 Accelerator 实例
- 确保在新的 Python 进程中运行训练

### Q5: Batch size 不匹配错误？

**A**: 这个问题已经修复:
- `collate_fn` 现在根据 `cond_mode` 动态计算条件 token 数量
- text: 77, image: 257, image+text: 334

### Q6: 如何从头开始训练？

**A**: 不要加载预训练权重，直接运行:
```bash
python main.py ArAE \
    --cond_mode image+text \
    --path data \
    --train_split_file data/train_valid.txt \
    --workspace checkpoints/cinevla \
    --batch_size 4 \
    --num_epochs 50 \
    --checkpointing \
    --freeze_encoder
```

## 📝 已知问题和修复

### ✅ 已修复的问题

1. **Accelerator 重复初始化**
   - 原因: `core/models.py` 有全局 Accelerator 实例
   - 修复: 删除全局实例，只在 main.py 中初始化

2. **Batch size 不匹配**
   - 原因: 固定使用 `opt.num_cond_tokens=77`
   - 修复: 动态计算条件 token 数量

3. **Dtype 不兼容**
   - 原因: CLIP (FP16) 和 Transformer (BF16) dtype 不匹配
   - 修复: 在 `encode_cond()` 中自动转换

## 📚 参考文档

- [REFACTORING_SUMMARY.md](REFACTORING_SUMMARY.md) - 详细的重构总结
- [ROS2_Trajectory_Publisher_Guide.md](ROS2_Trajectory_Publisher_Guide.md) - ROS2 集成指南

## 📄 License

MIT License

## 🙏 致谢

本项目基于 GenDoP 重构而来，感谢原作者的开源贡献。

## 📧 联系方式

如有问题，请提交 issue 或联系项目维护者。

---

**最后更新**: 2025-10-08
**训练状态**: ✅ 正常运行 (Loss: 5.78 → 3.35)
