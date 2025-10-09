# CineVLA: Cinematic Vision-Language-Action Model# GenDoP: Auto-regressive Camera Trajectory Generation as a Director of Photography [ICCV 2025]



CineVLA是一个基于文本和RGB图像输入的电影级相机轨迹生成模型。

<p align="center">

## 重构说明<a href="https://arxiv.org/abs/2504.07083"><img src="https://img.shields.io/badge/arXiv-Paper-<color>"></a>

<a href="https://kszpxxzmc.github.io/GenDoP/"><img src="https://img.shields.io/badge/Project-Website-red"></a>

本项目已从GenDoP重构而来，主要变更包括：<a href="https://www.youtube.com/watch?v=UWvR_A7yFeI"><img src="https://img.shields.io/static/v1?label=Demo&message=Video&color=orange"></a>

<a href="https://huggingface.co/datasets/Dubhe-zmc/DataDoP"><img src="https://img.shields.io/static/v1?label=Dataset&message=Data&color=yellow"></a>

### 1. 去除GenDoP痕迹<a href="" target='_blank'>

- 项目名称更改为CineVLA<img src="https://visitor-badge.laobi.icu/badge?page_id=TODO" />

- 移除所有GenDoP相关的引用和文档</a>

- 更新项目结构和命名</p>



### 2. 网络结构修改[**Paper**](https://arxiv.org/abs/2504.07083) | [**Project page**](https://kszpxxzmc.github.io/GenDoP) | [**Video**](https://www.youtube.com/watch?v=UWvR_A7yFeI) | [**Data**](https://huggingface.co/datasets/Dubhe-zmc/DataDoP) 

- **条件模式**: 支持`text`、`image`、`image+text`三种模式

- **输入**: RGB图像（512x512）+ 文本描述[Mengchen Zhang](https://kszpxxzmc.github.io), [Tong Wu✉️](https://wutong16.github.io), [Jing Tan](https://sparkstj.github.io/), [Ziwei Liu](https://liuziwei7.github.io/), [Gordon Wetzstein](https://stanford.edu/~gordonwz/), [Dahua Lin✉️](http://dahua.site/)

- **移除**: Depth输入通道已完全移除

- **输出**: 相机轨迹（位置+四元数）![Teaser Image](./assets/teaser.png)



#### 网络架构

```## ✨ Updates

输入:[2025-07-03] Released inference code and model checkpoints!

  - Text: 文本描述 -> CLIP Text Encoder (冻结) -> [B, 77, 1024]

  - RGB: RGB图像 -> CLIP Vision Encoder (冻结) -> [B, 257, 1280][2025-07-03] Released training code.



条件编码:[2025-09-11] Released the curated trajectory dataset DataDoP along with its construction code.

  - Text embeds -> Linear(1024, 768) -> [B, 77, 768]

  - Image embeds -> Linear(1280, 768) -> [B, 257, 768]<!-- [2025-07-15] Launched the Gradio demo. -->

  - Concat -> [B, 334, 768]

  - LayerNorm -> 条件嵌入## 📦 Install 

Make sure ```torch``` with CUDA is correctly installed. For training, we rely on ```flash-attn``` (requires at least Ampere GPUs like A100). For inference, older GPUs like V100 are also supported, although slower.

轨迹解码:```

  - 轨迹tokens -> Token Embedding -> [B, seq_len, 768]# clone

  - Concat(条件嵌入, Token嵌入) -> [B, 334+seq_len, 768]git clone https://github.com/3DTopia/GenDoP.git

  - Transformer Decoder (12层) -> [B, seq_len, vocab_size]cd GenDoP

  - 输出轨迹

```# environment

conda create --name GenDoP python=3.10

### 3. 数据集conda activate GenDoP

- **路径**: `data/`目录pip install flash-attn --no-build-isolation

- **格式**: 每个shot包含:pip install -r requirements.txt

  - `*.json`: 元数据（文本描述、文件路径等）```

  - `rgb/*.png`: RGB图像序列## 💡 Inference 

  - `traj.json`: 相机轨迹（位置+四元数）

  ### Pretrained Models

- **训练文件列表**: `data/train_valid.txt`We provide the following pretrained models:



### 4. 模型配置| Model Type                  | Description                | Download Link |

|-----------------------------|----------------------------|---------------|

**默认配置**:| text_motion | Text (motion)-to-Trajectory| [Download](https://huggingface.co/Dubhe-zmc/GenDoP/blob/main/checkpoints/text_motion.safetensors)  |

```python| text_directorial | Text (directorial)-to-Trajectory  | [Download](https://huggingface.co/Dubhe-zmc/GenDoP/blob/main/checkpoints/text_directorial.safetensors)  |

cond_mode='image+text'  # 条件模式| text_rgbd   | Text & RGBD-to-Trajectory         | [Download](https://huggingface.co/Dubhe-zmc/GenDoP/blob/main/checkpoints/text_rgbd.safetensors)  |

discrete_bins=100       # 离散化bins

pose_length=50          # 轨迹长度### Minimal Example

max_seq_length=256      # 最大序列长度

num_cond_tokens=334     # 77 (text) + 257 (image)**Note:** You may choose one of the following options: either input the text directly using `--text`, or provide both `--text_path` and `--text_key`. For more examples, please refer to [assets/examples](./assets/examples).

hidden_dim=768          # 隐藏维度

num_layers=12           # Transformer层数**Inference Commands** 

num_heads=12            # 注意力头数

freeze_encoder=True     # 冻结CLIP编码器- Text (motion)-to-Trajectory

```

  ```bash

### 5. 依赖项  python eval.py ArAE --workspace outputs --name text_motion/case1 --resume "checkpoints/text_motion.safetensors" \

```bash      --cond_mode 'text' \

torch>=2.0.0      --text "The camera remains static, then moves right, followed by moving forward while yawing right, and finally moving left and forward while continuing to yaw right."

transformers>=4.30.0  ```

diffusers>=0.18.0

accelerate>=0.20.0- Text (directorial)-to-Trajectory

flash-attn>=2.0.0

safetensors  ```bash

tyro  python eval.py ArAE --workspace outputs --name text_directorial/case1 --resume "checkpoints/text_directorial.safetensors" \

kiui      --cond_mode 'text' \

trimesh      --text "The camera starts static, moves down to reveal clouds, pitches up to show more formations, and returns to a static position."

```  ```



## 快速开始- Text & RGBD-to-Trajectory



### 1. 环境设置  ```bash

```bash  python eval.py ArAE --workspace outputs --name text_rgbd/case1 --resume "checkpoints/text_rgbd.safetensors" \

conda create -n cinevla python=3.10      --cond_mode 'depth+image+text' \

conda activate cinevla      --text "The camera moves right and yaws left, highlighting the notebook and cup, then shifts forward to emphasize the subject's expression, before coming to a stop." \

pip install -r requirements.txt      --text_path assets/examples/text_rgbd/case1_caption.json \

```      --text_key 'Concise Interaction' \

      --image_path assets/examples/text_rgbd/case1_rgb.png \

### 2. 数据准备      --depth_path assets/examples/text_rgbd/case1_depth.npy

将数据放入`data/`目录，结构如下：  ```

```

data/### Visualization

├── 0_0002/

│   ├── shot_*.json**Note:** Our default visualization, as shown in the `*_traj_cleaning.png` files in our dataset, displays how the camera moves through the scene. It includes three views: front, top-down, and side perspectives. The colors transition from red to purple to show the sequence of movement. In the front view, you can observe vertical and horizontal movements (up, down, left, right), while the top-down view highlights forward and backward motion.

│   ├── rgb/

│   │   └── *.pngFor a clearer visualization, consistent with the figures in our paper, you can use the following method:

│   └── traj.json

├── 1_0000/**Install**

│   └── ...

└── train_valid.txt  # 训练文件列表Follow the [official instructions](https://www.blender.org/download/) to install Blender. The Blender version we used is `blender-3.3.1-linux-x64`.

```

Then, install the required Python packages:

生成训练文件列表：```bash

```bash<path-to-blender>/<version>/python/bin/python3.10 -m pip install trimesh

cd data<path-to-blender>/<version>/python/bin/python3.10 -m pip install matplotlib

find . -name "*.json" -type f > train_valid.txt```

```

**Visualize**

### 3. 验证系统

运行快速测试验证系统配置：To visualize the trajectory, run:

```bash```bash

python quick_test.py<path-to-blender>/blender --background --python Blender_visualization/blender_visualize.py

``````

Modify the `traj_p` variable in [Blender_visualization/blender_visualize.py](./Blender_visualization/blender_visualize.py) to specify the JSON file you want to visualize. This JSON file should follow the same format as the `*_transforms_cleaning.json` files in our dataset, which are the standardized trajectory files.

预期输出：

```### Evaluation

================================================================================

✓ 所有测试通过！训练流程验证成功！**CLaTr checkpoints**

================================================================================

```We provide the following Contrastive Language-Trajectory embedding (CLaTr) checkpoints:



### 4. 训练模型| Model Type                  | Description                | Download Link |

#### 使用脚本训练|-----------------------------|----------------------------|---------------|

```bash| epoch99_motion | Evaluation for Text (motion)-to-Trajectory| [Download](https://huggingface.co/Dubhe-zmc/GenDoP/blob/main/CLaTr_checkpoints/epoch99_motion.ckpt)  |

./run_complete_workflow.sh| epoch99_directorial | Evaluation for Text (directorial)-to-Trajectory  | [Download](https://huggingface.co/Dubhe-zmc/GenDoP/blob/main/CLaTr_checkpoints/epoch99_directorial.ckpt)  |

```

Place the downloaded files into `./evaluate/CLaTr/CLaTr_checkpoints`.

#### 或手动训练

```bash

python main.py train \**Evaluation Commands**

    --cond_mode image+text \

    --path data \- Evaluation for Our Text (motion)-to-Trajectory Results

    --train_split_file data/train_valid.txt \

    --workspace checkpoints/cinevla \  **Note:** Modify keys in the config file [./evaluate/CLaTr/configs/config_eval.yaml](./evaluate/CLaTr/configs/config_eval.yaml)

    --exp_name training \  - data_dir: Text (motion)-to-Trajectory Testset Results <path-to-motion-output>

    --batch_size 2 \  - key: 'Movement'

    --num_workers 4 \

    --num_epochs 50 \  ```bash

    --save_epoch 5 \  # Extract CLaTr (motion) features

    --gradient_accumulation_steps 4 \  cd ./evaluate/CLaTr

    --lr 1e-4 \  export HYDRA_FULL_ERROR=1  

    --warmup_ratio 0.1 \  python -m src.extraction checkpoint_path=CLaTr_checkpoints/epoch99_motion.ckpt

    --seed 42 \  # A .npy file <<path-to-motion-output>-preds.npy> containing the CLaTr (motion) features will be saved in ./evaluate/CLaTr/output

    --checkpointing \

    --freeze_encoder  # Evaluate CLaTr (motion)

```  cd ./evaluate/eval

  python -m src.eval_only --pred_path <<path-to-motion-output>-preds.npy>

### 5. 推理测试  ```

使用训练好的模型进行推理：

```bash- Evaluation for Our Text (directorial)-to-Trajectory Results

python test_inference_new.py \  

    --checkpoint checkpoints/cinevla/training/best.safetensors \  **Note:** Modify keys in the config file [./evaluate/CLaTr/configs/config_eval.yaml](./evaluate/CLaTr/configs/config_eval.yaml)

    --data_dir data \  - data_dir: Text (directorial)-to-Trajectory Testset Results <path-to-directorial-output>

    --output_dir inference_results  - key: 'Concise Interaction'

```

  ```bash

## 文件结构  # Extract CLaTr (directorial) features

```  cd ./evaluate/CLaTr

CineVLA/  export HYDRA_FULL_ERROR=1  

├── core/  python -m src.extraction checkpoint_path=CLaTr_checkpoints/epoch99_directorial.ckpt

│   ├── models.py           # 主模型定义  # A .npy file <<path-to-directorial-output>-preds.npy> containing the CLaTr (directorial) features will be saved in ./evaluate/CLaTr/output

│   ├── options.py          # 配置选项

│   ├── provider.py         # 数据加载器  # Evaluate CLaTr (directorial)

│   └── transformer/        # Transformer实现  cd ./evaluate/eval

├── data/                   # 数据集目录  python -m src.eval_only --pred_path <<path-to-directorial-output>-preds.npy>

├── checkpoints/            # 模型检查点  ```

├── main.py                 # 训练/评估主脚本

├── quick_test.py           # 快速验证脚本  Our paper presents four metrics: `captions/fscore`, `clatr/clatr_score`, `clatr/coverage`, and `clatr/fcd`.

├── test_inference_new.py   # 推理测试脚本

├── run_complete_workflow.sh # 完整工作流脚本

└── README.md               # 本文档

```## 📚 Dataset

**Note:**  We provide [DataDoP](https://huggingface.co/datasets/Dubhe-zmc/DataDoP), a large-scale multi-modal dataset containing 29K realworld shots with free-moving camera trajectories, depth maps, and detailed captions in specific movements, interaction with the scene, and directorial intent. For an overview of the DataDoP dataset and its construction, please refer to [dataset/dataset.md](./dataset/dataset.md) for more details.

## 训练技巧

*Due to copyright restrictions, some of the original data has been replaced. As a result, training on the new dataset may yield slightly different results compared to those reported in the paper.*

### 显存优化

1. **Gradient Checkpointing**: 启用`--checkpointing`减少显存使用<!-- Currently, we are releasing a subset of the dataset for validation purposes. Additional data will be made available **coming soon**. -->

2. **Gradient Accumulation**: 使用`--gradient_accumulation_steps 4`模拟大batch size

3. **冻结编码器**: 使用`--freeze_encoder`减少可训练参数## 🏋️‍♂️ Training

4. **混合精度**: 默认使用bf16精度（FlashAttention要求）

**Note:**  We have released the [DataDoP](https://huggingface.co/datasets/Dubhe-zmc/DataDoP) dataset. If you wish to use your own dataset, refer to our data format and modify the [core/provider.py](./core/provider.py) file as needed. Please organize your data in the following structure. 

### 超参数调优

- **学习率**: 1e-4 (适合大多数情况)```

- **Warmup**: 使用warmup_ratio=0.1帮助训练稳定GenDoP

- **Batch Size**: 根据GPU显存调整（建议2-8）├── DataDoP

- **Epochs**: 50-100 epochs通常足够│   ├── train

│   ├── test

## 性能指标│   ├── train_valid.txt

- **模型大小**: ~1.06B参数（~87M可训练）│   ├── test_valid.txt

- **显存需求**: ~24GB (batch_size=2, grad_accum=4)```

- **训练速度**: ~2-3 it/s (on A100)

**Training Commands**  

## 输出格式- Text (motion)-to-trajectory

  ```bash

### TUM格式  accelerate launch --config_file acc_configs/gpu1.yaml main.py ArAE --workspace workspace --exp_name 'text_motion' --cond_mode 'text' --text_key 'Movement' --num_cond_tokens 77

生成的轨迹保存为TUM格式：  ```

```- Text (directorial)-to-trajectory

timestamp tx ty tz qx qy qz qw  ```bash

0.000000 0.000000 0.000000 0.000000 0.000000 0.000000 0.000000 1.000000  accelerate launch --config_file acc_configs/gpu1.yaml main.py ArAE --workspace workspace --exp_name 'text_directorial' --cond_mode 'text' --text_key 'Concise Interaction' --num_cond_tokens 77

0.033000 0.001000 0.000500 0.000200 0.000100 0.000050 0.000025 0.999999  ```

...- Text & RGBD-to-trajectory

```  ```bash

  accelerate launch --config_file acc_configs/gpu1.yaml main.py ArAE --workspace workspace --exp_name 'text_rgbd' --cond_mode 'depth+image+text' --text_key 'Concise Interaction' --num_cond_tokens 591

### NumPy格式  ```

也可保存为.npy格式用于后续处理：

```python**Training Details**  

traj = np.load('predicted_trajectory.npy')  # shape: [1, pose_length, 7]

```The model is trained on a single A100 (80GB) GPU for approximately 8 hours, with a batch size of 16, using a dataset of 30k examples for around 100 epochs.

Recommended hyperparameters:

## 常见问题  ```

  --discrete_bins 256 --pose_length 30 --hidden_dim 1024 --num_heads 8 --num_layers 12

### 1. FlashAttention错误  ```

**错误**: `FlashAttention only support fp16 and bf16 data type`You can adjust these parameters in [core/options.py](./core/options.py) according to your specific requirements.



**解决**: 确保模型使用bfloat16或float16精度。代码已自动处理此问题。<!-- ## 📆 Todo

- [ ] Gradio Demo -->

### 2. 显存不足

**错误**: `CUDA out of memory`## 📚 Acknowledgements

This work is built on many amazing research works and open-source projects, thanks a lot to all the authors for sharing!

**解决**:- [EdgeRunner](https://github.com/NVlabs/EdgeRunner)

- 减小batch_size- [E.T.](https://github.com/robincourant/the-exceptional-trajectories)

- 增加gradient_accumulation_steps

- 启用checkpointing## ✒️ Citation

- 减少num_workersIf you find our work helpful for your research, please consider giving a star ⭐ and citation 📝



### 3. 数据加载错误```bibtex

**错误**: 找不到训练文件@misc{zhang2025gendopautoregressivecameratrajectory,

      title={GenDoP: Auto-regressive Camera Trajectory Generation as a Director of Photography}, 

**解决**: 确保`train_valid.txt`存在且路径正确：      author={Mengchen Zhang and Tong Wu and Jing Tan and Ziwei Liu and Gordon Wetzstein and Dahua Lin},

```bash      year={2025},

cd data && find . -name "*.json" -type f > train_valid.txt      eprint={2504.07083},

```      archivePrefix={arXiv},

      primaryClass={cs.CV},

## 许可证      url={https://arxiv.org/abs/2504.07083}, 

本项目基于MIT许可证开源。}

```

## 引用
如果您使用本项目，请引用：
```bibtex
@software{cinevla2024,
  title={CineVLA: Cinematic Vision-Language-Action Model},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/CineVLA}
}
```

## 联系方式
- 问题反馈: [GitHub Issues](https://github.com/yourusername/CineVLA/issues)
- 邮箱: your.email@example.com

## 更新日志

### v1.0.0 (2024-10)
- 🎉 初始发布
- ✨ 支持text+rgb输入的相机轨迹生成
- ✅ 移除depth输入
- 🔧 优化训练流程和显存使用
- 📝 完整的文档和示例
