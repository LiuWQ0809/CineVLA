# GenDoP - 完整系统文档

## 📋 目录

1. [项目概述](#1-项目概述)
2. [环境配置与安装](#2-环境配置与安装)
3. [预训练模型](#3-预训练模型)
4. [快速开始](#4-快速开始)
5. [实时轨迹生成系统](#5-实时轨迹生成系统)
6. [视频轨迹生成功能](#6-视频轨迹生成功能)
7. [增强可视化与导出功能](#7-增强可视化与导出功能)
8. [快速参考卡片](#8-快速参考卡片)
9. [参数配置详解](#9-参数配置详解)
10. [性能优化与故障排除](#10-性能优化与故障排除)
11. [文件结构与输出](#11-文件结构与输出)
12. [高级功能与扩展](#12-高级功能与扩展)

---

## 1. 项目概述

GenDoP是一个基于文本输入的摄像机轨迹生成系统，发表于ICCV 2025。该项目能够根据自然语言描述生成高质量的摄像机运动轨迹，不需要深度信息或复杂的3D建模，仅通过文本描述就能创建专业级的摄像机动画。

### 核心特性

- 🎥 **纯文本驱动**: 仅需文本描述即可生成轨迹，无需深度信息
- 🎭 **多模式支持**: 支持运动模式和导演模式两种生成方式  
- 🚀 **实时生成**: 优化的实时轨迹生成工作流
- 📊 **丰富可视化**: 多种可视化格式和专业级渲染
- 🎬 **电影级质量**: 支持电影级摄像机运动生成
- 📱 **交互式操作**: 友好的命令行交互界面

### 技术特点

- **深度学习架构**: 基于PyTorch的Transformer架构
- **多模态融合**: 文本和视觉信息的有效结合
- **实时优化**: 针对实时应用场景的性能优化
- **跨平台支持**: 支持Linux、Windows、macOS
- **GPU加速**: 充分利用CUDA加速计算

---

## 2. 环境配置与安装

### 2.1 系统要求

- **操作系统**: Linux (Ubuntu 18.04+), Windows 10+, macOS 10.15+
- **Python版本**: Python 3.8-3.11 (推荐3.10)
- **GPU**: NVIDIA GPU with CUDA 11.0+ (推荐RTX 3080+)
- **内存**: 至少16GB RAM (推荐32GB)
- **存储**: 至少10GB可用空间

### 2.2 环境设置

```bash
# 1. 创建conda环境
conda create --name GenDoP python=3.10
conda activate GenDoP

# 2. 安装flash-attention (必须在其他依赖之前安装)
pip install flash-attn --no-build-isolation

# 3. 安装项目依赖
pip install -r requirements.txt

# 4. 验证安装
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
```

### 2.3 依赖包说明

| 包名 | 版本要求 | 用途 |
|------|----------|------|
| torch | >=2.0.0 | 深度学习框架 |
| torchvision | >=0.15.0 | 视觉处理 |
| flash-attn | >=2.0.0 | 注意力机制优化 |
| transformers | >=4.30.0 | Transformer模型 |
| opencv-python | >=4.5.0 | 图像视频处理 |
| matplotlib | >=3.5.0 | 可视化绘图 |
| numpy | >=1.21.0 | 数值计算 |
| scipy | >=1.7.0 | 科学计算 |
| pillow | >=8.3.0 | 图像处理 |

---

## 3. 预训练模型

GenDoP提供三个预训练模型，分别针对不同的应用场景优化：

### 3.1 模型下载

```bash
# 方法1: 使用wget下载 (推荐)
# 运动模式模型 - 精确动作控制
wget -O text_motion.safetensors "https://huggingface.co/Dubhe-zmc/GenDoP/resolve/main/checkpoints/text_motion.safetensors"

# 导演模式模型 - 电影风格描述 (默认推荐)
wget -O text_directorial.safetensors "https://huggingface.co/Dubhe-zmc/GenDoP/resolve/main/checkpoints/text_directorial.safetensors"

# RGBD模式模型 - 深度增强 (可选)
wget -O text_rgbd.safetensors "https://huggingface.co/Dubhe-zmc/GenDoP/resolve/main/checkpoints/text_rgbd.safetensors"

# 方法2: 使用huggingface-hub下载
pip install huggingface-hub
python -c "
from huggingface_hub import hf_hub_download
hf_hub_download(repo_id='Dubhe-zmc/GenDoP', filename='checkpoints/text_directorial.safetensors', local_dir='.')
"
```

### 3.2 模型特性对比

| 模型 | 文件大小 | 适用场景 | 文本描述风格 | 推荐程度 |
|------|----------|----------|--------------|----------|
| **text_directorial.safetensors** | ~2.1GB | 电影制作、艺术创作 | 导演意图、情感描述 | ⭐⭐⭐⭐⭐ |
| **text_motion.safetensors** | ~2.1GB | 精确控制、技术应用 | 具体动作指令 | ⭐⭐⭐⭐ |
| **text_rgbd.safetensors** | ~2.3GB | 深度感知应用 | 结合深度信息 | ⭐⭐⭐ |

### 3.3 文本提示示例

#### 导演模式 (text_directorial.safetensors)
```text
"smooth cinematic movement with elegant transitions"
"dramatic camera work emphasizing tension"
"gentle flowing motions for peaceful scenes"
"dynamic tracking shot following the subject"
"establishing shot with slow zoom reveal"
```

#### 运动模式 (text_motion.safetensors)
```text
"camera moves forward slowly then turns left"
"pan right then tilt down to reveal ground"
"steady zoom in followed by smooth pull back"
"horizontal tracking left to right"
"vertical tilt up from ground to sky"
```

---

## 4. 快速开始

### 4.1 一键运行脚本 🚀

最简单的使用方式是运行实时工作流脚本：

```bash
# 基础使用 - 交互式文本输入
./run_realtime_workflow.sh

# 直接指定文本
./run_realtime_workflow.sh --text "smooth cinematic movement"

# 快速预览 - 10秒生成
./run_realtime_workflow.sh --duration 10 --segment_length 4 --fps 2 --text "smooth preview"

# 电影质量 - 专业级输出
./run_realtime_workflow.sh --duration 60 --segment_length 12 --fps 5 --text "cinematic storytelling"
```

### 4.2 基础推理命令

```bash
# 激活环境
conda activate GenDoP

# 基础推理 - 使用默认模型
python realtime_trajectory_planner.py --text "your camera movement description"

# 指定模型
python realtime_trajectory_planner.py \
  --model text_directorial.safetensors \
  --text "smooth cinematic movement" \
  --duration 30

# 视频输入模式
python camera_trajectory_from_video.py \
  --video data/sample/video.mp4 \
  --text "camera movement description"
```

### 4.3 性能预设

| 预设 | 用途 | 完成时间 | 命令 |
|------|------|----------|------|
| 🚀 **快速** | 快速预览 | ~30秒 | `--duration 8 --segment_length 4 --fps 2` |
| ⚖️ **平衡** | 日常使用 | ~2分钟 | `--duration 30 --segment_length 8 --fps 5` |
| 🎭 **高质量** | 专业制作 | ~5分钟 | `--duration 60 --segment_length 12 --fps 10` |

---

## 5. 实时轨迹生成系统

GenDoP的核心功能是实时轨迹生成系统，它能够根据文本描述快速生成高质量的摄像机轨迹。

### 5.1 系统架构

```
实时轨迹生成系统
├── 文本处理模块
│   ├── 文本编码
│   ├── 语义解析
│   └── 意图理解
├── 轨迹生成核心
│   ├── Transformer编码器
│   ├── 位置预测器
│   └── 平滑优化器
├── 可视化模块
│   ├── 3D轨迹绘制
│   ├── 动画生成
│   └── 多格式导出
└── 交互界面
    ├── 命令行界面
    ├── 参数配置
    └── 实时反馈
```

### 5.2 核心特性

#### 实时处理能力
- **快速推理**: 单次轨迹生成 < 5秒
- **内存优化**: 最低8GB GPU内存要求
- **批量处理**: 支持并行生成多个轨迹
- **增量更新**: 支持实时轨迹调整

#### 文本理解能力
- **自然语言**: 支持自然语言描述
- **多语言**: 支持中英文混合输入
- **语义推理**: 智能理解摄像机运动意图
- **上下文感知**: 考虑前后文语义关系

### 5.3 使用流程

#### 标准工作流
```bash
# 1. 启动实时轨迹生成
./run_realtime_workflow.sh

# 2. 输入文本描述 (系统提示)
Enter camera movement description: smooth pan from left to right

# 3. 自动生成结果
# - 轨迹数据: data/results/video_realtime_20241201_143520.json
# - 动画文件: data/results/video_realtime_20241201_143520_simple_animation.gif

# 4. 查看结果
ls -la data/results/
```

#### 批量处理工作流
```bash
# 创建文本描述文件
cat > movement_descriptions.txt << EOF
smooth cinematic pan left to right
dramatic zoom in with slight rotation
gentle vertical tilt revealing landscape
dynamic tracking shot with depth
EOF

# 批量生成轨迹
while read text; do
  ./run_realtime_workflow.sh --text "$text" --duration 20
done < movement_descriptions.txt
```

### 5.4 高级配置

#### 轨迹质量控制
```bash
# 高精度模式
./run_realtime_workflow.sh \
  --segment_length 16 \
  --duration 60 \
  --fps 10 \
  --text "precise camera movement"

# 平滑优化模式
./run_realtime_workflow.sh \
  --smoothing_weight 0.8 \
  --interpolation_method "cubic" \
  --text "ultra smooth movement"
```

#### 实时交互模式
```bash
# 交互式参数调整
./run_realtime_workflow.sh --interactive

# 实时预览模式 (快速反馈)
./run_realtime_workflow.sh --preview_mode --duration 5
```

---

## 6. 视频轨迹生成功能

除了实时生成，GenDoP还支持基于视频输入的轨迹生成，这对于分析现有视频或创建匹配视频的轨迹非常有用。

### 6.1 功能特点

- 🎥 **视频输入**: 支持MP4, AVI, MOV等常见格式
- 📝 **文本驱动**: 通过自然语言描述期望的摄像机运动
- 🎭 **双模式支持**: Motion模式和Directorial模式
- 🚫 **无需深度**: 不需要深度图或3D信息
- 📊 **详细输出**: 轨迹数据、可视化和分析图表
- 🖼️ **关键帧提取**: 自动提取视频关键帧用于参考

### 6.2 快速使用脚本

我们提供了两个便于使用的bash脚本：

#### 方法1: 快速脚本 (推荐新手)
```bash
# Motion模式 - 运动描述
./quick_run.sh data/sample/video.mp4 "The camera moves right then forward" motion

# Directorial模式 - 导演意图
./quick_run.sh data/sample/video.mp4 "Camera reveals the scene dramatically" directorial

# 自定义参数
./quick_run.sh data/sample/video.mp4 "Camera description" motion 8 24
```

#### 方法2: 完整脚本 (高级用户)
```bash
# 基础使用
./run_trajectory_generation.sh -v data/sample/video.mp4 -t "Camera description" -m motion

# 多种导出格式
./run_trajectory_generation.sh \
  -v data/sample/video.mp4 \
  -t "Camera description" \
  -m directorial \
  -f 8 \
  -p 24 \
  --formats "json txt csv"

# 启用Blender渲染
./run_trajectory_generation.sh \
  -v data/sample/video.mp4 \
  -t "Camera description" \
  -m motion \
  --blender
```

### 6.3 参数说明

#### 快速脚本参数
| 参数 | 描述 | 示例 | 默认值 |
|------|------|------|--------|
| 视频文件 | 输入视频路径 | `data/sample/video.mp4` | 必需 |
| 文本描述 | 英文运动描述 | `"smooth camera movement"` | 必需 |
| 模式 | 生成模式 | `motion` 或 `directorial` | 必需 |
| 关键帧数 | 提取的关键帧数量 | `8` | 8 |
| 位姿数 | 生成的位姿数量 | `24` | 24 |

#### 完整脚本参数
| 参数 | 长参数 | 描述 | 示例 |
|------|--------|------|------|
| `-v` | `--video` | 视频文件路径 | `-v video.mp4` |
| `-t` | `--text` | 文本描述 | `-t "movement desc"` |
| `-m` | `--mode` | 生成模式 | `-m motion` |
| `-f` | `--frames` | 关键帧数 | `-f 8` |
| `-p` | `--poses` | 位姿数 | `-p 24` |
| | `--formats` | 导出格式 | `--formats "json csv"` |
| | `--blender` | 启用Blender | `--blender` |

### 6.4 输出结构

```
output_dir/
├── video_trajectory.json              # 主要轨迹数据
├── video_metadata.json                # 元数据信息
├── video_trajectory_visualization.png # 3D轨迹可视化
├── video_trajectory_timeline.png      # 时序分析图
└── video_key_frames/                  # 关键帧目录
    ├── frame_000.jpg
    ├── frame_001.jpg
    └── ...
```

---

## 7. 增强可视化与导出功能

GenDoP提供了强大的可视化和多格式导出功能，满足不同应用场景的需求。

### 7.1 多格式导出支持

#### JSON格式 (默认)
- **用途**: 原始格式，包含完整轨迹数据
- **特点**: 包含变换矩阵、四元数、平移等完整信息
- **文件**: `{name}_trajectory.json`

#### TXT格式
- **用途**: 纯文本格式，便于脚本处理
- **格式**: 每行一个位姿 `frame_id x y z r11 r12 r13 r21 r22 r23 r31 r32 r33`
- **文件**: `{name}_trajectory.txt`
- **示例**:
  ```
  000 -0.003359 -0.003359 -0.003359 0.997700 0.049067 -0.046767 ...
  001 -0.002239 -0.004478 -0.004478 0.996755 0.049838 -0.063206 ...
  ```

#### CSV格式
- **用途**: 表格格式，可用Excel、Python pandas等处理
- **字段**: frame, pos_x, pos_y, pos_z, rot_11-33, quat_w, quat_x, quat_y, quat_z
- **文件**: `{name}_trajectory.csv`

#### PLY格式 (点云)
- **用途**: 3D点云格式，可用MeshLab、CloudCompare等查看
- **特点**: 轨迹点带颜色渐变（红→蓝），直观显示运动路径
- **文件**: `{name}_trajectory.ply`

#### Blender格式
- **用途**: 兼容Blender的NeRF格式JSON
- **特点**: 标准变换矩阵格式，可直接用于Blender可视化
- **文件**: `{name}_blender.json`

### 7.2 Blender高质量可视化

#### 功能特点
- **轨迹线**: 3D NURBS曲线显示完整运动路径
- **摄像机模型**: 关键位置放置立方体代表摄像机
- **颜色渐变**: 时序颜色编码（蓝→红）
- **专业照明**: 太阳光照明设置
- **高分辨率**: 1920x1080 PNG输出

#### 使用方法
```bash
# 启用Blender渲染
python camera_trajectory_from_video.py \
  --video video.mp4 \
  --text "camera movement description" \
  --enable_blender \
  --blender_path /path/to/blender

# 多格式导出
python camera_trajectory_from_video.py \
  --video video.mp4 \
  --text "description" \
  --export_formats json txt csv ply blender
```

#### 生成文件
- `{name}_blender_render.png`: 高质量渲染图像
- `{name}_blender_render.py`: Blender脚本（可重用）

### 7.3 可视化应用场景

#### 数据分析
- **CSV格式**: Python/R统计分析
- **TXT格式**: 自定义脚本处理
- **JSON格式**: Web应用和API集成

#### 3D可视化
- **PLY格式**: MeshLab/CloudCompare轨迹查看
- **Blender格式**: 专业3D动画制作
- **PNG图像**: 报告和演示使用

#### 跨平台兼容
- **Windows**: Excel查看CSV，Paint3D查看PLY
- **macOS**: Numbers查看CSV，Blender查看3D
- **Linux**: LibreOffice查看CSV，Open3D查看PLY

---

## 8. 快速参考卡片

这是最常用命令的快速参考，适合日常使用时查阅。

### 8.1 一键命令 (最常用)

```bash
# 基础运行 - 默认参数，交互式文本输入
./run_realtime_workflow.sh

# 快速预览 - 10秒生成
./run_realtime_workflow.sh --duration 10 --segment_length 4 --fps 2 --text "smooth preview"

# 电影质量 - 专业级输出
./run_realtime_workflow.sh --duration 60 --segment_length 12 --fps 5 --text "cinematic storytelling"
```

### 8.2 核心参数速查

| 参数 | 默认值 | 推荐范围 | 说明 |
|------|--------|----------|------|
| `--duration` | 60 | 5-300 | 生成时长(秒) |
| `--segment_length` | 8 | 3-16 | 轨迹段长度 |
| `--fps` | 5 | 1-60 | 处理帧率 |
| `--text` | 交互输入 | - | 运动描述文本 |

### 8.3 模式选择

```bash
# 导演模式 (电影风格描述) - 默认推荐
--model text_directorial.safetensors --text "dramatic cinematic movement"

# 运动模式 (精确动作指令)
--model text_motion.safetensors --text "camera pans left then tilts up"
```

### 8.4 性能预设

```bash
# 🚀 快速 (30秒完成)
./run_realtime_workflow.sh --duration 8 --segment_length 4 --fps 2

# ⚖️ 平衡 (2分钟完成)  
./run_realtime_workflow.sh --duration 30 --segment_length 8 --fps 5

# 🎭 高质量 (5分钟完成)
./run_realtime_workflow.sh --duration 60 --segment_length 12 --fps 10
```

### 8.5 文本提示示例

#### 导演模式文本:
- `"smooth cinematic movement with elegant transitions"`
- `"dramatic camera work emphasizing tension"`
- `"gentle flowing motions for peaceful scenes"`

#### 运动模式文本:
- `"camera moves forward slowly then turns left"`
- `"pan right then tilt down to reveal ground"`
- `"steady zoom in followed by smooth pull back"`

---

## 9. 参数配置详解

### 9.1 轨迹生成参数

#### 时间控制参数
| 参数 | 说明 | 默认值 | 推荐范围 | 影响 |
|------|------|--------|----------|------|
| `duration` | 轨迹总时长(秒) | 60 | 5-300 | 生成时间、文件大小 |
| `segment_length` | 单个轨迹段长度 | 8 | 3-16 | 平滑度、计算精度 |
| `fps` | 处理帧率 | 5 | 1-60 | 精度、生成速度 |

#### 质量控制参数
| 参数 | 说明 | 默认值 | 推荐设置 |
|------|------|--------|----------|
| `smoothing_weight` | 平滑权重 | 0.5 | 0.3-0.8 |
| `interpolation_method` | 插值方法 | linear | linear/cubic/spline |
| `noise_level` | 噪声水平 | 0.1 | 0.05-0.2 |

#### 模型选择参数
| 参数 | 说明 | 可选值 | 推荐场景 |
|------|------|--------|----------|
| `model` | 预训练模型 | text_directorial.safetensors | 电影制作、艺术创作 |
| | | text_motion.safetensors | 精确控制、技术应用 |
| | | text_rgbd.safetensors | 深度感知应用 |

### 9.2 可视化参数

#### 动画生成参数
| 参数 | 说明 | 默认值 | 用途 |
|------|------|--------|------|
| `animation_fps` | 动画帧率 | 10 | 控制动画流畅度 |
| `animation_duration` | 动画时长 | 5.0 | 控制GIF长度 |
| `point_size` | 点大小 | 50 | 可视化点的大小 |
| `line_width` | 线宽 | 2 | 轨迹线的粗细 |

#### 渲染质量参数
| 参数 | 说明 | 可选值 | 质量影响 |
|------|------|--------|----------|
| `figure_size` | 图像尺寸 | (12, 8) | 输出分辨率 |
| `dpi` | 图像DPI | 100 | 图像清晰度 |
| `color_scheme` | 颜色方案 | viridis/plasma/cool | 视觉效果 |

### 9.3 输出控制参数

#### 文件格式参数
| 参数 | 说明 | 可选值 | 用途 |
|------|------|--------|------|
| `export_formats` | 导出格式 | json,txt,csv,ply,blender | 多格式支持 |
| `output_dir` | 输出目录 | data/results | 文件组织 |
| `filename_prefix` | 文件名前缀 | video | 文件命名 |

#### Blender渲染参数
| 参数 | 说明 | 默认值 | 说明 |
|------|------|--------|------|
| `enable_blender` | 启用Blender渲染 | False | 高质量可视化 |
| `blender_path` | Blender路径 | blender | 可执行文件路径 |
| `render_resolution` | 渲染分辨率 | (1920, 1080) | 输出图像尺寸 |

### 9.4 性能优化参数

#### 内存管理参数
| 参数 | 说明 | 默认值 | 优化目标 |
|------|------|--------|----------|
| `batch_size` | 批处理大小 | 1 | 内存使用 |
| `max_memory_gb` | 最大内存使用 | 16 | 系统稳定性 |
| `cache_size` | 缓存大小 | 1000 | 计算速度 |

#### 计算优化参数
| 参数 | 说明 | 默认值 | 性能影响 |
|------|------|--------|----------|
| `num_workers` | 工作进程数 | 4 | 并行计算 |
| `use_cuda` | 使用GPU加速 | True | 计算速度 |
| `precision` | 计算精度 | float32 | 速度vs精度 |

---

## 10. 性能优化与故障排除

### 10.1 性能优化建议

#### 硬件优化
```bash
# 检查GPU状态
nvidia-smi

# 优化GPU内存使用
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

# 设置CUDA设备
export CUDA_VISIBLE_DEVICES=0
```

#### 参数优化
```bash
# 内存受限时 - 减少批大小和轨迹长度
./run_realtime_workflow.sh \
  --segment_length 4 \
  --fps 2 \
  --duration 15

# 速度优先 - 简化可视化
./run_realtime_workflow.sh \
  --simple_animation \
  --no_timeline_plot \
  --duration 10

# 质量优先 - 增加计算精度
./run_realtime_workflow.sh \
  --segment_length 16 \
  --fps 10 \
  --smoothing_weight 0.8
```

#### 系统优化
```bash
# 清理缓存
python -c "
import torch
torch.cuda.empty_cache()
print('CUDA cache cleared')
"

# 监控系统资源
htop  # CPU和内存监控
watch -n 1 nvidia-smi  # GPU监控
```

### 10.2 故障排除

#### 常见错误及解决方案

##### 错误1: CUDA内存不足
```
RuntimeError: CUDA out of memory
```
**解决方案**:
```bash
# 方法1: 减少参数
./run_realtime_workflow.sh --segment_length 4 --fps 2

# 方法2: 使用CPU模式
./run_realtime_workflow.sh --device cpu

# 方法3: 清理GPU内存
python -c "import torch; torch.cuda.empty_cache()"
```

##### 错误2: 模型文件缺失
```
FileNotFoundError: text_directorial.safetensors not found
```
**解决方案**:
```bash
# 重新下载模型
wget -O text_directorial.safetensors \
  "https://huggingface.co/Dubhe-zmc/GenDoP/resolve/main/checkpoints/text_directorial.safetensors"

# 检查文件完整性
ls -lh *.safetensors
```

##### 错误3: 依赖包版本冲突
```
ImportError: No module named 'flash_attn'
```
**解决方案**:
```bash
# 重新安装flash-attention
pip uninstall flash-attn -y
pip install flash-attn --no-build-isolation

# 验证安装
python -c "import flash_attn; print('Flash Attention OK')"
```

##### 错误4: 权限问题
```
PermissionError: [Errno 13] Permission denied: 'data/results'
```
**解决方案**:
```bash
# 创建输出目录并设置权限
mkdir -p data/results
chmod 755 data/results

# 检查磁盘空间
df -h
```

#### 调试工具

##### 系统状态检查
```bash
# 创建系统检查脚本
cat > system_check.sh << 'EOF'
#!/bin/bash
echo "=== GenDoP系统状态检查 ==="
echo "Python版本: $(python --version)"
echo "PyTorch版本: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA可用: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "GPU数量: $(python -c 'import torch; print(torch.cuda.device_count())')"
echo "可用内存: $(free -h | grep Mem | awk '{print $7}')"
echo "磁盘空间: $(df -h . | tail -1 | awk '{print $4}')"
echo "模型文件:"
ls -lh *.safetensors 2>/dev/null || echo "  无模型文件"
EOF

chmod +x system_check.sh
./system_check.sh
```

##### 日志调试
```bash
# 启用详细日志
export PYTHONPATH=$PWD:$PYTHONPATH
export CUDA_LAUNCH_BLOCKING=1

# 运行并保存日志
./run_realtime_workflow.sh --text "test" --verbose 2>&1 | tee debug.log

# 查看错误信息
grep -i "error\|exception\|failed" debug.log
```

### 10.3 性能基准测试

#### 测试不同配置的性能
```bash
# 性能测试脚本
cat > benchmark.sh << 'EOF'
#!/bin/bash
echo "GenDoP性能基准测试"
echo "===================="

configs=(
  "8 4 2"    # 快速模式
  "30 8 5"   # 平衡模式  
  "60 12 10" # 高质量模式
)

for config in "${configs[@]}"; do
  duration=$(echo $config | cut -d' ' -f1)
  segment=$(echo $config | cut -d' ' -f2) 
  fps=$(echo $config | cut -d' ' -f3)
  
  echo "测试配置: duration=$duration, segment_length=$segment, fps=$fps"
  start_time=$(date +%s)
  
  ./run_realtime_workflow.sh \
    --duration $duration \
    --segment_length $segment \
    --fps $fps \
    --text "benchmark test movement" \
    --quiet
    
  end_time=$(date +%s)
  elapsed=$((end_time - start_time))
  echo "完成时间: ${elapsed}秒"
  echo "--------------------"
done
EOF

chmod +x benchmark.sh
./benchmark.sh
```

---

## 11. 文件结构与输出

### 11.1 项目文件结构

```
GenDoP/
├── 核心代码
│   ├── realtime_trajectory_planner.py    # 实时轨迹规划器
│   ├── camera_trajectory_from_video.py   # 视频轨迹生成
│   ├── create_simple_animation.py        # 动画生成器
│   └── core/                             # 核心算法模块
│       ├── foundation_stereo.py          # 基础立体视觉
│       ├── geometry.py                   # 几何计算
│       ├── extractor.py                  # 特征提取
│       └── update.py                     # 轨迹更新
├── 脚本工具
│   ├── run_realtime_workflow.sh          # 主工作流脚本
│   ├── run_trajectory_generation.sh      # 轨迹生成脚本
│   ├── quick_run.sh                      # 快速运行脚本
│   └── generate_trajectory_gif.sh        # GIF生成脚本
├── 预训练模型
│   ├── text_directorial.safetensors      # 导演模式模型
│   ├── text_motion.safetensors           # 运动模式模型
│   └── text_rgbd.safetensors             # RGBD模式模型
├── 数据目录
│   ├── sample/                           # 示例数据
│   └── results/                          # 输出结果
└── 文档
    ├── README.md                         # 项目主文档
    ├── COMPLETE_SYSTEM_GUIDE.md          # 完整系统指南
    ├── QUICK_REFERENCE.md                # 快速参考
    └── 其他文档...
```

### 11.2 输出文件结构

#### 实时轨迹生成输出 (新的文件夹结构)
```
data/results/
├── 20241201_143520_video_name/           # 时间戳+视频名文件夹
│   ├── session_info.json                # 会话信息
│   ├── video_name_realtime_20241201_143520.json           # 轨迹数据
│   ├── video_name_realtime_20241201_143520_simple_animation.gif # 动画文件
│   ├── video_name_realtime_20241201_143520_timeline.png   # 时序图
│   └── video_name_realtime_20241201_143520_keyframes/     # 关键帧
│       ├── frame_000.jpg
│       ├── frame_001.jpg
│       └── ...
├── 20241201_150830_another_video/        # 另一个会话
│   └── ...
└── latest_session -> 20241201_150830_another_video/  # 最新会话软链接
```

#### 视频轨迹生成输出
```
output_dir/
├── {video_name}_trajectory.json          # 主要轨迹数据
├── {video_name}_metadata.json            # 元数据信息
├── {video_name}_trajectory.txt           # TXT格式轨迹
├── {video_name}_trajectory.csv           # CSV格式轨迹
├── {video_name}_trajectory.ply           # PLY点云格式
├── {video_name}_blender.json             # Blender格式
├── {video_name}_trajectory_visualization.png  # 3D可视化
├── {video_name}_trajectory_timeline.png  # 时序分析图
├── {video_name}_blender_render.png       # Blender渲染 (可选)
├── {video_name}_blender_render.py        # Blender脚本 (可选)
└── {video_name}_key_frames/              # 关键帧目录
    ├── frame_000.jpg
    ├── frame_001.jpg
    └── ...
```

### 11.3 数据格式详解

#### JSON轨迹格式
```json
{
  "metadata": {
    "version": "1.0",
    "timestamp": "2024-12-01T14:35:20",
    "model": "text_directorial.safetensors",
    "text_description": "smooth cinematic movement",
    "duration": 30,
    "fps": 5,
    "total_frames": 150
  },
  "camera_trajectory": [
    {
      "frame": 0,
      "timestamp": 0.0,
      "position": [0.0, 0.0, 0.0],
      "rotation_matrix": [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0], 
        [0.0, 0.0, 1.0]
      ],
      "quaternion": [1.0, 0.0, 0.0, 0.0],
      "transformation_matrix": [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
      ]
    }
  ]
}
```

#### TXT轨迹格式
```
# GenDoP轨迹文件
# 格式: frame_id x y z r11 r12 r13 r21 r22 r23 r31 r32 r33
000 0.000000 0.000000 0.000000 1.000000 0.000000 0.000000 0.000000 1.000000 0.000000 0.000000 0.000000 1.000000
001 0.001234 0.000567 0.000890 0.999800 0.012000 0.001500 -0.012000 0.999700 0.002300 -0.001500 -0.002300 0.999600
```

#### CSV轨迹格式
```csv
frame,pos_x,pos_y,pos_z,rot_11,rot_12,rot_13,rot_21,rot_22,rot_23,rot_31,rot_32,rot_33,quat_w,quat_x,quat_y,quat_z
0,0.000000,0.000000,0.000000,1.000000,0.000000,0.000000,0.000000,1.000000,0.000000,0.000000,0.000000,1.000000,1.000000,0.000000,0.000000,0.000000
1,0.001234,0.000567,0.000890,0.999800,0.012000,0.001500,-0.012000,0.999700,0.002300,-0.001500,-0.002300,0.999600,0.999900,0.006000,0.001150,0.000750
```

### 11.4 文件命名规则

#### 命名约定
- **时间戳格式**: `YYYYMMDD_HHMMSS` (如: 20241201_143520)
- **文件夹命名**: `{时间戳}_{视频名}` (如: 20241201_143520_sample_video)
- **文件命名**: `{视频名}_realtime_{时间戳}.{扩展名}`

#### 示例文件名
```
实时生成:
- 文件夹: 20241201_143520_nature_scene
- 轨迹: nature_scene_realtime_20241201_143520.json
- 动画: nature_scene_realtime_20241201_143520_simple_animation.gif

视频生成:
- 轨迹: city_walk_trajectory.json
- 可视化: city_walk_trajectory_visualization.png
- Blender: city_walk_blender_render.png
```

---

## 12. 高级功能与扩展

### 12.1 API集成

GenDoP支持通过Python API进行程序化调用，方便集成到其他应用中。

#### Python API使用
```python
from realtime_trajectory_planner import RealtimeTrajectoryPlanner

# 初始化规划器
planner = RealtimeTrajectoryPlanner(
    model_path='text_directorial.safetensors',
    device='cuda'
)

# 生成轨迹
trajectory = planner.generate_trajectory(
    text_description="smooth cinematic movement",
    duration=30,
    fps=5
)

# 保存结果
planner.save_trajectory(trajectory, 'output/my_trajectory.json')

# 生成动画
planner.create_animation(trajectory, 'output/animation.gif')
```

#### 批量处理API
```python
import os
from pathlib import Path

# 批量处理文本描述
descriptions = [
    "smooth pan from left to right",
    "dramatic zoom in with rotation", 
    "gentle vertical tilt movement",
    "dynamic tracking shot"
]

results = []
for i, desc in enumerate(descriptions):
    print(f"Processing {i+1}/{len(descriptions)}: {desc}")
    
    trajectory = planner.generate_trajectory(
        text_description=desc,
        duration=20,
        segment_length=8
    )
    
    output_path = f'batch_output/trajectory_{i:03d}.json'
    planner.save_trajectory(trajectory, output_path)
    results.append(output_path)

print(f"Generated {len(results)} trajectories")
```

### 12.2 自定义模型训练

虽然GenDoP提供了预训练模型，但也支持在特定数据集上进行微调。

#### 数据准备
```python
# 训练数据格式
train_data = {
    "text_descriptions": [
        "camera moves smoothly to the right",
        "dramatic zoom with slight rotation",
        # ... 更多描述
    ],
    "trajectories": [
        # 对应的轨迹数据 (numpy arrays)
        trajectory_1,
        trajectory_2,
        # ...
    ]
}
```

#### 微调脚本
```bash
# 使用自定义数据进行微调
python train_custom_model.py \
  --base_model text_directorial.safetensors \
  --train_data custom_dataset.json \
  --output_model custom_model.safetensors \
  --epochs 10 \
  --learning_rate 1e-5
```

### 12.3 高级可视化定制

#### 自定义动画样式
```python
from create_simple_animation import AnimationGenerator

# 创建自定义动画生成器
generator = AnimationGenerator(
    style='cinematic',  # 预设样式
    color_scheme='sunset',  # 颜色主题
    camera_model='detailed'  # 摄像机模型详细程度
)

# 高级动画配置
animation_config = {
    'fps': 24,
    'duration': 10.0,
    'resolution': (1920, 1080),
    'point_size': 100,
    'trail_length': 20,
    'camera_size': 0.1,
    'lighting': 'studio',
    'background': 'gradient'
}

# 生成动画
generator.create_animation(
    trajectory_path='trajectory.json',
    output_path='custom_animation.mp4',
    config=animation_config
)
```

#### Blender集成脚本
```python
# 高级Blender渲染脚本
blender_script = """
import bpy
import json
import mathutils

# 加载轨迹数据
with open('trajectory.json', 'r') as f:
    data = json.load(f)

# 创建摄像机路径
curve = bpy.data.curves.new('camera_path', 'CURVE')
curve.dimensions = '3D'
spline = curve.splines.new('NURBS')

# 添加控制点
trajectory = data['camera_trajectory']
spline.points.add(len(trajectory) - 1)

for i, point in enumerate(trajectory):
    spline.points[i].co = (*point['position'], 1.0)

# 创建路径对象
path_obj = bpy.data.objects.new('CameraPath', curve)
bpy.context.collection.objects.link(path_obj)

# 设置摄像机跟随路径
camera = bpy.data.objects['Camera']
constraint = camera.constraints.new('FOLLOW_PATH')
constraint.target = path_obj

# 渲染设置
scene = bpy.context.scene
scene.render.resolution_x = 1920
scene.render.resolution_y = 1080
scene.render.filepath = 'rendered_trajectory.png'

# 执行渲染
bpy.ops.render.render(write_still=True)
"""

# 运行Blender脚本
import subprocess
subprocess.run([
    'blender', '-b', '-P', 'advanced_render.py'
])
```

### 12.4 性能监控与分析

#### 实时性能监控
```python
import time
import psutil
import torch
from contextlib import contextmanager

@contextmanager
def performance_monitor(operation_name):
    """性能监控上下文管理器"""
    start_time = time.time()
    start_memory = psutil.virtual_memory().used
    if torch.cuda.is_available():
        start_gpu_memory = torch.cuda.memory_allocated()
    
    print(f"开始 {operation_name}...")
    
    try:
        yield
    finally:
        end_time = time.time()
        end_memory = psutil.virtual_memory().used
        
        elapsed_time = end_time - start_time
        memory_diff = (end_memory - start_memory) / 1024 / 1024  # MB
        
        print(f"{operation_name} 完成:")
        print(f"  耗时: {elapsed_time:.2f} 秒")
        print(f"  内存变化: {memory_diff:.1f} MB")
        
        if torch.cuda.is_available():
            end_gpu_memory = torch.cuda.memory_allocated()
            gpu_memory_diff = (end_gpu_memory - start_gpu_memory) / 1024 / 1024
            print(f"  GPU内存变化: {gpu_memory_diff:.1f} MB")

# 使用示例
with performance_monitor("轨迹生成"):
    trajectory = planner.generate_trajectory(
        text_description="complex camera movement",
        duration=60
    )
```

#### 批量性能分析
```python
import pandas as pd
import matplotlib.pyplot as plt

def benchmark_configurations():
    """基准测试不同配置的性能"""
    configs = [
        {'duration': 10, 'segment_length': 4, 'fps': 2},
        {'duration': 30, 'segment_length': 8, 'fps': 5},
        {'duration': 60, 'segment_length': 12, 'fps': 10},
    ]
    
    results = []
    
    for config in configs:
        with performance_monitor(f"配置 {config}"):
            start_time = time.time()
            
            trajectory = planner.generate_trajectory(
                text_description="benchmark test",
                **config
            )
            
            end_time = time.time()
            
            results.append({
                'config': str(config),
                'duration': config['duration'],
                'time_taken': end_time - start_time,
                'fps_actual': config['duration'] / (end_time - start_time)
            })
    
    # 生成性能报告
    df = pd.DataFrame(results)
    print("\n性能基准测试结果:")
    print(df.to_string(index=False))
    
    # 绘制性能图表
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.bar(range(len(results)), df['time_taken'])
    plt.xlabel('配置')
    plt.ylabel('生成时间 (秒)')
    plt.title('不同配置的生成时间')
    
    plt.subplot(1, 2, 2) 
    plt.bar(range(len(results)), df['fps_actual'])
    plt.xlabel('配置')
    plt.ylabel('实际FPS')
    plt.title('不同配置的处理速度')
    
    plt.tight_layout()
    plt.savefig('performance_benchmark.png', dpi=150)
    plt.show()

# 运行基准测试
benchmark_configurations()
```

### 12.5 云端部署

#### Docker容器化
```dockerfile
# Dockerfile
FROM nvidia/cuda:11.8-devel-ubuntu20.04

# 安装系统依赖
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    git \
    wget \
    && rm -rf /var/lib/apt/lists/*

# 设置工作目录
WORKDIR /app

# 复制项目文件
COPY . /app/

# 安装Python依赖
RUN pip3 install --no-cache-dir -r requirements.txt
RUN pip3 install flash-attn --no-build-isolation

# 下载预训练模型
RUN wget -O text_directorial.safetensors \
    "https://huggingface.co/Dubhe-zmc/GenDoP/resolve/main/checkpoints/text_directorial.safetensors"

# 设置环境变量
ENV PYTHONPATH=/app
ENV CUDA_VISIBLE_DEVICES=0

# 暴露端口
EXPOSE 8000

# 启动命令
CMD ["python3", "api_server.py"]
```

#### API服务器
```python
# api_server.py
from flask import Flask, request, jsonify
from realtime_trajectory_planner import RealtimeTrajectoryPlanner
import base64
import io

app = Flask(__name__)
planner = RealtimeTrajectoryPlanner()

@app.route('/generate_trajectory', methods=['POST'])
def generate_trajectory():
    try:
        data = request.json
        text_description = data.get('text_description')
        duration = data.get('duration', 30)
        fps = data.get('fps', 5)
        
        # 生成轨迹
        trajectory = planner.generate_trajectory(
            text_description=text_description,
            duration=duration,
            fps=fps
        )
        
        # 生成动画
        animation_data = planner.create_animation_data(trajectory)
        
        # 编码为base64
        animation_b64 = base64.b64encode(animation_data).decode('utf-8')
        
        return jsonify({
            'success': True,
            'trajectory': trajectory.tolist(),
            'animation': animation_b64,
            'metadata': {
                'text_description': text_description,
                'duration': duration,
                'fps': fps
            }
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy'})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000, debug=False)
```

#### 部署脚本
```bash
#!/bin/bash
# deploy.sh

# 构建Docker镜像
docker build -t gendop:latest .

# 运行容器
docker run -d \
  --name gendop-service \
  --gpus all \
  -p 8000:8000 \
  -v $(pwd)/data:/app/data \
  gendop:latest

# 健康检查
sleep 10
curl -f http://localhost:8000/health || exit 1

echo "GenDoP服务已成功部署到 http://localhost:8000"
```

---

## 总结

本文档涵盖了GenDoP系统的所有功能和使用方法，从基础安装到高级扩展，为用户提供了全面的指导。GenDoP作为一个强大的文本驱动摄像机轨迹生成工具，能够满足从简单预览到专业制作的各种需求。

### 主要特点回顾：
- 🎥 **纯文本驱动**：仅需文本描述即可生成专业轨迹
- 🚀 **实时生成**：优化的工作流程，快速生成高质量结果
- 🎭 **多模式支持**：运动模式和导演模式适应不同场景
- 📊 **丰富输出**：多种格式导出和专业级可视化
- 🔧 **易于使用**：完善的脚本工具和交互界面
- 🌐 **扩展性强**：支持API集成、自定义训练和云端部署

无论您是初学者还是专业用户，都可以根据本文档快速上手并充分利用GenDoP的强大功能。如果在使用过程中遇到问题，请参考故障排除章节或查阅相关的专项文档。
