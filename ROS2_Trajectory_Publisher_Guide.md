# ROS2轨迹点发布器使用说明

## 功能描述

这个ROS2轨迹点发布器可以读取GenDoP生成的轨迹JSON文件，并按照指定的频率和顺序将轨迹点作为`geometry_msgs/Pose`消息发布到ROS2 topic。

## 主要特性

- ✅ **多轨迹支持**: 支持包含多个风格轨迹的数据集文件
- ✅ **智能选择**: 可指定风格和轨迹ID，或随机选择
- ✅ **完整变换**: 自动从transform_matrix、position、quaternion等字段提取位置和旋转信息
- ✅ **坐标系正确**: 正确处理GenDoP的右手坐标系轨迹数据
- ✅ **循环播放**: 支持轨迹循环播放
- ✅ **实时发布**: 可调节发布频率

## 安装依赖

### ROS2环境
```bash
# Ubuntu 22.04 (推荐)
sudo apt update
sudo apt install ros-humble-desktop
source /opt/ros/humble/setup.bash

# 安装Python ROS2包
pip install rclpy geometry-msgs
```

### 或者使用conda
```bash
conda install -c robostack ros-humble-rclpy
conda install -c robostack ros-humble-geometry-msgs
```

## 使用方法

### 1. 基本用法
```bash
# 随机选择轨迹发布
python trajectory_publisher_ros2.py -j constrained_trajectories/all_styles_dataset_20250918_122738.json

# 指定发布频率
python trajectory_publisher_ros2.py -j trajectory.json -r 20.0

# 指定topic名称
python trajectory_publisher_ros2.py -j trajectory.json -t /robot/target_pose
```

### 2. 轨迹选择
```bash
# 指定轨迹风格
python trajectory_publisher_ros2.py -j dataset.json -s orbit

# 指定具体轨迹ID
python trajectory_publisher_ros2.py -j dataset.json -s push_in -i 5

# 查看可用风格
python trajectory_publisher_ros2.py -j dataset.json --list_styles
```

### 3. 高级选项
```bash
# 循环播放
python trajectory_publisher_ros2.py -j trajectory.json -l

# 完整参数示例
python trajectory_publisher_ros2.py \
  --json_file constrained_trajectories/all_styles_dataset_20250918_122738.json \
  --style orbit \
  --trajectory_id 3 \
  --rate 15.0 \
  --topic /cr/ee_target_position \
  --loop
```

## 参数说明

| 参数 | 简写 | 类型 | 默认值 | 说明 |
|------|------|------|--------|------|
| `--json_file` | `-j` | str | **必需** | 轨迹JSON文件路径 |
| `--rate` | `-r` | float | 10.0 | 发布频率(Hz) |
| `--topic` | `-t` | str | `/cr/ee_target_position` | ROS2 topic名称 |
| `--style` | `-s` | str | 随机 | 轨迹风格选择 |
| `--trajectory_id` | `-i` | int | 随机 | 特定轨迹ID |
| `--loop` | `-l` | bool | False | 是否循环播放 |
| `--list_styles` | - | bool | False | 列出可用风格 |

### 支持的轨迹风格
- `push_in` - 推镜头
- `pull_out` - 拉镜头  
- `pan` - 摇镜头
- `tracking` - 移镜头
- `follow` - 跟镜头
- `orbit` - 环绕镜头
- `angle` - 角度镜头
- `complex` - 复合镜头

## 输出消息格式

发布的消息类型为`geometry_msgs/Pose`：

```yaml
geometry_msgs/Pose:
  position:
    x: float64    # X坐标 (米)
    y: float64    # Y坐标 (米) 
    z: float64    # Z坐标 (米)
  orientation:
    x: float64    # 四元数x分量
    y: float64    # 四元数y分量
    z: float64    # 四元数z分量
    w: float64    # 四元数w分量
```

## 坐标系说明

- **坐标系**: 右手坐标系
- **原点**: 第一帧相机位置
- **X轴**: 向右
- **Y轴**: 向上
- **Z轴**: 向前
- **单位**: 位置为米，旋转为四元数

## 测试功能

在没有ROS2环境的情况下，可以使用测试脚本验证JSON解析：

```bash
# 测试JSON解析功能
python test_trajectory_parsing.py -j trajectory.json

# 列出风格
python test_trajectory_parsing.py -j dataset.json --list_styles

# 测试特定轨迹
python test_trajectory_parsing.py -j dataset.json -s orbit -i 5
```

## 使用示例

### 示例1: 发布环绕镜头轨迹
```bash
python trajectory_publisher_ros2.py \
  -j constrained_trajectories/all_styles_dataset_20250918_122738.json \
  -s orbit \
  -r 10.0 \
  -t /cr/ee_target_position
```

### 示例2: 循环播放推镜头轨迹
```bash
python trajectory_publisher_ros2.py \
  -j constrained_trajectories/all_styles_dataset_20250918_122738.json \
  -s push_in \
  -i 0 \
  --loop \
  -r 5.0
```

### 示例3: 单个轨迹文件
```bash
python trajectory_publisher_ros2.py \
  -j exported_trajectories/sample_orbit_trajectory.json \
  -r 20.0
```

## 监听轨迹点

使用ROS2命令行工具监听发布的轨迹点：

```bash
# 监听topic
ros2 topic echo /cr/ee_target_position

# 查看topic信息
ros2 topic info /cr/ee_target_position

# 查看发布频率
ros2 topic hz /cr/ee_target_position
```

## 日志输出示例

```
=== ROS2轨迹发布器已启动 ===
JSON文件: constrained_trajectories/all_styles_dataset_20250918_122738.json
轨迹风格: orbit
轨迹描述: dramatic orbit shot, rotating around subject smoothly
轨迹ID: 5
轨迹点数: 30
发布频率: 10.0 Hz
Topic名称: /cr/ee_target_position
循环模式: 否
按 Ctrl+C 停止

[INFO] [1726742901.123456] [trajectory_publisher]: 轨迹发布器已启动
[INFO] [1726742901.234567] [trajectory_publisher]: 发布轨迹点 [1/30] Frame: 0 Pos: (0.0000, 0.0000, 0.0000) Ori: (1.0000, 0.0000, 0.0000, 0.0000)
[INFO] [1726742901.334567] [trajectory_publisher]: 发布轨迹点 [2/30] Frame: 1 Pos: (0.0000, 0.0000, 0.0000) Ori: (0.9999, -0.0078, -0.0078, -0.0078)
...
```

## 故障排除

### 1. ModuleNotFoundError: No module named 'rclpy'
```bash
# 安装ROS2 Python包
sudo apt install ros-humble-rclpy
# 或
pip install rclpy
```

### 2. JSON文件格式错误
```bash
# 使用测试脚本验证JSON格式
python test_trajectory_parsing.py -j your_file.json --list_styles
```

### 3. 轨迹选择错误
```bash
# 先查看可用的轨迹风格
python trajectory_publisher_ros2.py -j dataset.json --list_styles
```

### 4. Topic连接问题
```bash
# 检查ROS2环境
source /opt/ros/humble/setup.bash
ros2 topic list
```

## 集成到机器人系统

可以将此发布器集成到机器人控制系统中：

```python
# 在机器人控制节点中订阅轨迹点
import rclpy
from geometry_msgs.msg import Pose

class RobotController(Node):
    def __init__(self):
        super().__init__('robot_controller')
        self.subscription = self.create_subscription(
            Pose,
            '/cr/ee_target_position',
            self.pose_callback,
            10
        )
    
    def pose_callback(self, msg):
        # 将轨迹点发送给机器人控制器
        position = [msg.position.x, msg.position.y, msg.position.z]
        orientation = [msg.orientation.w, msg.orientation.x, 
                      msg.orientation.y, msg.orientation.z]
        
        # 控制机器人移动到目标位置
        self.move_robot_to_pose(position, orientation)
```

---

这个ROS2轨迹发布器为GenDoP生成的相机轨迹提供了完整的ROS2集成解决方案，方便在机器人系统中使用。