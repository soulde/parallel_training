# Parallel AMP 100000 轮部署交付包

策略 parallel_amp_99999.pt：TorchScript，输入45、输出12，控制周期20ms。
速度 vx [-0.5,0.7] m/s，vy [-0.5,0.5] m/s，wz [-0.6,0.6] rad/s。

| 电机 | Kp | Kd | 自然频率 Hz | 阻尼比 |
|---|---:|---:|---:|---:|
| A10020：髋 pitch / 膝 | 280.600688 | 8.931797 | 10 | 1 |
| A8112：髋 roll / yaw | 115.121214 | 4.580528 | 8 | 1 |
| A4310：踝 rocker A/B | 73.068483 | 2.325842 | 10 | 1 |

电机辨识报告与原始证据位于 MOTOR_SYSTEM_IDENTIFICATION_REPORT.md 和 assets/description/system_identification_data/。
四个被动球关节名义 armature=1e-4 kg·m²，训练随机倍率0.8–1.2；仿真使用名义值。

## 运行环境

目标机需已有兼容的 robot_deploy_real / LibTorch；Python 仿真依赖按该项目 sim2sim extra 安装。包不包含平台二进制或完整训练优化器checkpoint。部署文件均使用包内相对路径，可整体移动。training/ 仅保存训练追溯配置，不用于部署。

## 实机

沿用目标机器已确认的硬件 Driver 配置（CAN ID、方向、设备、力矩单位），不要用示例映射替代。先启动 Driver 和摇杆，再运行：

```bash
RDEPLOY_BIN=/path/to/robot_deploy_real/build/rdeploy bash run_policy.sh
```

实机 DDS domain=0，RobotState 话题 robot/state。PD、动作尺度与观测拼接以 deploy.json 为准。

## Sim2sim

终端一：`PYTHON_BIN=/path/to/python bash run_simulator.sh`

终端二：`RDEPLOY_BIN=/path/to/rdeploy bash run_sim_policy.sh`

页面 http://localhost:8081 。空格进入策略，I/K前后，J/L左右，R重置。
仿真 DDS domain=72，与实机domain隔离；仿真键盘发布摇杆消息。
模型来自正式共享模型，5ms、implicitfast、32次迭代，地面碰撞开启，自碰撞关闭。

## 校验

在解压目录执行 `sha256sum -c SHA256SUMS`。来源和版本见 MANIFEST.json。
