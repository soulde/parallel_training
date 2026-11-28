# Parallel AMP 30000 轮交付包：排除 A026 左侧移

策略：parallel_amp_29999.pt，原始 TorchScript actor，无推理补丁。输入45、输出12，控制周期20ms，仿真步长5ms。
本版action_rate=-0.00001，从零训练30000轮；AMP/RSI共18条参考，排除amp_walk_sideway_left_loop_004__A026_valid_000.npz。
速度指令vx[-0.5,0.7]、vy[-0.5,0.5] m/s，wz[-0.6,0.6] rad/s。

当前观察：后退仍存在脚尖支撑与屈膝停顿，本包不代表问题已修复。

## PD 与模型

|电机/关节|Kp|Kd|自然频率Hz|阻尼比|
|---|---:|---:|---:|---:|
|A10020 髋pitch、膝|280.600688|8.931797|10|1|
|A8112 髋roll/yaw|115.121214|4.580528|8|1|
|A4310 踝rocker A/B|73.068483|2.325842|10|1|

动作scale=0.5。自碰撞开启；包含当前sim2sim使用的碰撞模型、球关节45°限位及名义armature=1e-4。
assets/description包含profile、模型网格和电机辨识资料。sim2sim使用assets/sim2sim.xml，与本次播放模型一致。

## 实机

目标机需已有兼容的robot_deploy_real和LibTorch。沿用目标机已验证的硬件Driver与摇杆；本包不包含设备驱动映射或二进制。

```bash
RDEPLOY_BIN=/path/to/rdeploy bash run_policy.sh
```

实机DDS domain=0，state_topic=robot/state。部署配置使用包内相对路径。

## Sim2sim

目标Python需安装robot_deploy_real的仿真依赖。

```bash
# 终端一
PYTHON_BIN=/path/to/python bash run_simulator.sh
# 终端二
RDEPLOY_BIN=/path/to/rdeploy bash run_sim_policy.sh
```

页面http://localhost:8081；R重置，空格进入策略，I/K前后，J/L左右。等待DDS连接后重置并进入策略。
仿真DDS domain=72，默认使用同机loopback；与实机domain隔离。

## 来源与校验

MANIFEST.json记录权重来源、哈希和版本。training/仅供追溯，不用于部署；不包含完整优化器checkpoint。
在解压目录执行：sha256sum -c SHA256SUMS。
