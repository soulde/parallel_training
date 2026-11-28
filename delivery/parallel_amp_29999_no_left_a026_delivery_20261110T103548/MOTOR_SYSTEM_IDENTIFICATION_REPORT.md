# 电机系统辨识与 Isaac Lab 参数依据

日期：2026-10-30  
对象：X-Pang 平行踝机器人使用的 ENCOS EC-A4310、EC-A8112、EC-A10020 电机模组。

## 1. 范围、映射与方法

本报告保留三款电机最后采用的脉冲/滑行和 1–100 Hz 扫频 CSV、拟合参数及诊断图。三组最终拟合均未使用阶跃数据。电机到关节的实际映射按用户确认：hip pitch 和 knee 使用 A10020；hip roll/yaw 使用 A8112；踝 rocker A/B 使用 A4310。

`profile.json` 和 MJCF 中接近整数的关节轴分量已统一为对应的单位坐标轴（例如 0.999999→1、−0.001329→0），保持两份模型数据一致。

反馈力矩按驱动器相电流乘 Kt 估算，不是独立轴端力矩传感器读数。拟合模型为：

```text
J * dω/dt + B * ω + Tc * tanh(ω / 0.03) + τbias = τestimated
```

J 是减速器/模组输出端等效惯量，已经包含整套模组的传动影响，应用时不要再乘减速比。B 为粘性摩擦，Tc 为库仑摩擦；τbias 是估算偏置，不作为物理摩擦参数写入模型。

## 2. 官方峰值参数

用户提供的官方参数表中 “Tor Range” 是力矩指令范围；峰值扭矩和峰值转速取自 ENCOS 官方产品目录。该目录列出三款产品的额定扭矩、峰值扭矩和峰值转速：[ENCOS 第一代行星系列产品目录](https://www.encos.cn/ProductInfoCategory?PageInfoId=0&categoryId=3203095)。

| 官方型号 | 用户提供表中的 Tor Range（指令范围） | 额定扭矩 | 峰值扭矩 | 峰值转速 | Kt | 厂商转子惯量 |
|---|---:|---:|---:|---:|---:|---:|
| [EC-A4310-P2-36](https://www.encos.cn/productinfo/57543.html?templateId=6217) | ±30 N·m | 12 N·m | **36 N·m** | 167 rpm | 1.4 N·m/A | 19 kg·mm² |
| [EC-A8112-P1-18](https://www.encos.cn/productinfo/57074.html?templateId=6217) | ±90 N·m | 19 N·m | **90 N·m** | 150 rpm | 2.1 N·m/A | 149 kg·mm² |
| [EC-A10020-P1-12](https://www.encos.cn/productinfo/57076.html?templateId=6217) | ±150 N·m | 48 N·m | **150 N·m** | 140 rpm | 2.5 N·m/A（用户确认） | 485 kg·mm² |

转速换算后峰值分别约为 A4310 17.49、A8112 15.71、A10020 14.66 rad/s。Isaac Lab/profile 采用用户指定的保守限值 **17、15、14 rad/s**。

## 3. 最终采用的辨识数据与结果

| 电机 / CAN ID | 最终激励 | Kt | J (kg·m²) | B (N·m/(rad/s)) | Tc (N·m) | 训练 R² | 留出 RMSE (rad/s) |
|---|---|---:|---:|---:|---:|---:|---:|
| EC-A4310-P2-36 / ID 2 | 2 N·m 脉冲/滑行 + 2 N·m 扫频 | 1.4 N·m/A | 0.0185085 | 0.0199670 | 0.277241 | 0.9845 | 0.2555 |
| EC-A8112-P1-18 / ID 1 | 5 N·m 脉冲/滑行 + 5 N·m 扫频 | 2.09 N·m/A | 0.0455634 | 0.0152136 | 0.737599 | 0.9919 | 0.1879 |
| EC-A10020-P1-12 / ID 2 | 6 N·m 脉冲/滑行 + 6 N·m 扫频 | 2.5 N·m/A | 0.0710770 | 约 0¹ | 0.646364 | 0.9741 | 0.2598 |

¹ A10020 的粘性摩擦拟合值约为零，局部 95% 区间包含零，不能认为 B 已被可靠辨识；MJCF damping 设为 0。此前按 Kt=1.7 N·m/A 的敏感性结果仍保留在证据目录，但按用户确认的 Kt=2.5 作为最终采用值。

训练 R² 和留出误差来自当前灰箱模型，不包含 Kt、电流标定、未建模负载和结构误差。拟合参数及诊断图见证据目录。

## 4. 已写入仿真模型的辨识参数

已更新 `description/profile.json` 中 12 个受控关节的输出端等效惯量，以及 `description/mjcf/xpang_urdf_aligned.xml` 中对应关节的 `armature`、`damping`、`frictionloss`：

| 关节组 | 数量 | J / armature (kg·m²) | MJCF damping B | MJCF frictionloss Tc |
|---|---:|---:|---:|---:|
| 左右 hip pitch + knee（A10020） | 4 | 0.0710770 | 0 | 0.646364 |
| 左右 hip roll/yaw（A8112） | 4 | 0.0455634 | 0.0152136 | 0.737599 |
| 左右踝 rocker A/B（A4310） | 4 | 0.0185085 | 0.0199670 | 0.277241 |

### 位置执行器 Kp/Kd 参考值

每个 motor task 通过 `deployment_config` 选择自己的 deploy；deploy 引用所属机器人 asset 唯一的 `profile.json`。共享 `parallel_asset` 包不选择默认 deploy 或 profile；它只提供按调用方传入 deploy/profile 计算增益的解析器及通用零增益机器人配置。deploy 的 `actuator.gain_method` 可设为 `natural_frequency_damping_ratio`，并通过 `motor_by_joint` 将受控关节映射到电机型号。自然频率与阻尼比按电机配置，辨识惯量 J 从该 deploy 引用的 profile 读取，并按以下公式生成 Isaac Lab `DCMotorCfg.stiffness`（N·m/rad）和 `damping`（N·m·s/rad）：

```text
ωn = 2π fn
Kp = J ωn²
Kd = 2 ζ J ωn
```

统一阻尼比 ζ=1.0。A10020 与 A4310 使用 fn=10 Hz；A8112 因驱动器 Kd 设定范围为 0–5，采用 fn=8 Hz，使 Kd=4.58，满足范围。

| 电机 / 关节组 | fn | ζ | Kp (N·m/rad) | Kd (N·m·s/rad) |
|---|---:|---:|---:|---:|
| A10020 / hip pitch、knee | 10 Hz | 1.0 | 280.6007 | 8.9318 |
| A8112 / hip roll、yaw | 8 Hz | 1.0 | 115.1212 | 4.5805 |
| A4310 / ankle rocker A/B | 10 Hz | 1.0 | 73.0685 | 2.3258 |

这些是由辨识惯量和所选闭环带宽参数换算的仿真位置控制增益，不是力矩响应中独立辨识出的 Kp/Kd；MJCF 中的物理粘性摩擦 B 仍单独保留。deploy 中可选的 `stiffness`/`damping` 数组只作为兼容快照，不是自然频率模式的运行时增益来源；旧 deploy 可使用 `gain_method: explicit` 并直接提供数组。Isaac Lab task 与 `robot_deploy_real` 都按各自选中的 deploy 和 profile 解析增益。deploy 格式规范由专用检查器单独检查，训练及部署直接使用选中的配置。
## 5. 关节执行器上限核对

已经按官方峰值扭矩设置 `parallel.py` 的 effort/saturation、`profile.json` 的 effort 上限和 MJCF actuator 力矩范围；速度则按用户指定值设置为低于官方峰值速度的保守上限。

| 关节 | 电机 | 官方峰值扭矩 | `parallel.py` effort / saturation | profile 与 MJCF effort | 官方峰值转速 | profile 与 Isaac Lab 速度上限 | 核对 |
|---|---|---:|---:|---:|---:|---:|---|
| 左右 hip pitch、左右 knee（4） | A10020 | ±150 N·m | ±150 N·m | ±150 N·m | 140 rpm（14.66 rad/s） | 14 rad/s | 按峰值设置；速度保守 |
| 左右 hip roll/yaw（4） | A8112 | ±90 N·m | ±90 N·m | ±90 N·m | 150 rpm（15.71 rad/s） | 15 rad/s | 按峰值设置；速度保守 |
| 左右踝 rocker A/B（4） | A4310 | ±36 N·m | ±36 N·m | ±36 N·m | 167 rpm（17.49 rad/s） | 17 rad/s | 按峰值设置；速度保守 |

因此，踝部仿真 effort 采用峰值 ±36 N·m，而不是官方 Tor Range 的 ±30 N·m 指令范围。电机的控制指令范围与模组峰值扭矩是不同概念。

## 6. 机械位置范围

`profile.json` 的 position limits 是机器人关节机械行程，不是电机协议位置输入范围；本次保留这些机械限位：

| 关节 | 机械范围 (rad) |
|---|---:|
| 左右 hip pitch | [−0.4363, 1.5708] |
| 左 hip roll / 右 hip roll | [−0.139, 0.990] / [−0.990, 0.139] |
| 左右 hip yaw | [−0.785, 0.785] |
| 左右 knee | [−0.087, 1.570] |
| 左右 ankle rocker A | [−0.430, 0.520] |
| 左右 ankle rocker B | [−0.520, 0.430] |

## 7. 留存文件

- `description/system_identification_data/A4310_P2_36/`：最终 2 N·m 原始脉冲/滑行、扫频 CSV，拟合 JSON 与诊断图。
- `description/system_identification_data/A8112_P1_18/`：最终 5 N·m 原始脉冲/滑行、扫频 CSV，拟合 JSON 与诊断图。
- `description/system_identification_data/A10020_P1_12/`：最终 6 N·m 原始电流/速度 CSV、Kt=2.5 最终拟合结果，以及 Kt=1.7 敏感性结果。
- `description/system_identification_data/ENCOS_official_motor_parameter_table.png`：用户提供的厂商参数表截图。

原始数据均保留 CAN 反馈字段。目录中的 `Kt1p7` CSV 仅将估算力矩列改为 `current_a * 1.7`，原始电流和速度不变；该结果仅供敏感性比较，不是最终配置。
