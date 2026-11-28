# 修改后 MJCF 自碰撞检查（2026-11-07）

已将右髋 pitch collision_1 的 pos/size、右髋 yaw collision_2 的 pos/size 镜像到左侧；保留右腿及 pelvis_collision_2 的用户修改。左右腿对应碰撞体尺寸一致。

模型 SHA256：`8983260ec3ab859cb59ab73fcc491ea9dc268205da8dc911843b2521ab8100be`。全部19段参考动作共9719帧，逐帧进行 MuJoCo 静态前向碰撞检查，没有启动训练或修改自碰撞开关。零位姿无实际自碰撞接触。使用模型原有碰撞掩码和 MuJoCo 默认父子/焊接体过滤；不包含地面、不代表所有关节限位组合或动态响应。

| 碰撞体 A | 碰撞体 B | 最大穿透 mm | 穿透帧数 | 最严重动作 | 帧（从0计） |
|---|---|---:|---:|---|---:|
| left_ankle_roll_link_collision_1 | right_ankle_roll_link_collision_1 | 24.6654 | 14 | amp_walk_sideway_090_loop_002__A024_valid_000.npz | 107 |
| left_knee_link_collision_1 | left_ankle_roll_link_collision_1 | 10.1618 | 5178 | amp_walk_ff_loop_360_R_003__A234_valid_000.npz | 47 |
| right_knee_link_collision_1 | right_ankle_roll_link_collision_1 | 10.1616 | 5559 | amp_walk_backward_loop_002__A033_valid_000.npz | 395 |
| right_knee_link_collision_3 | right_ankle_rod_a_link_collision_1 | 1.4238 | 328 | amp_walk_backward_loop_002__A033_valid_000.npz | 261 |
| left_knee_link_collision_3 | left_ankle_rod_a_link_collision_1 | 1.4217 | 386 | amp_walk_ff_loop_360_R_003__A234_valid_000.npz | 48 |

修正髋部及骨盆后，本次扫描未再检出这些部件的有效自碰撞。双脚接触集中在侧移数据，应结合参考动作复核脚部几何和步态，而不能只凭穿透断定碰撞体错误。

复现：`source ~/env_isaaclab/bin/activate && python scripts/check_mjcf_self_collisions.py --motions data/ball45_mujoco_limited_ramped_20261019 --output delivery/self_collision_new_run`。输出目录必须不存在。
