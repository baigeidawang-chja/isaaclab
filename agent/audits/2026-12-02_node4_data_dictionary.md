# 节点 4 数据字典与标签试标 v1

配套实验：`agent/experiments/2026-12-02_node4_labels_continuous_turning.md`。

本字典描述当前真实仿真日志，不表示已有实车估计器、附着真值或失效预测器。原始 CSV 不改写，派生标签另存；失效判据沿用节点 3，未用本轮低附着结果调阈值。

## 1. 数据索引和分组

数据根目录 D：

```text
/media/chja/CE54D158C95990271/IsaacLabTrainingData/traction_protective_control_node4_labels_turning/20261202_node4_v1
```

- `D/analysis/data_dictionary.csv`：221 个实际出现的字段，逐项列出类别、来源、单位、坐标系、时刻、覆盖运行数、有效行数和检测输入候选资格。
- `D/analysis/detector_input_whitelist.json`：仅包含当拍及过去可获得的命令、执行状态、编码器、转角、IMU 及其因果派生量。不代表全部字段均有独立传感器验证。
- `D/labels/node3_<run>.csv` / `node4_<run>.csv`：原行加派生列，保留 `run_id`、`dataset_group`，不修改源 CSV。
- `D/analysis/run_events.csv`：逐运行首越限、持续确认、几何事件、失效、窗口缺失原因。
- `D/analysis/events.json`：全部越限区间，包括未满足持续条件的短区间、每轮失配试标、各轮入/离斑。
- J08_A/B 与 J08repeat_A/B 的 `dataset_group` 均为 `node3_J08`，禁止拆进训练集和验证集两侧。新增 Ccheck_A 与旧 C_A 物理轨迹完全相同，同归 `node3_C`。
- A/B 同一工况按完整运行组划分，不能随机拆逐拍样本。不同起点的 far 是不同物理条件，不是新增随机种子的统计重复；当前没有自动生成训练/验证划分。

## 2. 三类字段

| 类别 | 典型字段 | 当前来源与限制 |
| --- | --- | --- |
| 实车可获得输入 `real_obtainable_input` | `desired_*`、`mpc_*_target_*`、`normalized_action_*`、`physical_target_*`、`executed_*`、`previous_executed_*` | 规划/控制器已知量。当前 MPC 上游状态仍使用仿真真值；“命令可获得”不表示其上游估计已实车化 |
| 实车可获得输入 | `actual_wheel_speed_*_rad_s`、`actual_steering_front_*_rad`、`actual_equivalent_center_steering_rad`、`imu_*` | 仿真关节状态及 IMU 代理；前轮转角来自实际关节，不以目标转角替代。中心角由左右实测转角换算 |
| 实车可获得输入 | `encoder_error_*_rad_s`、`wheel_tracking_mae_rad_s*`、`wheel_peripheral_*` | 由上述编码器/命令因果计算，不使用轮位或材质 |
| 仿真辅助监督与评价 `sim_supervision_evaluation` | `actual_body_v*`、`actual_world_v*`、`actual_heading*`、`actual_yaw_rate*`、`pre_body_speed*`、`predicted_next_*`、`speed_prediction_abs_residual*` | GT 或 GT-assisted。未实现独立的实车速度/航向估计，不能混进“纯本体检测”输入 |
| 仿真辅助监督与评价 | `axle_velocity_*`、`wheel_ground_*`、`wheel_mismatch_*`、`label_*` | 运动学监督/事后事件标签。即使计算使用过去窗口，来源仍是仿真位置或速度真值 |
| 仿真辅助监督与评价 | `computed_wheel_torque_*`、`applied_wheel_torque_*` | 控制周期最后一个物理子步的执行器扭矩；不是周期均值，不是轮地接触力，也未验证为实车电流测量 |
| 仅离线核验 `offline_verification` | `wheel_center_*`、`axle_center_*`、`rolling_direction_*`、`offline_geometry_*`、scene audit 材质/边界 | 用于核验轮位、轮轴、采样和区域，不作为检测输入或失效真值 |
| 仅离线核验 | 时间/运行 ID、数据组、求解状态与耗时、配置哈希 | 对齐、完整性和复现元信息，不是低附着标签 |

## 3. 轮序、方向与采样契约

| 日志标签 | 实际 wheel joint | joint ID / body ID | 实测前轮转向 joint ID |
| --- | --- | --- | --- |
| front_left | joint_front_left_wheel_link_wheel | 9 / 10 | 7 |
| front_right | joint_front_right_wheel_link_wheel | 8 / 9 | 6 |
| rear_left | joint_back_left_wheel_link_wheel | 4 / 5 | 不适用 |
| rear_right | joint_back_right_wheel_link_wheel | 5 / 6 | 不适用 |

日志按实际关节名和 ID 读取，不能按 ActionTerm tensor 下标猜顺序。ActionTerm 内部轮序为 RL/RR/FL/FR；这与日志 FL/FR/RL/RR 不同，但由 ID 正确映射。

- USD joint `axis=X` 是局部轴；通过 `localRot1`、Body1 子 Xform 和轮体变换后，正关节轴近似世界 +Y。四轮正编码器转速均对应车辆 +X 前进，符号系数均为 +1。详见每个新运行的 `wheel_kinematics_audit.json`。
- 审计确认旧日志轮体 actor 原点与轮轴中心重合，偏移小于 `2.24e-16 m`。因此旧位置可用作轴心位置近似，但旧日志**没有同拍轴心速度**。
- `command_time_s=t_k` 生成参考与目标；执行 [t_k,t_k+0.05] 后，`sample_time_s=t_k+0.05` 读取实际关节、车体和 IMU。`pre_*` 是执行前状态，禁止把它与执行后速度当同拍值。
- 执行器扭矩只表示末物理子步；physics dt=0.01 s，日志 dt=0.05 s，不能从 20 Hz 样本重建全部轮速/扭矩振荡。
- IMU `*_b` 为传感器本地坐标，含配置的加速度约定；`actual_yaw_rate` 为仿真 root 状态，不与 IMU 字段混称独立实测。

## 4. 两个不同物理量

### 4.1 目标轮速与编码器误差

```text
encoder_error_i(t) = target_wheel_speed_i(t) - actual_wheel_speed_i(t)  [rad/s]
encoder_MAE(t) = mean_i(abs(encoder_error_i(t)))
filtered_encoder_MAE(t) = mean(last 5 encoder_MAE samples)
```

这是执行跟随误差，不是轮地速度差。即使在高附着面也能变大；不能将它直接命名为 slip。

### 4.2 有符号轮地纵向失配

```text
q_i(t) = sign_i * 0.065 * omega_i(t) - dot(v_axle_i_world(t), rolling_unit_i_world(t))  [m/s]
```

正值表示轮周速度沿该轮前进方向比轴心地速更大；倒车仍按此有符号定义，不取绝对值掩盖方向。近零速保留 m/s 差值，不计算容易发散的 slip ratio。

新日志 `wheel_mismatch_direct_*`：

```text
rolling_unit = normalize(sign_i * (actual_joint_axis_world cross world_Z))
v_axle_world = v_COM_world + omega_body_world cross R_world_body*(p_axle_body-p_COM_body)
```

实际轮轴从轮体姿态和 USD joint 轴构造，包含前轮实测转向。Isaac Lab `body_lin_vel_w` 是 COM 速度，`body_pos_w` 是 actor 原点，不能直接视为同一点；新记录器显式做刚体点速度转换。

旧日志 `wheel_mismatch_fd_*`：

```text
midpoint = (sample_time[k-1]+sample_time[k])/2
v_fd = (p_actor[k]-p_actor[k-1])/0.05
theta = body_heading + actual_front_steering  # rear steering = 0
rolling_mid = [cos(circular_midpoint(theta)), sin(circular_midpoint(theta)), 0]
q_fd(midpoint) = sign*R*(omega[k-1]+omega[k])/2 - dot(v_fd, rolling_mid)
available_time = sample_time[k]
```

只使用当时及过去样本；第一行无前一轴心位置，故差分值为 NaN，不填 0。该值是区间近似，不是执行后瞬时真值。参考半径固定，旧数据忽略微小轮轴外倾/车体倾斜；没有接触斑速度、接触法向力或有效滚动半径变化。

补测中，后向差分地速与相邻两拍直接地速梯形平均的逐轮 RMSE 为 `0.01043–0.01242 m/s`，最大绝对差 `0.04824 m/s`；实际轴方向与 yaw+steering 平面方向最大弦差 `1.54e-4`。这是同一采样日志的近似一致性检查，**不是对高频真实滑移的精度保证**，也不能把区间差值与端点差值直接比较后解释为模型误差。

## 5. 事件与标签状态机

节点 3 判据 JSON SHA-256 保持：

```text
4309e49f8039779c0d623cfb1858278486ffe5ee421b9b16ed50b203b68a1d6c
```

| 事件 | 首次越限与确认 | 来源与解释 |
| --- | --- | --- |
| 几何入/离斑 | 轮中心首次跨 x=[3,5], y=[-2,2] 边界 | 0.05 s 几何估计，不是接触材质切换真值；分别记 downstream_x / side_y / upstream_x |
| 编码器报警 | 五拍均值严格 >14.5 rad/s，连续 6 拍；排除 t<=1 s | 实车可获得；首次孤立越限、确认所在区间 onset、confirmation 分开保存 |
| 速度模型残差报警 | 五拍 mean(abs(v_body_post-v_pred_next)) >0.12 m/s，连续 6 拍 | GT-assisted，不能声称纯本体 |
| 任务失效 | 进展速度 <0.5*v_ref，或 abs(heading_error)>0.25 rad，各自连续 20 拍 | 当前正向参考的冻结标准；不自动推广至倒车。两个条件分别保持自己的连续计数，不交替凑足 20 拍 |
| 轮地失配试标 | 每轮 abs(q_fd) / abs(q_direct) 的五拍均值 >0.10 m/s，连续 6 拍 | 新增探索性监督标志，单独版本 `kinematic_proxy_v1`，**不是**节点 3 报警或任务失效。0.10 取原速度容差带的两倍作量纲尺度，未标定分类性能 |

六拍支持 0.30 s，onset 到 confirmation 为 0.25 s；二十拍支持 1 s，首末跨度 0.95 s。首次越限可能远早于最终确认所在的区间 onset。`confirmed_active` 仅在当前连续越限已达到持续要求时为 1，回落后清零；运行失效历史从事件表查询，不能把恢复后清零误读成从未失效。

所有事件使用当前及过去样本确认；区间结束、完整运行是否失效/驶出等是事后评价，不进入输入白名单。本版未生成未来预测时域标签，也未训练网络。后续若生成 future-failure 标签，必须保留预测时域、截尾状态和分组边界。

轮地失配试标在高附着组也于 1.30 s 确认，明显不具材质特异性。连续带符号值仍有监督价值，但不能将这次试阈值直接部署为报警，也不把“1.30 s 到后续失效”的时间差包装成预警窗口。

候选干预窗口只对冻结的编码器/模型残差报警分别计算：confirmation 早于 failure confirmation 才相减；无失效为 `no_failure`，有失效但无提前确认是 `no_early_alarm`（兼容旧汇总名 `no_early_anomaly`），数值留空，不填 0 或运行终点。本轮两个失效运行均无有效候选窗口。

## 6. 适用范围和缺失项

现有数据可支撑离线几何事件、执行器跟随误差、区间轮地失配的弱监督和新日志同拍运动学监督；不能支撑接触级滑移真值、附着系数真值或可靠实车速度估计。缺少高频子步序列、真实轮地接触点/法向力、实车噪声和时延校准，以及独立验证的报警阈值。

世界位置和材质只作核验，不作检测输入。带内占比是跟踪指标，不是失效标签。历史 F3 漂移和 S4 缺数保持原状态，未纳入或替代本轮监督样本。
