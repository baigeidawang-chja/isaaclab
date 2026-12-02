# 节点 4：数据字典、标签试标与持续转向局部低附着配对

## 结论摘要

本轮已实际复核节点 3 的 13 个局部场景运行，新增 7 次 Isaac Lab 仿真（3 对持续转向及 1 次记录器回归），共分析 20 次运行、8000 个有效控制步。新增仿真共 140 s、2800 步，均完整结束、全部 solved、0 fallback、无自动复位。控制器、模型、动作限幅、车辆和默认任务均未修改。

1. 现有日志支持轮地运动学监督，但旧日志只能提供位置后向差分的区间近似；新日志补齐同拍轮轴点地速与实际滚动方向。两者均不等于接触级滑移/附着真值。
2. 恒速 0.5 m/s、目标世界航向以 0.2 rad/s 持续变化 6 s 时，低附着组出现持续航向超限；起点后移 0.5 m 后同类失效再次出现，高附着对照均未失效。短档 2 s 两组均未失效。
3. 两个失效运行中，冻结的纯编码器报警和 GT-assisted 纵向残差报警均未确认，不能宣称已有可用提前预警。没有有效候选干预窗口。本轮不训练网络、不接入保护控制、不事后降低判据。

## 1. 实验起点与冻结配置

- 已阅读根目录 `AGENTS.md`、节点 3 记录。当前主仓库 `main`，实际 HEAD=`76026179b610e50e4378397ef369efab4a55df23`，与用户参照一致。本轮未提交、未改 Git 历史。
- 开始时未发现后续节点 4 结果，直接复用有效节点 3 CSV。原有 WheeledLab、tdmpc2 子模块修改及运行期间编辑器 `.vscode/browse.vc.db-shm` 修改保留。
- 节点 3 文档记载的是当时运行提交 `d527f69c...`；成果现已包含在 `76026179...`，不把旧运行重新标成当前提交。
- 算法为名义双向 OSQP MPC，PPO 绕开；任务 `Isaac-TractionProtect-CommandFollow-Car4WD-v0`，单环境，headless，seed42，初始静止、航向 0。
- 半径 0.065 m、轴距 0.411 m、轮距 0.290 m；规划速度范围 [-0.5,0.8] m/s。动作物理范围速度 [-1.5,1.5] m/s、中心转向尺度 0.24 rad，原速度/转向变化率均为 2.0 单位/s。
- physics dt=0.01 s、decimation=5、控制周期 0.05 s；关闭原评估中的随机复位和观测噪声，车辆与控制器每次重新初始化。
- USD 实际加载 `/home/chja/myproject/car_no_damper_04.usd`。本轮没有改轮胎材质、力矩上限、悬挂或 USD。

| 冻结对象 | SHA-256 |
| --- | --- |
| USD | `28c56b286c78df43a6f9d06a9f9393be205f9b3279211b5c05b14b95ee7a5940` |
| 双向模型 | `78fe257a39f108a103c0a0edb3dcc1afb53aff3b861bcac9926cfca7a28da3f3` |
| OSQP 配置 | `7d6f9fe16082d59e416e7a841fbb233adbb6c0827d4ad84300678680a4ceaf38` |
| 转向配置 | `16104c2c3febad5921d21d9d1989191cd2ee574c5d8c78325d319af778090ac0` |
| WheeledLab Ackermann | `7603e541e56b564f351e85d76e312ddf7a177bf55d9c73190e812b3a8e4e3355` |
| 节点 3 事件判据 | `4309e49f8039779c0d623cfb1858278486ffe5ee421b9b16ed50b203b68a1d6c` |
| 本轮高附着预试后冻结的协议 | `f4aa51918002d86cb3812f5bb5d2bb470beb6fd13a1128792d1d13a7739cbcad` |

前三类配置哈希、USD、动作实现与节点 3 相同。新源码哈希、工作区补丁和原 WheeledLab 补丁保存在 `D/provenance/`，每次运行另存环境/模型/MPC/转向快照及 runtime 信息。

运行时：Python `/home/chja/miniconda3/envs/env_isaaclab/bin/python`，Isaac Lab 0.34.1、Isaac Sim `4.5.0-rc.36+release.19112.f59b3005.gl`、PyTorch 2.5.1+cu124、NumPy 1.26.0、SciPy 1.10.1。OSQP distribution 显示 0.6.5，实际导入模块来自 Isaac Sim prebundle、native version=0.6.3，两者均如实登记。GPU RTX 4060、8188 MiB、driver570.144。未安装或升级依赖。

## 2. 原始与派生数据

旧目录 O（只读，全部 CSV 哈希与原 run_index 逐一核验）：

```text
/media/chja/CE54D158C95990271/IsaacLabTrainingData/traction_protective_control_nominal_mpc_local_patch/20261202_node3_r1
```

新目录 D：

```text
/media/chja/CE54D158C95990271/IsaacLabTrainingData/traction_protective_control_node4_labels_turning/20261202_node4_v1
```

`D/<run>/` 保存真实 `steps.csv`、`metadata.json`、`predictions.jsonl`、配置快照、`scene_audit.json`、`wheel_kinematics_audit.json` 和每 20 步落盘的 chunks；同级 `<run>.log` 保存完整运行日志。终止原因均为 `evaluation_horizon`。失效标签是离线任务评价，不会终止仿真，故仍保留恢复后的完整轨迹。

| 新运行 | 指令 | 起点 x | 步数 | 作用 |
| --- | --- | --- | --- | --- |
| Ccheck_A | 0.5 m/s，航向 0，20 s | 0 | 400 | 加日志后的物理回归 |
| TS_A / TS_B | 0.5 m/s；4.5–6.5 s 航向匀速增至 0.4 rad，此后保持 | 0 | 400 / 400 | 短档 |
| TL_A / TL_B | 0.5 m/s；4.5–10.5 s 航向匀速增至 1.2 rad，此后保持 | 0 | 400 / 400 | 长档，仅持续时间不同 |
| TLfar_A / TLfar_B | 同 TL | -0.5 m | 400 / 400 | 明确改变入场距离后的配对复核 |

本轮无失败的仿真启动工况，没有删掉“不好看”的运行。旧 `J_A` 高附着预试也完整纳入标签审查；节点 3 的无局部轮位 `regression_default` 不参与轮地标签，仍保留在原处。

## 3. 旧数据试标：两个问题的逐拍解释

冻结编码器判据不是车体超速：先求四轮目标-实测轮速绝对差的均值，再取过去五拍均值，严格大于 14.5 rad/s 连续六拍，t<=1 s 不评价。

| 运行 | 五拍均值最大值 rad/s | 越限总拍数 / 最长连续拍数 | 首次越限 | 首次确认 | 原因 |
| --- | --- | --- | --- | --- | --- |
| C_A | 11.190683 | 0 / 0 | 无 | 无 | 未越幅值阈值 |
| C_B | 17.265315 | 17 / 9 | 7.80 s | 8.05 s | 7.80–8.15 连续 8 拍；8.45–8.85 再有 9 拍 |
| Cfar_A | 11.102333 | 0 / 0 | 无 | 无 | 未越幅值阈值 |
| Cfar_B | 14.153779 | 0 / 0 | 无 | 无 | 低于阈值 0.346221，不是越限后持续不足 |
| J_A，全高附着 | 17.666235 | 24 / 8 | 7.75 s | 19.15 s | 早期越限很短；18.90–19.25 才连续 8 拍 |

C_B、Cfar_B 在斑块区平均车速分别约 0.698845、0.697812 m/s，相对 0.5 m/s 均持续超速，但车体速度误差与编码器目标误差不是同一变量。Cfar_B 存在大的瞬时轮误差，例如 8.25/8.45 s 四轮 MAE 为约 21.232/21.139 rad/s，中间较低值打断并拉低五拍平均，因此没有超过冻结阈值。仅凭 20 Hz 记录，不能确定其与 C_B 的差异究竟来自哪种高频接触/执行器相位机制。

J_A 在高附着上报警的直接数值证据：

| 时刻 s | 原始四轮 MAE rad/s | 五拍均值 rad/s | confirmed_active |
| --- | --- | --- | --- |
| 18.90 | 16.281383 | 14.542086 | 0 |
| 18.95 | 12.643952 | 15.202107 | 0 |
| 19.00 | 23.691307 | 16.074656 | 0 |
| 19.05 | 12.773741 | 16.108209 | 0 |
| 19.10 | 15.002707 | 16.078618 | 0 |
| 19.15 | 22.340713 | 17.290484 | 1 |
| 19.20 | 0.935431 | 14.948780 | 1 |
| 19.25 | 24.064116 | 15.023342 | 1 |

该区间实际车体速度 0.788–0.832 m/s，规划参考 0.7 m/s。前左轮目标均值 10.3281 rad/s，实测瞬时范围 -21.7438 至 11.8592 rad/s；四轮末子步扭矩裁剪占比分别 62.5%、75%、62.5%、62.5%。这些说明编码器确实存在大的执行偏差，而非因“低附着标签”触发；不能据此断定全部高频振荡由限矩或接触中的某一项单独造成。J_A 全程高附着，8.75 s 已驶出几何区域，19.15 s 报警不具材质特异性，也不是任务失效。

`threshold_evidence_rows.csv` 保留逐拍证据，`threshold_amplitude_duration.png` 显示原始幅值、因果均值、阈值和持续确认。`node3_event_reproduction.json` 的 12 个旧配对事件全部精确复现；J_A 确认时刻也与原实验记录一致。

## 4. 轮地监督和字段字典

完整定义见 `agent/audits/2026-12-02_node4_data_dictionary.md` 及 `D/analysis/data_dictionary.csv`。

四轮按实际 joint ID=FL9/FR8/RL4/RR5，对应 body10/9/5/6；前轮转向 FL7/FR6。审计 USD 局部轴后四轮正转速均映射前进，轮轴中心与旧 actor 原点重合。旧位置差分采用后向区间速度、圆周中点方向及两端轮速平均，第一行留空；新日志直接读取同拍轴点速度并做 COM 到轴点转换。

两个量分别保留：`encoder_error=target_omega-actual_omega` [rad/s]；`wheel_mismatch=R*omega-v_ground_along_actual_wheel` [m/s]。后者保留符号、不在近零速除以速度。几何轮位、材质、车体真值速度、模型残差和轮地失配不进入纯本体检测输入白名单。

探索性 `kinematic_proxy_v1` 以每轮 abs(失配) 五拍均值 >0.10 m/s 连续六拍作试标，早于 B 冻结、没有根据结果修改。高附着和低附着多轮都在 1.30 s 确认，故该二值标志不具材质特异性，不能充当有效预警。保留连续运动学量与空缺信息，不把试阈值包装成真实附着标签。

新旧地速近似的逐轮 RMSE=0.01043–0.01242 m/s、最大差 0.04824 m/s，见 `fd_precision_comparison.csv`。比较对象为差分区间速度与端点直接地速梯形平均，不是对接触滑移真值的误差验证。

## 5. 持续转向协议和场景核验

场景完全沿用节点 3：五块共面 collision cuboid，中央斑块 x=[3,5]、y=[-2,2] m；A 全高附着 0.8/0.6，B 仅中央斑块 0.2/0.15，min 组合。逐运行 scene audit 确认实际碰撞面材质绑定。没有用全局摩擦开关冒充局部斑块。

新增可选 `heading_ramp`，世界航向在 [4.5,4.5+duration] 以 0.2 rad/s 增长，随后保持；20 Hz 零阶保持，每拍参考变化 0.01 rad。MPC 仍只接收当前参考，不添加未来预览、参考角速度前馈或控制器调参。长档最终航向 1.2 rad 是本次评估轨迹，并未修改训练任务默认 [-0.4,0.4] rad 命令范围。

先运行 Ccheck_A、TS_A、TL_A，确认高附着无失效且实际驶出；于 18:51:31.942575 冻结时间表，首个 B 于 18:51:35.477832 启动。TL_B 失效后按冻结规则将起点后移 0.5 m；先验证 TLfar_A，无失效且已侧向驶出，再运行 TLfar_B。

三对初态完全一致，入斑前保守窗口内参考、实际速度/航向、执行速度/转角逐拍最大差均为 0；几何和环境仅斑块材质不同。TS 与 TL 只改变 ramp 持续时间。转向开始相对首轮入斑：标准起点为 -0.75 s，far 为 -1.60 s。远起点改变了指令相对边界的时间，不能把跨起点的差异当成同一暴露时长。

## 6. 逐工况结果

指标窗口为首轮中心入斑至最后一轮中心离斑，包括混合附着段；航向误差为 wrap(参考-实际)。任务失效仍是进展 <0.5*参考或 abs(航向误差)>0.25 rad 持续 20 拍，±0.05 m/s 离带不作为失效。

| 工况 | 入斑 / 全轮离斑 s | 离斑边界 | 斑块区速度 MAE m/s | 最大航向误差 rad | 失效 onset / confirmation |
| --- | --- | --- | --- | --- | --- |
| TS_A | 5.25 / 9.85 | 全部下游 | 0.068031 | 0.048622 | 无 |
| TS_B | 5.25 / 9.05 | 全部下游 | 0.187975 | 0.122653 | 无 |
| TL_A | 5.25 / 11.00 | 左前/左后侧向，其余下游 | 0.066628 | 0.048622 | 无 |
| TL_B | 5.25 / 9.65 | 全部下游 | 0.139720 | 0.308494 | 航向 8.30 / 9.25 s |
| TLfar_A | 6.10 / 11.25 | 全部侧向 | 0.053464 | 0.046310 | 无 |
| TLfar_B | 6.10 / 10.35 | 全部下游 | 0.185503 | 0.417820 | 航向 8.00 / 8.95 s |

“侧向离开”不是失效：任务没有 waypoint/必须从 x=5 驶出的约束。旧分析器 `passed_without_task_failure` 要求全轮下游驶出，故本轮新增独立的 `exit_result`、`task_no_failure_and_all_out`，没有改旧判据来混淆两者。反过来，TL_B/TLfar_B 虽从下游离开，却已经发生持续航向跟踪失效。

TL_B 航向越限持续 22 拍（8.30–9.35 s，支持 1.10 s）；TLfar_B 持续 56 拍（8.00–10.75 s，支持 2.80 s）。所有新运行都未触发持续进展不足，不能将这些失效称为“卡住”或通行停止。随后航向恢复不抹除已发生的失效事件。

每轮在斑块内的几何停留时间（FL/FR/RL/RR，s）：

| 工况 | FL | FR | RL | RR |
| --- | --- | --- | --- | --- |
| TS_A | 3.85 | 3.70 | 3.75 | 3.70 |
| TS_B | 3.25 | 3.20 | 3.00 | 3.00 |
| TL_A | 4.95 | 4.30 | 4.90 | 4.40 |
| TL_B | 3.65 | 3.45 | 3.60 | 3.30 |
| TLfar_A | 4.10 | 4.45 | 4.00 | 4.45 |
| TLfar_B | 3.35 | 3.30 | 3.35 | 3.15 |

各轮具体进入/离开时刻、边界见 `wheel_geometry_events.csv`。全部为 0.05 s 分辨率的中心几何估计，不是实际接触材质开始作用的精确时刻。

## 7. 报警、失效与候选窗口

| 工况 | 编码器首越限 / 确认 | GT 纵向残差首越限 / 确认 | 失效确认 | 窗口 |
| --- | --- | --- | --- | --- |
| TS_B | 7.65 / 无，最长 3 拍 | 7.35 / 7.60 s | 无 | no_failure |
| TL_B | 6.90 / 无，最长 3 拍 | 16.75 / 无，最长 2 拍 | 9.25 s | no_early_alarm |
| TLfar_B | 6.80 / 无，最长 4 拍 | 无 / 无 | 8.95 s | no_early_alarm |
| 所有新 A | 无 / 无 | 无 / 无 | 无 | no_failure |

本轮有纵向残差报警而未失效的短档，也有航向失效而纵向残差不报警的长档。因而“异常”“轮地失配”“失效”不可互相替代。TL_B/TLfar_B 编码器信号有短时越限，但未达到六拍要求，不能回看失效后把这些短峰改为已确认预警。

`turning_proprioceptive_signals.png` 另展示 IMU yaw rate、命令变化率、前轮实际转角和执行转角。图中信号可用于提出后续转向响应判据，但本轮没有在 B 上补选阈值，未把视觉上较早的差异声称为已验证的检测性能。轮地失配试标使用 GT 且高附着也触发，同样不能提供可靠提前量。

复核是两种显式入场条件的各一对完整运行，不是同分布多次独立抽样；证据支持“在这两种条件下可复现的持续航向退化”，不支持统计失效率或泛化保证。J08repeat 与 J08 的非计时物理轨迹相同，归同一组，不增加独立重复数。

## 8. 工程改动和复现命令

修改 `scripts/user/eval_nominal_mpc.py`：只增可选连续航向参考与同拍轮轴点/方向日志。新增 `evaluation/heading_ramp.py`、`wheel_kinematics.py`、`labeling.py`，以及 `scripts/user/{run,freeze}_nominal_mpc_turning.py`、`analyze_nominal_mpc_node4.py`、`test_nominal_mpc_node4.py`。未修改 PPO、任务注册、奖励、动作实现或 MPC 后端。

完整实际展开命令、起始时间、wall time、退出码、步数、哈希在 `D/run_index.jsonl`。下面 O/D 指向上述目录；采集须换新的 D，运行器拒绝覆盖原有 run/log，冻结器拒绝覆写或在已有 B 后冻结。

```bash
PY=/home/chja/miniconda3/envs/env_isaaclab/bin/python
O=/media/chja/CE54D158C95990271/IsaacLabTrainingData/traction_protective_control_nominal_mpc_local_patch/20261202_node3_r1
D=/media/chja/CE54D158C95990271/IsaacLabTrainingData/traction_protective_control_node4_labels_turning/20261202_node4_v1
$PY scripts/user/run_nominal_mpc_turning.py --root "$D" --runs Ccheck_A TS_A TL_A
$PY scripts/user/freeze_nominal_mpc_turning.py --source "$O" --root "$D"
$PY scripts/user/run_nominal_mpc_turning.py --root "$D" --runs TS_B TL_B
# 实际检查 TL_B 失效后，才运行 far 高附着对照；确认该 A 无失效且已离斑后才运行 B。
$PY scripts/user/run_nominal_mpc_turning.py --root "$D" --runs TLfar_A
$PY scripts/user/run_nominal_mpc_turning.py --root "$D" --runs TLfar_B
$PY scripts/user/analyze_nominal_mpc_node4.py --source "$O" --root "$D"
$PY scripts/user/test_nominal_mpc_node4.py
$PY scripts/user/test_nominal_mpc_local_patch.py
```

新参考的单次等价展开示例：

```bash
./isaaclab.sh -p scripts/user/eval_nominal_mpc.py \
  --task Isaac-TractionProtect-CommandFollow-Car4WD-v0 --headless --seed 42 \
  --profile heading_ramp --speed 0.5 --heading 0 --heading-rate 0.2 \
  --turn-start 4.5 --turn-duration 6 --duration 20 --segment_duration 20 \
  --local-patch low --patch-start-x 3 --patch-length 2 --patch-half-width 2 \
  --initial-x 0 --log-wheel-ground --output_dir <新的输出目录>
```

10 项新增纯离线测试和 5 项节点 3 回归测试通过；编译检查及 `git diff --check` 通过。Ccheck_A 对旧 C_A 的实际速度、航向、执行速度/转角逐拍最大差全为 0，证实新增只读采集未改变该回归工况。全部新运行完整 solve 中位数 27.815 ms、P95 28.613 ms、最大 44.986 ms，>50 ms 为 0，不把这称为硬实时保证。

分析器核验原 CSV 哈希、配置快照哈希、预测/chunks/主 CSV 行数和内容、有效响应标志、前后拍状态、投影速度、动作变化率、指令时间表、配对场景及冻结先后顺序。数据可通过 O/D 参数重定位；历史绝对路径保留为 provenance，不改旧 CSV。

## 9. 图表索引、限制与下一步

- `analysis/data_dictionary.csv`、`detector_input_whitelist.json`：字段与检测输入边界。
- `analysis/run_events.csv`、`paired_cases.csv`、`events.json`、`wheel_geometry_events.csv`：逐运行/配对/逐轮事件和缺失原因。
- `analysis/node3_C_entry_aligned.png`、`node3_Cfar_entry_aligned.png`、`node3_J_entry_aligned.png`：旧代表工况。
- `analysis/node4_TS_entry_aligned.png`、`node4_TL_entry_aligned.png`、`node4_TLfar_entry_aligned.png`：入斑对齐的目标/实际航向、误差、执行转角、进展速度、逐轮失配、报警与失效确认。
- `analysis/threshold_amplitude_duration.png`、`threshold_evidence_rows.csv`：幅值/持续时间的原始证据。
- `analysis/turning_scene.png`：起点、边界、转向开始位置、实际轨迹和轮离斑点。
- `analysis/turning_proprioceptive_signals.png`、`wheel_signal_regions.csv`：本体信号与轮端诊断，不据此新增判据。
- `analysis/integrity_checks.json`、`node3_event_reproduction.json`、`logging_regression_and_repeats.json`、`provenance/manifest.json`：完整性、旧事件复现、重复及源码快照。

仍有原 USD 的六个 FixedJoint 引用不存在的 contact prim 告警，以及旧 API、隐式 actuator 字段和无关 Gym 注册告警。未擅自修资产，也不据成功运行宣称接触结构完全正确。接触力/接触点速度、高频轮速序列、真实传感器噪声/延迟和独立验证检测阈值仍缺失。

本机已验证，跨机器待验证。历史 F3 零速漂移仍待诊断；S4/L_S4_2 缺数保持缺失，未以本轮数据替代。

可进入论文的结论：连续转向时，低附着在两种入场条件下造成高附着对照未出现的持续航向跟踪失效；既有纵向/编码器报警不足以覆盖这一失效形式。可以推进节点 4 的监督字段、因果输入和标签状态机设计，但这 2 个失效运行不足以声称已建立可训练且泛化可靠的失效预测数据集。下一步应独立设计并验证基于 IMU/转角历史的转向响应异常候选，同时保持本轮判据和数据冻结，不追改本轮报警来获得提前量。
