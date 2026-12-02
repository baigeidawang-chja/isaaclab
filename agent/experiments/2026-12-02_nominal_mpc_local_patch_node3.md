# 节点 3：局部低附着斑块下的名义 MPC 配对实验

## 研究问题与结论

在车辆、名义 MPC、输入限幅和指令时间表不变时，仅改变中间碰撞面的材质，是否造成可观测的持续退化或任务失效？本次实际完成场景验证与六对实验，不训练网络、不调整控制器、不接入保护控制。

结论：局部材质绑定已核验，A/B 入斑前物理轨迹逐拍相同。恒速 0.5 m/s 下出现可复现的持续超速退化；把起点后移 0.5 m 后仍出现。加速及速度-航向联合阶跃能够通过，跟踪指标变差，但没有触发冻结的持续异常判据。全部正式运行均未触发持续进展不足或航向超限，不能宣称已经采集到任务失效，也不能生成候选干预窗口。

当前数据适合节点 4 的标签字段规范、事件对齐和初步离线试标；不足以构成失效预测训练集或验证提前预警能力。尤其不能把“进入低附着区域”“速度离带”或“名义残差异常”直接当作失效标签。

## 实验起点

- 实际主仓库：`main`，`d527f69c34d365543654f9d15197c9e4bbb495e4`，未提交本轮改动、未修改 Git 历史。
- 已阅读 `AGENTS.md`、`2026-11-26_nominal_mpc_longitudinal_ref08.md`、`2026-12-02_nominal_mpc_traction_pair_ref08.md`。相较 ref08，当前提交已经包含此前全局地面摩擦覆盖和平台带内指标统计；这些不是本轮新增的局部斑块。
- 原有 WheeledLab、tdmpc2 子模块工作区改动保留。运行期间 `.vscode/browse.vc.db-shm` 发生的编辑器改动未处理。
- 任务：`Isaac-TractionProtect-CommandFollow-Car4WD-v0`；算法：冻结的双向名义 OSQP MPC，不使用 PPO/checkpoint。
- 车辆 USD：`/home/chja/myproject/car_no_damper_04.usd`。理想执行几何仍为半径 0.065 m、轴距 0.411 m、轮距 0.290 m。
- 规划范围仍为 `[-0.5, 0.8] m/s`；ActionTerm 物理速度范围 `[-1.5, 1.5] m/s`，中心转向尺度 0.24 rad，变化率均为 2.0 单位/s；physics dt=0.01 s，decimation=5，控制周期 0.05 s。
- 未修改默认任务配置、PPO 奖励/观测/动作、模型参数、MPC 权重、驱动限矩或原始 USD。局部场景只在评估入口显式传入 `--local-patch` 时启用。

冻结文件 SHA-256：

| 项目 | SHA-256 |
| --- | --- |
| USD | `28c56b286c78df43a6f9d06a9f9393be205f9b3279211b5c05b14b95ee7a5940` |
| 双向模型 | `78fe257a39f108a103c0a0edb3dcc1afb53aff3b861bcac9926cfca7a28da3f3` |
| OSQP 配置 | `7d6f9fe16082d59e416e7a841fbb233adbb6c0827d4ad84300678680a4ceaf38` |
| 转向配置 | `16104c2c3febad5921d21d9d1989191cd2ee574c5d8c78325d319af778090ac0` |
| WheeledLab Ackermann | `7603e541e56b564f351e85d76e312ddf7a177bf55d9c73190e812b3a8e4e3355` |
| 本轮 eval_nominal_mpc.py | `5196b4535dbe220e385f31454b39417c1aea32b6fb4e7d0d3ebab5ffd2d6c7c2` |
| 冻结事件判据 JSON | `4309e49f8039779c0d623cfb1858278486ffe5ee421b9b16ed50b203b68a1d6c` |

前五项与 ref08 相同。`provenance/manifest.json` 保存其余源码哈希、实际分支、GPU 和子模块状态；`source_snapshot/` 保存 46 个源码/配置文件；同时保存主仓库补丁、WheeledLab 原有补丁及 ref08 至当前提交的相关历史差异。

运行环境：Python `/home/chja/miniconda3/envs/env_isaaclab/bin/python`；Isaac Lab 0.34.1；Isaac Sim `4.5.0-rc.36+release.19112.f59b3005.gl`；OSQP 0.6.5；PyTorch 2.5.1+cu124；NumPy 1.26.0；SciPy 1.10.1；RTX 4060 8188 MiB，驱动 570.144。每次运行的完整配置与版本在 `runtime_environment.json`。

## 场景与工程改动

新增 `traction_protective_control/evaluation/local_patch.py`、`run_journal.py` 和独立包入口；修改 `scripts/user/eval_nominal_mpc.py` 添加可选局部地面、初始 x、轮中心和 IMU 日志；新增批量运行器、分析器和五项离线回归测试。默认平地任务未改。

地面总范围 x=[-10,30] m、y=[-10,10] m，五块静态 cuboid 顶面共面 z=0，厚度 0.2 m。中央斑块 x=[3,5] m、y=[-2,2] m；前后两块覆盖全宽，中间两侧补齐高附着地面。边界对接，无叠放无限平面，没有障碍物或高度台阶。两组接触 offset=0.02 m、rest offset=0，几何、接缝、碰撞设置完全相同。

- A：全部五块材质 static/dynamic=0.8/0.6。
- B：仅中央斑块改为 0.2/0.15，其余仍为 0.8/0.6。
- restitution=0，摩擦和恢复系数组合方式均为 min；全局 sim 默认材质保持高附着。
- `scene_audit.json` 使用 USD CollisionAPI、MaterialBindingAPI 的 physics purpose 和 PhysX MaterialAPI 核验实际绑定，不只记录配置意图。中间碰撞面路径为 `/World/ground/patch/geometry/mesh`，物理材质为 `/World/ground/patch/geometry/material`。
- 轮胎原有材质未改变；本实验核验的是地面材质绑定，不是从接触力反演实际轮地摩擦系数。

轮位来自实际 wheel body 的世界位置。关节/轮体顺序显式对齐：FL/FR/RL/RR 关节 ID=9/8/4/5，body ID=10/9/5/6；前轮转向关节 ID=7/6。左右部分 USD Joint Body1 指向轮体子级 `Xform`，记录器沿祖先解析到 articulation body，未修改机器人结构。

进入/离开时刻为轮体中心首次跨越矩形边界的**几何估计**，采样分辨率 0.05 s，不是接触面材质切换真值。轮胎半径、接触 offset 和接触斑范围可能使实际材质作用早于中心跨界。入斑前可比性检查截至首轮中心入斑前 0.25 s；这些位置/材质只用于离线核验，不输入 MPC 或异常检测。

记录器每 20 步落盘一个 CSV/prediction 分段并 fsync；启动时即保存调用、初态和配置。异常在关闭 Isaac Sim 前打印，Python 控制循环异常另存 `error.txt`。完整运行仍保存标准 `steps.csv`、`predictions.jsonl`、metadata 和终止原因。

## 数据目录与运行清单

本次数据根目录 D：

```text
/media/chja/CE54D158C95990271/IsaacLabTrainingData/traction_protective_control_nominal_mpc_local_patch/20261202_node3_r1
```

`D/run_index.jsonl` 保存每次局部场景实际展开命令、起始时间、耗时、退出码、有效步数和 CSV SHA-256。所有正式运行均为 headless、单环境、20 s、400 步、静止复位、初始航向 0；每次运行重置控制器，阶段间连续。

| 工况目录前缀 | 指令时间表 | 条件 | A/B 步数 | 备注 |
| --- | --- | --- | --- | --- |
| C | 0.5 m/s，航向 0，保持 20 s | x0=0，seed42 | 400/400 | 首组场景核验 |
| ACC | t=6 s：0.5→0.8 m/s，航向 0 | x0=0，seed42 | 400/400 | 先通过高附着对照 |
| J08 | t=6 s：0.5→0.8 m/s，0→0.2 rad | x0=0，seed42 | 400/400 | 高附着预试后固定 |
| Cfar | 与 C 相同 | x0=-0.5 m，seed42 | 400/400 | 入场距离增加 0.5 m |
| J08far | 与 J08 相同 | x0=-0.5 m，seed42 | 400/400 | 入场距离增加 0.5 m |
| J08repeat | 与 J08 相同 | x0=0，seed43 | 400/400 | 仅技术重复 |

每项原始文件在 `D/<前缀>_A/`、`D/<前缀>_B/`，主日志为同级 `<前缀>_<组>.log`。六对共 12 次、240 s、4800 步，全部 `solved`、0 fallback、0 自动复位，终止原因均为 `evaluation_horizon`。完整 solve 耗时中位数 27.869 ms、P95 28.594 ms、最大 43.779 ms，超过 50 ms 为 0；不是独立实时调度压力测试。

另保留：

- `D/J_A`：400 步高附着联合指令预试，t=6 s 为 0.5→0.7 m/s、0→0.2 rad；末 1 s 均速 0.798103 m/s，并在 19.15 s 触发轮速异常，说明该候选本身不适合充当理想高附着对照。其结果未删除，也未与正式 B 拼接。仅根据此高附着预试将正式指令选为 J08，不改控制器或阈值。
- `D/regression_default`：未开启局部地面的 4 s、0.6 m/s、seed42 回归，80 步。与 ref08 `smoke/B1` 的参考、实际车速、航向、执行速度和执行转角最大逐拍差异均为 0；MAE=0.062438741 m/s，RMSE=0.155170482 m/s。
- 总计 14 个完整运行、5280 步通过原始 CSV/prediction/chunk/配置哈希/动作映射/时序对齐核验。
- 同级旧目录 `20261202_node3/C_A.log` 保留一次零有效步的诊断解析失败：`Wheel body Xform not in articulation`。仅修复轮位记录映射后重新建立 r1 目录。该进程退出码为 0，但没有 metadata；批量器据输出完整性正确判为失败，未计入实验。

## 判据：在低附着运行前冻结

`criteria_frozen.json` 于本机时间 2026-12-02 16:38:55 写入；首个 B 于 16:38:59 启动。只使用 C_A 和 ref08 高附着 F5/F6/F7/S1/S2a/S2b 定阈值，原始路径、哈希及高附着上界均在 JSON 中。

1. 首次持续异常：忽略启动首 1 s；四轮目标-实测转速绝对差的均值，作过去 5 拍因果均值，连续 6 拍大于 14.5 rad/s；或实际纵向速度与同拍 MPC 一步预测的绝对残差，过去 5 拍均值连续 6 拍大于 0.12 m/s。阈值分别为高附着最大值加 0.5 rad/s、0.01 m/s 后向上取整。连续 6 拍支持 0.30 s，记录首拍 onset 与第六拍 confirmation，后者为可作决定的异常时刻。
2. 任务失效：同样排除启动首 1 s，沿指令方向进展速度小于参考的 50%，或绝对航向误差大于 0.25 rad，连续 20 拍（1 s）。这是预登记的操作性任务标准，不是由 B 拟合。0.25 rad 高于本轮 0.2 rad 航向阶跃；全部正式高附着组均未触发。当前协议仅用于这些正向参考，不外推倒车判据。
3. 候选干预窗口：只在异常 confirmation 早于失效 confirmation 且两者均有记录时相减；没有失效填 `no_failure`，不是填 0 s，也不把运行终点当失效。本轮全部属于 `no_failure`。
4. 跟踪指标：速度误差为参考减执行后车体纵向速度；进展速度为同一执行后时刻 world vx*cos(heading_ref)+world vy*sin(heading_ref)。斑块区指标按首轮中心入斑至最后一轮中心离斑统计，含混合轴段。±0.05 m/s 带内占比和最长连续离带仅描述跟踪，不参与失效判定。末 1 s 使用 (T-1,T] 的 20 点；逐阶段结果复用原分析器。

信号来源必须区别：

| 类别 | 本轮使用与边界 |
| --- | --- |
| 本体可获得 | 轮编码器、前轮转角、目标与执行动作；纯编码器异常单独列时刻 |
| 仿真传感器代理 | IMU 加速度、角速度；已记录，未据 B 重新选阈值 |
| 估计器待替换的仿真真值 | 车体/世界速度和航向；MPC 状态、任务评价及速度模型残差使用这些值，故称 GT-assisted residual，不能当作已实现的实车本体估计器 |
| 仅离线核验 | 轮体世界位置、斑块边界、材质标识 |
| 执行器诊断 | computed/applied torque 为控制周期最后一个物理子步的采样，不是周期均值、接触力或滑移真值 |

## 配对检查与接缝响应

六对的初始 root/joint/action 差异均为 0；每对入斑前参考、实际速度、航向和执行动作最大逐拍差异也均为 0。环境配置仅 patch_condition 不同，五块几何/接缝相同，模型、USD 和动作映射一致，见 `analysis/pair_checks.json`。

标准起点在保守入斑前窗口内，两组均速同为 0.533699 m/s、平均航向 0.001441 rad，已完成起步，但高附着分块场景本身不是零误差基线。C_A 首轮入界附近 ±0.25 s 的车速范围约 0.5004～0.6040 m/s，未触发持续异常或任务失效；进入和离开边界附近存在波动，不能宣称接缝完全无扰动。局部对照与旧无限平面不同，只用同几何 A/B 做材质效果比较。

标准起点首轮入斑 5.30 s、全轮入斑约 6.05 s；ACC/J08 的指令切换比首轮入斑晚 0.70 s，靠近后轴入斑。J08far 首轮入斑 6.10 s，指令切换早 0.10 s。不同入场距离之间既改变了入斑时间，也改变了指令与边界的相对时刻；只在各对内部进行严格对照。

## 逐工况结果

下表 MAE 单位为 m/s，异常为运行绝对时间；“通过”指所有轮中心从下游边界离开且没有任务失效，不代表始终在速度容差带内。

| 工况 | 入斑 A/B (s) | 全轮离斑 A/B (s) | 斑块区速度 MAE A/B | 带内占比 A/B | B 首次异常 | 任务失效/窗口 |
| --- | --- | --- | --- | --- | --- | --- |
| C | 5.30/5.30 | 9.60/8.75 | 0.054254/0.199980 | 44.83%/18.57% | 残差 7.25 s；编码器 8.05 s | 无/不可计算 |
| Cfar | 6.15/6.15 | 10.50/9.60 | 0.048967/0.197822 | 56.82%/7.14% | 残差 7.60 s；编码器未触发 | 无/不可计算 |
| ACC | 5.30/5.30 | 8.70/8.40 | 0.059252/0.087052 | 55.07%/22.22% | 未触发 | 无/不可计算 |
| J08 | 5.30/5.30 | 8.80/8.55 | 0.058805/0.071538 | 54.93%/37.88% | 未触发 | 无/不可计算 |
| J08far | 6.10/6.10 | 9.30/9.05 | 0.042278/0.084240 | 76.92%/21.67% | 未触发 | 无/不可计算 |
| J08repeat | 5.30/5.30 | 8.80/8.55 | 与 J08 相同 | 与 J08 相同 | 未触发 | 无/不可计算 |

全部 A/B 都通过。`paired_case_table.csv` 包含可比性、首异常/失效/窗口、缺失原因和重复类型；`case_metrics.csv` 另有独立的 `passed_without_task_failure`、`sustained_anomaly_in_patch`。`normal_pass` 仅表示通过且无登记的斑内持续异常，不等价于严格跟踪达标。

### 恒速退化可复现，但没有任务失效

C 在斑块区的平均实际速度 A=0.552827、B=0.698845 m/s；Cfar 为 A=0.547450、B=0.697812 m/s，均相对于 0.5 m/s 参考超速。最长连续离带 C 为 0.85→2.50 s，Cfar 为 0.50→2.75 s。低附着组更早驶离不代表跟踪更好。

C_B 的残差异常 onset=7.00 s、confirmation=7.25 s；纯编码器异常 onset=7.80 s、confirmation=8.05 s。Cfar_B 残差异常 onset=7.35 s、confirmation=7.60 s，但纯编码器阈值未连续触发。因此可以说基于仿真速度的名义残差在两种入场条件下检出了持续退化，不能声称纯本体检测已经稳健。

C 斑块区 FL/FR/RL/RR 目标-实测轮速 MAE 从 A 的 8.145/6.238/5.741/5.729 增至 B 的 14.067/12.844/10.637/11.520 rad/s。扭矩裁剪采样占比从 58.62%/49.43%/40.23%/51.72% 增至 90.00%/91.43%/70.00%/80.00%。具体目标、实测均值及 computed/applied torque 在 `wheel_zone_metrics.csv`；不能据这些末子步采样认定滑移真值或完整周期能量行为。

### 加速和联合指令仍可通过

ACC、J08、J08far 在 B 下斑块区速度 MAE 增加，连续离带分别为 1.75、1.15、1.90 s，但均没有满足冻结的持续异常或任务失效判据。J08 的 B 斑块区最大航向误差为 0.211978 rad，没有持续越过 0.25 rad。不能为了获得失败样本而事后缩小阈值。

J08repeat 与 J08 的所有非计时物理记录逐拍最大差为 0，A/B 各自如此，属于技术重复。六对中只有五种物理条件；每个物理条件各一个完整 A/B 运行，不将 400 个控制步当作 400 次独立重复，也不报告统计显著性。入场距离变化提供有限稳健性证据，尚非大范围分布验证。

## 文件索引与图表

- `analysis/scene_schematic.png`：起点、斑块范围、行驶方向、实际轨迹和 t=6 s 切换位置。
- `analysis/<工况>_entry_aligned.png`：按各自首轮入斑对齐的参考/实际速度、投影进展速度、航向误差、速度/转向执行量、轮速误差、模型残差、扭矩；竖线含入斑和全轮离斑。
- `analysis/<工况>_wheels_entry_aligned.png`：四轮目标/实测转速、computed/applied torque，按实际轮名绘图。
- `analysis/paired_case_table.csv`、`case_metrics.csv`：逐工况配对主表和单组明细。
- `analysis/plateau_metrics.csv`：全部平台的 MAE/RMSE、末 1 s 带内占比及最长离带等原口径指标。
- `analysis/events.json`：四轮进入/离开、异常 onset/confirmation/结束及任务失效事件，空列表为确实未触发。
- `analysis/technical_repeat_max_differences.json`：seed43 与 seed42 的物理逐拍比较。
- `analysis/integrity_checks.json`：14 个完整运行的步数、分段落盘、预测、配置哈希、时序和动作映射核验。
- `analysis/default_plane_regression.json`：默认平地与历史 80 步短测的零差异复核。

## 实际命令与复现

使用现有环境，无安装依赖。以下 D 指向上述本次目录，H 指向历史 ref08；重采集必须换新的 D，批量器拒绝覆盖已有目录/日志。完整命令逐次保存在 `run_index.jsonl`，包含 `--duration 20 --segment_duration 6` 等真实展开参数，第二阶段连续保持至 20 s。

```bash
PY=/home/chja/miniconda3/envs/env_isaaclab/bin/python
D=/media/chja/CE54D158C95990271/IsaacLabTrainingData/traction_protective_control_nominal_mpc_local_patch/20261202_node3_r1
H=/media/chja/CE54D158C95990271/IsaacLabTrainingData/traction_protective_control_nominal_mpc_longitudinal/20261126_chapter2_ref_m05_p08
$PY scripts/user/run_nominal_mpc_local_patch.py --root "$D" --runs C_A
$PY scripts/user/analyze_nominal_mpc_local_patch.py --root "$D" --freeze --baseline "$H"
$PY scripts/user/run_nominal_mpc_local_patch.py --root "$D" --runs C_B
$PY scripts/user/run_nominal_mpc_local_patch.py --root "$D" --runs ACC_A J_A
$PY scripts/user/run_nominal_mpc_local_patch.py --root "$D" --runs J08_A Cfar_A
$PY scripts/user/run_nominal_mpc_local_patch.py --root "$D" --runs ACC_B J08_B Cfar_B J08repeat_A J08far_A
$PY scripts/user/run_nominal_mpc_local_patch.py --root "$D" --runs J08repeat_B J08far_B
./isaaclab.sh -p scripts/user/eval_nominal_mpc.py --task Isaac-TractionProtect-CommandFollow-Car4WD-v0 --headless --profile fixed --speed 0.6 --speed_sequence 0.6 --heading 0 --duration 4 --segment_duration 4 --seed 42 --output_dir "$D/regression_default" > "$D/regression_default.log" 2>&1
$PY scripts/user/analyze_nominal_mpc_local_patch.py --root "$D" --baseline "$H"
$PY scripts/user/test_nominal_mpc_local_patch.py
```

执行门槛不是一次性盲跑上述命令：先核验 C_A/C_B 的材质/入斑前一致性/接缝，再检查各高附着候选的任务可执行性，才启动对应 B。本次实际遵守此顺序。分析入口不重写原始运行；相同 D 可重复生成派生表图，`--freeze` 不可重复覆盖阈值。

五项离线测试通过；所有新增 Python 文件及评估入口编译检查通过；`git diff --check` 通过。本机已验证，跨机器待验证。重定位数据时分析器使用传入 D/H 和运行内快照；含 `--baseline` 的完整核验仍会检查本机 USD 路径，换机需明确核验对应资产，不默默忽略缺失路径。

## 限制与下一节点

- 原 USD 的六个固定关节仍引用不存在的 `contact_front/rear_*` prim，Isaac Sim 日志提示这些关节不会创建；另有隐式 actuator limit 重复字段、MDL/MaterialX、旧 API 和无关 Gym 注册告警。均与既有配置一致，本轮没有擅自修模；不能据“运行成功”宣称资产没有问题。
- 高附着分块地面也有轮端振荡和速度偏差。A/B 同几何消除了组间几何差异，但没有单独证明相对无限平面的所有差异都来自接缝。正负轮速瞬时采样和扭矩裁剪不能自动转换成滑移标签。
- 0.7 m/s 高附着预试出现编码器异常，提醒当前阈值只在所登记范围中有有限校准，不是材质分类器。正式实验的两种恒速条件也未同时被纯编码器检测覆盖。
- 无任务失效正例、无“异常先于失效”的完整事件链，所以所有干预窗口为空，不能开展提前预警准确率/召回率或保护收益评价。下一步可以冻结数据字段与标签状态机草案，但需要另行设计高附着仍可执行、低附着可能持续退化至失效的配对条件，并独立验证检测阈值；不得把本轮已通过样本改标成失效来补类别。
- 历史全局低附着 F3 零速漂移仍待单独诊断；S4 与 L_S4_2 缺失保持缺失。本轮没有重跑或用局部正向实验补齐它们。

可进入论文第三章的结论：局部材质场景与同几何配对方法已验证；低附着不必然造成通行失败；恒速下存在可复现的跟踪退化，且名义残差、编码器异常、任务失效是不同层次的事件。不能进入论文的结论：已实现稳健失效预测、已经获得有效干预窗口、纯本体信号已准确估计附着、保护控制有效。
