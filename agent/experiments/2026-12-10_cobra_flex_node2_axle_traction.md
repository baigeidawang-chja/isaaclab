# Cobra 节点 2：固定执行器与前后轴四种附着组合

## 运行前登记

2026-12-10，当前 main，参考和本地 HEAD 均为
`2c1c62337a91b9b6b9726071b445a4dff8664083`。
起始主工作区干净，WheeledLab 和 tdmpc2/tdmpc2 子模块有既存修改，保留。
已读 AGENTS、objectives、节点 0 和节点 1 Kp 对照记录。
本轮问题是固定执行器下前后轴附着条件如何影响物理响应与可获得信号，
不把“低摩擦材质”自动等同于可观测打滑或任务失效。

用户确认采用 kp_x2；完整参数与只读历史
`cobra_flex_ground_stop/20261210_node1_kp_x2_r1/G01_kp_x2` 比对。
Kp=0.012 N·m/(rad/s)，Ki=0.010 N·m/rad，限矩 0.080 N·m，
力矩响应 5 ms，anti-windup 50 ms，其余参数逐项相同。
同一 `/home/chja/myproject/CobraFlex_5Body.usd`，SHA-256
`fda779b30b56dd9aefeb8cf51d2e3593f88ba716c94fffb8a661a42c7f72be6e`。
原 nominal、全部旧入口和历史数据保留，不重跑旧矩阵。

新入口 `--scenario axle_traction` 默认并锁定 kp_x2、1 ms；
`--traction-group HH|LH|HL|LL` 顺序表示前轴/后轴。
自由车体，同一无接缝高附着地面；仅改变轮碰撞体材质，轴内左右一致。
H=静/动 0.8/0.6，L=0.20/0.15，min 组合。L 是仿真试验值，非硬件标定。
四组都创建前后两份材质，几何不变；地面和车架保持 H。
运行前检查 USD 实际绑定及 PhysX 轮材质数值，运行中检查接触。
没有空间条带或入带时刻，不能报告入带检测延迟。

每组 seed42、物理 1 ms、上层 50 ms、斜坡 1 ms/rpm；
1 s 零速落地预运行后不覆盖接触平衡或伺服状态。
正式 0–3 s 静止、3–13 s 四轮同速参考 0.10 m/s、13–19 s 零速。
每组预期 380 控制步、19000 物理步、76000 逐轮记录，独立重复数各为 1。
先 HH 与历史候选比对，若超调差>0.5 百分点、前冲/回退差>1 mm、确认差>0.10 s，
先排查再继续。这是配置一致性排查门槛，不是控制器调参目标。

原 ground_stop_criteria 继续定义稳态、停稳、原始/显著反转和距离；
正向异常反转与零速负轮速分开。新结果根目录：
`/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_axle_traction/20261210_node2_r1`。

## 可见性口径（运行前冻结）

阶段采用执行后时间：起步 (3,5]、恒速 (5,13]、末稳态 (11,13]、制动 (13,19] s。
首次可见时间相对对应指令变化 3 s 或 13 s；恒速仍相对 3 s。
首先只从 deployment_observations 取指令、已收到编码器、时间/新鲜度/有效性、IMU；
另列模型等效电流。真实 Iq 始终空且 invalid。

轮速误差采用“该反馈采样时刻的报文目标−编码器轮速”；另保存前/后轴均值与
前轴−后轴轮速差。既报告直接保持值，也用所有已收到历史样本在共同过去时刻
做线性插值对齐；不得利用接收时刻之后的数据。该对齐是因果估计而非同步真值，
缓变有效性与瞬态插值误差另注明。记录各轮采样跨度/年龄和刷新点。
组间相减前逐项核验反馈采样时间表一致。HH 仅为离线配对参照，不是在线算法输入。

描述性差异阈值预登记：轮速/误差/轴差 0.05 rad/s（约五个 0.1 rpm 量化计数），
IMU ax 0.05 m/s²、gyro z 0.01 rad/s、模型等效电流 0.003 A。
后三者只是本轮统计口径，不是经硬件噪声标定的检测器。
逐阶段报告全部最大差、RMS 和阈下差异，不以过阈替代连续数值。
首次越限与持续确认分开：连续观测过阈，首末跨度≥0.15 s，
涉及轮子各至少收到两条新样本才确认；时间分辨率为 50 ms。
保持值不计作新包；保存事件内各轮新样本数、持续时长和首次确认时间。
没有过阈就标无描述性事件，不临时改阈值、增益或激励。

## 实际结果

四组真实 Isaac Sim 均完成，退出码 0，没有追加仿真、重试、调参或增加激励。
本轮正式总计 76 s、1520 控制步、76000 物理步、304000 逐轮记录；
另有每组 1000 步落地预运行。统计重算不计独立重复。
**最终分析目录为 `analysis_v3/`**，不是保留的中间版 `analysis/` 或 `analysis_v2/`。

### 运行清单与冻结检查

| 组（前/后） | 实际轮材质 静/动 | 控制/物理/逐轮行 | 运行函数墙钟耗时 | 终止 |
| --- | --- | --- | ---: | --- |
| HH | 0.8/0.6；0.8/0.6 | 380 / 19000 / 76000 | 70.977 s | evaluation_horizon |
| LH | 0.20/0.15；0.8/0.6 | 380 / 19000 / 76000 | 71.496 s | evaluation_horizon |
| HL | 0.8/0.6；0.20/0.15 | 380 / 19000 / 76000 | 69.941 s | evaluation_horizon |
| LL | 0.20/0.15；0.20/0.15 | 380 / 19000 / 76000 | 72.166 s | evaluation_horizon |

墙钟值来自运行函数，不是整个 Isaac Sim 启动耗时或实时控制性能。
每组 0 自动复位、四轮接触占比 100%、全程无力矩饱和。
每组四轮 Kp/Ki/限矩/响应/anti-windup 及完整 actuator 字典与 G01_kp_x2 一致。
额外冻结 no_load_speed=18.8495559215 rad/s、solver velocity=50 rad/s、
rigid angular limit 配置=50 rad/s、armature=0、joint friction=0。
PhysX 轮关节 effort limit=1 N·m 是求解器上限，不替代显式伺服 0.080 N·m 限矩。
USD 角驱动已移除，运行时 stiffness/damping 均为 0，只有一个显式速度环。

各轮绑定到 `/World/envs/env_0/Cobra/wheel_FL|FR|RL|RR/collision`；
材质路径为同一 Cobra 下的 `node2_front_material`、`node2_rear_material`。
每轮有一个 PhysX 碰撞形状，直接读取的静/动/恢复系数与预期一致
（float32 约为 0.200000003/0.150000006/0 或 0.800000012/0.600000024/0）。
四轮及地面组合模式均为 min；车架和单一 CollisionPlane 保持高附着。
材质已实际生效，不是只在 JSON 写了组名；无空间斑块和接缝。

四组 `config.json` 完全相同；全部运行源码快照哈希表也相同。
逐拍报文、斜坡、轮名/ID、物理步索引、反馈采样/接收时刻、年龄和新鲜度
已严格对齐。材质只进入 asset/metadata 审计，不进入 deployment 字段。
完整审计见各组 `asset_audit.json`、`reference_audit.json`、`scene.usda`，
以及 `analysis_v3/four_group_audit.json`、`run_index.csv`。

HH 的四项排查指标均与历史候选完全一致。进一步核对以下文件 SHA-256 也相同：
`physics_steps.csv`、`physics_truth.csv`、`deployment_observations.csv`、
`candidate_feedback_packets.csv`、`initial_state.json`、`settling_physics.csv`。
因此新场景 HH 已复现历史轨迹；这属于技术复现，不增加独立统计样本。

### 落地后初态和轮载

保留各自预运行平衡，没有强制对齐状态。位置差很小，但单拍轮载分配不同：

| 组 | 相对 HH 初始 COM x/y 差 (µm) | 初始航向 (rad) | FL/FR/RL/RR 接触法向合力 (N) |
| --- | --- | ---: | --- |
| HH | 0 / 0 | -0.000000703 | 4.438 / 7.208 / 5.744 / 5.905 |
| LH | -8.364 / -0.342 | -0.000003855 | 5.458 / 6.206 / 4.687 / 6.959 |
| HL | -0.475 / -5.431 | +0.000066865 | 5.175 / 6.475 / 4.973 / 6.683 |
| LL | -0.864 / -6.469 | +0.000058459 | 5.129 / 6.520 / 5.026 / 6.610 |

例如 LH 的单拍左右轮载与 HH 差约 1 N，不能说初态逐值相同。
这些是同一复位/落地流程在不同摩擦条件下得到的状态，非人为改变的第二因素。
原始数据在 `initial_state.json`、`settling_physics.csv`；汇总在 `initial_states.json`。

### 四组物理指标

| 组 | 起步超调 (%) | 末 2 s 均速 (m/s) | 末 2 s 速度 MAE (m/s) | 最大前冲 (mm) | 最大回退 (mm) | 停稳确认 (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HH | 5.065353 | 0.099836178 | 0.000163822 | 8.328974 | 7.065177 | 0.683 |
| LH | 5.042174 | 0.099843763 | 0.000156237 | 8.331478 | 7.085919 | 0.683 |
| HL | 5.037451 | 0.099845067 | 0.000154933 | 8.331895 | 7.085025 | 0.683 |
| LL | 5.052397 | 0.099850871 | 0.000149129 | 8.337200 | 7.087827 | 0.683 |

四组稳态 ±0.01 m/s 带内占比均为 100%，首次持续进入停稳容差均为 0.184 s，
原节点 1 判据全部通过。最大直行航向漂移约为 HH 0.0000566、LH 0.0001781、
HL 0.0000780、LL 0.0001408 rad，均远小于 0.05 rad。精确值见指标表。
最终制动净位移分别为 +1.263857/+1.245677/+1.246870/+1.249372 mm，
不可用它代替最大前冲。停稳确认仍不代表完全不动。

所有组四轮在有效正向指令期间原始/显著反转均为 0。
零速之后仍有与高附着相同类型的缓慢回退，最低轮速为：

| 组 | FL | FR | RL | RR |
| --- | ---: | ---: | ---: | ---: |
| HH | -0.150890 | -0.143528 | -0.148172 | -0.147861 |
| LH | -0.169404 | -0.150705 | -0.146728 | -0.143035 |
| HL | -0.147604 | -0.149678 | -0.144420 | -0.149581 |
| LL | -0.147078 | -0.156938 | -0.141118 | -0.143327 |

单位 rad/s。每轮制动反向角位移约 0.1900–0.1911 rad。
逐轮负样本数、反向角增量和原始事件表均保留在各组分析子目录。
不把正常零速回退当作低附着报警标签。

## LH 的可见性与混淆

### LH 对 HH：主体响应本来就接近

逐物理步的车体纵向速度配对最大绝对差，起步/恒速/制动分别为
0.0000846/0.0000867/0.0001004 m/s；LH 最大前冲只多 0.002504 mm，
最大回退多 0.020742 mm。这里没有证据表明发生了持续的纵向性能退化。
低摩擦材质存在，不意味着这个激励一定要求足够大的附着力而产生明显失配。
这只是与观测一致的解释；本轮未记录切向摩擦力，不能给出摩擦锥利用率结论。

下表是仅基于已收到轮速/IMU 的组间最大绝对差，轮特征采用共同过去时刻插值。
轮速误差是目标−编码器，不是轮周速度−地速。

| 阶段 | 前轴误差差 (rad/s) | 后轴误差差 (rad/s) | 轴间轮速差的差 (rad/s) | IMU ax 差 (m/s²) | gyro z 差 (rad/s) | 每轮新轮速样本数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 起步 (3,5] | 0.005236 | 0.007825 | 0.006502 | 0.035368 | 0.002759 | 22 |
| 恒速 (5,13] | 0.006617 | 0.010472 | 0.013061 | 0.027595 | 0.006118 | 88 |
| 制动 (13,19] | 0.010472 | 0.009149 | 0.013119 | 0.068001 | 0.007222 | 66 |

数值非零不等于可可靠识别。起步首次非零前/后轴误差差出现在指令后
0.10/0.15 s，制动为 0.10/0.75 s；IMU 首次数值差在 0.05 s。
恒速窗口开始于指令后 2 s，前/后误差首次非零为 2.10/2.05 s。
这些是配对 CSV 数值首次不同，不是硬件噪声下的检测时刻；所有轮特征都未跨过
预登记 0.05 rad/s 描述阈值。持续确认事件为 0，不能报告入带检测延迟。

LH−HH 制动 IMU ax 仅有两个孤立过阈观察点：

| 相对零速命令时间 | ax 差 (m/s²) | 连续观察点 | 该点新 FL/FR/RL/RR 样本数 | 持续确认 |
| --- | ---: | ---: | --- | --- |
| 2.85 s | +0.068001 | 1 | 0 / 1 / 0 / 1 | 无 |
| 3.20 s | -0.055473 | 1 | 1 / 1 / 0 / 1 | 无 |

单点事件的观察跨度记为 0，不代表物理脉冲持续时间为零或恰好 50 ms；
50 ms 采样只能确认孤立观察点。它们发生在正常制动回退尾段，不能据此判失效。

### 真值短脉冲与部署采样

主体运动很接近，**但高频 IMU 并非逐拍相同**。LH−HH 的物理 1 ms ax 差峰值
在起步/恒速/制动为 0.104985/0.100201/0.178302 m/s²，
50 ms 部署观测对应峰值降为 0.035368/0.027595/0.068001 m/s²。
起步和恒速的高频过阈峰值没有出现在部署采样中；制动只留下孤立点。
不能把这一点说成“数据完全没有差别”，也不能把漏采的接触/IMU 短脉冲
直接称为可提前预警的退化信号。详见 `sampling_visibility_comparison.csv`。

末 2 s 的 LH−HH 前轴真实轮速误差差峰值为 0.023119 rad/s，
部署前轴均值误差差则为 0；量化和异步采样抹掉了该小差异。
但即使在高频真值中，它也没有达到本轮 0.05 rad/s 的持续差异口径。

### LH 对 HL：尚无稳健的轴别区分证据

LH−HL 起步/恒速/制动的部署轴间差峰值分别为
0.007825/0.013061/0.011853 rad/s，均未达到 0.05 rad/s。
前轴误差差峰值分别为 0.003970/0.007940/0.009149 rad/s，
后轴为 0.007825/0.009149/0.009149 rad/s。
IMU ax 差峰值为 0.018880/0.032638/0.081245 m/s²。
仅制动后 5.10、5.50 s 两个单点超过 0.05，分别为 -0.081245、-0.077880 m/s²；
新包数 FL/FR/RL/RR 为 1/1/0/0 和 0/1/1/1，均未持续确认。
每阶段新样本数与上表相同，不能用“缺少新回包”解释全部近似。
单次配对的小差异不足以训练或宣称可靠的前低/后低分类器。

### LL：轴间差不能覆盖共同变化

LL−HH 的部署轴间差峰值为 0.005294/0.013119/0.014442 rad/s，
恒速末 2 s LL 自身部署前后轴差为 0，实际同拍物理轴差仍有约 0.018722 rad/s 峰值。
末段 LL 平均车速仅比 HH 高约 0.00001469 m/s，没有出现大的共同轮速失配或欠速。
所以本轮不能宣称“已验证共同打滑检测失败”，只能说：轴间差对共同模式天然不敏感，
本轮 LL 并未提供可用的持续分离信号；轴间差接近零也不能反推高附着。

### 异步相位比附着差异更显著

各轮约 91 ms 更新，四轮最新样本的时间跨度为 68–69 ms，
共同过去时刻相对观察时刻最多旧 114 ms。期间保持值不是新样本。
以本轮 HH 为例，前轴均速减后轴均速的阶段峰值：

| 阶段 | 同拍物理真值 (rad/s) | 直接使用异步保持值 | 因果插值对齐值 |
| --- | ---: | ---: | ---: |
| 起步 | 0.018203 | 0.141372 | 0.158806 |
| 恒速 | 0.011468 | 0.015708 | 0.011738 |
| 制动 | 0.019704 | 0.795870 | 0.254434 |

插值只保证没有使用未来接收数据，并不保证快速非线性响应下插值准确。
HH 制动对齐值相对共同过去时刻真值最大误差仍约 0.254115 rad/s。
因此不能直接对绝对轴差设阈值，就将正常起步/停车判为低附着。
本轮组间相减时间表相同，公共相位伪差大致抵消，但这种离线配对参照
不能在未知地面在线运行时当作现成输入。

### 加入模型等效电流之后

LH−HH 前/后轴模型电流差峰值，起步为 0.0578/0.0885 mA，
恒速为 0.1315/0.1233 mA，制动为 0.1645/0.1654 mA；
轴间电流差峰值最多 0.3031 mA。
LH−HL 轴间差峰值最多 0.4219 mA，LL−HH 最多 0.1560 mA，
均小于预登记 3 mA，新增持续确认事件为 0。
模型电流数值差通常在指令后首个 50 ms 观察点已存在，未形成可靠额外区分证据。
它由同一伺服力矩除以 Kt 得到，与执行器模型不独立；真实 Iq 一直不可用，
不能把模型小数位差别当作已验证实车电流检测能力。

## 产物与复现

原始根目录：
`/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_axle_traction/20261210_node2_r1`。

- `HH/`、`LH/`、`HL/`、`LL/`：全部原始 CSV、metadata、初态、预运行、运行时审计、场景 USD、命令、源码快照和哈希。
- 各组同名 `.log`：实际 Isaac Sim 控制台日志。
- `HH_check/`：先行 HH 对历史候选的一致性核验。
- `analysis_v3/run_index.csv`、`four_group_metrics.csv`：四组清单、路径、版本及统一主指标。
- `analysis_v3/{HH,LH,HL,LL}/`：复用原分析器的完整性检查、逐轮反转/制动统计、原始文件哈希收据和制动轨迹。
- `four_group_audit.json`、`initial_states.json`、`HH_reference_gate.json`：完整配置、逐轮材质、初态与历史一致性。
- `visibility_comparison.csv`、`visibility_events.json`：逐阶段差值、首次非零/越限、持续时间、确认和实际新样本数。
- `*_deployment_features.csv`：只由当时及过去部署数据形成的保持/对齐特征，可逐行追溯。
- `physical_phase_differences.csv`、`sampling_visibility_comparison.csv`、`refresh_and_async_effects.csv`：物理响应与采样混淆分别量化。
- `phase_contact_diagnostics.csv`：轮载、接触占比、力矩和饱和；`diagnostic_field_notes.json` 明确法向力、当前量及采样限制。
- **图 1 `physical_response.png`**：四组原始物理车速、制动 COM 位移、前后轴轮速/力矩及真实横摆响应。
- **图 2 `deployment_response.png`**：仅部署轮速与 IMU、样本跨度，点/x 为左右轮实际新鲜值，未刷新值按保持绘制；不画真值地速/材质。
- `paired_deployment_differences.png`：部署差值与预登记描述带；`model_current_supplement.png` 单列模型电流。
- `receipt.json`、分析脚本副本：最终分析精确调用和源码哈希。

以下是实际执行参数（ROOT 已存在，重跑必须换新目录）：

```bash
cd /home/chja/IsaacLab
DATA=/media/chja/CE54D158C95990271/IsaacLabTrainingData
ROOT="$DATA/cobra_flex_axle_traction/20261210_node2_r1"
REF="$DATA/cobra_flex_ground_stop/20261210_node1_kp_x2_r1/G01_kp_x2"
F0="$DATA/cobra_flex_air_load/20261210_node0_kp_x2_r1/F0"
PY=/home/chja/miniconda3/envs/env_isaaclab/bin/python
mkdir -p "$ROOT"

./isaaclab.sh -p scripts/user/eval_cobra_flex.py --headless \
  --scenario axle_traction --traction-group HH --physics-dt 0.001 \
  --output-dir "$ROOT/HH" > "$ROOT/HH.log" 2>&1

"$PY" scripts/user/analyze_cobra_axle_traction.py --root "$ROOT" --groups HH \
  --reference "$REF" --air-load-reference "$F0" --output "$ROOT/HH_check" \
  > "$ROOT/HH_check.log" 2>&1

# HH 核验通过后，以下三条实际逐条执行，每条退出并核对后再执行下一条。
./isaaclab.sh -p scripts/user/eval_cobra_flex.py --headless \
  --scenario axle_traction --traction-group LH --physics-dt 0.001 \
  --output-dir "$ROOT/LH" > "$ROOT/LH.log" 2>&1
./isaaclab.sh -p scripts/user/eval_cobra_flex.py --headless \
  --scenario axle_traction --traction-group HL --physics-dt 0.001 \
  --output-dir "$ROOT/HL" > "$ROOT/HL.log" 2>&1
./isaaclab.sh -p scripts/user/eval_cobra_flex.py --headless \
  --scenario axle_traction --traction-group LL --physics-dt 0.001 \
  --output-dir "$ROOT/LL" > "$ROOT/LL.log" 2>&1

"$PY" scripts/user/analyze_cobra_axle_traction.py --root "$ROOT" \
  --reference "$REF" --air-load-reference "$F0" --output "$ROOT/analysis_v3" \
  > "$ROOT/analysis_v3.log" 2>&1
"$PY" -m unittest discover -s scripts/user -p 'test_cobra*.py' -v
```

本机入口默认 USD 为 `/home/chja/myproject/CobraFlex_5Body.usd`，新场景默认 kp_x2，
默认 actuator-reference 为上述 REF；换机器/迁移数据可显式传
`--five-body-usd <path> --actuator-reference <path>`。seed42 来自原 criteria。
原场景不传 variant 时仍为 nominal，需复现候选时显式 `--variant kp_x2`。

工程改动：更新 AGENTS.md、agent/objectives.md；eval_cobra_flex.py 增加新入口与
场景专属默认参数；ground_stop.py 复用原执行循环并接入材质/参考审计；
新增 cobra_flex/axle_traction.py 与 axle_traction.json，独立分析器
analyze_cobra_axle_traction.py、测试 test_cobra_axle_traction.py，
并扩展 test_cobra_ground_stop.py 的材质组序检查。未修改执行器、原日志物理步
循环、旧 ground_stop 分析器或 PPO/MPC。已有子模块及编辑器数据库改动保留，
没有 Git 提交或推送。

运行环境：Isaac Lab 0.34.1，Isaac Sim 4.5.0-rc.36+release.19112.f59b3005.gl，
Python env_isaaclab，PyTorch 2.5.1+cu124，NumPy 1.26.0，RTX 4060，驱动 570.144。
源码版本为上述 HEAD 加本轮未提交补丁，原始目录中的 provenance/source_snapshot
准确保存运行时状态。没有安装新包或修改外部 Isaac Sim/驱动。

### 告警、分析修正和验证边界

- LH 启动日志有两条 `omni::platforminfo::ICpuInfo` 循环依赖/插件解析错误。
  进程之后继续完成，退出码 0，PhysX 审计和全部数据检查通过；原日志保留，未重跑覆盖。
- 其他组没有 Error 行；仍有既有 Gym 注册覆盖、MaterialX 提示、非 NVIDIA GPU 忽略等告警。
- 首次 `analysis/` 在事件 JSON 写入时遇到 `numpy.int64` 序列化错误。
  转换为 Python int 并增加序列化回归测试后重算，未改原始数据。
- `analysis_v2/` 的附加接触统计曾将法向合力水平分量误称切向/法向比。
  核对 PhysX/Isaac Lab 本地实现后撤回该比值；目录内 NOTICE 标为不可用，
  最终 `analysis_v3/` 只报告有效法向/接触统计，并补充插值误差核验。
  不据此声称摩擦未饱和；主运动指标未变化。
- 32 项离线测试通过，覆盖前/后组序、轴内一致、因果前缀、未来回包拒绝、
  保持值不重复计数及事件序列化。语法检查与 git diff --check 通过。
- 四组各 23 个原始索引文件 SHA-256 复核一致；历史候选 21 个文件哈希未变。
  当前 USD、baseline.json、ground_stop_criteria.json 未改。
  两张主图已本机检查；本机已验证，跨机器与实车未验证。

## 结论与下一步

1. **固定执行器和材质配对条件已成立。** 四组只有轮地摩擦组合主动改变，
   HH 与历史轨迹完全复现；节点 0/1 的 kp_x2 已成为本研究新场景固定配置。
2. **LH 在本次低速激励下没有持续退化。** 主体车速、起步和制动都接近 HH；
   编码器差异多在量化计数附近。制动 IMU 有孤立数值差，但没有持续确认。
3. **现有数据不足以宣称可稳健区分 LH 与 HL，LL 也没有带来有用的持续轴差。**
   原始信号存在数值差，不等于硬件噪声下可辨别；每组一次无法估计可靠性。
4. **必须先处理正常瞬态和异步相位混淆。** 即使 HH，起步/停车也能产生很大
   保持值轴差；因果插值不自动消除非线性瞬态误差。零速后的负轮速也不是低附着标签。
5. **建议下一项先做受控、小幅轮速探测，而非直接宣称具备未知入口条带检测能力。**
   保持 kp_x2 和四轮速度模式，另行预登记有限幅值/时长的激励与时间对齐方法，
   在同四种附着下确认是否有可重复的新增观测信息，再进入未知入口条带与制动窗口。
   条带场景工程本身已有基础，但本轮尚无支持被动低速持续检测的正证据。
6. 本轮未加探测激励、未训练网络/分类器、未接保护控制、未改变执行器或阈值。
   Kp 参数和真实 Iq/时延/IMU/接触仍是仿真假设或待实车标定项。
