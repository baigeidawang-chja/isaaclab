# Cobra 节点 2 补充：受控小幅轮速探测

## 运行前登记

问题：固定 kp_x2 时，短时、有限幅值的前后轴轮速扰动是否比原0.10m/s
被动直行提供更多可观测差异？差异是否跨越多个新反馈样本，并对采样相位稳健？
本轮不以检测到低附着为验收前提，不降阈值、不追加更强激励、不训练分类器。

2026-12-10，本地 main/HEAD `e4845dc7517200d75256694895db795542646987`。
开始时主工作区干净；WheeledLab、tdmpc2/tdmpc2 有既存子模块修改，保留。
已读 AGENTS、objectives、节点2原记录及现有执行/分析/反馈代码。
旧 `cobra_flex_axle_traction/20261210_node2_r1` 只读。
本轮根目录：`/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_axle_probe/20261210_probe_r1`。

冻结同一五体USD、完整kp_x2参数、地面与按轴轮材质、复位和1s预运行；
seed42、1ms物理步、50ms上层、1ms/rpm斜坡。仍逐轮审计PhysX材料及唯一速度环。
USD SHA256为 `fda779b30b56dd9aefeb8cf51d2e3593f88ba716c94fffb8a661a42c7f72be6e`。
HH/LH/HL/LL只改变前/后轮摩擦；没有空间条带，没有入带时刻。

| 时间(s) | 参考 | 四轮报文前的目标 |
| --- | --- | --- |
| 0–3 | 0 | 四轮0 |
| 3–7 | 0.10m/s | 四轮v/r |
| 7–9 | 0.10m/s | 前轴v/r+0.5rad/s，后轴v/r−0.5rad/s |
| 9–13 | 0.10m/s | 四轮v/r |
| 13–15 | 0.10m/s | 前轴v/r−0.5rad/s，后轴v/r+0.5rad/s |
| 15–19 | 0.10m/s | 四轮v/r |
| 19–25 | 0 | 四轮0 |

左右轮始终相同；轮周速度扰动幅值约0.0186m/s。先协议0.1rpm量化，
再原斜坡，保存两者。期望每组500控制步、25000物理步、100000逐轮行。
两个脉冲有顺序和历史效应，不当作独立重复。主动下发的轴间差不是打滑标签。

安全边界见 `axle_probe.json`：车体平面速率0.20m/s、横摆率0.20rad/s、
倾角0.15rad；任一轮持续离地0.10s、饱和0.50s、有效正向指令下显著反转0.05s
则停止仿真并保留失败。该真值监控仅是仿真实验中止条件，不是部署保护控制器。
HH先完成完整25s：审计及日志完整、无正向原始反转、无饱和、四轮接触≥95%、
航向漂移≤0.05rad；扰动前和最终恢复末1s的0.10±0.01m/s带内率≥95%；
停车满足原节点1的持续停稳口径。未通过就停止矩阵，不改参强行通过。

描述阈值沿用节点2：轮特征0.05rad/s、ax0.05m/s²、gyro0.01rad/s、
模型电流0.003A；持续跨度≥0.15s，涉及每轮至少2条新样本。
先比较因果命令对齐后的轮速误差与IMU，再单列模型电流。
HH是离线对照，不是在线输入；越限只能称配对差异，不称在线地面检测。
保存无阈值的均值/RMS/峰值；末1s平台与瞬态分开，单点不算持续事件。

同一原始物理轨迹以反馈相位0、22.75、45.50、68.25ms重采样；
保留约91ms逐轮周期、22.75ms延迟、50ms上层及轮顺序，IMU仍取上层最新采样。
每包只取轮询时刻之前的物理样本，只在收到后可见；零相位必须复现原部署CSV。
相位重放不是新的仿真轨迹或独立样本。真实Iq仍无效，电流仅模型力矩/Kt。

## 结果

四组均实际完成，进程退出码0。每组500控制步/25000物理步/100000逐轮记录，
总计100s正式仿真、2000控制步、100000物理步、400000逐轮记录；另各1s落地预运行。
每组独立物理运行数为1，没有追加激励、重复物理实验、改变阈值或调参。
HH通过完整门槛后才运行LH；随后HL、LL。没有中止、自动复位或失败重试。

| 组(前/后) | 退出/终止 | 正式步数(控制/物理) | 运行函数墙钟时间 | 门槛 |
| --- | --- | --- | ---: | --- |
| HH | 0 / evaluation_horizon | 500 / 25000 | 91.926s | 全通过 |
| LH | 0 / evaluation_horizon | 500 / 25000 | 96.239s | 全通过 |
| HL | 0 / evaluation_horizon | 500 / 25000 | 94.637s | 全通过 |
| LL | 0 / evaluation_horizon | 500 / 25000 | 96.576s | 全通过 |

墙钟时间不包含全部应用启动成本，不代表实时控制性能。
四组实际USD哈希、完整执行器字典、运行时唯一速度环均通过原G01_kp_x2审计。
实际轮材质和min组合通过USD及PhysX核验。配置文件SHA256均为
`de65c80801dd269b232c2094300aa3fbe545377ab0e4f2f6e8914c3b4857b4c0`。
四组源码快照哈希表相同。各组扰动前7s的全部数值物理真值逐值精确复现对应
节点2旧组，不仅是HH。四轮目标与物理步索引跨组严格一致。
旧节点2每组23个原始文件哈希未变；新组每组24个顶层原始文件哈希复核通过。

量化后的同速目标为2.680825731rad/s；探测快轴3.183480556rad/s、
慢轴2.188642882rad/s。因0.1rpm量化，正/负增量不是完全相等的小数；
四组报文与斜坡完全相同，分析使用实际报文而非未量化理论目标。

### 车辆物理响应

下表均从执行后逐物理步CSV计算；探测末窗分别为(8,9]、(14,15]s，
恢复末窗为(18,19]s。距离相对19s零速命令时的COM，沿初始航向投影；
最大回退相对之前最前位置，不用最终净位移替代。停稳沿用原节点1定义。

| 组 | 前轴快末1s均速(m/s) | 后轴快末1s均速(m/s) | 最终恢复末1s均速(m/s) | 最大前冲(mm) | 最大回退(mm) | 停稳确认(s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HH | 0.100098 | 0.100034 | 0.099835 | 8.325 | 7.109 | 0.683 |
| LH | 0.100089 | 0.100046 | 0.099843 | 8.332 | 7.095 | 0.683 |
| HL | 0.100129 | 0.100035 | 0.099843 | 8.334 | 7.125 | 0.683 |
| LL | 0.100125 | 0.100044 | 0.099849 | 8.336 | 7.116 | 0.690 |

四组上述末窗及扰动前末窗的0.10±0.01m/s带内率均100%；四轮同时接触率100%。
有效正向指令下原始负轮速样本和事件均0，全部力矩饱和样本0。
零速命令后负轮速样本仍存在，分别22646/22588/22657/22451个逐轮物理样本，
单独归为制动回退，不能当作低附着报警。逐轮最小值和阶段指标保存在各组
`wheel_phase_metrics.csv`；其中raw_reverse和negative_angle_in_valid_window列
专指有效正向指令窗口，不是制动反向角统计。制动逐步角增量保留在原始physics_steps.csv。
最大航向漂移HH/LH/HL/LL约0.000088/0.000299/0.000128/0.000276rad。
前三组首次持续进入停稳容差0.184s，LL为0.191s；确认时刻加0.499s。
LL比HH晚7ms只是本次观察，不能据一次运行判定普遍制动恶化。

LH−HH的真实车体速度差峰值，前轴快/后轴快段为0.000101/0.000084m/s；
四个比较对在这两个窗口内的最大速度差不超过0.000160m/s。
这不是只被低频反馈掩盖的巨大车速差，车体响应本来就接近。

### 探测改变了什么

快慢轴目标相差约0.995rad/s，但HH实际四轮仍主要随车身同速滚动。
第一探测段前轴目标−编码器误差约+0.5rad/s，后轴约−0.5rad/s，
低附着组也呈类似行为。这种主动制造的跟踪误差不是低附着标签。

第一探测段电机力矩从约±0.006逐渐达到±0.016N·m；四组探测期间逐轮
绝对峰值为0.015899/0.015905/0.015879/0.015920N·m，没有触及限矩。
恢复同速后(9,13]，HH左前/左后平均力矩仍约+0.009962/−0.009938N·m，
其他组三者同样约±0.010N·m。由现有伺服公式可解释：速度误差消失并不会主动
清除PI积分项，恢复轮速不等于恢复原来的力矩状态。第二个反向探测继承该状态，
不能视作与第一个探测初态相同的轴别独立实验；本轮没有额外清零积分器。

这是探测的实际代价和设计限制。数据与“当前激励未激发明显附着差别”一致，
但本轮只记录法向接触力，没有切向摩擦力，不能宣称测得摩擦锥利用率或滑移真值。

### 本体信号与采样相位

最终 `visibility_by_phase.csv` 全部比较中，满足持续确认口径的事件为0。
该表的四种相位来自每组同一轨迹，不增加独立重复数；IMU采样未改变，不能
把其在四相位下相同的结果称为IMU时序稳健性验证。

下表是四种反馈相位中，轴间响应残差的配对最大绝对差范围。
残差为“实际前后轴轮速差−对应时刻指令前后轴差”，由已收到历史因果对齐计算。
单位rad/s，冻结阈值0.05；所有行确认相位数都是0/4。

| 比较 | 前轴快(7,9] | 后轴快(13,15] |
| --- | ---: | ---: |
| LH−HH | 0.011738–0.020944 | 0.011795–0.023476 |
| HL−HH | 0.007825–0.019678 | 0.006559–0.013061 |
| LH−HL | 0.010530–0.022210 | 0.013061–0.026122 |
| LL−HH | 0.014442–0.019736 | 0.010414–0.013061 |

以LH−HH前轴快段为例，前轴误差差均值随相位从−0.001802变到+0.002189rad/s，
轴间残差差均值从−0.001141变到+0.001149rad/s；小均值连符号都可能受采样相位影响。
原相位每个探测段每轮都有22条实际新反馈。共同对齐时刻仍滞后约112–114ms，
插值误差另见 `phase_alignment_limits.csv`，不能把插值结果当同步测量真值。

原相位LH−HH的前轴/后轴误差差峰值：第一段0.017031/0.006559rad/s，
第二段0.009149/0.009149rad/s。IMU ax配对差峰值为0.055506、0.080268m/s²，
首越限相对探测开始0.70s、1.25s，最长连续观察跨度分别0.05s、0s，
没有达到0.15s持续确认。0s跨度表示只有一个观察点，不代表物理脉冲没有持续时间。
原始逐物理步IMU差更大，但不能直接把高频接触脉冲当作部署可用的持续异常。

模型电流的增量与地面区分也要分开：探测引起的电流变化明显，但四组变化相近。
LH−HH前轴快段的前轴电流差峰值，在四相位为0.106–0.154mA，后轴0.075–0.128mA。
所有比较对、两个探测段和四相位的单轴电流差最大约0.381mA，小于3mA描述阈值，
未增加持续确认。该阈值不是实机噪声标定，不能据此证明硬件永远无法利用微小差异；
反过来也不能用模型小数位差声称实机电流已具有地面识别能力。
真实Iq全程为空且iq_valid=0，所有候选电流均为同一模型力矩/Kt。

### 结论和下一步边界

1. **工程和有界运行验证通过，识别假设未获支持。** 相同固定执行器和材质审计下，
   本次±0.5rad/s、2s的探测没有提供满足冻结口径的持续地面区分证据。
2. **不能把负结果扩大为本体感知原则上不可行。** 本轮只覆盖一个幅值、时长、
   指令顺序和每组一次物理初态；反馈/IMU/电流仍为仿真假设。
3. **发现重要历史效应：同速恢复后存在轴间对抗力矩。** 此时再做第二个探测不是
   独立轴别对照。未因结果不理想而改积分器、提高Kp或加大激励，失败假设原样保留。
4. **暂不据此训练地面分类器或宣称未知入口条带可检测。** 下一次应先独立登记探测
   的受力与安全需求，以及不同轴探测的初态/积分历史控制方法，必要时补切向接触
   诊断以解释物理可观测性；不能仅继续降低阈值或反复放大探测直到出现正例。
   任何更强激励、不同恢复安排或独立轴别复测均未在本轮实施。

## 文件与复现

最终结果在根目录的 **`analysis/`**；`HH_check/`和`pair_check/`是先行检查，均保留。

- `HH/`、`LH/`、`HL/`、`LL/`：原始steps/physics_steps/physics_truth/deployment_observations/
  candidate_feedback_packets CSV，协议、预运行、初态、metadata、配置、材质/执行器审计、
  USD场景导出、源码快照和实际invocation。每组同名`.log`为Isaac Sim启动和运行日志。
- `analysis/group_metrics.csv`：四组车辆响应、恢复、制动和验收指标，含原始路径/提交/配置哈希。
- `analysis/{组}/wheel_phase_metrics.csv`：逐轮逐阶段的目标、实际轮速、误差、反转、力矩/饱和/接触。
- `analysis/{组}/phase_*/`：各相位的因果模拟报文、部署观测和特征，仅由该组真实物理CSV重采样。
- `analysis/visibility_by_phase.csv`、`phase_robustness.csv`、`visibility_events.json`：逐对/逐窗口/逐相位幅值、
  新包数、首次越限与确认、相位敏感性；`physical_pair_differences.csv`和`phase_alignment_limits.csv`分开记录真值与时序误差。
- `analysis/physical_response.png`：参考、轮指令/响应、前后轴力矩和真值航向全程叠图。
- `analysis/deployment_response.png`：仅命令对齐轮速误差、编码器刷新点和IMU。
- `analysis/phase_paired_differences.png`：四相位配对差异及冻结阈值带，模型电流单列。
- `analysis/{组}/gate.json`、`integrity.json`、`raw_sha256.json`、`historical_integrity.json`及`receipt.json`：
  验收、时间/采样/字段检查、哈希与分析命令、版本和源码副本。

以下四条仿真命令实际逐条执行；复跑应把ROOT替换为新的未使用目录，入口拒绝覆盖。
HH_check通过后才执行后续三条。默认USD/参考目录均在metadata和invocation中；
迁移机器可显式传`--five-body-usd`、`--actuator-reference`。

```bash
cd /home/chja/IsaacLab
DATA=/media/chja/CE54D158C95990271/IsaacLabTrainingData
ROOT="$DATA/cobra_flex_axle_probe/20261210_probe_r1"
PY=/home/chja/miniconda3/envs/env_isaaclab/bin/python
REF="$DATA/cobra_flex_ground_stop/20261210_node1_kp_x2_r1/G01_kp_x2"
OLD="$DATA/cobra_flex_axle_traction/20261210_node2_r1"
mkdir -p "$ROOT"
./isaaclab.sh -p scripts/user/eval_cobra_flex.py --headless --scenario axle_probe --traction-group HH --physics-dt 0.001 --output-dir "$ROOT/HH" > "$ROOT/HH.log" 2>&1
"$PY" scripts/user/analyze_cobra_probe.py --root "$ROOT" --groups HH --reference "$REF" --node2-root "$OLD" --output "$ROOT/HH_check" > "$ROOT/HH_check.log" 2>&1
./isaaclab.sh -p scripts/user/eval_cobra_flex.py --headless --scenario axle_probe --traction-group LH --physics-dt 0.001 --output-dir "$ROOT/LH" > "$ROOT/LH.log" 2>&1
./isaaclab.sh -p scripts/user/eval_cobra_flex.py --headless --scenario axle_probe --traction-group HL --physics-dt 0.001 --output-dir "$ROOT/HL" > "$ROOT/HL.log" 2>&1
./isaaclab.sh -p scripts/user/eval_cobra_flex.py --headless --scenario axle_probe --traction-group LL --physics-dt 0.001 --output-dir "$ROOT/LL" > "$ROOT/LL.log" 2>&1
"$PY" scripts/user/analyze_cobra_probe.py --root "$ROOT" --reference "$REF" --node2-root "$OLD" --output "$ROOT/analysis" > "$ROOT/analysis.log" 2>&1
"$PY" -m unittest discover -s scripts/user -p 'test_cobra*.py' -v
```

另外在HL运行期间实际执行了同一分析命令`--groups HH LH --output "$ROOT/pair_check"`，
其实际完整参数保存在该目录receipt.json。三个分析目录均成功，无需重算物理轨迹。

新增`cobra_flex/axle_probe.py`、`axle_probe.json`、`scripts/user/analyze_cobra_probe.py`、
`test_cobra_probe.py`和本记录；修改eval入口、ground_stop的显式可选探测路径、
timed_feedback可选相位参数，以及AGENTS/objectives。默认相位为0，旧场景/原执行器/材料/
车辆USD/旧PPO/MPC均未修改。没有提交或推送；既有子模块修改和编辑器自动数据库修改保留。

38项离线测试、语法检查、git diff --check通过。测试夹具只验证代码，不是实验数据。
主图已查看；全部原始行数、时刻、四轮映射、报文/斜坡、接收因果性与字段白名单核验通过，
四组零相位重采样均在1e-12数值容差内逐值还原原部署CSV。最终分析额外验证每段实际时长和量化目标。
Isaac Lab0.34.1、Isaac Sim4.5.0-rc.36+release.19112.f59b3005.gl、PyTorch2.5.1+cu124、
NumPy1.26.0、RTX4060/驱动570.144，使用现有env_isaaclab，没有安装依赖。
四组日志未发现Error/Traceback；存在既有Gym重复注册及非NVIDIA GPU忽略等启动告警。
HH先行检查的空图例提示仅影响图例，最终绘图已处理。
本机已验证；未做不同初态重复、新探测的半步长复核、跨机器验证或实车验证。
