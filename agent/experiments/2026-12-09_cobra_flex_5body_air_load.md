# Cobra Flex 五体 USD 单轮恒速加载与卸载

## 目标与结论

2026-12-09，本机真实启动 Isaac Sim，完成一次冒烟和五个正式单轮试验。仅激励左前轮，其他三轮维持零速模式；没有启动 MPC、强化学习、整车过带或旧基线矩阵。

假设：给固定、离地的五体 USD 车轮施加独立外力矩后，原 CobraSpeedServo 能重新维持目标轮速；稳态电机力矩增量应抵消外载，模型等效电流可以显示负载平台。

**结论分开表述：稳态增量力矩平衡通过；0.02 N·m 突加载荷下的无反转要求未通过。** 1 ms 和 0.5 ms 步长都出现约 128 ms 的反转，未调整 PI 掩盖结果。模拟异步回包能观察到持续平台，不能完整观察短瞬态，也不构成实际 Iq 已可用的证据。

## 实验起点与边界

- 本地分支 `main`，HEAD `0b6c3452694614be4820b5221012fc16313073d1`，与用户提供的参考提交一致。
- 运行使用该提交加本轮未提交实现。原有 `.vscode/browse.vc.db-shm`、WheeledLab、tdmpc2 工作区改动保留；未提交、推送或改写历史。
- 已读取根目录 AGENTS.md、既有 Cobra 入口、配置、执行器、协议和 recorder；已核对旧输出 `cobra_flex_baseline/20261209_v2` 的真实日志。旧生成资产的结果不算作五体 USD 结果。
- 保留原 `air/acc/turn` 行为、`baseline.json`、旧 `criteria.json`、`actuator.py`、`asset.py`、`protocol.py`。Car4WD、旧 USD、PPO、Ackermann MPC 和历史实验未改。
- 本轮只使用原 torque PI，参数均是仿真假设，不是电流 PI 参数或硬件辨识值。没有执行器调参组。

数据根目录：

```text
/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_air_load/20261209_5body_r1
```

下文 `ROOT` 指此目录。`provenance.json` 保存分支、提交、运行前状态和 GPU 信息；`tracked_changes.patch` 保存运行时已有跟踪文件差异；每组 `source_snapshot/` 与 `source_hashes.json` 保存实际运行源码，而不是仅靠 HEAD 复现未提交实现。

## 资产、坐标与运行时驱动审计

实际资产不在 Git 仓库内，而在本机共享模型目录：

```text
/home/chja/myproject/CobraFlex_5Body.usd
SHA-256: fda779b30b56dd9aefeb8cf51d2e3593f88ba716c94fffb8a661a42c7f72be6e
```

运行后重新校验哈希，并将原始字节归档为 `analysis/CobraFlex_5Body_frozen.usd`。源 USD 未改写；只在实例化后的场景层关闭轮关节 DriveAPI。

| 项目 | 源 USD 与运行时核验 |
| --- | --- |
| 默认 prim、单位、向上轴 | `/CobraFlex`、m、Z |
| 刚体与自由度 | 车体加四轮，共 5 个刚体、4 个转动关节，无悬架关节 |
| 轴距、物理轮距、轮半径 | 0.154 m、0.153 m、0.03725 m |
| 轮心坐标 | x=±0.077 m，y=±0.0765 m；源模型 z=0.03725 m |
| 总质量 | 2.375 kg；车体约 1.431 kg，每轮约 0.236 kg |
| 轮轴惯量 | 四轮均为 0.000163732373039 kg·m²，轴为轮体局部 +Y |
| 轮体其他主惯量 | X/Z 约 0.000089732857305 kg·m²；主轴旋转为单位旋转 |
| armature、关节摩擦 | 0、0；未另加转子惯量 |
| 源 USD 角驱动 | stiffness=0、damping=0.0004、maxForce=0.15 N·m |
| 运行时角驱动 | DriveAPI 已移除；PhysX DOF stiffness/damping 均为 0，只有显式 CobraSpeedServo 输出 |
| 求解器关节限值 | 速度 50 rad/s，力矩 1 N·m；与显式伺服的 0.08 N·m 包络限幅分开 |
| 固定方式 | Isaac Lab `fix_root_link=True`；保留 USD 固定锚点实际世界位姿，不用默认 root state 覆盖 |
| 实际离地状态 | 轮心 z≈1.037250 m，保守间隙下界 0.998533 m；全程接触力为 0，车体位移为 0 |

运行时按名称查询 ID，不依赖执行器排序。实际映射如下；四轮关节正方向均为车辆前进方向：

| 轮位 | 关节名 | 关节 ID | 刚体名 / ID | 协议电机 |
| --- | --- | ---: | --- | --- |
| FL | wheel_FL_joint | 0 | wheel_FL / 1 | M1 |
| FR | wheel_FR_joint | 1 | wheel_FR / 2 | M2 |
| RL | wheel_RL_joint | 2 | wheel_RL / 3 | M4 |
| RR | wheel_RR_joint | 3 | wheel_RR / 4 | M3 |

源资产审计见 `source_asset_audit.json`，运行时审计见 `asset_audit.json`，加载后的场景见 `scene.usda`。刚体 angular damping 与 max angular velocity 未显式写入源 USD，对应审计字段为 null；本轮没有把某个引擎默认值冒充实测生效值。约 2.2e-5 N·m 的空载维持力矩提示仍有小的背景损耗，未独立辨识其来源，故核心验收使用增量平衡。

`config.json` 复用旧 baseline 的完整结构，但五体场景不用其中旧生成资产的 carrier、悬架、车体 box、轮质量初值或旧几何来源说明；实际质量与惯量以 USD/runtime audit 为准。此文件的 `air_load` 标识说明了这一点。0.159 m 固件有效轮距仅保留为协议配置，不用于此单轮台架动力学。旧 baseline 关于“无等效电流”的说明属于旧场景，本场景新增的模型派生列由 `air_load`、criteria 和 metadata 单独声明，实机 Iq 仍不可用。

## 冻结参数与运行前判据

判据文件为新增的 `cobra_flex/air_load_criteria.json`，版本 `cobra_5body_air_load_20261209_v1_preregistered`，在冒烟及正式仿真前写入，并逐组快照。没有用运行结果倒推阈值。

| 参数 | 数值与性质 |
| --- | --- |
| Kp | 0.006 N·m/(rad/s)，沿用原力矩型速度环 |
| Ki | 0.010 N·m/rad，沿用原积分增益 |
| 伺服力矩限值 | 0.080 N·m，含既有转速相关驱动包络 |
| 力矩建立时间常数 | 0.005 s，按秒定义的指数响应 |
| anti-windup 时间常数 | 0.050 s |
| 空载速度参数 | 18.849555922 rad/s |
| seed / 上层周期 | 42 / 0.050 s |
| 物理周期 | 0.001 s；只对 F02 增加 0.0005 s 复核 |
| 报文目标 | T=11，受试轮 ±26 rpm=±2.722713633 rad/s，其他轮 0 |
| 指令斜坡 | 1 ms/rpm，即 1000 rpm/s；从 0 到 26 rpm 用 26 ms |
| 等效 Kt | 0.30 N·m/A，仅用于请求/输出力矩除法换算，非已确认实机常数 |

每次独立启动、固定车体、全轮速度模式。先用零目标预运行 1 s，另存 `settling_physics.csv`，再将关节位置、速度和伺服状态复位。正式时间表相同：

| 时间区间（输入生效时刻） | 速度报文 | 外载 |
| --- | --- | --- |
| [0,6) s | 四轮 0 | 0 |
| [6,12) s | 受试轮 ±26 rpm，其他轮 0 | 0 |
| [12,18) s | 保持同一目标 | F0=0；F01/F02 为 -0.01/-0.02 N·m；R01 为 +0.01 N·m |
| [18,24) s | 保持同一目标，不停车 | 每个物理步明确提交 0 |

外载通过 PhysX 的独立刚体 wrench 接口作用于轮体局部 Y 轴，与电机 DOF actuation 分开。它是恒定符号的已知外力矩；即使轮子短时反转，也不偷偷按实际轮速改号。日志中的外载是实际提交的 wrench 参数，不是独立传感器测量值。各轮局部 Y 旋转轴和相应正方向已审计。

- 末 1 s 为 `(阶段结束-1, 阶段结束]`，主组 1000 个、半步组 2000 个原始样本。稳态要求所有样本位于目标 ±0.05 rad/s，约 ±0.477 rpm；不是原整车实验的 ±0.05 m/s。
- 恢复时间：事件后第一次进入上述带内并持续至段末、且至少还剩 1 s 的执行后采样时刻，减事件时刻。不满足则记未稳定。F0 没有真实扰动，其 0.001 s 只是第一个采样点，不解释为响应时间。
- 增量平衡残差：`持载末1s平均电机力矩 - 对照空载平均电机力矩 + 有符号外载`；容差 `max(0.0005 N·m, 5%外载)`，同时要求稳态、末窗不饱和、无接触。
- 原始反转：斜坡目标绝对值≥1 rad/s 且 `sign(报文目标)*原始执行后轮速<0`；显著反转再要求小于 -0.05 rad/s。连续物理样本构成一个事件，时长为样本数乘 dt，角度由展开关节位置的反方向增量求和。没有绝对值消号、负值裁零、平滑或降低采样率。
- 饱和：请求与限幅力矩差超过 1e-7 N·m；连续 0.5 s 定义持续饱和。其余三轮异常阈值为 0.05 rad/s。

## 实际运行与数据完整性

| 目录 | 转速 / 外载幅值 | dt | 正式控制步 | 正式物理步 | physics CSV 行 | 进程耗时 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| smoke | +26 rpm / 0.02 N·m | 1 ms | 40 | 2000 | 8000 | 场景运行 7.627 s |
| F0 | +26 rpm / 0 | 1 ms | 480 | 24000 | 96000 | 56.507 s |
| F01 | +26 rpm / 0.01 N·m | 1 ms | 480 | 24000 | 96000 | 57.854 s |
| F02 | +26 rpm / 0.02 N·m | 1 ms | 480 | 24000 | 96000 | 56.734 s |
| R01 | -26 rpm / 0.01 N·m | 1 ms | 480 | 24000 | 96000 | 56.347 s |
| F02_dt0005 | +26 rpm / 0.02 N·m | 0.5 ms | 480 | 48000 | 192000 | 112.018 s |

冒烟使用四个 0.5 s 平台，仅验证场景、记录和外载接口，不作为 6 s 稳态评价。五个正式运行共 120 s 仿真、2400 控制步、144000 物理步、576000 逐轮物理行。预运行和冒烟不混入正式统计。全部正常达到 `evaluation_horizon`，自动复位为 0，无 NaN/Inf；各正式进程退出码均为 0。

逐组核验了：连续唯一的物理步、前后速度衔接、四轮 ID、角增量、外载清零、电机提交量、等效电流除法、末物理步与 steps.csv 精确对齐，以及 T=1001 的 0.1 rpm 量化误差。`integrity_checks.json` 保存核验摘要。

五组初态逐字段完全一致。F0/F01/F02 的目标、斜坡、采样时刻完全一致；加载前轮速逐拍差异为 0；首次加载物理步的电机请求差异为 0，之后因物理轮速响应才出现差异。这支持外载没有通过前馈写入 PI 或电机请求。`pair_checks.json` 保存结果。其他三轮在所有正式样本中速度均为 0，无非预期激励。

## 工况汇总与解释

主表：`analysis/case_summary.csv`。各轮分阶段结果：`analysis/wheel_stage_metrics.csv`。

| 工况 | 加载最大偏差 rad/s | 恢复 s | 持载末1s rpm | 持载电机力矩 N·m | 电机增量 N·m | 等效电流增量 A | 原始反转 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| F0 | 0.000004 | 不适用 | 26.000001 | 0.000022272 | 约0 | 约0 | 无 |
| F01 | 1.534482 | 2.057 | 25.998690 | 0.010021809 | 0.009999537 | 0.033331789 | 无 |
| F02 | 3.068965 | 2.454 | 25.997351 | 0.020021362 | 0.019999090 | 0.066663634 | 1次，0.128 s |
| R01 | 1.534482 | 2.057 | -25.998690 | -0.010021809 | -0.009999538 | -0.033331793 | 无相对指令反转 |
| F02_dt0005 | 3.067754 | 2.454 | 25.997242 | 0.020021834 | 0.019999562 | 0.066665206 | 1次，0.1275 s |

F01/F02 使用 F0 同一持载时间窗作配对扣除。R01 没有额外负转空载运行，使用自身加载前末 1 s 扣除，不能称为独立负向空载配对。半步组表中也扣除 1 ms F0，属于跨步长参考；其同组加载前扣除结果另为 0.019999612 N·m，结论相同。

增量平衡残差 F01=-4.632e-7、F02=-9.094e-7、R01=+4.620e-7、半步组=-4.376e-7 N·m，均远小于预登记容差。所有组在持载末窗稳定、全程限幅饱和时间为 0、接触为 0。因此核心**稳态力矩增量平衡**成立。等效电流增量约 0.0333/0.0667 A 只是同一力矩模型除以 Kt 的内部一致性检查，不是独立的电流验证。

卸载结果如下；外载从 18 s 起逐物理步为零，目标从未改变：

| 工况 | 沿目标方向最大超调 rad/s | 恢复 s | 卸载末1s rpm | 卸载末1s电机力矩 N·m |
| --- | ---: | ---: | ---: | ---: |
| F0 | 约0 | 不适用 | 26.000001 | 0.000022272 |
| F01 | 1.534442 | 2.057 | 26.001307 | 0.000022246 |
| F02 | 3.068891 | 2.454 | 26.002625 | 0.000022202 |
| R01 | 1.534442 | 2.057 | -26.001307 | -0.000022246 |
| F02_dt0005 | 3.067592 | 2.454 | 26.002619 | 0.000022240 |

### 反转与动力学定位

F02 原始负速出现在执行后时刻 12.039–12.166 s，共 128 点、一个事件，最负 -0.346251 rad/s；反向角增量 0.027458191 rad，128 点均有反向位置增量。显著反转为 115 点、0.115 s。

半步组原始负速同样在 12.039–12.166 s，共 255 点、0.1275 s，最负 -0.345041 rad/s，反向角度 0.027303696 rad。254/255 点的位置增量为负，另一个点因有限精度为零，未删除其原始负速记录。显著反转 230 点、0.115 s。事件细目见 `reversal_events.csv`。没有借用旧资料的 12 bit 编码器假设。

原始 F02 行抽查：12.001 s 时外载为 -0.02 N·m，电机仍仅提交约 0.000022 N·m；12.020 s 电机已提交 0.009174 N·m，但仍不足抵消外载，轮速降到 0.786750 rad/s；12.039 s 电机为 0.015853 N·m，轮速已到 -0.013317 rad/s。18.001 s 卸载已为零，电机仍约 0.020021 N·m，随后出现正向超调。这与有限增益的误差反馈及 5 ms 力矩响应相符，而非日志变号或外载清零失败。

两种 dt 在共同 50 ms 时刻的最大速度差为 0.016825438 rad/s，平均绝对差为 0.000096500 rad/s。步长减半没有消除反转。由于无接触、无饱和、轴向与角增量一致，当前证据指向该 PI/力矩响应假设下的突加载荷抗扰能力不足；不能单独归因于某个增益或惯量参数，更不能外推真实 Cobra 驱动器会如此。没有改参重跑。

### 候选异步反馈能看到什么

真实上位机 Iq 接口继续为空、`iq_valid=0`。物理日志另存两列：请求力矩/0.30、实际提交的模型输出力矩/0.30。两列来自同一个执行器模型，不是电流状态、独立传感器或真实驱动器反馈。

事后在同一真实物理轨迹上生成独立的候选流：把“每轮约 91 ms 更新”解释为每轮完整刷新周期，四轮依 M1、M2、M3、M4 顺序轮询，槽位 22.75 ms；传输等待也暂设 22.75 ms。91 ms 和传输延迟均为估算，不是官方实测协议时序。相位取 0、22.75、45.5、68.25 ms。只取轮询时刻以前最近一个完成的物理样本，不插值、不看未来；分别记录采样、接收时刻以及 50 ms 上层读取时的年龄与 fresh 标志。

F02 的四个相位在持载末 1 s 收到 10–11 个受试轮样本，均能看到约 0.066738 A 的绝对平台，以及约 0.066664 A 的平台增量。达到负载电流增量一半的首次接收相对加载延迟分别为 125.75、57.50、80.25、103.00 ms。这只是候选流可见性指标，不是硬件报警延迟。

- 本次约 128 ms 反转在四种相位都至少采到 1 个负速包，其中一个相位采到 2 个；不能据此保证更短事件也可见。
- 加载后最大速度偏差被采样低估约 0.054%–4.961%。逐物理步才是反转判定依据。
- 26 ms 指令斜坡只有相位0采到 1 点，另外三相位为 0 点。所测相位在起转、加载、卸载后的最初 5 ms 均没有样本。
- 起转输出等效电流原始峰值约 0.036011 A，不同相位只采到约 0.005843–0.035957 A；卸载附近原始绝对峰值约 0.066738 A，采到约 0.002377–0.039608 A。长平台可见不等于短瞬态可重建。

50 ms 的 T=1001 仿真报文仍单独保存，只含现有协议字段；没有把候选电流塞入报文，也没有宣称四轮电流每 50 ms 同步更新。

## 文件与图表索引

| 产物 | 内容与使用边界 |
| --- | --- |
| 每组 `physics_steps.csv` | 每物理步四行：轮名/ID、步前后速度、角增量、报文和斜坡目标、请求/限幅/提交力矩、外载、事件、饱和、接触、模型等效电流；反转判定的主数据 |
| 每组 `steps.csv` | 50 ms 上层记录，严格取周期最后一个物理步；不是复制成多行的物理日志 |
| 每组 `feedback.csv`、`protocol.jsonl` | 按 T=1001 量化的反馈与 T=11 下发，Iq 不可用 |
| 每组 `settling_physics.csv` | 1 s 预运行，单独计数 |
| 每组 `metadata.json`、`initial_state.json`、`events.json` | 实际步数、终止原因、初态及加载/卸载时间表 |
| 每组 `config.json`、`criteria.json`、两份 asset audit、`scene_config.json`、`scene.usda` | 配置/判据/实际加载资产与运行时驱动 |
| 每组 `source_snapshot/`、`source_hashes.json`、`invocation.json` | 精确源码与调用参数 |
| 根目录 `run_index.jsonl`、各组 `.log` | 完整命令、进程耗时、退出码、启动告警 |
| `analysis/case_summary.csv` | 一行一工况核心汇总表 |
| `analysis/wheel_stage_metrics.csv` | 每轮每平台指标，含其余三轮、稳态误差、动量平衡残差与饱和 |
| `analysis/reversal_events.csv` | 原始/显著反转时刻、时长、反向角度和位置复核 |
| `analysis/*_candidate_packets.csv` | 四相位候选回包，sample/receive 时间、轮ID、派生等效电流；不是真实回包 |
| `analysis/*_candidate_visible.csv` | 50 ms 上层因果可见的候选 held 值、fresh、age，未收到前 invalid |
| `analysis/candidate_visibility.csv` | 平台可见性和瞬态漏采统计 |
| `analysis/*_aligned.png` | 五组各自同时间轴三联图：轮速、力矩、模型电流与候选接收点 |
| `analysis/data_index.json` | 每组原始文件 SHA-256 与 metadata，便于搬迁后复核 |
| `analysis/analysis_receipt.json`、分析脚本副本 | 实际分析命令与脚本哈希 |

主图为 `ROOT/analysis/F02_aligned.png`，原始曲线无平滑；红色背景是加载区间。图中 RPM 变化没有截掉负值，卸载超调亦完整显示。

## 工程修改与验证

- 修改 `scripts/user/eval_cobra_flex.py`：新增显式 `air_load` 分支、USD/载荷/转向符号/冒烟参数，旧场景仍要求旧资料入口并保持原 dt 默认值。
- 修改 `cobra_flex/config.py`：独立五体固定台架配置；不改旧 scene factory。
- 修改 `cobra_flex/recording.py`：可选资产名称映射、可空悬架字段、增量记录 hook；旧默认映射保留。
- 新增 `cobra_flex/five_body_asset.py`、`air_load.py`、`air_load_criteria.json`：源资产核验、关闭重复驱动、真实物理循环、独立外载及新增日志。
- 新增 `scripts/user/run_cobra_air_load.py`、`analyze_cobra_air_load.py`、`test_cobra_air_load.py`：受控串行五组运行、CSV 核验/分析和因果采样测试。
- 纯离线新测试 4 项通过，既有协议测试 9 项通过；语法检查与 `git diff --check` 通过。真正场景创建、逐物理步采样和资产审计由上述六次 Isaac Sim 运行验证。

## 本机复现命令

实际使用环境 `/home/chja/miniconda3/envs/env_isaaclab/bin/python`，无新环境、无依赖安装。Isaac Lab 0.34.1，Isaac Sim `4.5.0-rc.36+release.19112.f59b3005.gl`，PyTorch `2.5.1+cu124`，NumPy 1.26.0；RTX 4060，驱动 570.144。只有本机 headless 已验证；跨机器和实车未验证。

下面给出本次实际使用的参数。重跑必须把 ROOT 换成新的结果目录；脚本拒绝覆盖已存在的运行或分析目录。

```bash
cd /home/chja/IsaacLab
ROOT=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_air_load/20261209_5body_r1
PY=/home/chja/miniconda3/envs/env_isaaclab/bin/python
USD=/home/chja/myproject/CobraFlex_5Body.usd

./isaaclab.sh -p scripts/user/eval_cobra_flex.py --headless --scenario air_load \
  --five-body-usd "$USD" --physics-dt 0.001 --wheel front_left \
  --wheel-rpm 26 --load-torque-nm 0.02 --air-load-smoke \
  --output-dir "$ROOT/smoke" > "$ROOT/smoke.log" 2>&1

"$PY" scripts/user/run_cobra_air_load.py --root "$ROOT" --usd "$USD"

"$PY" scripts/user/analyze_cobra_air_load.py --root "$ROOT" --output "$ROOT/analysis"
```

初次运行前先创建新的 ROOT 空目录，以便 shell 打开 smoke.log。批量入口仅执行上述五个单轮正式工况，真实展开的逐条命令已保存在 `run_index.jsonl`。单独 F02 的精确调用为：

```bash
./isaaclab.sh -p scripts/user/eval_cobra_flex.py --headless --scenario air_load \
  --five-body-usd /home/chja/myproject/CobraFlex_5Body.usd \
  --wheel front_left --wheel-rpm 26 --load-torque-nm 0.02 --physics-dt 0.001 \
  --output-dir /media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_air_load/20261209_5body_r1/F02
```

初始化审计时，未启动 AppLauncher 的普通 Python 曾无法导入 pxr；改用已有 Isaac Sim 启动环境后解决，未安装包。第一份 USD 审计 stdout 未强制刷新，保留为 `usd_inspection.log`，不把它当有效资产审计；有效审计是 `usd_inspection_unbuffered.log` 及每组结构化 JSON。正式运行没有失败进程。日志含原有 Gym 注册覆盖、MaterialX、deprecated dynamic_control、无 crash reporter、跳过 Intel GPU 等告警，未阻止本轮运行。

## 尚待确认

1. 真实驱动器是否提供逐轮实际 Iq，定义、单位、符号、量化、时间戳与完整传输路径仍未建立；候选流不能替代这些证据。
2. Kt=0.30、torque PI、限矩、5 ms 建立响应、实际轮端惯量、机械损耗和 1 ms/rpm 指令斜坡均须实车或下位机资料确认；本轮只验证当前仿真假设的行为。
3. 91 ms 刷新、顺序轮询槽位和传输延迟只是明确登记的采样假设。需要实测 latency/jitter/staleness 后才能评估实机瞬态可观测性。
4. 其余三轮只验证了零速保持，没有新增其余轮加载工况。本轮不提供整车、MPC、低附着或保护控制性能结论。
5. 若下一步要改善 0.02 N·m 突加载荷反转，应保留本组作为失败基线，在同一 USD、同一载荷和时间表下另开单因素组验证抗扰参数，不能改写本轮结果。本轮没有擅自执行该调参工作。
