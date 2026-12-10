# Cobra 节点 0：五体单轮加载 Kp 单因素复核

## 运行前登记

2026-12-10。本轮只检验力矩型速度环 Kp 从 0.006 改为 0.012
N·m/(rad/s) 的仿真候选值，不是 DDSM400 出厂参数，不采用到节点 1。
`ground_stop`、nominal 默认值、执行器公式、USD、MPC 和历史实验保持不变。

- 起点：`main`，HEAD `f012a49c5ef5e2cee7ebeb9df83c2f4e5768deea`。
- 开始时仅 WheeledLab、tdmpc2/tdmpc2 两个子模块已有本地改动，保留。
- 只读对照：`IsaacLabTrainingData/cobra_flex_air_load/20261209_5body_r1`。
- 新目录：`IsaacLabTrainingData/cobra_flex_air_load/20261210_node0_kp_x2_r1`。
- 数据根：`/media/chja/CE54D158C95990271`。
- USD：`/home/chja/myproject/CobraFlex_5Body.usd`，SHA-256
  `fda779b30b56dd9aefeb8cf51d2e3593f88ba716c94fffb8a661a42c7f72be6e`。
- 已直接重算原 F02 CSV：1 次原始反转，128 个 1 ms 样本，最低
  -0.3462509215 rad/s，反转角 0.027458190918 rad。原失败记录不改写。

冻结 Ki=0.010 N·m/rad、力矩包络上限 0.080 N·m、响应时间 5 ms，
anti-windup 50 ms、seed=42、控制周期 50 ms。其余参数沿用原组。
固定车体、四轮离地、四轮速度模式，仅 FL 激励；其他三轮目标为零。
0–6 s 静止，6 s 起 +26 rpm，斜坡 1 ms/rpm；12 s 加载、18 s 卸载，24 s 结束。
用旧组同资产的已核验 smoke 作为入口检查依据，不额外加入新仿真工况。

### 先验门槛

复用 `air_load_criteria.json`，版本 `cobra_5body_air_load_20261209_v1_preregistered`。
先实际运行 Kp=0.012 的 F0、F02，dt=1 ms。只要任一验收项未通过，就停止：

1. 报文目标为正且斜坡目标绝对值 ≥1 rad/s 时，原始负轮速事件为零。
   同时保留原始最低轮速和关节角增量交叉检查，不裁零或平滑。
2. F0 稳定；F02 加载、卸载末 1 s 的全部 1000 个样本位于目标 ±0.05 rad/s。
3. F02 加载末窗减去本轮 F0 同时间窗，电机力矩增量为 +0.020±0.001 N·m；
   加载末窗不饱和。无接触、固定车体、非受试轮与日志检查均通过。
4. 逐组配置、实际实例化的 servo 参数、初态、输入时间表、资产与原组核对，
   除 Kp 外不改变动力学参数。

第一阶段全部通过才运行 F02_dt0005、F01、R01。R01 采用相对负指令反转；
它与半步长组另报同组加载前末 1 s 扣除的力矩增量，注明对照来源。
恢复时间、显著反转、稳态窗口、卸载超调与平衡残差均使用原判据定义。
模型等效电流仍只是力矩/0.30，真实 Iq 不可用。

## 实现与预检查

仅为 air_load 接通现有 kp_x2；新增实际执行器参数审计。运行器支持
screen/confirm/auto，分析器支持仅 F0/F02 的部分矩阵及严格通过门槛。
原 nominal 全矩阵入口保持原行为。23 个纯离线测试通过；ground_stop
传入 kp_x2 在启动 Isaac Sim 前被拒绝，退出码 2，符合节点 1 冻结要求。

## 实际结果

### 第一阶段

F0、F02 已真实运行，每组 24 s、480 个控制步、24000 个物理步、96000
逐轮物理行。第一阶段 23 项检查全部通过，之后才自动启动三组复核。
`analysis_stage1/phase1_checks.csv` 是逐项通过表；`phase1_gate.json` 包含原始
文件哈希和确认门槛，不以报文低频轮速代替物理步轮速。

| 验收项 | F0 | F02 |
| --- | --- | --- |
| 有效正指令窗口原始反转事件 / 反向角增量样本 | 0 / 0 | 0 / 0 |
| 加载前、持载、卸载末 1 s 全样本带内 | 各 1000/1000 | 各 1000/1000 |
| 持载末窗饱和样本 | 0 | 0 |
| 配对增量力矩 | 空载对照 | +0.0200012049 N·m，通过 |
| 接触力 / 车体位移 | 0 N / 0 m | 0 N / 0 m |
| 最小离地间隙下界 | 0.9985331 m | 0.9985331 m |
| 非受试轮最大绝对轮速 | 0 rad/s | 0 rad/s |
| 日志连续性、末物理步/上层对齐、结束原因 | 通过，evaluation_horizon | 通过，evaluation_horizon |

`candidate_parameter_audit.json` 核对每组实际实例化参数与 config.json 一致，
相对历史同名组仅 Kp 变化。Ki、限矩、响应时间及其他动力学参数没有变化。
五体固定、四关节，运行时四轮隐式 stiffness/damping=0，无 USD angular drive。
执行器、recorder、protocol 源码与原组逐字节相同；五体资产加载文件因节点 1
新增落地功能而变化，但原 audit_source/spawn_five_body 函数的 AST 未变。
同组 F0/F02 的初态、报文、斜坡、采样相位完全一致，加载前原始轮速逐拍差为 0，
首次加载子步电机请求差为 0，外载没有作为前馈写入电机请求。

### 原 F02 与候选 F02

| 指标 | 原 Kp=0.006 | 候选 Kp=0.012 |
| --- | ---: | ---: |
| 加载段最低轮速 rad/s | -0.3462509215 | +1.0512663126 |
| 加载最大偏差 rad/s | 3.06896455 | 1.67144732 |
| 原始反转事件 / 时长 s | 1 / 0.128 | 0 / 0 |
| 反转角 rad | 0.027458190918 | 0 |
| 加载恢复时间 s | 2.454 | 4.183 |
| 持载末 1 s 均速 rpm | 25.997351 | 25.838051 |
| 持载电机平均力矩 N·m | 0.0200213621 | 0.0200234767 |
| 配对 F0 后力矩增量 N·m | 0.0199990901 | 0.0200012049 |
| 增量平衡残差 N·m | -9.0943e-7 | +1.2053e-6 |
| 卸载超调 rad/s | 3.06889136 | 1.66113885 |
| 卸载恢复时间 s | 2.454 | 4.176 |
| 卸载末 1 s 均速 rpm | 26.002625 | 26.160942 |
| 全程限幅饱和时间 s | 0 | 0 |

表中最低轮速专指加载段。整个有效正指令窗口还包含起步斜坡，候选 F0/F02
的窗口最低轮速是 +0.196830526 rad/s，也没有负速或负向角增量。
加载、卸载的末窗虽然通过 ±0.05 rad/s，却不代表候选误差比原组更小。
**此候选消除了本工况的反转并保住平衡，但恢复更慢，不宣称所有性能均改善。**

叠图：`analysis_stage1/F02_original_candidate.png`，左列全程、右列加载后前
200 ms；同时显示报文/斜坡目标、原始轮速、请求/限幅/提交力矩和独立外载。
对应逐拍摘录为 `F02_loading_first200ms.csv`，没有平滑或负值截零。

加载首步，两组都只提交约 2.23e-5 N·m 的原空载维持力矩，外载则独立跃变到
-0.02 N·m。加载前实际轮速有约 0.000188 rad/s 的微小差异，是同初态、同时间表
下不同 Kp 的响应结果，不是更改初始化。随后：

| 加载后时刻 | 原请求 / 提交 N·m | 候选请求 / 提交 N·m |
| --- | --- | --- |
| 10 ms | 0.006235 / 0.003699 | 0.011597 / 0.007022 |
| 20 ms | 0.011427 / 0.009174 | 0.018222 / 0.015389 |
| 40 ms | 0.017095 / 0.016078 | 0.020519 / 0.020328 |

两组请求与限幅后力矩逐拍完全相等，说明原失败不是此次限矩裁剪造成。
同一 5 ms 力矩响应仍造成请求与提交量滞后，但候选比例作用更强，提交力矩
在 36 ms 首次达到 0.02 N·m，原组为 77 ms；对应轮速最低点为 35 ms、76 ms。
这与候选轮速在到零之前就停止下降一致。Ki 不变的 PI 尾段恢复更慢是本轮
观测到的代价；本轮不继续调整 Ki、响应时间或限矩。

### 条件复核

第一阶段通过后按 F02_dt0005 → F01 → R01 顺序真实运行，全部完成且通过。
以下“最低轮速”采用 `sign(报文目标)*实际轮速`，只统计加载段；因此 R01 的
1.887083 rad/s 表示仍沿负向指令转动，不能解读为轮子变为正转。
R01 加载段原始有符号轮速范围为 [-2.717310,-1.887083] rad/s。

| 工况 | 加载最低方向化轮速 rad/s | 反转次数 / 时长 s / 角度 rad | 加载恢复 s | 卸载超调 rad/s | 卸载恢复 s | 平衡残差 N·m | 结论 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| F0 | 2.722715 | 0 / 0 / 0 | 不适用 | 0.00000127 | 不适用 | +2.68e-8 | 空载跟踪通过 |
| F02 | 1.051266 | 0 / 0 / 0 | 4.183 | 1.661139 | 4.176 | +1.2053e-6 | 通过 |
| F02_dt0005 | 1.051744 | 0 / 0 / 0 | 4.1835 | 1.660650 | 4.176 | +1.6989e-6 | 同组加载前扣除，通过 |
| F01 | 1.887083 | 0 / 0 / 0 | 3.361 | 0.830571 | 3.353 | +6.1562e-7 | 通过 |
| R01 | 1.887083 | 0 / 0 / 0 | 3.361 | 0.830571 | 3.353 | -6.4246e-7 | 同组加载前扣除，通过 |

F0 无真实加载或卸载，分析器中的 0.001 s 只代表该段第一个采样点，不称为恢复时间。
所有组原始/显著反转事件为 0，有效指令窗口反方向角增量样本也为 0；
全程饱和时长为 0，其他三轮轮速为 0。未通过降低采样频率或裁剪负值取得此结果。

| 工况 | 持载末 1 s rpm | 卸载末 1 s rpm | 持载 / 卸载末窗最大绝对误差 rad/s | 力矩增量 N·m | 扣除来源 |
| --- | ---: | ---: | --- | ---: | --- |
| F0 | 26.000020 | 26.000001 | 0.00000294 / 0.00000008 | +2.68e-8 | 同组加载前，零载参考 |
| F02 | 25.838051 | 26.160942 | 0.0250875 / 0.0249317 | +0.0200012049 | 同 Kp、同 dt F0 的 (17,18] s |
| F02_dt0005 | 25.837882 | 26.161104 | 0.0251183 / 0.0249606 | +0.0200016984 | 同组 (11,12] s |
| F01 | 25.919033 | 26.080475 | 0.0125426 / 0.0124646 | +0.0100006154 | 同 Kp、同 dt F0 的 (17,18] s |
| R01 | -25.919033 | -26.080475 | 0.0125426 / 0.0124646 | -0.0100006422 | 同组 (11,12] s |

各末窗为 1000 个原始样本，半步长组为 2000 个，全部在 ±0.05 rad/s 内。
F01、R01 平衡容差 ±0.0005 N·m；0.02 N·m 组为 ±0.001 N·m。
半步长组在 `case_summary.csv` 为兼容原分析器仍另保留与 1 ms F0 的跨步长
扣除 +0.0200017166 N·m、残差 +1.7170e-6 N·m；上表优先列同组加载前扣除，
不将跨步长 F0 称为严格同 dt 配对。R01 未额外运行负向空载组，不声称有独立
负向 F0 对照。两者的 `within_run_motor_increment_nm`、`within_run_balance_residual_nm`
均在 CSV 中保存。

F02/F01 配对电流增量分别为 +0.06667068、+0.03333538 A；R01 同组扣除为
-0.03333547 A，半步长同组扣除为 +0.06667233 A。它们都是模型力矩/0.30，
不是新电流测量，真实 Iq 始终为空且 iq_valid=0。

1 ms 与 0.5 ms 的 F02 在相同 50 ms 采样点上，轮速最大差 0.00708318 rad/s、
平均绝对差 0.0000389747 rad/s。原始高频轮速的反转判断分别独立进行，均为零。
不能把两条不同时间网格的曲线称为逐拍完全相同。

## 运行索引、复现与数据交付

实际新目录全路径：

```text
/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_air_load/20261210_node0_kp_x2_r1
```

下文为 `ROOT`；只读旧目录为同级 `20261209_5body_r1`。

| 实际顺序 / 目录 | dt ms | 控制步 | 物理步 | 逐轮物理行 | 进程耗时 s | 状态 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 / F0 | 1 | 480 | 24000 | 96000 | 57.088 | 正常结束 |
| 2 / F02 | 1 | 480 | 24000 | 96000 | 57.263 | 正常结束 |
| 3 / F02_dt0005 | 0.5 | 480 | 48000 | 192000 | 110.010 | 门槛通过后运行，正常结束 |
| 4 / F01 | 1 | 480 | 24000 | 96000 | 57.492 | 门槛通过后运行，正常结束 |
| 5 / R01 | 1 | 480 | 24000 | 96000 | 56.456 | 门槛通过后运行，正常结束 |

合计 120 s 正式仿真、2400 个控制步、144000 个物理步、576000 逐轮物理行。
每组预运行 1 s 单独保存在 settling_physics.csv，不混入统计。
退出码全为 0，结束原因均为 evaluation_horizon，自动复位为 0；没有仿真失败重试。

本机实际启动命令，仓库根目录执行；重做时须换一个不存在的新结果目录，
运行器会拒绝覆盖原目录：

```bash
/home/chja/miniconda3/envs/env_isaaclab/bin/python scripts/user/run_cobra_air_load.py \
  --root /media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_air_load/20261210_node0_kp_x2_r1 \
  --usd /home/chja/myproject/CobraFlex_5Body.usd \
  --variant kp_x2 --stage auto \
  --reference-root /media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_air_load/20261209_5body_r1
```

`--stage screen` 仅运行并分析 F0/F02；`--stage confirm` 对既有两组重新核验后才
继续三组，不直接相信旧 gate 文件。`--stage auto` 是本次实际采用的两阶段流程。
子进程实际运行 `./isaaclab.sh -p scripts/user/eval_cobra_flex.py --headless
--variant kp_x2 --scenario air_load`；完整的五条命令、耗时、退出码见
`run_index.jsonl`，各组控制台输出见 `F0.log` 等文件。

自动分析分别为 `analysis_stage1`（仅 F0/F02）和 `analysis_final`（五组）。
仿真结束后补强离线日志检查：显式核对加载外力矩幅值与方向，直接检查
电机增量 +0.020±0.001 N·m，给无反转事件的 CSV 保留列名，并生成五组通过表。
没有改变指标阈值或仿真参数。最终复核命令实际执行为：

```bash
/home/chja/miniconda3/envs/env_isaaclab/bin/python scripts/user/analyze_cobra_air_load.py \
  --root /media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_air_load/20261210_node0_kp_x2_r1 \
  --output /media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_air_load/20261210_node0_kp_x2_r1/analysis_review \
  --reference-root /media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_air_load/20261209_5body_r1
```

部分矩阵可另指定 `--runs F0 F02`。分析目录同样必须新建，不能覆盖已有分析。
最终以 `analysis_review` 阅读交付文件；与 `analysis_final` 的 case_summary.csv
逐字段比较完全一致，第一阶段门槛仍全部通过。早期分析也原样保留。

| 文件位置 | 内容 |
| --- | --- |
| 各工况/physics_steps.csv | 真正逐物理步的前后轮速、角增量、目标、三层电机力矩、外载、接触和模型派生电流 |
| 各工况/steps.csv、feedback.csv、protocol.jsonl | 控制周期末日志、量化反馈与协议报文；不是高频反转的替代判据 |
| 各工况/config.json、asset_audit.json、scene_config.json、scene.usda | 实际参数、实例化 servo 参数、单速度环及资产审计、场景快照 |
| 各工况/metadata.json、initial_state.json、events.json、criteria.json | 版本、步数、结束原因、初态、时间表和冻结判据 |
| 各工况/source_snapshot、source_hashes.json | 实际运行源码与 SHA-256，包含未提交实现 |
| analysis_review/case_acceptance.csv | 五组逐项通过表，全部 true |
| analysis_review/case_summary.csv、wheel_stage_metrics.csv | 工况汇总和四轮分阶段指标 |
| analysis_review/F02_original_candidate.png | 原/候选全程叠图及加载后前 200 ms 放大 |
| analysis_review/F02_loading_first200ms.csv | 放大图逐拍数据，可核对请求、限幅、提交和外载 |
| analysis_review/F02_original_candidate.csv | 原 F02 与候选 F02 的数值对照，两者均使用各自 Kp 的配对 F0 |
| analysis_review/reversal_events.csv | 有列名、零事件，不能误解成缺失日志 |
| analysis_review/*_aligned.png | 各组速度、力矩和模型等效电流/假设异步回包对齐图 |
| analysis_review/candidate_parameter_audit.json、pair_checks.json、integrity_checks.json | 仅 Kp 改变、严格配对和日志完整性核验 |
| analysis_review/data_index.json、CobraFlex_5Body_frozen.usd | 原始文件哈希、索引及再次核验哈希后的 USD 归档 |
| stage_outcome.json、historical_integrity.json | 第一阶段通过后继续的记录，历史索引 80 个文件前后哈希不变 |

候选异步回包仍为原分析器基于同一真实物理轨迹的因果重采样，91 ms 为估算。
本轮未校准通信时延，不将这些回包或模型力矩折算值写成实机反馈证据。

## 版本与修改边界

- 本机：Isaac Lab 0.34.1；Isaac Sim 4.5.0-rc.36+release.19112.f59b3005.gl；
  Python `/home/chja/miniconda3/envs/env_isaaclab/bin/python`；PyTorch 2.5.1+cu124；
  NumPy 1.26.0；NVIDIA GeForce RTX 4060，驱动 570.144。
- 实际版本为上述 HEAD 加未提交本轮实现，不能仅检出 HEAD 就声称得到相同程序。
  provenance.json、tracked_changes.patch、逐组源码快照和分析器 receipt 保存对应关系。
  `analysis_review` 自带最终分析器快照及哈希；运行前根目录分析器快照对应自动流程版本。
- 修改：eval_cobra_flex.py 的 air_load 参数入口；air_load.py 的配置透传和审计；
  run_cobra_air_load.py 的分阶段门槛；analyze_cobra_air_load.py 的部分分析、对照图和核验；
  test_cobra_air_load.py 的门槛回归测试；本记录。
- `config.py`、baseline.json、actuator.py、recording.py、five_body_asset.py、protocol.py、
  air_load_criteria.json、ground_stop.py 和 AGENTS/objectives 未修改。
  nominal 默认 Kp 仍为 0.006。未训练策略、启动 MPC 或运行整车试验。
- 23 项纯离线测试通过，包含单项失败即阻止确认、只存在 F0/F02 也能分析、缺失 F02
  不得通过，以及零力矩增量不能因残差为零而通过的回归检查。
- `ground_stop --variant kp_x2` 被 argparse 拒绝（退出码 2），没有启动落地仿真。
  这是预期边界检查，不是本轮仿真失败。
- 日志无 Traceback/ERROR；保留既有 Unitree Gym 重复注册、MaterialX、已废弃
  dynamic_control、无 crash reporter 及跳过 Intel 非 NVIDIA GPU 等告警。
- 运行中编辑器自动更新 `.vscode/browse.vc.db-shm`，与原有两个子模块修改一起保留。
  没有 commit/push、覆盖历史数据或修改外部 Isaac Lab 安装。

## 结论与未验证项

**已通过：**候选 F0、F02 及三组条件复核均实际完成。单轮悬空、给定惯量和
±26 rpm 指令下，Kp=0.012 未观察到原始或显著反转；加载/卸载末窗带内、力矩增量
平衡、无饱和、无接触、固定车体、其他轮静止及日志完整性均通过。

**保留的失败：**原 Kp=0.006 的 F02 为 128 ms 反转失败，原数据不改写。
本轮候选验收没有失败项；但候选 0.02 N·m 加载恢复由 2.454 s 延长为 4.183 s，
小误差尾段更慢，不能宣称所有性能改进或已经获得最优增益。

**未运行/未验证：**没有将候选应用于节点 1、整车接触、其他受试轮、其他转速/
载荷、保护网络或实车，也没有追加调参。每个工况一次本机运行，不是统计重复试验。
真实电机速度环、轮端惯量/损耗、负载、实际电流定义与通道、报文时延仍待实车确认。
是否采用该参数由后续决定；本轮交付止于节点 0 候选复核。
