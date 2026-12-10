# Cobra 节点 1：整车高附着直行与停车 Kp 对照

## 运行前登记

2026-12-10。本轮只新增一组真实 Isaac Sim 候选运行：四轮 Kp 从
0.006 改为 0.012 N·m/(rad/s)，其余动力学设置不改；默认值仍保留 0.006。
候选值是仿真假设，不是 DDSM400 出厂参数。本轮不运行节点 2、MPC、强化学习、
其他增益或旧矩阵，不依据本次结果继续调参。

- 本地 `main`，HEAD `a25b7b204bbe97d7a99a2ba02f08c0a2aaad471f`，与参考一致。
- 起始仅 WheeledLab、tdmpc2/tdmpc2 有既存子模块改动，保留。
- 已读 AGENTS.md、节点 0 Kp 记录、节点 1 ground_stop 记录及对应入口/执行/分析代码。
- 数据根目录：`/media/chja/CE54D158C95990271/IsaacLabTrainingData`。
- 历史只读：`cobra_flex_ground_stop/20261210_node1_r1/G01`。
- 新组：`cobra_flex_ground_stop/20261210_node1_kp_x2_r1/G01_kp_x2`。
- 新目录同时保存基线重算、候选分析、配对核验和图表，历史目录不写入。
- 原 G01 的 21 个索引文件 SHA-256 已核验；当前 config、执行器、recorder、
  五体资产加载、协议、异步反馈和 ground_stop 执行源码均与其快照一致。

USD：`/home/chja/myproject/CobraFlex_5Body.usd`，SHA-256
`fda779b30b56dd9aefeb8cf51d2e3593f88ba716c94fffb8a661a42c7f72be6e`。

冻结：Ki=0.010 N·m/rad、限矩 0.080 N·m、响应时间 5 ms、anti-windup 50 ms，
原 USD 惯量和碰撞设置；水平全高附着 0.8/0.6/min。四轮全程速度模式，
seed=42、物理步 1 ms、上层 50 ms、斜坡 1 ms/rpm。先零速落地预运行 1 s，
保留落地平衡与伺服状态，不人为对齐候选与原组的预运行结束状态。

正式 [0,3) s 零速、[3,13) s 参考 0.10 m/s 直行、[13,19) s 零速制动与保持。
预期 380 控制步、19000 物理步、76000 逐轮物理行。只跑这一组新正式运行，
不额外新跑 smoke 或重跑 nominal；复用既有同资产场景验证和本轮离线测试。

## 判据和统计口径

原 `ground_stop_criteria.json` 不改，版本
`cobra_5body_node1_ground_stop_20261210_v1_preregistered`，SHA-256
`fa82d849a98681777c1d9d1b5cb59993493cfbbbbcf275b7c96eb51b8c5fcd7c`。

1. 稳态 `(11,13]` s，2000 个执行后物理样本：均速偏差≤0.01 m/s，
   0.10±0.01 m/s 带内占比≥95%；直行最大 wrapped 航向漂移≤0.05 rad。
2. 四轮接触合力各>0.01 N 的同时接触占比≥95%；正报文且斜坡≥1 rad/s
   的窗口内统计原始负速。零速后的负轮速与回退另列，不能混为正向异常反转。
3. 停稳：平面真值速率≤0.01 m/s、|横摆速率|≤0.05 rad/s、全部
   |轮速|≤0.2 rad/s，进入后保持到结束且至少 0.5 s；确认=进入+0.5 s−1 ms。
4. 起步峰值取正向指令段 `(3,13]` 的最大执行后车体纵向速度，同时记录峰值时刻。
   超调率=100×max(峰值/0.10−1,0)，不按量化后几何车速重新定义参考。
5. 制动原点为 t=13.000 s、零速指令首次施加前的 COM 位置。沿每组正式初始航向
   投影质心位置；最大前冲是最大投影，最大回退是“截至该时刻已达最前位置−当前位置”
   的最大值。最终净位移单独报告；累计路程为逐物理步 COM 平面位置差的模长之和。
   到停稳确认的累计路程不是净位移，也不是最大前冲。
6. 全部差值均为候选−原组；超调率/带内占比差用百分点。原始信号不平滑、不裁零。

分析器仍要求与同 Kp 单轮 F0 的 actuator 字典和 USD 哈希一致：
原组用 `cobra_flex_air_load/20261209_5body_r1/F0`；
候选用 `cobra_flex_air_load/20261210_node0_kp_x2_r1/F0`。
候选增加实际实例化伺服参数审计，原组的场景配置快照保留作为旧参数证据。

## 基线复算

使用本轮同一分析器直接重算原 CSV。已有 metrics.json 的所有字段逐项完全一致，
没有数据或口径差异；补充的起步/峰值时刻是从原物理 CSV 计算，不是新仿真。

| 指标 | 原 G01 重算 |
| --- | ---: |
| 起步峰值 / 超调率 | 0.114460588 m/s / 14.4605875% |
| 起步峰值时刻（相对 3 s） | 0.646 s |
| 最大前冲 / 最大回退 | 13.173103 / 11.961997 mm |
| 最前位置时刻（相对 13 s） | 0.326 s |
| 首次持续进入 / 确认停稳 | 1.139 / 1.638 s |

26 项离线测试通过，包含 COM 投影/累计路程与净位移的区别、仅 Kp 变化检查。

## 实际候选结果

唯一一组候选已真实运行完成，进程返回 0，无重试、无追加调参或其他仿真。
`metadata.json` 核验：380 控制步、19000 物理步、76000 逐轮行，
380 条部署观测、835 条候选回包；另存 1000 步落地预运行。
19 s 正式时长，`evaluation_horizon` 结束、0 自动复位。
运行函数记录的墙钟耗时为 93.873 s，不是控制步耗时或整个启动进程耗时。

`asset_audit.json` 直接读取实际实例化执行器：四轮 Kp=0.012，Ki=0.010，
限矩 0.080 N·m，响应 0.005 s，与 `config.json`、`scene_config.json` 一致。
自由基座、5 刚体/4 轮关节，四轮 USD 隐式驱动刚度/阻尼全部为零；
几何、惯量、碰撞材质和限幅审计与原组一致，没有重复速度环。
`pair_checks.json` 逐行核验报文/斜坡目标、物理/控制时间、轮名/ID、
异步回包采样/接收时间及部署观测的新鲜度/有效性，均完全相同。
标准实际 Iq 始终不可用，`iq_valid=0`；模拟候选电流仅为模型力矩/Kt 派生值。

### 预运行结束状态

复用原零速落地流程，不重新覆盖车辆或伺服状态。
以下是初态逐分量最大绝对差，不是运行中的最大差：

| 量 | 候选与原组最大绝对差 |
| --- | ---: |
| 根刚体位置 | 5.52e-8 m |
| COM 位置 | 5.48e-8 m |
| 世界线速度 | 5.03e-6 m/s |
| 世界角速度 | 8.48e-5 rad/s |
| 轮关节角 | 5.51e-6 rad |
| 轮关节速度 | 6.73e-5 rad/s |

初态航向差为 -1.75e-6 rad。位置/速度差很小，但**单拍接触力分配不完全一致**：
FL/FR/RL/RR 合力原组为 5.379/6.259/4.859/6.809 N，
候选为 4.438/7.208/5.744/5.905 N，逐轮最大差约 0.949 N。
两组仍四轮接触，合力之和相差约 -0.010 N。
详见 `comparison/initial_state_comparison.json`；不强制改写初态，不把两组描述为
逐比特相同的接触平衡。每组只有一次完整运行，本次不估计统计置信区间。

### 双组核心指标

完整数值见 `comparison/comparison.csv`。制动时间均相对 13 s 零速命令，
距离均为 COM 沿正式初始航向投影或明确标注的平面累计路程。

| 指标 | 原 Kp=0.006 | 候选 Kp=0.012 | 候选−原组 |
| --- | ---: | ---: | ---: |
| 起步峰值车速 (m/s) | 0.114461 | 0.105065 | -0.009395 |
| 起步超调率 (%) | 14.460588 | 5.065353 | -9.395234 百分点 |
| 峰值时刻，相对 3 s (s) | 0.646 | 0.498 | -0.148 |
| 末 2 s 平均车速 (m/s) | 0.099835407 | 0.099836178 | +0.000000770 |
| 末 2 s ±0.01 m/s 带内占比 (%) | 100 | 100 | 0 |
| 直行最大航向漂移 (rad) | 0.000042386 | 0.000056626 | +0.000014239 |
| 四轮同时接触占比 (%) | 100 | 100 | 0 |
| 制动最大前冲 (mm) | 13.173103 | 8.328974 | -4.844129 |
| 最前位置时刻 (s) | 0.326 | 0.246 | -0.080 |
| 相对已达最前位置最大回退 (mm) | 11.961997 | 7.065177 | -4.896820 |
| 最终净位移 (mm) | +1.211643 | +1.263857 | +0.052214 |
| 至停稳确认累计平面路程 (mm) | 24.408395 | 10.259237 | -14.149159 |
| 制动最低有符号车体速度 (m/s) | -0.014603 | -0.005209 | +0.009395 |
| 首次持续进入停稳容差 (s) | 1.139 | 0.184 | -0.955 |
| 停稳确认 (s) | 1.638 | 0.683 | -0.955 |

原组复算重现用户给定的约 14.46%、13.17 mm、11.96 mm、1.139 s、1.638 s。
候选最大前冲减少 36.77%，最大回退减少 40.94%，确认延迟缩短 58.30%。
最终净位移反而增加 0.052 mm，不能用它替代最大前冲，也不把该小差异宣称为
具有统计意义的性能变化。航向漂移略增，但两组都远低于 0.05 rad 阈值。

### 原始轮速与制动负速

正向有效指令窗口内，四轮两组的原始/显著异常反转样本和事件均为 0。
下表仅统计**零速制动后的负轮速**，不将其归入正向异常反转；
原始判定为轮速<0，显著判定为轮速<-0.05 rad/s，反向角位移由原始关节角增量累计。
各轮全程力矩饱和时长均为 0 s。

| 轮 | 最低轮速原值 (rad/s) | 候选 (rad/s) | 差值 (rad/s) | 原始负速样本 原/候选 | 显著负速样本 原/候选 | 反向角位移 原/候选 (rad) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FL | -0.394343 | -0.150890 | +0.243452 | 4162 / 5595 | 1365 / 1434 | 0.322511 / 0.190432 |
| FR | -0.399001 | -0.143528 | +0.255474 | 4675 / 5611 | 1354 / 1435 | 0.322877 / 0.190306 |
| RL | -0.396402 | -0.148172 | +0.248230 | 3345 / 5561 | 1361 / 1432 | 0.322254 / 0.190280 |
| RR | -0.400891 | -0.147861 | +0.253030 | 4749 / 5619 | 1355 / 1439 | 0.322262 / 0.190001 |

候选负速幅值和累计反向角度更小，**但负速样本更多，小幅回退尾段更长**。
这不是反转完全消失的证据，也不能只用带内时间掩盖原始负值。

### 停稳容差不等于完全静止

候选在 0.184 s 已进入允许小幅运动的容差，0.246 s 才到最前位置，
0.683 s 满足持续 0.5 s 的确认条件。这一顺序符合冻结判据，不是瞬时零速判据。
确认时原组/候选的车体速度分别为 -0.002194/-0.004639 m/s，
COM 前向位移为 1.938/6.399 mm；确认后到结束仍回退约 0.726/5.135 mm。
整个 6 s 制动段累计平面路程为 25.168/15.423 mm。
候选最后 1 s 仍有 -0.0442 mm 有符号漂移，末拍速度约 -2.99e-5 m/s。

因此可以说候选“更早满足原停稳容差”，不能说“0.683 s 后完全不动”。
这些量可用 `comparison/{baseline,candidate}/braking_trajectory.csv` 复核，
不修改原判据去追求更有利的停稳时间。

### 逐项验收

| 原节点 1 检查 | 原 G01 | 候选 G01_kp_x2 |
| --- | --- | --- |
| 末 2 s 车速误差与带内占比 | 通过 | 通过 |
| 直行航向漂移 | 通过 | 通过 |
| 四轮同时接触 | 通过 | 通过 |
| 正向有效窗口原始反转为零 | 通过 | 通过 |
| 持续停稳容差与确认 | 通过 | 通过 |
| 逐物理步/控制末拍对齐与因果反馈 | 通过 | 通过 |
| 与各自同增益 F0 的执行器、USD 一致性 | 通过 | 通过 |
| 日志完整、无复位、正常结束 | 通过 | 通过 |

`unchanged_servo_and_USD` 字段指与各自指定的同增益 F0 一致，
不是指候选 Kp 与原 G01 相同。完整检查见 `acceptance.csv`、
`pair_checks.json` 和两组 `integrity_checks.json`。

## 文件与图表索引

本轮根目录：
`/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_ground_stop/20261210_node1_kp_x2_r1`。

- `G01_kp_x2/physics_steps.csv`：76000 行逐轮真实物理步，前/后轮速、角增量、目标、力矩、接触与模型电流。
- `G01_kp_x2/physics_truth.csv`：19000 行车体/COM/IMU 真值，距离统计使用 COM 而非 actor 原点。
- `steps.csv`、`deployment_observations.csv`：50 ms 控制日志与部署格式观测；后者不混入地速/世界航向真值。
- `candidate_feedback_packets.csv`、`feedback.csv`、`protocol.jsonl`：候选异步回包与原同步协议日志，真实 Iq 未启用。
- `initial_state.json`、`settling_physics.csv`：预运行结束状态与预运行原始过程。
- `config.json`、`scene_config.json`、`asset_audit.json`、`source_asset_audit.json`、`scene.usda`：配置及实际运行资产审计。
- `metadata.json`、`invocation.json`、`provenance.json`、`source_hashes.json`、`tracked_changes.patch`、`source_snapshot/`：步数、命令、版本、源码哈希/快照及运行时修改。
- `G01_kp_x2.log`：本次实际 Isaac Sim 标准输出/错误日志；无失败仿真。
- `baseline_precheck/`：候选运行前对原 G01 的只读重算。
- `comparison/baseline/`、`comparison/candidate/`：同分析器结果、逐轮指标、制动轨迹、原始数据哈希收据和分析器副本。
- `comparison/comparison.csv`、`acceptance.csv`：双组数值与逐项判定表。
- `comparison/full_comparison.png`：全程有符号车速、COM 位置、航向漂移、四轮原始轮速叠图。
- `comparison/braking_comparison.png`：零速命令为 t=0，六轴对齐车速、COM 前向位移和四轮原始轮速；圆点/点划线为最前位置，点线为进入容差，方点/虚线为确认。
- `comparison.log`、`comparison_receipt.json`：分析输出与精确调用；`initial_state_comparison.json` 保存初态差异。

结束前复核：原 G01 21 个索引文件、新候选 21 个索引文件哈希均未变；
原 `analysis_v2/metrics.json` 的全部既有指标与本次重算完全相同。

## 运行与复现

使用原 `env_isaaclab`，不安装/升级依赖。实际环境为 Isaac Lab 0.34.1、
Isaac Sim 4.5.0-rc.36+release.19112.f59b3005.gl、PyTorch 2.5.1+cu124、
NumPy 1.26.0、NVIDIA RTX 4060、驱动 570.144。
启动有既有 Gym 注册覆盖、MaterialX 扩展提示、dynamic_control 弃用、忽略非 NVIDIA GPU
等告警，没有阻塞错误或 traceback。详见完整日志。

以下为本机已执行命令（变量展开后的参数亦见 invocation/analysis receipt）。
重跑时必须将 ROOT 改为新目录；本轮目录已完成，不能覆盖。seed=42 和时间表
来自未改动的 `ground_stop_criteria.json`，本入口不另加未定义的 seed 参数。

```bash
cd /home/chja/IsaacLab
DATA=/media/chja/CE54D158C95990271/IsaacLabTrainingData
ROOT="$DATA/cobra_flex_ground_stop/20261210_node1_kp_x2_r1"
PY=/home/chja/miniconda3/envs/env_isaaclab/bin/python

"$PY" scripts/user/analyze_cobra_ground_stop.py \
  --run "$DATA/cobra_flex_ground_stop/20261210_node1_r1/G01" \
  --air-load-reference "$DATA/cobra_flex_air_load/20261209_5body_r1/F0" \
  --output "$ROOT/baseline_precheck"

./isaaclab.sh -p scripts/user/eval_cobra_flex.py \
  --headless --scenario ground_stop --variant kp_x2 \
  --five-body-usd /home/chja/myproject/CobraFlex_5Body.usd \
  --physics-dt 0.001 --output-dir "$ROOT/G01_kp_x2" \
  > "$ROOT/G01_kp_x2.log" 2>&1

"$PY" scripts/user/analyze_cobra_ground_stop.py \
  --run "$ROOT/G01_kp_x2" \
  --air-load-reference "$DATA/cobra_flex_air_load/20261210_node0_kp_x2_r1/F0" \
  --compare-run "$DATA/cobra_flex_ground_stop/20261210_node1_r1/G01" \
  --compare-air-load-reference "$DATA/cobra_flex_air_load/20261209_5body_r1/F0" \
  --output "$ROOT/comparison" > "$ROOT/comparison.log" 2>&1

"$PY" -m unittest discover -s scripts/user -p 'test_cobra*.py' -v
```

本机已验证，跨机器与实车均未验证。26 项离线测试、修改文件 py_compile 和
`git diff --check` 通过。没有重跑 nominal，重复数为每组一条完整轨迹，
重新分析与重新绘图不算独立重复。

## 工程改动与结论

本轮改动仅为：

- `eval_cobra_flex.py`：ground_stop 显式允许 kp_x2，nominal 默认不变。
- `cobra_flex/ground_stop.py`：贯通 variant 到真实执行器，保存并核对实际伺服参数。
- `analyze_cobra_ground_stop.py`：保留原单组入口/判据，补充配对检查、起步/制动统计与叠图，各组分别指定同增益 F0。
- `test_cobra_ground_stop.py`：新增 COM/路程口径及仅 Kp 改变的回归测试。
- 本实验记录。

`baseline.json` 未改，SHA-256
`e7b9749cd56f432261f21b3b5415081c5e9124703e1fd2a04b1a8eb30add5a7f`。
执行器实现、USD、判据、协议、反馈节拍、MPC/PPO、AGENTS 和 objectives 均未修改。
运行时 HEAD 仍是 a25b7b2 加本轮未提交补丁；既存子模块修改及编辑器自动生成的
`.vscode` 数据库变化保留，未提交或推送。

1. **候选通过原节点 1 全部判据。** 0.10 m/s 稳态跟踪没有可见退化，正向原始反转仍为零。
2. **起步超调、制动最大前冲和最大回退改善，原判据停稳确认提前。**
   但末端净位移略增、航向漂移略增，小幅负轮速尾段更长；不能说停车回退被消除。
3. 节点 0 的已知取舍保留：单轮 F02 的约 128 ms 反转消失，
   但加载恢复由 2.454 s 延长至 4.183 s。本轮不重新解释或覆盖其原结果。
4. **建议经用户确认后优先将 0.012 用作下一轮仿真候选增益**：已有同资产证据支持
   起步和制动峰值改善，同时节点 0 突加载荷不再反转；0.006 保留为对照。
   下一轮必须重点观察载荷/附着变化下较慢的恢复及容差内回退，不能据高附着直行
   判定低附着保护能力或实车安全停车性能。
5. **本轮不采用候选，不进入节点 2。默认仍为 Kp=0.006。**
   0.012 仍是仿真候选，不是 DDSM400 出厂标定；真实电流、延时、地面接触及
   硬件速度环的匹配仍待实车确认。
