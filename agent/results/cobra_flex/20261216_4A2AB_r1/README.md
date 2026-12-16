# Cobra 4A-2A / 4A-2B第一组审核包

归档修复说明（2026-12-16第二组任务C）：下述研究结果不变；原被忽略的`runs/`
逐字节恢复到`case_data/`，`.log`另存`.txt`，manifest只列可跟踪文件。
修复本地完整且可Git跟踪，不等于已经远端提交；原外置数据及本地ignored文件保留。

2026-12-16，本机`main@d023a5823166d09e6a559825120ccd47b7eae260`未提交工作区。
[完整中文实验记录](../../../experiments/2026-12-16_cobra_flex_differential_sensitivity.md)
包含26项回答、21图解释、精确命令、失败证据与后续仅规划。

## 先读这五项

1. `review_core_table.csv`：七组及G-S00/G-L03/G-L12对照。末2s是转向平台末2s。
2. `validation.json`：7次退出0、816300物理步、3265200逐轮行，但N01变量无效。
3. `historical_15_claims.csv`、`history_regression.json`：13组历史只读重算，原判定不变。
4. `spawn_precision_audit.json`、`spawn_correction_amendment.json`：正roll舍入失效，未补跑。
5. `figures/20_summary.png`、`12_candidate_wheels.png`、`19_hold.png`：速度恢复不等于转向或保持通过。

188项Cobra离线测试通过、无跳过。21张PNG实际打开检查，PDF为相同绘图对象的矢量输出。
`figure_review.json`记录检查与限制，`figure_manifest.json`记录图表SHA。

## 数据根与运行索引

```text
D=/media/chja/CE54D158C95990271/IsaacLabTrainingData
R=$D/cobra_flex_differential_sensitivity/20261216_4A2AB_r1
H=$D/cobra_flex_differential_diagnosis/20261215_4A1_r1
```

原始数据在R/N01、N02、N03、N04、N05、E01、E02，历史H只读。
`run_inventory.csv`及每组`*_launch.json`/`*_exit.json`保存实际命令、起止时间和退出码。
每组45.35s/907控制区间，另有1s沉降。N03/N04每组181400物理步，其余90700。
R保留完整CSV；本包为摘要、50ms时序及原始分辨率局部窗口，不替代原始数据。
本机已验证，跨机器未验证；迁移时应保留目录结构并修改机器路径，不重写历史哈希。

|原始文件|内容及用途|
|---|---|
|physics_steps.csv|逐物理步、逐轮原始速度/角增量、目标/斜坡、PI、限幅/提交力矩、法向载荷|
|physics_truth.csv|同物理时刻车体及五体COM、真实姿态/速度；仅离线评价|
|body_states.csv|10ms五体状态，供角动量和共同时间轴积分|
|contact_details.csv|10ms瞬时法向/切向接触点与力，不是完整冲量|
|settling_physics.csv / settling_truth.csv|1s落地预运行；独立于正式样本|
|spawn_state.json / initial_state.json|物理初始化姿态及沉降后初态，不相互覆盖|
|steps.csv / command_mapping.csv|50ms控制末状态及实际协议量化目标、时钟映射|
|deployment_observations.csv|上层已收到的轮速、IMU、年龄/新鲜度；不可用Iq不补零冒充|
|candidate_feedback_packets.csv / feedback.csv|模拟采样与回传，候选模型电流不是实测Iq|
|execution_state.jsonl / protocol.jsonl|执行状态与报文记录，供接口/时序复核|
|config.json / metadata.json / asset_audit.json|实际参数、几何/驱动/限制与完整运行计数|

## 审核表及异常窗口

- `single_variable_audit.json`：设计变量与实际生效区分；E独立包络，历史默认不变。
- `envelope_validation.csv`：候选界/限幅/AW/积分/响应实际核对，绝对转矩未超过.080。
- `phase_metrics.csv`、`wheel_metrics.csv`、`pi_decomposition.csv`：逐阶段/轮/状态分解。
- `numerical_consistency.csv`、`wheel_integrals.csv`、`time_alignment_audit.csv`：共同物理时间比较，native另列。
- `contact_statistics.csv`、`contact_offset_frames.csv`、`contact_moment_metrics.csv`：载荷、支撑与外部横摆力矩。
- `force_capacity.csv`、`theory_balance.csv`、`quasistatic_feasibility.csv`：理论/轮轴估计/离线平衡，非实机启动阈值。
- `recovery_events.csv`、`internal_recovery.csv`、`holding_motion.csv`：首次与持续恢复、PI记忆、实际回退。
- `differential_measurement_layers.csv`、`received_feedback_metrics.csv`、`feedback_event_visibility.csv`：原始/角差/50ms/异步回包分开。
- `case_data/<case>/timeseries_50ms.csv`：快速时序；局部`hold_event_*_raw.csv`、`worst_hold_raw.csv`及truth保留native分辨率。
- `case_data/<case>/all_zero_hold_excursions.csv`包含确认前建立阶段，`hold_exits.csv`仅确认后，二者不混淆。

大于1MB的摘要或局部CSV在包内使用无损`.csv.gz`，`pandas.read_csv`可直接读取；
压缩前原件完整保留在外置R。没有降低局部物理采样频率。`archive_manifest.json`
登记包内文件大小/哈希；`complete_raw_hashes.json`登记七组全部原始顶层文件哈希。

## 结果边界

- N01正roll未进入Physics；其轨迹与G-S00一致不证明roll不敏感。N02负roll有效但偏置未反向。
- E01/E02外轮提交均值+.014426/+.006343N·m、车速回到.152888/.150834m/s；差速仍仅2.8967%/.6893%。
- N03/N04细化dt后差速幅值增加但无持续10%响应，接触间隙反而达8/7ms；不宣布收敛。
- N05接触通过但稳定转向失败。五组非零横摆均无合格转向，半径/表观轮距NA。
- N03/E01未完成首次停稳确认，确认后指标NA；N04观察末尾不足，且有原始.25ms越限。
- 模型派生电流/内部PI/接触力不可当作实机可读真值。四轮全速度模式始终保持。

## 源码、失败与复现

`source_snapshot/`为预登记版本；`amendment_source/`为N02之前的出生四元数精度修订；
`analysis_source_snapshot/`为最终离线处理版本。外置每组也保存实际源码快照及哈希。
N01当时版本不含修订；用当前源码重新运行N01会施加正roll，不能称为原失败复现。
`analysis_execution.txt`保留N05旧固定航向表示容差断言失败，最终独立审计使用与
float32量级相符的表示误差预算，原运动/接触/停车阈值完全不改。`runtime_warnings.csv`
保存真实模拟器警告，七次正式运行均无异常退出。

仅离线复核可用：

```bash
PY=/home/chja/miniconda3/envs/env_isaaclab/bin/python
R=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_differential_sensitivity/20261216_4A2AB_r1
$PY scripts/user/summarize_cobra_differential_sensitivity.py --root "$R"
$PY scripts/user/plot_cobra_differential_sensitivity.py --root "$R"
$PY scripts/user/finalize_cobra_differential_sensitivity.py --root "$R"
```

完整物理命令见实验报告和run_inventory；本轮不再启动。最大转矩.100/.125/.150、
接触候选、正确正roll复核和4A-3都只是后续方案，需新授权。未提交/推送Git。
