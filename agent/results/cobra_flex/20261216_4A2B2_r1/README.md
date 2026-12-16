# Cobra 4A-2B第二组轻量审核包

基线main@8bcfa19a6dce，2026-12-16本机实际完成。E02历史只读，E03/E04/E05仅三次新物理启动。
默认执行器、USD、历史数据未改；本包可Git跟踪，**尚未提交或推送**。

报告：[主实验](../../../experiments/2026-12-16_cobra_flex_torque_capacity.md)、
[历史直行资格](../../../experiments/2026-12-16_cobra_flex_straight_data_qualification.md)。
主结论：轮差建立但横摆约8%–10%，接触/恢复/停车门槛仍失败；E03/E04/E05均C类。
E04/E05完整执行轨迹同值，新增.150容量未激发。没有合格正常转向模型或实机验证。

## 文件索引

- `review_core_table.csv`：四组核心数值与分类；`turning_response.csv`：150ms持续响应。
- `run_inventory.csv`：原始目录、精确实际命令、启动结束与退出状态。
- `single_variable_audit.json`及`case_data/*/torque_capacity_audit.json`：候选仅T0差异及运行时限矩。
- `torque_capacity_audit.csv`：逐轮请求/提交/限幅/超出旧容量比例。
- `pi_buildup_analysis.csv`、`*_pi_buildup.csv[.gz]`：真实时钟的理论未饱和PI建立，不是实际输出。
- `contact_statistics.csv`、`contact_moment_metrics.csv`、`onset_mechanics.csv`：原始接触及起转窗口量级。
- `wheel_metrics.csv`、`forward_reversals.csv`：轮速波动、反转和角增量核对。
- `recovery_events.csv`、`holding_motion.csv`、`internal_recovery.csv`：首次/永久恢复、停车与PI残余。
- `deployment_visibility.csv`、`differential_measurement_layers.csv`：因果接收与真值比较，不是在线分类器。
- `straight_data_qualification.csv`、`straight_pair_audit.csv`、`straight_repeat_audit.csv`：218次物理运行资格。
- `historical_regression.csv`：上一轮七组49项只读数值回归。
- `case_data/`：配置、metadata、50ms时序、部署数据及原始.5ms局部窗口；不存在的事件不伪造。
- `case_data/*/forward_reversal_*`：E04/E05正向命令下负轮速原始窗口。
- `figures/`：20张300dpi PNG及矢量PDF，`figure_review.json`记录逐张检查。
- `analysis_source_snapshot/`、`model_source/`：分析与候选实现快照。
- `complete_raw_hashes.json`、`analysis_source_hashes.json`、`archive_manifest.json`：源及归档完整性。
- `validation.json`、`tests_final.txt`、`runtime_warnings.csv`：工程验收与未隐藏的告警。

CSV空值和JSON null表示NA，不等于0或通过。E03/E04/E05未首次停稳确认，确认后指标必须NA。
末2s=(30.833333,32.833333]，原始物理采样4000点。50ms审核曲线不能替代原始频率验收。
10ms接触明细不能证明全频率冲量闭合。模型电流不是实机Iq。
大CSV以gzip无损压缩，pandas可直接读取；完整大体积物理真值不放Git。

## 原始数据和复核

数据根D=`/media/chja/CE54D158C95990271/IsaacLabTrainingData`；可整体替换该根重定位。
R=`D/cobra_flex_torque_capacity/20261216_4A2B2_r1`。
E02原始为`D/cobra_flex_differential_sensitivity/20261216_4A2AB_r1/E02`。
E01及N01–N05仅历史审核，不是新增物理运行。

在仓库根目录、已有env_isaaclab下执行以下纯离线命令：

```bash
PY=/home/chja/miniconda3/envs/env_isaaclab/bin/python
R=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_torque_capacity/20261216_4A2B2_r1
$PY scripts/user/analyze_cobra_torque_capacity.py --root "$R"
$PY scripts/user/audit_cobra_capacity_history.py --root "$R"
$PY scripts/user/qualify_cobra_straight_history.py --root "$R"
$PY scripts/user/plot_cobra_torque_capacity.py --root "$R"
```

物理命令已记录，但本轮预算用尽，不应再启动；后续复现必须新授权、新目录。
旧4A2AB与4A1的`runs/`受忽略规则影响，修复为`case_data/`，日志为`.txt`。
只改变审核归档，不修改外置历史原始文件，原本地ignored目录也保留。
所有历史直行数据已经参与方案开发，独立盲测留出为0。
