# Cobra Flex | 跨阶段本体感知与恢复闭环

批次 `20261218_150713_4F2AR2`，本地隔离仿真。任务书、历史评分器、资产身份和预登记见 [预登记摘录](case_data/preregistration_redacted.json)。**此目录不签发许可**。本次 test_dispatch 只为模拟单车独立任务，未启用实车、真实总线、旧路线放行、外部盲测或 4F-2B。

[实验报告](../../../experiments/2026-12-18_cobra_flex_4F2AR2.md) · [判据和接口](methods.md) · [论文章节](chapters.md) · [交底草稿](disclosure.md) · [收尾清单](closeout.json)

## 如何审查

1. [执行台账](case_data/execution.csv) 保留进程命令、起止、退出码及实际目录，[版本哈希](case_data/source_history.json) 按阶段列出。脚本集中在 `scripts/user/*cobra_span.py`，策略与时序定义在 Cobra 模块的 `span_net.py`、`span_plan.py`。物理批次由 run 入口持锁，定期人工查看状态与续约，失败留原目录；用户控制暂停优先。台账是**已执行**历史，不得在旧目录重发许可。
2. [旧值](case_data/history/historical.csv)、[旧模型五个离线分歧](case_data/audit/historical_misses.csv)、[四条实跑后续](case_data/audit/historical_forks.csv)、[历史正常路](case_data/audit/historical_normal.csv)。终点退净、连续运动保持、统计承载、原严格通过不可混用。首个真实不同包前才是共同观测史。
3. [首次采集后果](case_data/labels_0/consequences.csv)、[同计划配对](case_data/audit/matched_schedule.csv)、[冲突](case_data/audit/conflicts.csv)、[训练](case_data/audit/training.csv)、[开发回归](case_data/audit/development.csv)。各 `labels_N` 中 provenance 追到轨迹，masks 对应每拍。仅 A 拟合，V 只排序；[选择](case_data/selection/done.json)、[冻结清单](case_data/lock/done.json)、[权重索引](case_data/model_index.json)。随机种子不是独立物理入口。
4. [G](case_data/audit/G.csv)、[复测](case_data/audit/replica.csv)、[H](case_data/audit/H.csv)、[全命中与通过](case_data/audit/holdout.csv)、[配对](case_data/audit/paired.csv)、[覆盖解除](case_data/audit/release_chain.csv)、[未通过](case_data/audit/not_passed.csv)、[事件](case_data/audit/events.csv)。首个不同实发、概率和物理效果见 [逐对比较](case_data/figures/decision_contrasts.csv)、[分歧邻域](case_data/figures/turn_detail.csv)。新批次以 `id=batch/key` 绑定原车；`batch` 在 [索引](case_data/index.json) 中映射实际目录，`key` 对应原始 CSV，`slot` 对应物理数组第二维。时间以 s 计；事件为相对交接，实发时刻为绝对仿真时刻。
5. [图表及源数据](case_data/figures) 与 [测试日志](case_data/tests/console.txt)。大 CSV 使用无损 gzip（文件名加 .gz），可由 pandas 直接读取。原始密集记录、优化器、全体网络、输入张量与逐阶段源码快照只留外盘。case_data/manifest.json 校验轻量文件，hashes.json 对应外盘原件，非压缩件哈希。

## 只读复算

在本机仓库根目录，保留历史实验盘路径。不启动 Isaac Sim 或训练；首条列出合格批次，第二条逐车重建一批，第三条可完整校验（耗时长）。脚本要求当前实验已关闭，只写临时目录。

```bash
PY=/home/chja/miniconda3/envs/env_isaaclab/bin/python
ROOT=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_first_brake/20261218_150713_4F2AR2
OMP_NUM_THREADS=1 "$PY" scripts/user/review_cobra_span.py "$ROOT"
OMP_NUM_THREADS=1 "$PY" scripts/user/review_cobra_span.py "$ROOT" first
OMP_NUM_THREADS=1 "$PY" scripts/user/review_cobra_span.py "$ROOT" --all
```

## 技术核查与说明

- [完整状态](closeout.json) 和 [中断前后分块](case_data/restart.csv)。97 个完成阶段并不等于 97 批物理；请按 execution.csv 的 physics、exit 及评分状态交叉核对。tradition_01 未获评分资格，不能作为第二份传统对照。regression_5_01 部分输出未拼接。
- [输入顺序](case_data/inputs.json)、[保留决策](case_data/audit/retained.csv.gz)、[训练来源与屏蔽](case_data/labels_5/masks.csv.gz)、[全车汇总](case_data/audit/all_trials.csv.gz)、[每拍提议与报文](case_data/audit/decisions.csv.gz)、[全部学习轨迹重放](case_data/counterexamples/replayed.csv)。计数与定时的逐车全量实发见外盘物理批次 dispatch.csv。CSV 标识 M343 和 M344 为 M3 的额外两种初始化，不是新架构。
- [留出配对](case_data/counterexamples/specific_pairs.csv)、[单点越限放大](case_data/counterexamples/09_spikes.pdf)、[未滤波数据](case_data/counterexamples/09_spikes.csv)。复测只读命令同上，批次名用 repeat。主模型 M3_42.pt 在外盘 fit_5_02，原输入统计量、优化器状态与版本同文件保存。先前检查点只能回顾，不能代替末态。
- 所有旧任务均未重新放行。复核可重试只读步骤；关闭状态不支持恢复物理许可。新运行需另行授权，禁止凭本包复用旧令牌。
