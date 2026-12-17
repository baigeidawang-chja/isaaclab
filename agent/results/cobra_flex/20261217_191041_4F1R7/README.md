# 4F-1R7 审核入口｜通信时序与学习型保护

[中文报告](../../../experiments/2026-12-17_cobra_flex_4F1R7.md) · [第 2 至 5 章可编辑稿](chapters.md) · [方法、标签、判据](methods.md) · [离线恢复说明](recovery.md)

**保留 HU-Robust 作直行开发候选，不能定型。** R1 与 R2 均从复驱越界变为自主持续 600 包，R1 仍有轮端中断。C1 只连续 3 包，第 141 拍曾错误复驱，随后再制动未越界。无三路严格合格配对。外部盲测 0，未进入 4F-2。

## 查数据

|问题|轻量记录|
|---|---|
|全量对照、首次失效|[109 行角色表](case_data/evidence/trials.csv)、[B1](case_data/evidence/baselines.csv)、[通行](case_data/evidence/normals.csv)、[危险](case_data/evidence/danger.csv)、[配对资格](case_data/evidence/qualification.csv)。含复用和历史消融，不能当独立样本。|
|历史来源与训练|[历史核对](case_data/history/reference.csv)、[六段源](case_data/views/sources.csv)、[时序重建](case_data/views/views.csv)、[特征顺序](case_data/views/columns.json)、[分段损失](case_data/fit/segments.csv)、[每视图](case_data/fit/per_view.csv)、[权重与步数](case_data/fit/done.json)、[回载](case_data/reload/done.json)|
|选择与 C1|[预登记](case_data/preregistration_redacted.json)、[开发封存](case_data/freeze/done.json)、[留出判定](case_data/audit/done.json)、[时间顺序与模型](case_data/evidence/done.json)|
|首次分化|[时间](case_data/evidence/first_divergence.csv)、[固定输入](case_data/freeze/fixed_diagnostic.csv)、[旧策略首次漏请求交叉推理](case_data/evidence/old_miss_diagnostics.csv)、[开发](case_data/freeze/matched_prefix.csv)、[留出](case_data/audit/matched_prefix.csv)|
|连续性与拦截|[双窗](case_data/evidence/dual_windows.csv)、[网络与影子输出](case_data/evidence/decisions_by_source.csv)、[撤权](case_data/evidence/combined_task.csv)、[Pulse](case_data/evidence/combined_pulse.csv)、[开发逐拍](case_data/freeze/authority/)、[留出逐拍](case_data/audit/authority/)、[余距变化](case_data/evidence/margin_changes.csv)|
|接触与运动|[开发分区](case_data/freeze/support.csv)、[留出分区](case_data/audit/support.csv)、[轮端去重](case_data/evidence/all_dedup.csv)、[异常段](case_data/evidence/all_wheel_events.csv)、[局部统计](case_data/evidence/all_local.csv)、[全窗对比](case_data/evidence/all_wheel_summary.csv)|
|复核与失败|[命令清单](case_data/execution.csv)、[独立重建](case_data/evidence/combined_reconstruction.csv)、[测试](case_data/tests/console.txt)、[未通过的工程尝试](case_data/failures/)、[外盘索引](case_data/index.json)、[完整阶段哈希](case_data/hashes.json)、[轻量文件校验](case_data/manifest.json)|

图表：[01 通信输入](case_data/figures/01_timing.pdf) · [02 训练](case_data/figures/02_training.pdf) · [03 余距](case_data/figures/03_clearance.pdf) · [04 连续性](case_data/figures/04_chains.pdf) · [05 留出](case_data/figures/05_holdout.pdf) · [06 轮端](case_data/figures/06_wheels.pdf)。同目录含 300 dpi PNG、数据 CSV 及排版复核 print.json。外盘 figures 阶段为初版，print_01 为本包印刷版，全部图源 CSV 字节一致。原始 CSV、物理块、模型及优化器仅放外盘。

## 实际流程

以下为实际入口，按仓库根目录执行。监管时钟从本次用户请求开始，单 GPU，四小时上限，最后半小时不启长任务。不要重开原目录、借用旧时钟或删除优化锁。下列历史训练命令**不是再次训练授权**，已完成阶段会跳过。每次失败与续行的精确参数见 execution.csv。

```bash
PY=/home/chja/miniconda3/envs/env_isaaclab/bin/python
RUN=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_first_brake/20261217_191041_4F1R7
DOC='/home/chja/Downloads/CobraFlex_4F-1R7_通信时序增强与学习型主动保护闭环验收_Codex指令.md'
"$PY" scripts/user/run_cobra_robust.py "$RUN" prepare history views --document "$DOC"
"$PY" scripts/user/run_cobra_robust.py "$RUN" fit reload
"$PY" scripts/user/run_cobra_robust.py "$RUN" dev
"$PY" scripts/user/run_cobra_robust.py "$RUN" freeze
"$PY" scripts/user/run_cobra_robust.py "$RUN" c1 audit
"$PY" scripts/user/run_cobra_robust.py "$RUN" wheels evidence figures tests
"$PY" scripts/user/archive_cobra_robust.py "$RUN" --proof
"$PY" scripts/user/archive_cobra_robust.py "$RUN"
```

每 240 s 内人工核对 active 和 console 的真实进度再通过同一监督器 ping；不做自动续租。真实启动时还包含已列在 execution.csv 的离线续行。独立 fit 子命令从已封存的 views 读取样本，写一次性 optimizer.started；不允许在现有归档重新训练。原始目录按 state.json 的 stages[名称].dir 解析，不能假定每个阶段都是 _01。

## 只读复算

以下命令不启动 Isaac Sim、不拟合，不修改已封存阶段。输出目录每次生成新的临时目录。依赖原 R5/R6/4F1 索引路径仍可访问。复算 figures 使用已封存原始统计，复算 audit 使用原始物理与车辆 CSV。历史材料与本轮物理输出不可互相替换。

```bash
PY=/home/chja/miniconda3/envs/env_isaaclab/bin/python
RUN=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_first_brake/20261217_191041_4F1R7
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
for ST in history views reload freeze audit wheels evidence figures
do
  mkdir "$OUT/$ST"
  "$PY" scripts/user/analyze_cobra_robust.py "$RUN" "$ST" "$OUT/$ST" || break
done
export COBRA_SETTLED_RUN=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_first_brake/20261217_181615_4F1R6
export COBRA_ROBUST_RUN="$RUN"
export COBRA_PREENTRY_DATA_ROOT=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_slope_strip/20261210_slope_r1
"$PY" -m unittest discover -s scripts/user -p 'test_cobra*.py' -v
```

原始数据查找：trials.csv 的 path、trace、slot、controls、n 对应外盘阶段目录、车辆 CSV 文件名及各块的第 2 维索引。按 raw/yaw/tiles_XXXX.npy 文件名顺序拼接，控制记录限 controls 拍，物理评价限 n 个端点；不要把其他槽结束后的填充当样本。permissions.csv 和 ack.json 为实际任务控制链，history.npz 只作对照。外盘 wheels_01、evidence_03 的 close/context 明细分为原始与 C1 增补；分别覆盖 ±50、±500 ms。
