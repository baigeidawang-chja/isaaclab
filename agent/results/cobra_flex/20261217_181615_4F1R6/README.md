# Cobra Flex 4F-1R6 审核入口

[实验记录](../../../experiments/2026-12-17_cobra_flex_4F1R6.md) · [第 2 至 5 章可编辑稿](chapters.md) · [恢复接口与评价器](interface.md)

**保留 HU-300 作为开发候选，不定型，不进入 4F-2。** 标称纯策略能自主连续发零，不等于所有报文时序下都能持续制动；连续发零也不代表严格停稳或位置保持。独立盲测 0。所有结果限于本机、既有三路仿真。

## 从结论回查

|问题|存档入口|
|---|---|
|哪些轨迹来自哪里|[角色、槽位、首因、资格](case_data/audit/roles.csv)；[B1](case_data/audit/b1.csv)；[R4 历史](case_data/history/conditions_R4.csv)、[撤权](case_data/history/R4_task.csv)|
|撤权到底挡了什么|[HU-200](case_data/primary/task.csv)；[HU-300](case_data/select/task.csv)；[全组](case_data/audit/task.csv)；[逐车逐拍](case_data/audit/authority/)；[回执](case_data/audit/ack.csv)；[扰动 Z 等价](case_data/audit/stress_Z.csv)|
|训练预算与输入消融|[六段哈希](case_data/fit/sources.csv)；[分段](case_data/fit/segments.csv)；[损失](case_data/fit/loss.csv)；[冻结](case_data/fit/done.json)；[共同参考](case_data/audit/reference.csv)；[掩码保留](case_data/audit/mask_summary.csv)；[常数与重复列](case_data/audit/columns.csv)|
|扰动前如何选模型|[预登记](case_data/preregistration_redacted.json)；[标称](case_data/select/recommendation.csv)；[封存选择与扰动矩阵](case_data/select/done.json)；[误零反例](case_data/audit/pulse.csv)|
|时序与后果|[汇总](case_data/audit/perturbations.csv)；[逐车](case_data/audit/conditions.csv)；[双窗](case_data/audit/windows.csv)；[保持中断](case_data/audit/breaks.csv)；[配对前缀](case_data/audit/matched_prefix.csv)；[首处分化 175 列](case_data/audit/feature_changes.csv)|
|扰动是否生效|[真根复位](case_data/audit/initial.csv)；[对照](case_data/audit/baseline_checks.csv)；[CPU 复核](case_data/audit/reconstruction.csv)；逐槽 timings、reset_pose 见各物理阶段|
|接触与余距|[旧车](case_data/evidence/historical.csv)；[接触缺口](case_data/evidence/historical_gaps.csv)；[专项](case_data/evidence/contacts.csv)；[几何](case_data/evidence/planes.csv)；[分类](case_data/evidence/cause.csv)；[相邻发令](case_data/evidence/neighbors.csv)；[后撤几何下限](case_data/evidence/exit_geometry.csv)|
|材料与运行环境|[图及源数据](case_data/figures/)；[测试](case_data/tests/console.txt)；[执行清单](case_data/execution.csv)；[索引](case_data/index.json)；[外盘文件指纹](case_data/hashes.json)；[轻量清单](case_data/manifest.json)|

外盘各阶段目录由 state.json 的 stages[name].dir 定位。原始历史经 history/input_index.json 校验。物理目录中 registered.json 对应槽位顺序，车名 CSV 含实发与接收，history.npz 为决策前缓存，raw、tiles、yaw 按物理端点分块，polls.csv 为全量轮询，permissions.csv 是实跑授权记录。必须按 done.json 的每车 ticks 裁去整批尾部无效槽，离场再用有效物理端点。points 阶段 detail.npz 记录指定异常上下文。audit/context.csv、decisions.csv、authority.csv、polls.csv 和 evidence/contexts.csv、points.csv 为较大明细，保留在外盘。NA 表示未测、不适用或无该事件，具体见 status 和 cause；不是零。

## 复算（仓库根目录）

以下命令不启动仿真，不训练，不修改原记录。每次在新目录输出；原始路径须保持可访问。生产运行实际 argv、时间和退出码见 execution.csv；run_cobra_settled.py 的监管起点绑定本次授权，不能拿旧配额另开训练。各阶段源文件副本及哈希以外盘为准。

```bash
PY=/home/chja/miniconda3/envs/env_isaaclab/bin/python
RUN=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_first_brake/20261217_181615_4F1R6
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 WANDB_MODE=disabled
export COBRA_PREENTRY_DATA_ROOT=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_slope_strip/20261210_slope_r1
export COBRA_SETTLED_RUN="$RUN"
CHECK=$(mktemp -d)
"$PY" scripts/user/analyze_cobra_settled.py "$RUN" audit "$CHECK"
"$PY" -m unittest discover -s scripts/user -p 'test_cobra*.py' -v
CHECK=$(mktemp -d)
"$PY" scripts/user/analyze_cobra_settled.py "$RUN" evidence "$CHECK"
CHECK=$(mktemp -d)
"$PY" scripts/user/analyze_cobra_settled.py "$RUN" figures "$CHECK"
```

审计、专项与图表各自读取封存的上游输入，不把重算输出冒充原始结果。case_data/manifest.json 对 case_data 内除清单本身外所有轻量文件按相对路径计算 SHA-256。轨迹与 checkpoint 不入库。
