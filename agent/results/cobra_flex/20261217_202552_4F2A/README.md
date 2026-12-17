# 4F-2A｜P01 同车后撤、退净和再次停车（停止待复核）

**结论：实现保护交接与有贡献的退行，未实现学习型自主恢复。** 51 个非零动作分支，42 个曾退净，23 个曾确认再停，0 个保持到 15 s。按指令 §7.1 停止拟合，不存在本轮恢复权重。无 R2、P06 恢复实跑或外部盲测。原保护模型不是恢复模型。

[正式记录](../../../experiments/2026-12-17_cobra_flex_4F2A.md) · [方法及输入字典](methods.md) · [论文章节](chapters.md) · [实际运行命令与退出码](case_data/execution.csv) · [预算、阶段及跳过原因](case_data/index.json)

## 证据入口

|问题|表格|
|---|---|
|运行与配置|[授权与预登记副本](case_data/preregistration_redacted.json)、[原预登记摘要](case_data/seal.sha256)、[来源](case_data/history/done.json)、[352 项](case_data/history/verified.json)、[监督](case_data/supervision.txt)、[初始化失败](case_data/failures/zero_01/failure.txt)|
|前缀、协议及撤权|[最大差与首差](case_data/align/prefix.csv)、[交接](case_data/audit/handoff.csv)、[权限反例](case_data/align/negative.csv)、[物理预检](case_data/preflight/protocol.csv)、[实发与拒绝](case_data/link/dispatch.csv)、[输入帧](case_data/audit/input_example.json)|
|全部行为|[55 车次](case_data/audit/all_trials.csv)、[独立端点](case_data/audit/endpoints.csv)、[同前缀核对](case_data/audit/pairs.csv)、[轮端分期](case_data/audit/wheel_phases.csv)、[收包](case_data/audit/reconstruction.csv)|
|方案与失败|[定时排序](case_data/rank/ranking.csv)、[全部来源](case_data/labels/sources.csv)、[82 个冲突](case_data/labels/conflicts.csv)、[15,548 个候选位置及掩码](case_data/labels/provenance.csv)、[无有效训练信号](case_data/labels/done.json)|
|接触与停车|[条件分解](case_data/audit/causes.csv)、[持续性](case_data/audit/durations.csv)、[逐次事件](diagnostics/events.csv)、[缺口交叉验证](diagnostics/summary.json)、[中断时间](case_data/labels/interruptions.csv)|
|测试与核查|[测试](case_data/tests/console.txt)、[只读复核](case_data/print.json)、[最终审计](case_data/audit/done.json)、[外盘指纹](case_data/hashes.json)、[轻量指纹](case_data/manifest.json)|

物理目录 zero、link、coarse、refine、vary 分别对应判定目录 align、preflight、edges、rank、labels。每个判定目录的 legacy.csv 为原评分器、trials.csv 为新增口径，prefix.csv 对比档案，permission.csv 记录同车许可，protocol.csv 为逐轮执行。首轮零组程序退出码为 0 但记录有 Python 异常，由监督器拒收，完整车次为 0。

## 图表

均有同名 300 dpi PNG、矢量 PDF 与 CSV 底表。以 proof_01 复核版为准。无学习数据，不画虚构训练曲线或迁移成绩。

1. [全流程与交接](case_data/figures/01_flow.pdf)
2. [两次指令切换](case_data/figures/02_wheels.pdf)
3. [自然与有令退行](case_data/figures/03_pair.pdf)
4. [51 条动作分支](case_data/figures/04_candidates.pdf)
5. [保持中断](case_data/figures/05_gaps.pdf) · [端点底表](case_data/figures/05_endpoints.csv)
6. [分段动作](case_data/figures/06_segments.pdf)

## 溯源示例

外盘根为 `/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_first_brake/20261217_202552_4F2A`。查 all_trials.csv 的 coarse/O070-P01_N096，按 state.json 得 coarse_01、槽 10。对 raw、tiles、yaw 分别按四位文件名排序拼接后取该槽；settling 单独读取。第 73,699 行为交接点（0 基），73,700…103,699 是恢复；第 11,903 个零基恢复端点即全局数组索引 85,603，对应全局 42.802 s、相对 5.952 s，列 14 是 RR 轮速。相同路径下的 O070-P01_N096.csv 第 k 行对应全局物理端点 [100k,100k+100)，dispatch.csv 的 j=k−737 是恢复实发拍。权限及来源另见 permissions.csv、ack.json、grants.json。raw 43 列按 xyz、4 轮坡程、3 维线速度、航向、四轮速度、轮角、世界 Z 合力、斜坡、请求、限幅、提交、积分排列；tiles 每轮上游/带/下游。图 2 从这些原始端点绘制，图 4 采用汇总跨度，不能将图 4 的保持跨度与旧主动判据的同步时长混用。

## 命令与复算边界

从仓库根目录使用 env_isaaclab。下列为本轮实际阶段顺序，仅供追溯；原目录不可重建，不续租、不重启、不重新训练。运行目录从 20:25:52+08 起算，最晚 06:25:52 转入收尾，08:25:52 绝对截止。单卡单进程组，实际检查后人工 ping，监督间隔上限 240 s。

```bash
PY=/home/chja/miniconda3/envs/env_isaaclab/bin/python
RUN=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_first_brake/20261217_202552_4F2A
DOC='/home/chja/Downloads/CobraFlex_4F-2A_学习型主动后撤与再次停车闭环验证_12小时夜间Codex指令.md'
"$PY" scripts/user/run_cobra_retreat.py "$RUN" prepare history zero --document "$DOC"
# 首次初始化失败后，修正旧锁存字段
"$PY" scripts/user/run_cobra_retreat.py "$RUN" zero
"$PY" scripts/user/run_cobra_retreat.py "$RUN" align link preflight coarse edges
"$PY" scripts/user/run_cobra_retreat.py "$RUN" refine rank
"$PY" scripts/user/run_cobra_retreat.py "$RUN" vary labels
# labels 已判定无示范；监督器只执行剩余独立任务
"$PY" scripts/user/run_cobra_retreat.py "$RUN" resume
"$PY" scripts/user/archive_cobra_retreat.py "$RUN" --proof
"$PY" scripts/user/archive_cobra_retreat.py "$RUN"
"$PY" scripts/user/explain_cobra_retreat.py "$RUN" "$RUN/explain_01"
```

只读复算用以下命令，保留原盘挂载及 R5–R7 原档。只生成临时文件，不含物理、优化或历史覆盖：

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
for ST in history align preflight edges rank labels audit figures
do
  mkdir "$OUT/$ST"
  "$PY" scripts/user/analyze_cobra_retreat.py "$RUN" "$ST" "$OUT/$ST" || break
done
"$PY" scripts/user/explain_cobra_retreat.py "$RUN" "$OUT/events"
export COBRA_RETREAT_RUN="$RUN"
export COBRA_ROBUST_RUN=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_first_brake/20261217_191041_4F1R7
export COBRA_SETTLED_RUN=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_first_brake/20261217_181615_4F1R6
export COBRA_PREENTRY_DATA_ROOT=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_slope_strip/20261210_slope_r1
"$PY" -m unittest discover -s scripts/user -p 'test_cobra*.py' -v
```

本轮程序：scripts/user 下 run_cobra_retreat 管理预算、锁与封存，cobra_retreat 驱动物理，analyze/verify/audit/explain 负责来源、评分、复算和分解，train 为条件训练入口，plot/archive 和 test 负责交付；研究包 cobra_flex 下新增 retreat_plan、retreat_dispatch、retreat_net、retreat_score。入口白名单与阶段产物分别核对，旧轨迹、旧模型、旧评分器及环境不变。运行时版本及每阶段源码存外盘；补充事件脚本另见 diagnostics/summary.json。
