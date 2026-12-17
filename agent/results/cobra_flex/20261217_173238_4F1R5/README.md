# 4F-1R5 复核入口

[实验报告](../../../experiments/2026-12-17_cobra_flex_4F1R5.md) · [论文章节](chapters.md) · [总体判决](case_data/figures/qualification.csv) · [工程后果](case_data/figures/outcomes.csv)

**短窗行为通过不代表获得长窗保护。** 不启动 4F-2。只在原开发工况上评估，独立盲测 0。正式 H/HU 为两次配对的末次模型；Z 是外层保持；Seq-Task 是已验证报文等价的任务逻辑重放。Pulse 是一次人为误包，非成绩。

## 快速查证

|疑问|直接证据|
|---|---|
|用什么路径，谁被隔离|[历史筛选](case_data/history/paths.csv)、[拟合来源与分段哈希](case_data/fit/sources.csv)、[末次权重](case_data/fit/done.json)|
|按车、按窗的原始判决|[三路对照](case_data/audit/conditions.csv)、[双窗](case_data/audit/windows.csv)、[方法](case_data/audit/methods.csv)、[后轮](case_data/audit/rear.csv)|
|HU 为什么在 27.35 s 正驱|[解除与复驱前后各半秒](case_data/figures/release.csv)、[逐拍](case_data/audit/decisions.csv)、[影子请求](case_data/figures/shadow_reports.csv)|
|谁申请、谁允许前进|[自主事件](case_data/figures/actor_reports.csv)、[任务确认](case_data/task/acknowledgements.csv)、[任务权限逐拍](case_data/task/authority.csv)、[等价性](case_data/task/coordination.csv)|
|正常起步与备用解释|[误包结果](case_data/audit/counter.csv)、[误包事件](case_data/audit/counter_events.csv)、[历史反例](case_data/audit/historical_pulse.csv)、[相同轨迹](case_data/audit/reference.csv)|
|输入是否泄漏|[复算与因果性](case_data/audit/causal.csv)、[175 列顺序](verification/order.json)、[保掩码消融](verification/mask_preserved.csv)、[逐车报文独立复算](verification/wire.csv)|
|是否接触合格|[逐轮接触](case_data/physics/contacts.csv)、[门槛缺口](case_data/physics/gaps.csv)、[车体与保持](case_data/physics/consequences.csv)、[轮端中断](case_data/physics/excursions.csv)|
|复核环境和异常|[预登记去设备细节副本](case_data/preregistration_redacted.json)、[运行总表](case_data/execution.csv)、[失败日志](case_data/failures/history_01/console.txt)、[281 项测试](case_data/tests/console.txt)、[补核记录](verification/status.json)|

`conditions` 的短窗字段不代表长窗；完整判定用 `windows` 与身份列，正常组没有制动窗。若同一路径为 Z，`request` 是潜在请求，`applied` 才是受外层影响的实际发送。`request` 不等于上升沿。`first_contact_failure_s` 是最早不可逆门槛违反，非首次零载。`gaps` 只列超过时长、涉及轴或占比预算的段，全部缺口在外盘。`NA` 不得填 0。确认后列仅在确认存在时解释。

## 核验数据与代码

- Git 基线 fcc0ee0a35e4289c71aeeea96d2bf7ce86a89238；本包位于 `agent/results/cobra_flex/20261217_173238_4F1R5`。原始分块、模型、运行环境和完整诊断只在外盘 `/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_first_brake/20261217_173238_4F1R5`。R4 和上游按 `case_data/history/input_index.json` 绝对路径与哈希定位。
- `case_data/manifest.json` 覆盖主包，不包括自身与可编辑稿；`verification/manifest.json` 单独覆盖补核。`case_data/seal.sha256` 对应外盘未脱敏的预登记原件，**不是**去设备细节副本。`index.json` 记录每阶段封印，`hashes.json` 索引主要原始文件，`source_history.json` 是每阶段实际脚本哈希。图 05_outcomes 使用外盘 `print_01` 仅移开图例，CSV 与 `figures_01` 逐字节相同。
- 入口：`scripts/user/run_cobra_coherent.py` 管理预登记、源文件快照、预算和串行执行；`cobra_coherent.py` 采集；`analyze_cobra_coherent.py` 负责训练、事件与回放；`diagnose_cobra_coherent.py` 负责原始物理复核；`plot_cobra_coherent.py`、`archive_cobra_coherent.py` 出图与封存；`verify_cobra_coherent.py` 是封存后只读交叉检查；`test_cobra_coherent.py` 含 15 个新增单测。研究包新增 `coherent_plan.py`、`coherent_policy.py`、`coherent_task.py`。未替换原执行器、协议和旧路由。

以下命令在仓库根目录运行，只读原始证据，复算输出用空临时目录，不重新训练或启动物理：

```bash
PY=/home/chja/miniconda3/envs/env_isaaclab/bin/python
R=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_first_brake/20261217_173238_4F1R5
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export COBRA_PREENTRY_DATA_ROOT=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_slope_strip/20261210_slope_r1
"$PY" -m unittest discover -s scripts/user -p 'test_cobra*.py' -v
"$PY" scripts/user/analyze_cobra_coherent.py "$R" history "$(mktemp -d)"
"$PY" scripts/user/analyze_cobra_coherent.py "$R" task "$(mktemp -d)"
"$PY" scripts/user/analyze_cobra_coherent.py "$R" physics "$(mktemp -d)"
"$PY" scripts/user/analyze_cobra_coherent.py "$R" audit "$(mktemp -d)"
"$PY" scripts/user/analyze_cobra_coherent.py "$R" figures "$(mktemp -d)"
"$PY" scripts/user/verify_cobra_coherent.py "$R" "$(mktemp -d)/check"
```

上述各项独立重读旧封存阶段，未让临时结果流回实验。`case_data/execution.csv` 保存实际子进程命令、退出码和时间，**不要直接以历史输出目录重跑**。当时监管入口为 `run_cobra_coherent.py R prepare history --document 附件`，随后按预登记顺序 `history`（纠正汇总断言）、`unit`、`fit lock`、`play`、`task`、`taskplay counter`、`physics audit`、`figures tests`。taskplay 因等价跳过。每次真实启动受 240 s 租约和总预算控制。归档命令 `archive_cobra_coherent.py R` 仅在新包不存在时执行一次。补核首版把 Z 的队列当未锁存上拍请求，在 522/736 点报错，外盘 `mask_01/README.md` 为人工摘录，首次终端未重定向，无精确起止；`mask_02` 用原始请求/队列/强制/实际分别检查，7,746 拍一致，无重复物理或训练。
