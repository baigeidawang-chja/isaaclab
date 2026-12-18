# Cobra Flex 4F-2A-R｜从本车保护交接到学习后撤再停

[实验记录](../../../experiments/2026-12-17_cobra_flex_4F2AR.md) · [方法和口径](methods.md) · [论文第二至第五章](chapters.md) · [实际命令及退出](case_data/execution.csv) · [原始文件 SHA-256](case_data/hashes.json)

**冻结网络在 P01 与其通信变体 R2 完成自主运动恢复，P06 与五拍覆盖失败。原严格验收不通过。** 本轮只限模拟许可。以下命令说明实际发生的过程，并非再次授权。

## 证据导航

- [指令摘要与预登记](case_data/preregistration_redacted.json)，[封存](case_data/seal.sha256)，[历史来源](case_data/history/done.json)，[文件校验](case_data/history/verified.json)，[阶段与例外](case_data/index.json)，[监督记录](case_data/supervision.txt)。原指令存外盘 instructions.md。
- [同批接触复核](case_data/evidence/summary.csv)，[原始点映射](case_data/contact/detail.json)，[逐轮事件](case_data/evidence/events.csv)，[±10 ms 窗](case_data/evidence/windows.csv)。事件表是逐轮展开，不能直接以行数当作退出次数。点数组、轮心与车体位姿在外盘 contact_01/{detail.npz,body.npy}，重建映射在 evidence_01/points.npz。
- [历史口径回归](case_data/inventory/historical.csv)，[资格和排序](case_data/labels/ranking.csv)，[同发令前缀](case_data/labels/common_prefix.csv)，[数据来源](case_data/labels/sources.csv)，[逐决定权重和掩码](case_data/labels/provenance.csv)，[分歧](case_data/labels/conflicts.csv)。以 full motion candidate 与实际入损失层分开计数。mask 为主屏蔽原因，forced 列独立保留。
- [计数反例](case_data/micro/count_queue.csv)，[参数轨迹](case_data/fit/loss.csv)，[训练召回](case_data/fit/recall.csv)，[逐拍输出](case_data/fit/probabilities.csv)，[独立回载](case_data/reload/done.json)，[开发判决](case_data/decision/done.json)，[冻结](case_data/freeze/done.json)，[权重索引](case_data/model_index.json)。外盘 labels_01/train.npz 为损失张量，fit_01/initial.pt 与 last.pt 含权重及优化器。
- [全部历史及新增](case_data/audit/all_trials.csv)，[冻结对照矩阵](case_data/audit/matrix.csv)，[保护与权限](case_data/results/permission.csv)，[五拍真实报文](case_data/interrupt/dispatch.csv)，[复测](case_data/replica/trials.csv)。每条轨迹重新沉降，原跨阶段接力不靠状态快照。control 列 M1/M2/M4/M3 为 FL/FR/RL/RR 整数；每车 CSV 和 polls.csv、permissions.csv、raw/yaw/tiles_*.npy、network.npz、history.npz、timings.json、runtime.json 在对应外盘阶段。
- [独立物理复算](case_data/audit/endpoints.csv)，[运动确认后支撑](case_data/audit/clearance_and_support.csv)，[原始观测复算](case_data/audit/reconstruction.csv)，[网络与遮蔽](case_data/audit/network.csv)，[配对与分歧](case_data/audit/contrasts.csv)，[同令窗口](case_data/audit/received_pairs.csv)，[拒收记录](case_data/failures/covers_01/rejected.txt)，[测试](case_data/tests/console.txt)。
- 新入口 scripts/user/run_cobra_renew.py；实跑 cobra_renew.py；审计 analyze/contact/verify/label/train/audit/plot/archive_cobra_renew.py；测试 test_cobra_renew.py；研究包 cobra_flex/renew_plan.py、renew_score.py。新监督器只允许本轮固定预算，旧 retreat 源文件和历史命令不改。版本按 [实际启动快照](case_data/source_history.json) 和外盘每阶段代码副本区分。

## 不启动仿真的只读复核

在 /home/chja/IsaacLab 下使用原 env_isaaclab。第一条加载独立权重，第二项从原始端点和反馈重算到临时目录。不会启动车辆或训练。

```bash
PY=/home/chja/miniconda3/envs/env_isaaclab/bin/python
R=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_first_brake/20261217_212119_4F2AR
"$PY" -c 'import sys; from pathlib import Path; sys.path.insert(0,"scripts/user"); from run_cobra_renew import finished; from cobra_flex.retreat_net import restore; r=finished(Path(sys.argv[1]),"freeze"); print(r["sha"],restore(Path(r["model"]),r["sha"]))' "$R"
D=$(mktemp -d)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" scripts/user/analyze_cobra_renew.py "$R" audit "$D"
```

[测试控制台](case_data/tests/console.txt)对应：

```bash
export COBRA_RENEW_RUN="$R"
export COBRA_RETREAT_RUN=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_first_brake/20261217_202552_4F2A
export COBRA_ROBUST_RUN=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_first_brake/20261217_191041_4F1R7
export COBRA_SETTLED_RUN=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_first_brake/20261217_181615_4F1R6
export COBRA_PREENTRY_DATA_ROOT=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_slope_strip/20261210_slope_r1
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" -m unittest discover -s scripts/user -p 'test_cobra*.py' -v
```

## 历史执行清单（不重启）

以下逐行参数传给 `"$PY" scripts/user/run_cobra_renew.py "$R"`。检查活动 PID、日志尾、拍数、GPU、失败标志后才人工调用同一入口 ping。无自动心跳，PAUSE 不清除。跨阶段仍用同一 T0、独立锁和训练游标。

```text
prepare history contact --document /home/chja/Downloads/CobraFlex_4F-2A-R_恢复策略训练与自主后撤再停车闭环验证_12小时Codex指令.md
evidence inventory
supplement
labels micro
fit reload dev decision
repair revise tune reload2 dev2 review freeze main results
interrupt covers repeat replica
covers repeat replica
```
audit figures tests
```

监督器按实际结果跳过无授权的纠偏分支，covers_01 只读校验因入口字段缺失报错，修正后从 covers_02 接续。最终导出使用 `"$PY" scripts/user/archive_cobra_renew.py "$R"`，仅新建归档，已封存时不再执行。

## 论文插图

每张均有矢量 PDF、300 dpi PNG 和数据 CSV。图 3 分图按有数据范围显示，分支未退净时过退为 NA；图 6 不同子图为不同时间尺度，按 50 ms 抽取展示，不用于判决。

- S / M / C 与失败：[PDF](case_data/figures/01_layers.pdf) · [PNG](case_data/figures/01_layers.png) · [底表](case_data/figures/01_layers.csv)
- 四例缺口或真实越限：[PDF](case_data/figures/02_contact.pdf) · [PNG](case_data/figures/02_contact.png) · [底表](case_data/figures/02_contact.csv)
- 候选净空与过退：[PDF](case_data/figures/03_selection.pdf) · [PNG](case_data/figures/03_selection.png) · [底表](case_data/figures/03_selection.csv)
- 首版拟合与转折（另见 04_examples.csv）：[PDF](case_data/figures/04_fit.pdf) · [PNG](case_data/figures/04_fit.png) · [底表](case_data/figures/04_fit.csv)
- 首次保护至自主再停：[PDF](case_data/figures/05_handoff.pdf) · [PNG](case_data/figures/05_handoff.png) · [底表](case_data/figures/05_handoff.csv)
- 同态 Z/T/L：[PDF](case_data/figures/06_motion.pdf) · [PNG](case_data/figures/06_motion.png) · [底表](case_data/figures/06_motion.csv)
- 迁移与覆盖：[PDF](case_data/figures/07_transfer.pdf) · [PNG](case_data/figures/07_transfer.png) · [底表](case_data/figures/07_transfer.csv)
- 提议、实发与计数：[PDF](case_data/figures/08_cover.pdf) · [PNG](case_data/figures/08_cover.png) · [底表](case_data/figures/08_cover.csv)
