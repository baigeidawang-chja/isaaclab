# 4F-1R3 复核索引

[实验记录](../../../experiments/2026-12-17_cobra_flex_4F1R3.md) · [可编辑论文材料及五图](chapters.md)。全部是开发数据。旧 M11 按原 ID 标识，方法列写作 R3-Base；Z 为外层持续零速，不是自主成功。仓库不含物理原始块、权重或专利材料。

- [配置、版本、矩阵和输入源](case_data/preregistration.json)、[登记 SHA](case_data/seal.sha256)、[阶段命令、耗时和退出状态](case_data/execution.csv)、[权重及阶段索引](case_data/index.json)、[包内校验](case_data/manifest.json)、[原始输入](case_data/history/input_index.json)、[本轮文件索引](case_data/hashes.json)、[测试](case_data/tests/console.txt)。每个阶段原盘 launch.json 还记录当时源码 SHA。物理块名 raw、tiles、yaw，按时间、槽号、列存储，以 done.json 的 names/ticks 和实际边界截断；逐车 CSV 为控制、接收报文和反馈。禁止用其他槽尾部补齐。人工路线的队列边沿在外盘 manual_edges.json 单列，不是风险上报。
- A：[旧轨复算](case_data/history/regression.csv)、[冻结 11 点预测](case_data/history/sealed_11.csv)、[相同输入](case_data/history/conflicts.csv)、[近邻](case_data/history/closest.csv)。首发/续发标签只用于表述两种因果后果。原 B1 不含 queued 列，表内 inferred_first_queue 来自上一拍请求和当拍 applied；续发以历史同前缀 Release 分支实录队列交叉核对。
- B：[11 对后果](case_data/learn/early_pairs.csv)、[两拍对照](case_data/learn/pulse.csv)、[逐包端点](case_data/audit/packet_response.csv)、[前缀哈希](case_data/audit/packet_prefix.csv)、[接触](case_data/audit/manual.csv)。keep/open 分别为持续制动和下一拍起恢复本车 B1，余距 mm、回退 back 为 m、时间 s。12.45 s 短窗两侧同长。pulse.strict_hold 只描述物理容差，须另看 continuous。图 02 数据用 pulse_series.csv。
- C：[各组贡献](case_data/audit/groups.csv)、[逐决策方向](case_data/audit/gradient_balance.csv)、[首发质量](case_data/audit/first_mass.csv)、[参考重放](case_data/audit/reference_segments.csv)。逐更新 loss、逐拍 distribution、逐对 contributions 在 learn 与 refit 中。图 03 对应 conflicts，图 04 对应 early_pairs、reference_decisions 和各组 loss。
- D/E：[主结果封存](case_data/verdict/done.json)、[逐车](case_data/audit/conditions.csv)、[方法](case_data/audit/methods.csv)、[双窗](case_data/audit/windows.csv)、[退出](case_data/audit/breaks.csv)、[上报](case_data/audit/reports.csv)、[后轮支撑](case_data/audit/rear.csv)、[B1 接触](case_data/audit/b1_contact.csv)、[因果检查](case_data/audit/causal.csv)。图 05 取 vehicle_series、pulse_series 和 reference_decisions。未确认时中断数 NA。short/long_physical_pass 仍要求报文连续；Z 的网络撤销是影子输出。严格自主通过另看 autonomous_pass 和 complete_protection。

## 只读复算

在本轮版本的仓库根执行。外盘沿用原目录结构。只复算审计及制图，不产生物理运行或权重。时间预算已从本次真实启动时刻登记，不重复使用本轮授权。

```bash
PY=/home/chja/miniconda3/envs/env_isaaclab/bin/python
R=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_first_brake/20261217_161047_4F1R3
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 WANDB_MODE=disabled
T=$(mktemp -d)
mkdir "$T/review" "$T/plots"
"$PY" scripts/user/analyze_cobra_dense.py "$R" audit "$T/review"
"$PY" scripts/user/analyze_cobra_dense.py "$R" figures "$T/plots"
diff agent/results/cobra_flex/20261217_161047_4F1R3/case_data/audit/methods.csv "$T/review/methods.csv"
COBRA_PREENTRY_DATA_ROOT=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_slope_strip/20261210_slope_r1 "$PY" -m unittest discover -s scripts/user -p 'test_cobra*.py' -v
```

## 本轮启动记录

以下是已完成运行的调度命令，不能对已封存目录重新 prepare。仅手工查验进度后更新 ping；240 s 无监管会暂停。late 仅为计划中的条件阶段名，实际由 verdict 选择，跳过时不启动仿真。

```bash
"$PY" scripts/user/run_cobra_dense.py "$R" prepare --document "/home/chja/Downloads/CobraFlex_4F-1R3_连续制动决策学习与自主停车保持验证_Codex指令.md"
"$PY" scripts/user/run_cobra_dense.py "$R" history branches
"$PY" scripts/user/run_cobra_dense.py "$R" learn main verdict
"$PY" scripts/user/run_cobra_dense.py "$R" late refit candidate
"$PY" scripts/user/run_cobra_dense.py "$R" audit figures tests
"$PY" scripts/user/archive_cobra_dense.py "$R"
```
