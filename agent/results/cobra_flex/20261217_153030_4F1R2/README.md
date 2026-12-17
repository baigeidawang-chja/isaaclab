# 4F-1R2 审核索引 | 2026-12-17

结论见[实验记录](../../../experiments/2026-12-17_cobra_flex_4F1R2.md)，可编辑[论文第二至第五章](chapters.md)。本目录不含原始物理块和权重；同名实际外盘目录保留全部阶段快照和失败尝试。独立盲测为 0。

- [预登记](case_data/preregistration.json) 与 [摘要](case_data/seal.sha256)；[原始输入](case_data/history/inputs.json)、[本轮原始索引](case_data/hashes.json)、[阶段及权重摘要](case_data/index.json)、[逐阶段命令与退出码](case_data/execution.csv)、[单测](case_data/tests/console.txt) 和 [文件校验](case_data/manifest.json)。每个外盘阶段的 launch.json 保存对应代码 SHA-256，exit.json 保存退出状态。测试和制图自身的摘要由 index 中的阶段 seal 覆盖。*.pt 仅在外盘。
- 阶段 A：[30 点及长窗](case_data/signals/mechanics.csv)、[轮询相位](case_data/signals/available.csv)、[分段留出](case_data/signals/folds.csv)、[邻点](case_data/signals/adjacent.csv)。long 是人工持续发零，不能记入自主保护。
- 阶段 B：[16 对](case_data/learn/pairs.csv)、[逐对输出与梯度](case_data/learn/gradients.csv)、[首发分布](case_data/audit/survival.csv)、[逐拍示例](case_data/learn/M11_distribution.csv)、[强制续发回放](case_data/audit/forced_replay.csv)。质量为首发概率分布，不是成功率。M00 为旧 CF-HC 同权重开发基线。
- 阶段 C：[主判定](case_data/classify/done.json)、[补样前封存](case_data/classify/sealed.csv)、[5 对实测](case_data/predict/extra_pairs.csv)、[增强候选](case_data/refit/gradients.csv)、[方法](case_data/audit/methods.csv)、[新车](case_data/audit/conditions.csv)、[含旧对照](case_data/audit/comparison.csv)、[双窗](case_data/audit/windows.csv)、[越限](case_data/audit/breaks.csv)、[上报](case_data/audit/reports.csv)、[后轮](case_data/audit/rear_support.csv)、[因果](case_data/audit/invariance.csv)、[失败](case_data/audit/reasons.csv)。O070 发令首段长度 first_train 按连续实际零包计，release_decision_s 为网络首次撤销，Z 仍由外层续发。人工参考与解除分支不发真实策略报警。Z 的上报来自影子网络。正常轨驶出后余距为负，不按保护失败计。
- 原始列：每车控制 CSV 在该阶段目录；raw、yaw、tiles 分块按物理端点、槽号存储，槽映射来自 done.json，禁止用其他车的尾部填充。世界 Z 载荷不是纵向摩擦力。轴序 FL/FR/RL/RR，线序 FL/FR/RR/RL。未确认时保持中断次数为 NA；区分短窗、长窗及长窗提前终止。
- 图 02/03/04/05 数据分别来自 signals/mechanics、signals/available 与 rank_summary、learn/*distribution 与 gradients、figures/closed_loop 与 diagnostic_series 及 learn/reference_prob。图仅为展示聚合，判定直接使用逐 0.5 ms 端点。

## 复核命令

以下从仓库根目录运行，只读原始目录；分析写入新建的临时目录，不能把已有阶段作为输出。复算依赖清单中三个历史根和对应轨迹仍在原盘。

```bash
PY=/home/chja/miniconda3/envs/env_isaaclab/bin/python
R=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_first_brake/20261217_153030_4F1R2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 WANDB_MODE=disabled
T=$(mktemp -d)
mkdir "$T/review" "$T/plots"
"$PY" scripts/user/analyze_cobra_timing.py "$R" audit "$T/review"
"$PY" scripts/user/analyze_cobra_timing.py "$R" figures "$T/plots"
diff "$R/$( "$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]))["stages"]["audit"]["dir"])' "$R/state.json" )/methods.csv" "$T/review/methods.csv"
COBRA_PREENTRY_DATA_ROOT=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_slope_strip/20261210_slope_r1 "$PY" -m unittest discover -s scripts/user -p 'test_cobra*.py' -v
```

以下为本轮真实执行入口记录，**不是复跑授权**。原绝对时钟、目录与封存不能复用为新实验；4 小时预算内单 GPU 串行，最后 30 分钟预留。监督者检查活进程输出后才发送 ping，停顿后由已封存阶段继续。物理子进程完整参数见 execution.csv，不可脱离登记单独运行。

```bash
"$PY" scripts/user/run_cobra_timing.py "$R" prepare --document "/home/chja/Downloads/CobraFlex_4F-1R2_首次制动时机与自主持续停车闭环验证_Codex指令.md"
"$PY" scripts/user/run_cobra_timing.py "$R" history long
"$PY" scripts/user/run_cobra_timing.py "$R" signals learn main
"$PY" scripts/user/run_cobra_timing.py "$R" classify comparisons release predict refit enhanced
"$PY" scripts/user/run_cobra_timing.py "$R" audit figures tests
"$PY" scripts/user/archive_cobra_timing.py "$R"
```
