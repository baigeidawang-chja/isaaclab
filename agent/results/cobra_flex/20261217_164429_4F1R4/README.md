# Cobra Flex 4F-1R4 复核索引

[实验报告](../../../experiments/2026-12-17_cobra_flex_4F1R4.md) · [论文图文](chapters.md)。所有工况为开发集，独立盲测 0。全程是仿真记录。“接收”只指进程内通知接口，绝不表示硬件收到了报文。

## 从表回到原车

- [预登记](case_data/preregistration.json)、[封印](case_data/seal.sha256)、[实际执行](case_data/execution.csv)、[原盘目录和权重哈希](case_data/index.json)、[每阶段实际源码哈希](case_data/source_history.json)、[原盘文件摘要](case_data/hashes.json)、[仓库校验](case_data/manifest.json)。预登记的 matrix 是允许的超集，实际用 routes 和 done，不能按预登记数量报成绩。每个通过阶段有独立 launch、exit、hashes。失败按原目录名留存。
- [旧链文件索引](case_data/history/input_index.json)、[旧车端点](case_data/history/regression.csv)、[实测路径明细](case_data/history/paths.csv)、[各次中断](case_data/history/breaks.csv)、[同输入反向偏好](case_data/history/conflicts.csv)。send 为实际发包拍，H 为报文数，t=k/20 秒。115 续发隔离；其早期效用已被 FirstR2 使用。全窗行为资格与完整证据资格不能互换。
- [偏离前缀](case_data/audit/prefix.csv)、[分化后果](case_data/audit/fork_windows.csv)、[原始中断](case_data/audit/fork_breaks.csv)、[人工与接管事件](case_data/audit/diagnostic_edges.csv)、[纠偏选择](case_data/resolve/done.json)。窗口 249、729 为右开控制拍索引，分别对应物理终点 12.45、36.45 s。B、C 和 D 均为诊断。
- [主模型输入](case_data/seq/sources.csv)、[完整路径各项](case_data/seq/shares.csv)、[损失](case_data/seq/loss.csv)、[主模型封存](case_data/verdict/done.json)、[保权系数](case_data/weight/pairs.csv)、[长时训练](case_data/longfit/shares.csv)。gap 为路径要求动作的概率减 0.5，包含首发前不能请求的情况。路径概率不是仿真成功率。
- [真实闭环](case_data/audit/conditions.csv)、[双窗](case_data/audit/windows.csv)、[方法](case_data/audit/methods.csv)、[原始越限](case_data/audit/breaks.csv)、[重新确认](case_data/audit/reconfirmation.csv)、[后轮](case_data/audit/rear.csv)、[分化](case_data/audit/split.csv)、[逐拍](case_data/audit/decisions.csv)、[过阈和请求](case_data/audit/requests.csv)、[上报](case_data/audit/reports.csv)、[B1](case_data/audit/b1.csv)、[因果性](case_data/audit/causal.csv)、[起步与时间戳](case_data/audit/sensor_audit.csv)。Z 的 request 是影子，applied 才是实际制动。等待期即使原始概率过阈也不发报。
- [参考逐拍](case_data/audit/reference_decisions.csv)、[参考统计](case_data/audit/reference_segments.csv)、[共同钟点不同历史](case_data/audit/same_clock.csv)。actual_misses 仅按会影响窗内动作的决定，shadow_misses 沿旧口径从首包同拍到窗末。NA 为未定义或缺测。先看 complete，再看物理保持，最后看是否自主。

原盘每个物理阶段 done.json 的 names 给出从零计数的槽号；ticks[i] 为该槽有效控制拍数，不能以最后一个存活槽补齐较短记录。按文件名排序拼接 raw、yaw、tiles 的时间维，取该槽的前 ticks[i]×100 行，再以场景边界截取有效物理端点。每拍 CSV 的时间是决定时刻，端点是执行后。物理轮顺序 FL/FR/RL/RR，报文 FL/FR/RR/RL。受试轮接触只看世界 Z 及分块载荷，不把它当作切向力。逐轮真实 Iq 无效。

## 只读复算

仓库根目录，同一已有环境。原始目录不允许写入；下列命令只在临时目录生成审计副本，不启动 Isaac Sim 或重新训练。复算前确认挂载路径与 index 一致。

```bash
PY=/home/chja/miniconda3/envs/env_isaaclab/bin/python
R=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_first_brake/20261217_164429_4F1R4
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 WANDB_MODE=disabled
export COBRA_PREENTRY_DATA_ROOT=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_slope_strip/20261210_slope_r1
"$PY" -m unittest discover -s scripts/user -p 'test_cobra*.py' -v
"$PY" scripts/user/analyze_cobra_sequence.py "$R" history "$(mktemp -d)"
"$PY" scripts/user/analyze_cobra_sequence.py "$R" resolve "$(mktemp -d)"
"$PY" scripts/user/analyze_cobra_sequence.py "$R" audit "$(mktemp -d)"
"$PY" scripts/user/analyze_cobra_sequence.py "$R" figures "$(mktemp -d)"
```

制图读取已封存的 audit。原始命令逐项见 execution.csv。调度器按本次真实开始时间限时，过期后不可拿旧授权重新启动。外盘保留当阶段源码和日志。不要向仓库放入权重、专利交底或物理 NPY。
