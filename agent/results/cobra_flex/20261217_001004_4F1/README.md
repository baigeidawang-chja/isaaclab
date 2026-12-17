# Cobra Flex 4F-1 / 4F-2 审核入口

**有单车风险差异和真实制动证据，未完成自主持续保护。** 主方案 H+ 种子 42 从未在正向任务请求停车。主矩阵 21 条中，全窗接触通过 3 条、严格配对 0 条，独立盲测 0。D、O080 均能通过；O070 75 s 未出；O075 横向离场截断。无首报的停车短窗与长窗均不适用，不是通过。没有实机试验。4F-2 只做了离线评价和反例，不具备启动物理恢复的条件。

## 阅读顺序

- [实验记录](../../../experiments/2026-12-17_cobra_flex_4F1_overnight.md)、[导师汇报](brief.md)。
- [第二章](chapter2.md)与 [29 点](case_data/old/brakes.csv)、[六条长窗及各次发令](case_data/windows.csv)、[中断明细](case_data/breaks.csv)。
- [第三章](chapter3.md)与 [单车评分](case_data/risk/risk_events.csv)、[风险拟合](case_data/risk/risk_fit.csv)。
- [第四章](chapter4.md)与 [训练汇总](case_data/training.csv)、[首次尝试](case_data/train_HP_attempts.csv)、[优势与灵敏度](case_data/train_HP_credit.csv)。
- [第五章及实机空表](chapter5.md)、[导师用表](case_data/chapter5.csv)、[全量结果](case_data/conditions.csv)、[图表](case_data/figures)。
- [方法矩阵](case_data/matrix.csv)、[分支命令](case_data/stages.csv)、[独立复算](case_data/recheck.csv)、[同轨与冻结](case_data/score_audit.csv)、[接触缺口](case_data/gap_groups.csv)、[证据索引](case_data/raw_index.json)、[封存清单](manifest.json)。

## 外盘数据布局

**最终索引**：`/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_risk_night/20261217_050151_4F1_reset`。修订后 train_HP_02/agent_72.pt 为主权重，SHA-256 `231383061e6fd4c96cea946b76ea30c8aa27b4669194a043b6f5591047c84c54`。只使用本目录中的 PPO 做结论。按 state.json 的 dir 定位复用项，不能仅凭子目录同名判断。每个进程的代码、launch.json 和 hashes.json 为准。未封存的 train_HP_01 中途失去监督，保留失败，不拼接回合。

**原始索引**：`/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_risk_night/20261217_001004_4F1`。复用此处 history、start、check、risk、rules 和 mechanics。旧 PPO 在局部复位中错误地将父层位置写入根刚体。原 7 组优化、对应回载和 1 次精度失败只能作诊断，见 [隔离清单](case_data/quarantine/stages.json) 与 [复位审核](case_data/quarantine/reset_HP.csv)。修订批次的 [复位表](case_data/train_HP_reset.csv)、[修订说明](case_data/revision02.json)、[消融](case_data/ablation.csv) 与旧结果不合并。

- history_01 从旧索引重读原始物理块；check_01 给出本次 12 条回归；mechanics 按阶段比较冲量、接触与个别中断原始局部窗。risk_01 的 H.pt 等为独立风险评分器，风险评分不等同于策略概率。
- start、rules、play、stress 目录中，物理块按控制时间排序，每行一个 0.5 ms 端点，按槽截取实际终止步。raw 的半开列区间：0:3 根质心 XYZ、3:7 四轮坡程、7:10 根线速度、10 航向、11:15 轮速、15:19 角位置、19:23 世界 Z 接触、23:27 斜坡目标、27:31 PI 请求、31:35 限幅、35:39 提交、39:43 积分。yaw 和 tiles 分开；顺序 FL FR RL RR。时间、报文和本地上报见控制 CSV、reports.json。根部速度不是五体各质心加权速度。真实 Iq 无效。
- 训练块在 43 列之后加横摆率，frames 每步 23 维，steps 同步记录当前样本与执行中的前拍，valid 才计更新。原始 updates 的确认是全材料物理事件，核实 O070 需用分材料 coverage 与 training 的 confirmations，不能混入正常组误停。H+43、H+44 只改变优化种子；Clean 是 H+ 无训练扰动。M10d、H+d、H+Pd 对应去导航纠偏。Z 为外层锁停诊断。NA 为无事件或不可计算。
- audit 的 analysis/conditions.csv 是最终汇总；首次 main 不含后续追加组。模型影子回放只作对齐和因果核对，不计为干预后物理运行。大体积原始文件及权重不入仓库。

## 不启动物理的复算

仓库根目录运行。以下各输出用新建目录，不改写已封存结果。最后两项直接读取 state.json 已核实的原始阶段和审计包；单独复算不会更新训练权重。

```bash
PY=/home/chja/miniconda3/envs/env_isaaclab/bin/python
R=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_risk_night/20261217_050151_4F1_reset
P=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_risk_night/20261217_001004_4F1
T=$(mktemp -d)
mkdir "$T/previous" "$T/check" "$T/audit" "$T/figures"
"$PY" scripts/user/analyze_cobra_night.py "$R" history "$T/previous"
"$PY" scripts/user/analyze_cobra_night.py "$R" check "$T/check"
"$PY" scripts/user/mechanics_cobra_night.py "$R" "$T/physics"
"$PY" scripts/user/score_cobra_night.py single "$R" "$P/start_01/O070-B1.csv" "$T/single.csv"
"$PY" scripts/user/audit_cobra_night.py "$R" audit "$T/audit"
"$PY" scripts/user/plot_cobra_night.py "$R" figures "$T/figures"
COBRA_PREENTRY_DATA_ROOT=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_slope_strip/20261210_slope_r1 "$PY" -m unittest discover -s scripts/user -p 'test_cobra*.py' -v
```

单车评分命令只选择接收传感列与当前时标，不读取材料、目标或配对轨迹。接收帧间隔不完整则拒绝整段；M10 缺少有效证据时记 NA。t=0 的静止评分不是正需求报警。实测 1500 拍重算与归档 H、S 分数最大差 2.6e-8、1.4e-9，M10 中位数误差 0。闭环权重经 night_ppo.reload_model 核对。离线 audit 与图表脚本读 state.json 已封存的输入，不会自动替换原分析或更新策略。运行中断时只有仍受原监督的进程可 ping 继续；其余从初态重启对应分支，不串接物理记录。本轮结束后无进一步授权。
