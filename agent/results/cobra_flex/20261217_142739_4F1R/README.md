# Cobra Flex 4F-1R | 2026-12-17

**CF-HC 及时自主首发，通过正常反例，但未在任一后轮入带前实现持续停车。** 主三轨接触 0/3、配对 0/3、独立盲测 0。没有执行 C4、4F-2、后撤、主动探测或实机实验。7 次 Isaac Sim 正常退出。历史规则、参考锁存和训练样本不算自主成功。

[实验记录](../../../experiments/2026-12-17_cobra_flex_4F1R.md) · [论文章节](chapters.md) · [判决表](case_data/audit/comparison.csv) · [实际子进程命令](case_data/execution.csv) · [数据索引](case_data/index.json) · [测试](case_data/tests/console.txt)

- 物理真值、事件、优化器、接收帧、模型和图表 CSV：`/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_first_brake/20261217_142739_4F1R`。根目录 state.json 索引实际阶段、命令、退出、耗时和 SHA-256。各目录 hashes.json 覆盖该次代码快照及原始产物。审计包 manifest.json 覆盖 case_data 除自身以外的文件。
- 冻结依据：[预登记](case_data/preregistration.json)。新增源码为 scripts/user 下的 run_cobra_first、cobra_first、analyze_cobra_first、plot_cobra_first、archive_cobra_first、test_cobra_first，以及研究命名空间 cobra_flex 下 first_brake、first_policy、first_online。未改旧物理、旧控制和评价模块。
- [判据时标](case_data/figures/01_decisions.pdf) · [D](case_data/figures/02_D.pdf) · [O080](case_data/figures/02_O080.pdf) · [O070](case_data/figures/02_O070.pdf) · [后果差](case_data/figures/03_pairs.pdf) · [自主与外层](case_data/figures/04_closed.pdf) · [长窗](case_data/figures/05_drift.pdf) · [H-Z](case_data/figures/06_O070-CF-H-Z.pdf) · [HC-Z](case_data/figures/06_O070-CF-HC-Z.pdf) · [PPO](case_data/figures/07_online.pdf) · [回载](case_data/figures/08_policy.pdf)。
- 逐拍生存分布：fitB、fitC 下 *_distribution.csv，tick 为决定拍，send_s 为实际发令时刻，epoch 0 与末次分列。对照结果见 fitB/consequences.csv 和 fitC/pair_response.csv。数值缺失为 NA，无同条件数据不补全。CF-P 指 CF-HC-PPO。B0 与 O075 不计入 B1 主表资格。
- 43 条评价中 17 条自身接触通过，3 条完整配对通过，均为 B0。首次 audit_01 的错误延伸比较记录保存在 [失败目录](case_data/failures/audit_01/rejected.txt)；修正后 audit_02 使用 B0 自身参照，无物理重跑。全部物理和部署日志只在外盘。

## 已执行命令

以下为本机历史执行记录，不要为查看结果重新启动。单次 prepare 只允许新目录，监管 lease 超过 240 秒自动挂起；人工检查进度后使用 ping，主动暂停用 pause，进程已退出则 resume 从未完成阶段继续，不能延长登记时限。旧目录已封存，禁止续写。

```bash
cd /home/chja/IsaacLab
P=/home/chja/miniconda3/envs/env_isaaclab/bin/python
R=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_first_brake/20261217_142739_4F1R
D=/home/chja/Downloads/CobraFlex_4F-1R_首次制动决策学习与自主保持闭环验证_Codex指令.md
$P scripts/user/run_cobra_first.py "$R" prepare --document "$D"
$P scripts/user/run_cobra_first.py "$R" prior
$P scripts/user/run_cobra_first.py "$R" fill
$P scripts/user/run_cobra_first.py "$R" fitB playB
$P scripts/user/run_cobra_first.py "$R" release fitC playC gate
$P scripts/user/run_cobra_first.py "$R" trainP playP transfer
$P scripts/user/run_cobra_first.py "$R" audit figures tests
# 首次审计失败，修正 B0 额外分支索引后原命令再执行一次
$P scripts/user/run_cobra_first.py "$R" audit figures tests
$P scripts/user/archive_cobra_first.py "$R"
```

## 仅离线复核

保留环境变量 P、R。以下命令只读取先前完成的原始轨迹，写到新的临时目录，不启动 Kit，不覆盖历史结果。每个阶段的结论以该阶段源码快照为准。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export COBRA_PREENTRY_DATA_ROOT=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_slope_strip/20261210_slope_r1
$P scripts/user/analyze_cobra_first.py "$R" prior "$(mktemp -d)"
$P scripts/user/analyze_cobra_first.py "$R" audit "$(mktemp -d)"
$P scripts/user/analyze_cobra_first.py "$R" figures "$(mktemp -d)"
$P -m unittest discover -s scripts/user -p 'test_cobra*.py' -v
```
