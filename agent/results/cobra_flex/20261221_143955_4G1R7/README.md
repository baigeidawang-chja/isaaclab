# 4G-1R7 小型审核包：D7 完成，无合格提名

[中文实验记录](../../../experiments/2026-12-21_cobra_flex_4G1R7.md)。
时间基准为上海时区；ID 20261221_143955_4G1R7；目录前缀为
`/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_4g1r7/20261221_143955_4G1R7`。
本包不是一组独立盲测。Y 是唯一主对照。第 8 批三组标称自主联合均 3/8，与 Y 相同，但成功集合各有一进一出。保留 Y，不加训，V7/H7 未测。

## 如何核查

1. [预登记](preregistration.json)含历史排除、分层抽样、位置、槽位、通信和批次；T 加 open 是训练池，commD 和 commH 是相应面板的子集，不额外计数。未用的 V/H 也需留在历史登记中。[启动索引](launch_index.csv)给出了真正的命令、退出码、路径和版本散列；[模型](models.csv)含冻结 Y 与全部 24 个训练版本。每次启动的源码对应外盘 `<stage>/launch.json:sources` 和 `snapshots/<sha>.py`，不要用预登记时尚未完成的源码列表代替各批快照。
2. [全部成绩](rates.csv)、[逐位置](positions.csv)、[相对 Y 得失](paired_changes.csv)、[逐车](vehicles.csv)、[提名失败项](nomination.csv)、[完整封存决定](nomination.json)。位置 um 是相对起点偏移（微米），clock=joint 是通信联合扰动，指标 joint 是同位自主联合；二者含义不同。Sxx 是通过总数，Sxx_active 排除旁路并要求实际量化降速。safe 保轴；stop 完整短停；shared_hold 仅双方均保轴；C 为严格接触资格，不是分轴训练组；double_joint 按双轴都减速复核。J06 另要求两车严格接触均通过。NA 不表示零。proposal/zero/redrive/hu 是 50 ms 拍号；confirm、first_break、loss_s 以秒计，out_ms 是累计越限毫秒。
3. [训练批次](ppo.csv)、[真实更新](steps.csv)、[回报分布](reward_distribution.csv)、[逐车结算](training_cars.csv)。A 的 own_new 和 pair_offer 只作同轨迹核查，实际进入 GAE 的是分项、pair 和 used。外盘每批 `returns.npz` 的 credit 数组列依次为提案拍、派发拍、奖励、优势、价值目标、阶段。模型、优化器/续训随机键、结算和进程日志分别为 `policy.pt`、`restart.pt`、`credit.json`、`console.log`。
4. [测试](tests.json)、[重放和共同前缀](replay.csv)、[分轴执行](axes.csv)、[分轴量化分布](axis_distribution.csv)。后者是 D7 确定性 C 组 MOVE，以 0.1 rpm 为一格，前减后，负数表示后快；after_loss 是长带失守时刻及之后派发，其余为 on_task，并非都属于有效保护决策。DY 保存原物理数组；训练和 D7 新模型在进程内用完整端点评分，再保存压缩轨迹、逐拍响应、失败摘要及指纹。未存全量端点的记录不能事后任意改判据重评分。
5. [封存收据](receipt.json)含 34 个退出收据哈希和本包 26 项证据哈希。退出收据再覆盖逐车文件和日志。正文和 README 是封存后的解释，不是评分输入。只读复查（在原仓库和对应挂载盘上执行，不启动仿真）：

```bash
export COBRA_R7_ID=20261221_143955_4G1R7 OMP_NUM_THREADS=1
PY=/home/chja/miniconda3/envs/env_isaaclab/bin/python
"$PY" -B scripts/user/close_4g1r7_review.py --verify
"$PY" -B scripts/user/audit_cobra_r7.py DY A01 B01 C01 DA08 DB08 DC08
```

第二条审计命令用各阶段实际输入权重重放历史，不是新增独立闭环。要回载训练后的权重，例如 C08，用 `cobra_flex.axis_gru.load_policy(ROOT/"C08/policy.pt","C")`，对应确定性回放阶段为 DC08。批次 C08 本身采样时使用的是 C07。禁止在本 ID 上重复生成或覆盖原文件。

## 三张图

- [等预算轨迹](01_training.png) | [PDF](01_training.pdf) | [数据](source_01_training.csv)
- [D7 逐位置比较](02_pairs.png) | [PDF](02_pairs.pdf) | [数据](source_02_pairs.csv)
- [真实短带通过与长带保持中断](03_axles.png) | [PDF](03_axles.pdf) | [数据](source_03_axles.csv)

图 3 在 C08 标称已保轴、发生保持退出且确有分轴的例子中选取同位指令差较大的轨迹。只为展示执行过程。图中 50 ms 端点不用于重判 0.5 ms 退出。未提停的 −6.95 mm 长带仍在逐车表，初版示图留在外盘 figure3_preflight。
